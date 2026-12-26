use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::*;
use crate::pc_bindless::emit::RawSiblings;
use crate::host::FastMap;
use crate::pc_bindless::{DirectSlotBatch, HeapError, PcDescriptorHeap, PcViewHandle, QueueFences, ViewKind};
use crate::shadow::Shadow;

const RAW_MAX: u64 = 512 << 20;
const EXACT_MAX: usize = 4096;
const FED_EXACT_MAX: usize = 1 << 15;
const GRID: u64 = 16;
const FED_RECORD_MAX: usize = 96 << 10;
static RECORD_CAP: AtomicU64 = AtomicU64::new(0);
static RECORD_EVICT: AtomicU64 = AtomicU64::new(0);
static RECORD_RECYCLE: AtomicU64 = AtomicU64::new(0);
static RECORD_EVICT_REUSED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn raw_record_counts() -> [u64; 4] {
    [&RECORD_CAP, &RECORD_EVICT, &RECORD_RECYCLE, &RECORD_EVICT_REUSED].map(|n| n.load(Ordering::Relaxed))
}

#[derive(Clone, Copy)]
enum Loss {
    PageAlloc,
    PageRetire,
    ChainRetire,
    RecordRetire,
    RecordAlloc,
    WholeAlloc,
}

const LOSSES: usize = Loss::WholeAlloc as usize + 1;
static LOST: [AtomicU64; LOSSES] = [const { AtomicU64::new(0) }; LOSSES];
static LOST_OTHERWISE: AtomicU64 = AtomicU64::new(0);

#[cold]
fn lost(at: Loss, error: &HeapError) {
    LOST[at as usize].fetch_add(1, Ordering::Relaxed);
    if *error != HeapError::HeapExhausted {
        LOST_OTHERWISE.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn raw_view_losses() -> ([u64; LOSSES], u64) {
    (LOST.each_ref().map(|n| n.load(Ordering::Relaxed)), LOST_OTHERWISE.load(Ordering::Relaxed))
}

const SOURCES: usize = 5;
const FIXED_SOURCE: usize = 0;
static STABLE_SOURCES: [AtomicU64; SOURCES] = [const { AtomicU64::new(0) }; SOURCES];
static SOURCE_OF: std::sync::OnceLock<fn(u64, u64) -> usize> = std::sync::OnceLock::new();

/// `source` names the allocator of a range whose exact view is about to be made, as an index below five; 0 is none of
/// the title's transient ones.
pub fn use_range_sources(source: fn(u64, u64) -> usize) {
    let _ = SOURCE_OF.set(source);
}

pub(crate) fn stable_sources() -> [u64; SOURCES] {
    STABLE_SOURCES.each_ref().map(|n| n.load(Ordering::Relaxed))
}

const FLUSHED_HITS: u32 = 1024;
static STABLE_HITS: AtomicU64 = AtomicU64::new(0);
static PINNED_HITS: AtomicU64 = AtomicU64::new(0);

struct Hits(std::cell::Cell<u32>, &'static AtomicU64);

impl Hits {
    #[inline]
    fn add(&self) {
        self.0.set(self.0.get() + 1);
        if self.0.get() == FLUSHED_HITS {
            self.flush();
        }
    }

    fn flush(&self) {
        self.1.fetch_add(u64::from(self.0.take()), Ordering::Relaxed);
    }
}

impl Drop for Hits {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static HITS: Hits = const { Hits(std::cell::Cell::new(0), &STABLE_HITS) };
    static PINS: Hits = const { Hits(std::cell::Cell::new(0), &PINNED_HITS) };
}

/// Exact views found under the lock and found pinned.
pub(crate) fn stable_hits() -> [u64; 2] {
    let _ = HITS.try_with(Hits::flush);
    let _ = PINS.try_with(Hits::flush);
    [&STABLE_HITS, &PINNED_HITS].map(|n| n.load(Ordering::Relaxed))
}

static TRANSIENT_WRITES: AtomicU64 = AtomicU64::new(0);
static STABLE_WRITES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn exact_producer_counts() -> [u64; 2] {
    [TRANSIENT_WRITES.load(Ordering::Relaxed), STABLE_WRITES.load(Ordering::Relaxed)]
}

thread_local! {
    static PAGE_WRITES: std::cell::RefCell<Option<DirectSlotBatch>> = const { std::cell::RefCell::new(None) };
}

type ExactKey = (u64, u32);

pub(crate) struct RawViews {
    pool: Arc<PcDescriptorHeap>,
    base: u64,
    bytes: u64,
    whole: [Option<PcViewHandle>; 2],
    exact: Mutex<HashMap<ExactKey, ExactViews>>,
    pinned: Pinned,
    records: Mutex<RawRecords>,
    tags: Arc<[AtomicU32]>,
}

const PINS_MOST: usize = 256;
const PIN_PROBES: usize = 8;

/// Views of ranges at fixed addresses, kept as long as the copy and found without a lock. Only the holder of the
/// records' lock adds one.
struct Pinned(Box<[std::sync::OnceLock<(ExactKey, PcViewHandle)>]>);

impl Pinned {
    fn new(most: usize) -> Self {
        Self((0..most).map(|_| std::sync::OnceLock::new()).collect())
    }

    #[inline]
    fn probes(&self, (offset, bytes): ExactKey) -> impl Iterator<Item = &std::sync::OnceLock<(ExactKey, PcViewHandle)>> {
        let hash = (offset ^ u64::from(bytes) << 40).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        (0..PIN_PROBES.min(self.0.len())).map(move |probe| &self.0[(hash as usize + probe) % self.0.len()])
    }

    #[inline]
    fn get(&self, key: ExactKey) -> Option<PcViewHandle> {
        self.probes(key).map_while(|slot| slot.get()).find(|(of, _)| *of == key).map(|&(_, handle)| handle)
    }

    fn vacancy(&self, key: ExactKey) -> Option<&std::sync::OnceLock<(ExactKey, PcViewHandle)>> {
        self.probes(key).find(|slot| slot.get().is_none())
    }

    fn handles(&self) -> impl Iterator<Item = PcViewHandle> {
        self.0.iter().filter_map(|slot| slot.get()).map(|&(_, handle)| handle)
    }
}

#[derive(Default)]
struct RawRecords {
    by_range: FastMap<ExactKey, RawRecord>,
    oldest: VecDeque<ExactKey>,
    batch: Option<DirectSlotBatch>,
}

impl RawRecords {
    fn hit(&mut self, key: ExactKey) -> Option<PcViewHandle> {
        let made = self.by_range.get_mut(&key)?;
        made.reused = true;
        let _ = HITS.try_with(Hits::add);
        Some(made.handle)
    }
}

#[derive(Clone, Copy)]
struct RawRecord {
    handle: PcViewHandle,
    reused: bool,
}

struct ExactViews {
    handles: [Option<PcViewHandle>; 2],
    stores_attempted: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RawPlace {
    pub(crate) handle: PcViewHandle,
    pub(crate) raw_bias: u32,
    pub(crate) left: u64,
}

impl RawViews {
    fn place(&self, offset: u64, stores: bool) -> Option<RawPlace> {
        let handle = self.whole[usize::from(stores)]?;
        let past = offset.checked_sub(self.base).filter(|past| *past < self.bytes)?;
        Some(RawPlace { handle, raw_bias: u32::try_from(past).ok()?, left: self.bytes - past })
    }
}

impl Drop for RawViews {
    fn drop(&mut self) {
        let exact = self.exact.get_mut().unwrap_or_else(PoisonError::into_inner);
        let records = self.records.get_mut().unwrap_or_else(PoisonError::into_inner);
        drop(records.batch.take());
        for handle in records.by_range.values().map(|made| made.handle).chain(self.pinned.handles()) {
            clear_tag(&self.pool, &self.tags, handle);
            let _ = self.pool.retire_direct_slot(handle, QueueFences::NONE);
        }
        let handles = self
            .whole
            .iter()
            .chain(exact.values().flat_map(|made| &made.handles));
        for &handle in handles.flatten() {
            if let Err(error) = self.pool.retire_direct_slot(handle, QueueFences::NONE) {
                tracing::warn!(%error, "pc identity heap: a raw view of a copy was not retired");
            }
        }
        self.pool.reclaim(&QueueFences::NONE);
    }
}

fn clear_tag(pool: &PcDescriptorHeap, tags: &[AtomicU32], handle: PcViewHandle) {
    let at = (handle.index() - pool.layout().persistent.start) as usize;
    tags[at].store(0, Ordering::Release);
}

fn writable(copy: &Shadow) -> bool {
    copy.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
}

impl IdentityHeap {
    pub(crate) fn raw_place(&self, copy: &Shadow, address: u64, stores: bool) -> Option<RawPlace> {
        self.raw_views(copy)?.place(copy.buffer_offset(address), stores)
    }

    pub(crate) fn raw_siblings(&self, copy: &Shadow, address: u64, bytes: u64) -> RawSiblings {
        self.exact_views(copy, address, bytes, true)
    }

    pub(crate) fn exact_raw_srv(&self, copy: &Shadow, address: u64, bytes: u64) -> RawSiblings {
        self.exact_views(copy, address, bytes, false)
    }

    fn exact_views(&self, copy: &Shadow, address: u64, bytes: u64, stores: bool) -> RawSiblings {
        let width = copy.resource_width();
        let offset = copy.buffer_offset(address);
        let shown = bytes & !3;
        if !offset.is_multiple_of(4) || shown < 4 {
            return RawSiblings::of([None; 2], 0);
        }
        if shown > RAW_MAX || shown > copy.left(address) || offset.checked_add(shown).is_none_or(|end| end > width) {
            return RawSiblings::default();
        }
        let Some(views) = self.raw_views(copy) else { return RawSiblings::default() };
        let key = (offset, shown as u32);
        let mut exact = views.exact.lock().unwrap_or_else(PoisonError::into_inner);
        let cap = if copy.fed() { FED_EXACT_MAX } else { EXACT_MAX };
        if exact.len() >= cap && !exact.contains_key(&key) {
            return RawSiblings::default();
        }
        let raw_bias = offset % GRID;
        let (start, length) = (offset - raw_bias, shown + raw_bias);
        let write = |kind| self.make_raw_view(copy, kind, start, length).inspect(|h| {
            self.note_raw(h.index(), raw_bias as u32);
        });
        let made = exact.entry(key).or_insert_with(|| ExactViews {
            handles: [write(ViewKind::RawBuffer), None],
            stores_attempted: false,
        });
        if stores && !made.stores_attempted {
            made.handles[1] = writable(copy).then(|| write(ViewKind::UavRawBuffer)).flatten();
            made.stores_attempted = true;
        }
        if made.handles[0].is_none() || stores && writable(copy) && made.handles[1].is_none() {
            return RawSiblings::default();
        }
        RawSiblings::of(made.handles.map(|h| h.map(|h| h.index())), raw_bias as u32)
    }

    pub(crate) fn exact_raw_for_page(
        &self, copy: &Shadow, address: u64, bytes: u64, page: &AtomicU64,
    ) -> Option<(u32, u32, u32)> {
        let (offset, shown, bias) = exact_range(copy, address, bytes)?;
        let handle = PAGE_WRITES.try_with(|slots| {
            let mut slots = slots.borrow_mut();
            if slots.as_ref().is_none_or(|slots| !slots.serves(self.pool())) {
                *slots = Some(DirectSlotBatch::new(self.shared_pool()));
            }
            slots.as_mut()?.alloc_raw(|id| self.publish_raw_srv(id, &copy.buffer, offset - bias, shown + bias))
                .map_err(|error| lost(Loss::PageAlloc, &error)).ok()
        }).ok().flatten()?;
        let index = handle.index();
        let tag = handle.generation();
        let at = (index - self.pool().layout().persistent.start) as usize;
        self.note_raw(index, bias as u32);
        self.raw_record_tags[at].store(tag, Ordering::Release);
        let epoch = u64::from(self.raw_identity());
        if page.fetch_update(Ordering::AcqRel, Ordering::Acquire, |previous| {
            if previous != 0 && previous >> 32 != epoch {
                return None;
            }
            self.raw_page_links[at].store(u64::from(tag) << 32 | u64::from(previous as u32), Ordering::Relaxed);
            Some(epoch << 32 | u64::from(index))
        }).is_err() {
            clear_tag(self.pool(), &self.raw_record_tags, handle);
            self.raw_page_links[at].store(0, Ordering::Relaxed);
            if let Err(error) = self.pool().retire_direct_slot(handle, QueueFences::NONE) {
                lost(Loss::PageRetire, &error);
            }
            return None;
        }
        TRANSIENT_WRITES.fetch_add(1, Ordering::Relaxed);
        Some((index, bias as u32, tag))
    }

    pub(crate) fn shows_raw_record(&self, index: u32, tag: u32) -> bool {
        index.checked_sub(self.pool().layout().persistent.start)
            .and_then(|at| self.raw_record_tags.get(at as usize))
            .is_some_and(|live| tag != 0 && live.load(Ordering::Acquire) == tag)
    }

    pub(crate) fn retire_page_raw(&self, chain: u64) {
        if chain >> 32 != u64::from(self.raw_identity()) {
            return;
        }
        let mut index = chain as u32;
        let pool = self.pool();
        while index != 0 {
            let Some(at) = index.checked_sub(pool.layout().persistent.start).map(|at| at as usize) else { return };
            let Some(link) = self.raw_page_links.get(at) else { return };
            let link = link.swap(0, Ordering::Relaxed);
            if link == 0 {
                return;
            }
            let generation = (link >> 32) as u32;
            self.raw_record_tags[at].store(0, Ordering::Release);
            if let Ok(handle) = PcViewHandle::new_in_mode(index, 0, ViewKind::RawBuffer.class(), generation, pool.cut_mode())
                && let Err(error) = pool.retire_direct_slot(handle, QueueFences::NONE)
            {
                lost(Loss::ChainRetire, &error);
            }
            index = link as u32;
        }
    }

    pub(crate) fn exact_raw_record(&self, copy: &Shadow, address: u64, bytes: u64) -> Option<(u32, u32, u32)> {
        let cap = if copy.fed() { FED_RECORD_MAX.min(self.pool().layout().persistent.len() / 2) } else { EXACT_MAX };
        self.exact_raw_record_with_cap(copy, address, bytes, cap)
    }

    pub(crate) fn exact_raw_record_with_cap(
        &self, copy: &Shadow, address: u64, bytes: u64, cap: usize,
    ) -> Option<(u32, u32, u32)> {
        let (offset, shown, bias) = exact_range(copy, address, bytes)?;
        let views = self.raw_views(copy)?;
        let key = (offset, shown as u32);
        let found = |handle: PcViewHandle| Some((handle.index(), bias as u32, handle.generation()));
        let pinned = || views.pinned.get(key).inspect(|_| { let _ = PINS.try_with(Hits::add); });
        let locked = || views.records.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(handle) = pinned().or_else(|| locked().hit(key)) {
            return found(handle);
        }
        let source = SOURCE_OF.get().map(|source| source(address, bytes).min(SOURCES - 1));
        let mut records = locked();
        if let Some(handle) = pinned().or_else(|| records.hit(key)) {
            return found(handle);
        }
        let pin = views.pinned.vacancy(key).filter(|_| source == Some(FIXED_SOURCE));
        if pin.is_none() && records.by_range.len() >= cap {
            let mut oldest = records.oldest.pop_front()?;
            for _ in 0..8 {
                if !std::mem::take(&mut records.by_range.get_mut(&oldest)?.reused) {
                    break;
                }
                records.oldest.push_back(oldest);
                oldest = records.oldest.pop_front()?;
            }
            let evicted = records.by_range.remove(&oldest)?;
            RECORD_CAP.fetch_add(1, Ordering::Relaxed);
            RECORD_EVICT_REUSED.fetch_add(u64::from(evicted.reused), Ordering::Relaxed);
            clear_tag(&views.pool, &views.tags, evicted.handle);
            let batch = records.batch.get_or_insert_with(|| DirectSlotBatch::new(Arc::clone(&views.pool)));
            batch.retire(evicted.handle).map_err(|error| lost(Loss::RecordRetire, &error)).ok()?;
            RECORD_EVICT.fetch_add(1, Ordering::Relaxed);
        }
        let handle = if let Some(batch) = &mut records.batch {
            batch.alloc_raw(|slot| self.publish_raw_srv(slot, &copy.buffer, offset - bias, shown + bias))
                .map_err(|error| lost(Loss::RecordAlloc, &error)).ok()?
        } else {
            self.make_raw_view(copy, ViewKind::RawBuffer, offset - bias, shown + bias)?
        };
        let index = handle.index();
        let tag = handle.generation();
        self.note_raw(index, bias as u32);
        views.tags[(index - views.pool.layout().persistent.start) as usize].store(tag, Ordering::Release);
        if tag > 1 {
            RECORD_RECYCLE.fetch_add(1, Ordering::Relaxed);
        }
        STABLE_WRITES.fetch_add(1, Ordering::Relaxed);
        STABLE_SOURCES[source.unwrap_or(FIXED_SOURCE)].fetch_add(1, Ordering::Relaxed);
        if !pin.is_some_and(|pin| pin.set((key, handle)).is_ok()) {
            records.by_range.insert(key, RawRecord { handle, reused: false });
            records.oldest.push_back(key);
        }
        found(handle)
    }

    #[cfg(test)]
    pub(crate) fn with_records_locked<R>(&self, copy: &Shadow, run: impl FnOnce() -> R) -> R {
        let _held = self.raw_views(copy).unwrap().records.lock().unwrap();
        run()
    }

    fn raw_views<'a>(&self, copy: &'a Shadow) -> Option<&'a RawViews> {
        Some(copy.raw_views(|| self.make_raw_views(copy))).filter(|views| std::ptr::eq(&*views.pool, self.pool()))
    }

    fn make_raw_views(&self, copy: &Shadow) -> RawViews {
        let (start, len) = copy.span();
        let first = copy.buffer_offset(start);
        let base = first - first % GRID;
        let end = (first + len).min(copy.host_shape().0);
        let bytes = end.saturating_sub(base).min(RAW_MAX) & !3;
        let whole = if copy.fed() || bytes == 0 { [None; 2] } else { self.raw_pair(copy, base, bytes) };
        RawViews {
            pool: self.shared_pool(), base, bytes, whole, exact: Mutex::default(),
            pinned: Pinned::new(if copy.fed() { PINS_MOST } else { 0 }),
            records: Mutex::new(RawRecords {
                batch: copy.fed().then(|| DirectSlotBatch::new(self.shared_pool())),
                ..RawRecords::default()
            }),
            tags: Arc::clone(&self.raw_record_tags),
        }
    }

    fn raw_pair(&self, copy: &Shadow, start: u64, bytes: u64) -> [Option<PcViewHandle>; 2] {
        let read = self.make_raw_view(copy, ViewKind::RawBuffer, start, bytes);
        let store = writable(copy).then(|| self.make_raw_view(copy, ViewKind::UavRawBuffer, start, bytes)).flatten();
        [read, store]
    }

    fn make_raw_view(&self, copy: &Shadow, kind: ViewKind, start: u64, bytes: u64) -> Option<PcViewHandle> {
        debug_assert!(start.is_multiple_of(GRID));
        let write = |slot| {
            if kind.is_uav() {
                write_raw_uav_at(self.at(slot), &copy.buffer, start, bytes);
            } else {
                self.publish_raw_srv(slot, &copy.buffer, start, bytes);
            }
        };
        let mut magazine = self.pool().magazine();
        loop {
            match self.pool().alloc_direct_published(&mut magazine, kind, 0, write) {
                Err(HeapError::HeapExhausted) if self.pool().make_room() => {}
                made => return made.map_err(|error| lost(Loss::WholeAlloc, &error)).ok(),
            }
        }
    }

}

fn exact_range(copy: &Shadow, address: u64, bytes: u64) -> Option<(u64, u64, u64)> {
    let offset = copy.offset_in(address)?;
    let shown = bytes & !3;
    if !offset.is_multiple_of(4) || !(4..=RAW_MAX).contains(&shown) || bytes > copy.left(address)
        || offset.checked_add(shown)? > copy.resource_width()
    {
        return None;
    }
    Some((offset, shown, offset % GRID))
}
