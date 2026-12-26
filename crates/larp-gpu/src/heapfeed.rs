//! Announcements feed a single GPU buffer. First fill publishes its mapping
//! only after copying the whole heap. Subsequent writes exclude card-owned ranges.
//! Staged uploads and direct writes share a submission epoch. Diagnostics compare
//! the submitted model with guest memory at binds and flips.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyUp};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

mod fastcopy;
mod keep;
pub(crate) use keep::keep as keep_upload;

/// Use shared helpers for large direct batches.
pub fn fast_copy_on() -> bool {
    fastcopy::on() && fastcopy::shared().has_helpers()
}

/// Source of a write announcement, in counter order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    WriteBack,
    Flip,
    TransientRelease,
    TransientKick,
    TransientRetired,
    Material,
    RecordPool,
    InstanceLists,
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

const EVENTS: usize = 9;

static HOOKED: AtomicBool = AtomicBool::new(false);

static NOT_FED: AtomicBool = AtomicBool::new(false);

/// Called once all heap announcement hooks are installed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// Permanently refuse the feed if hooks or title views are missing.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// Named half-open title range for diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// Copy from upload offset to card offset `at`.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// One retirement per cut, on the first entry of a shared chunk.
    counted: bool,
}

const CHUNK: u64 = 64 << 10;
const CHUNK_PIECE_MOST: u64 = 16 << 10;
const GAP_MOST: u64 = 4096;
const LOOK_BACK: usize = 64;

/// Bridging unannounced gaps may copy stale bytes. Contiguous joins are always safe.
fn opt_feed_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_OPT_FEED_MERGE").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

fn gap_most() -> u64 {
    if opt_feed_merge() { GAP_MOST } else { 0 }
}

fn joins(last: (u64, u64), mut later: impl ExactSizeIterator<Item = (u64, u64)>, at: u64, len: u64, gap: u64) -> Option<u64> {
    let end = last.0 + last.1;
    if at < end || at - end > gap || later.len() > LOOK_BACK {
        return None;
    }
    let to = at + len;
    later.all(|(a, n)| a >= to || a + n <= end).then_some(at - end)
}

#[derive(Clone, Copy, Default)]
struct QueuedTake {
    src: usize,
    dst: *mut u8,
    len: usize,
    gap: usize,
}

impl QueuedTake {
    #[inline]
    fn run(self) {
        if self.gap == 0 {
            take(self.src, self.dst, self.len);
            return;
        }
        if crate::safecopy::copy_known(self.src as *const u8, self.dst, self.len) {
            return;
        }
        take(self.src, self.dst, self.gap);
        // SAFETY: inside the `len` bytes of upload memory.
        take(self.src + self.gap, unsafe { self.dst.add(self.gap) }, self.len - self.gap);
    }
}

#[derive(Default)]
struct Tail {
    generation: u64,
    arena: usize,
    offset: u64,
    data: *mut u8,
    used: u64,
    entry: Option<usize>,
}

thread_local! {
    static TAIL: std::cell::RefCell<Option<Tail>> = const { std::cell::RefCell::new(None) };
}

struct Heap {
    start: usize,
    end: usize,
    shadow: Arc<Shadow>,
    /// Persistently mapped ReBAR `GPU_UPLOAD` VRAM pointer (`0` when `DEFAULT`).
    mapped: usize,
}
struct Uploads {
    queued: Vec<Queued>,
    generation: u64,
    staging: Staging,
}

struct Feed {
    heap: Option<Heap>,
    uploads: Uploads,
    /// Sorted, disjoint half-open title ranges.
    cards_own: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    uploads: Uploads {
        queued: Vec::new(),
        generation: 0,
        staging: Staging::new("upload memory of the fed graphics heap", |_, _| {}),
    },
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// Flip under DRAIN_LOCK. Only the old slot must quiesce.
static EPOCH: AtomicUsize = AtomicUsize::new(0);
/// Invalidate per-thread ownership snapshots on frame changes.
static CARDS_GEN: AtomicU64 = AtomicU64::new(0);
static CARDS_SNAP: Mutex<Option<Arc<[(usize, usize)]>>> = Mutex::new(None);

thread_local! {
    static CARDS_HERE: std::cell::RefCell<(u64, Arc<[(usize, usize)]>)> =
        std::cell::RefCell::new((0, Arc::from([] as [(usize, usize); 0])));
}

fn enabled(key: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| !matches!(
        std::env::var(key).ok().as_deref().map(str::trim),
        Some("0" | "false" | "off" | "no")
    ))
}

#[inline]
fn shard_inflight_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled("LARP_HEAPFEED_SHARD_INFLIGHT", &ON)
}
#[inline]
fn with_cards_own_here<R>(f: impl FnOnce(&[(usize, usize)]) -> R) -> R {
    let generation = CARDS_GEN.load(Ordering::Acquire);
    CARDS_HERE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.0 != generation {
            let snap = CARDS_SNAP.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
            *slot = (generation, snap);
        }
        if shard_inflight_on() {
            f(&slot.1)
        } else {
            let own = slot.1.clone();
            drop(slot);
            f(&own)
        }
    })
}

static MAPPED_BASE: AtomicUsize = AtomicUsize::new(0);
static DIRECT_DIRTY: AtomicBool = AtomicBool::new(false);

/// Serializes drainers through writer retirement.
static DRAIN_LOCK: Mutex<()> = Mutex::new(());

// Shard zero alone serves the unsharded mode.
const IN_FLIGHT_SHARDS: usize = 16;
#[repr(align(128))]
struct InFlightShard([AtomicUsize; 2]);
static IN_FLIGHT: [InFlightShard; IN_FLIGHT_SHARDS] =
    [const { InFlightShard([const { AtomicUsize::new(0) }; 2]) }; IN_FLIGHT_SHARDS];

fn active_shards() -> &'static [InFlightShard] {
    if shard_inflight_on() { &IN_FLIGHT } else { &IN_FLIGHT[..1] }
}

static WAIT_MTX: Mutex<()> = Mutex::new(());
static WAIT_CV: Condvar = Condvar::new();
static WAITERS: AtomicUsize = AtomicUsize::new(0);

struct InFlightGuard(&'static AtomicUsize);

impl Drop for InFlightGuard {
    #[inline]
    fn drop(&mut self) {
        // The locked decrement also orders write-combining stores on x86.
        if self.0.fetch_sub(1, Ordering::SeqCst) == 1 && WAITERS.load(Ordering::SeqCst) != 0 {
            let _g = WAIT_MTX.lock().unwrap_or_else(|e| e.into_inner());
            WAIT_CV.notify_all();
        }
    }
}

#[inline]
fn enter_epoch() -> InFlightGuard {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! { static IDX: usize = NEXT.fetch_add(1, Ordering::Relaxed); }
    enter_epoch_with_shard(IDX.try_with(|i| *i).unwrap_or(0))
}

#[inline]
fn enter_epoch_with_shard(shard: usize) -> InFlightGuard {
    let counters = &IN_FLIGHT[if shard_inflight_on() { shard % IN_FLIGHT_SHARDS } else { 0 }].0;
    loop {
        let slot = EPOCH.load(Ordering::Acquire);
        let guard = InFlightGuard(&counters[slot]);
        guard.0.fetch_add(1, Ordering::SeqCst);
        if EPOCH.load(Ordering::SeqCst) == slot {
            return guard;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FedCopy {
    Copied,
    Faulted,
    Ineligible,
}

/// Capabilities for a live runtime WB source and its owned ReBAR destination.
struct FedEndpoints {
    start: usize,
    stop: usize,
    mapped: usize,
    kernel: crate::safecopy::FedKernel,
    _reading: Option<crate::watch::Reading>,
}

impl FedEndpoints {
    fn acquire(heap: (usize, usize, usize)) -> Option<Self> {
        // FED owns the persistent mapping for the process. Loading an atomic
        // address alone cannot certify either endpoint or its allocation.
        let fed = FED.get()?;
        let (base, bytes) = fed.span();
        Self::acquire_for((base as usize, bytes, fed.fed_mapped), heap)
    }

    fn acquire_for(
        (fed_base, fed_bytes, fed_mapped): (usize, u64, usize),
        (start, stop, mapped): (usize, usize, usize),
    ) -> Option<Self> {
        if fed_base != start
            || (stop.checked_sub(start)? as u64) != fed_bytes
            || mapped == 0
            || fed_mapped != mapped
        {
            return None;
        }
        let bytes = usize::try_from(fed_bytes).ok()?;
        if bytes == 0
            || crate::regions::meets_wc_heap(start, bytes)
            || crate::regions::meets_guarded(start, bytes)
        {
            return None;
        }
        if crate::regions::in_committed_heap(start, bytes) {
            return Some(Self {
                start,
                stop,
                mapped,
                kernel: crate::safecopy::FedKernel::select_raw(),
                _reading: None,
            });
        }
        // A `titleviews::shown` view can still have a decommitted middle page,
        // so view-backed fed heaps MUST stay on a VEH-protected assembly routine
        // while holding the remap lease.
        let reading = crate::watch::title_memory_reading_now(start, bytes)?;
        if !crate::titleviews::shown(start, bytes) {
            return None;
        }
        Some(Self {
            start,
            stop,
            mapped,
            kernel: crate::safecopy::FedKernel::select_protected(),
            _reading: Some(reading),
        })
    }

    #[inline]
    fn copy(&self, src: usize, dst: *mut u8, len: usize) -> FedCopy {
        let Some(src_end) = src.checked_add(len) else { return FedCopy::Ineligible };
        let dst_at = dst as usize;
        let Some(dst_end) = dst_at.checked_add(len) else { return FedCopy::Ineligible };
        if len == 0
            || src < self.start
            || src_end > self.stop
            || self.mapped.checked_add(src - self.start) != Some(dst_at)
            || self.mapped.checked_add(self.stop - self.start).is_none_or(|end| dst_end > end)
            || (src < dst_end && dst_at < src_end)
            || crate::regions::meets_guarded(src, len)
        {
            return FedCopy::Ineligible;
        }
        // SAFETY: Each address is in its verified allocation (and view-backed
        // endpoints use the VEH-protected routine). The caller clipped card
        // ownership before enrolling this issuing thread.
        if unsafe { self.kernel.copy(src as *const u8, dst, len) } {
            FedCopy::Copied
        } else {
            FedCopy::Faulted
        }
    }
}

/// One issuing thread's bounded group. Retire the bank only after that
/// thread has drained its WC/NT stores. A group with no stores never enrolls.
#[derive(Default)]
struct DirectWriteBatch {
    guard: Option<InFlightGuard>,
    endpoints: Option<Option<FedEndpoints>>,
    pieces: usize,
    issuer: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl DirectWriteBatch {
    #[inline]
    fn begin(&mut self) {
        if self.guard.is_none() {
            self.guard = Some(enter_epoch());
            dirty();
        }
    }

    #[inline]
    fn begin_piece(&mut self) {
        if self.pieces == 8 {
            self.finish();
        }
        self.begin();
        self.pieces += 1;
    }

    #[inline]
    fn copy(&mut self, heap: (usize, usize, usize), src: usize, dst: *mut u8, len: usize) {
        self.copy_with(heap, src, dst, len, || FedEndpoints::acquire(heap));
    }

    #[inline]
    fn copy_with(
        &mut self,
        _heap: (usize, usize, usize),
        src: usize,
        dst: *mut u8,
        len: usize,
        acquire: impl FnOnce() -> Option<FedEndpoints>,
    ) {
        // Keep larger and streaming transfers on their established routines.
        if len <= 256
            && let Some(endpoints) = self.endpoints.get_or_insert_with(acquire).as_ref()
        {
            match endpoints.copy(src, dst, len) {
                FedCopy::Copied => return,
                FedCopy::Faulted => {
                    // Drop the remap lease before invoking the kernel fallback.
                    self.endpoints = Some(None);
                    count(FAULTED, 1);
                    read_or_zero(src, dst, len);
                    return;
                }
                FedCopy::Ineligible => {}
            }
        }
        if !crate::safecopy::copy_known_direct(src as *const u8, dst, len) {
            // The kernel fallback may acquire its own title-memory lease.
            self.endpoints = Some(None);
            count(FAULTED, 1);
            read_or_zero(src, dst, len);
        }
    }

    #[inline]
    fn finish(&mut self) {
        self.endpoints = None;
        self.pieces = 0;
        if let Some(guard) = self.guard.take() {
            fence_writes();
            drop(guard);
        }
    }
}

impl Drop for DirectWriteBatch {
    #[inline]
    fn drop(&mut self) {
        self.finish();
    }
}

fn any_in_flight(slot: usize) -> bool {
    active_shards().iter().any(|s| s.0[slot].load(Ordering::SeqCst) != 0)
}

#[inline]
fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled("LARP_HEAPFEED_COALESCE", &ON)
}

const COALESCE_MAX: usize = 256;
const COALESCE_CAP: usize = 16 * 1024;
const COALESCE_MAX_RUNS: usize = 64;
const COALESCE_MAX_PAGES: usize = 128;
const MAX_COALESCE_SLOTS: usize = 64;
const NO_COALESCE_SLOT: usize = usize::MAX;
/// 4 KiB page-ownership hash directory (`1..=64` => `slot + 1`, `0` => unowned).
const PAGE_BUCKETS: usize = 32768;
const PAGE_SHIFT: usize = 12;

#[inline]
fn hash_page(page: usize) -> usize {
    // 64-bit Fibonacci multiply spreads adjacent 4 KiB pages across distinct
    // 64-byte cache lines of `PAGE_OWNER` to prevent false sharing.
    ((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 49) as usize
}

#[inline]
fn page_bucket(vram_off: usize) -> usize {
    hash_page(vram_off >> PAGE_SHIFT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalesceRun {
    vram_off: usize,
    buf_off: u16,
    len: u16,
}

impl CoalesceRun {
    const EMPTY: Self = Self { vram_off: 0, buf_off: 0, len: 0 };
}

struct CoalesceBuf {
    mapped_base: usize,
    heap_start: usize,
    heap_stop: usize,
    data_used: usize,
    run_count: usize,
    owned_pages_len: usize,
    runs: [CoalesceRun; COALESCE_MAX_RUNS],
    owned_pages: [u16; COALESCE_MAX_PAGES],
    data: [u8; COALESCE_CAP],
}

impl CoalesceBuf {
    const fn new() -> Self {
        Self {
            mapped_base: 0,
            heap_start: 0,
            heap_stop: 0,
            data_used: 0,
            run_count: 0,
            owned_pages_len: 0,
            runs: [CoalesceRun::EMPTY; COALESCE_MAX_RUNS],
            owned_pages: [0; COALESCE_MAX_PAGES],
            data: [0; COALESCE_CAP],
        }
    }

    #[inline]
    fn merged_offset(&self, off: usize) -> Option<usize> {
        let last = self.runs[..self.run_count].last()?;
        let rel = off.checked_sub(last.vram_off)?;
        (rel <= last.len as usize).then_some(last.buf_off as usize + rel)
    }

    fn can_fit_data(&self, off: usize, n: usize) -> bool {
        match self.merged_offset(off) {
            Some(at) => at + n <= COALESCE_CAP,
            None => self.run_count < COALESCE_MAX_RUNS && self.data_used + n <= COALESCE_CAP,
        }
    }

    #[inline]
    fn can_fit(&self, vram_off: usize, n: usize, p0: usize, p1: usize, my_tid: u8) -> bool {
        let new_pages = usize::from(PAGE_OWNER[p0].load(Ordering::Relaxed) != my_tid)
            + usize::from(p1 != p0 && PAGE_OWNER[p1].load(Ordering::Relaxed) != my_tid);
        if self.owned_pages_len + new_pages > COALESCE_MAX_PAGES {
            return false;
        }
        self.can_fit_data(vram_off, n)
    }

    #[inline]
    fn record_owned_page(&mut self, bucket: u16) {
        debug_assert!(self.owned_pages_len < COALESCE_MAX_PAGES);
        self.owned_pages[self.owned_pages_len] = bucket;
        self.owned_pages_len += 1;
    }

    #[inline]
    fn release_owned_pages(&mut self, my_tid: u8) {
        for i in 0..self.owned_pages_len {
            let bucket = self.owned_pages[i] as usize;
            debug_assert_eq!(PAGE_OWNER[bucket].load(Ordering::Relaxed), my_tid);
            PAGE_OWNER[bucket].store(0, Ordering::Release);
        }
        self.owned_pages_len = 0;
    }

    fn insert_with(&mut self, vram_off: usize, n: usize, write_into: impl FnOnce(*mut u8, usize)) {
        debug_assert!(n > 0 && self.can_fit_data(vram_off, n));
        let at = self.merged_offset(vram_off).unwrap_or_else(|| {
            self.runs[self.run_count] = CoalesceRun { vram_off, buf_off: self.data_used as u16, len: 0 };
            self.run_count += 1;
            self.data_used
        });
        write_into(self.data[at..at + n].as_mut_ptr(), n);
        self.data_used = self.data_used.max(at + n);
        let last = &mut self.runs[self.run_count - 1];
        last.len = (self.data_used - last.buf_off as usize) as u16;
    }

    #[inline]
    fn drain_runs(&mut self, mut emit: impl FnMut(usize, &[u8])) {
        for i in 0..self.run_count {
            let run = self.runs[i];
            let off = run.buf_off as usize;
            let len = run.len as usize;
            emit(run.vram_off, &self.data[off..off + len]);
        }
        self.run_count = 0;
        self.data_used = 0;
    }
}

/// Spin through short owner/flusher collisions before parking on the condvar.
#[repr(align(64))]
struct SlotLock {
    state: AtomicU32, // 0 = unlocked, 1 = locked, 2 = locked with waiters
    mtx: Mutex<()>,
    cv: Condvar,
}

impl SlotLock {
    const fn new() -> Self {
        Self { state: AtomicU32::new(0), mtx: Mutex::new(()), cv: Condvar::new() }
    }

    #[inline]
    fn lock(&self) {
        if self.state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
            self.lock_slow();
        }
    }

    #[inline]
    fn unlock(&self) {
        if self.state.compare_exchange(1, 0, Ordering::Release, Ordering::Relaxed).is_err() {
            self.unlock_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) {
        for _ in 0..32 {
            std::hint::spin_loop();
            if self.state.load(Ordering::Relaxed) == 0
                && self.state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok()
            {
                return;
            }
        }
        let mut g = self.mtx.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match self.state.compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return,
                Err(1) => {
                    if self.state.compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed).is_err() {
                        continue;
                    }
                }
                Err(2) => {}
                Err(_) => continue,
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cold]
    #[inline(never)]
    fn unlock_slow(&self) {
        let _g = self.mtx.lock().unwrap_or_else(|e| e.into_inner());
        self.state.store(0, Ordering::Release);
        self.cv.notify_all();
    }
}

#[repr(align(128))]
struct CoalesceSlot {
    lock: SlotLock,
    inner: UnsafeCell<CoalesceBuf>,
}

// SAFETY: `inner` is exclusively accessed while `self.lock` is held.
unsafe impl Sync for CoalesceSlot {}

impl CoalesceSlot {
    const fn new() -> Self {
        Self { lock: SlotLock::new(), inner: UnsafeCell::new(CoalesceBuf::new()) }
    }

    #[inline]
    fn lock(&self) -> CoalesceSlotGuard<'_> {
        self.lock.lock();
        CoalesceSlotGuard { slot: self }
    }
}

struct CoalesceSlotGuard<'a> {
    slot: &'a CoalesceSlot,
}

impl std::ops::Deref for CoalesceSlotGuard<'_> {
    type Target = CoalesceBuf;
    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `self.slot.lock` is held exclusively by this guard.
        unsafe { &*self.slot.inner.get() }
    }
}

impl std::ops::DerefMut for CoalesceSlotGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `self.slot.lock` is held exclusively by this guard.
        unsafe { &mut *self.slot.inner.get() }
    }
}

impl Drop for CoalesceSlotGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.slot.lock.unlock();
    }
}

static COALESCE_SLOTS: [CoalesceSlot; MAX_COALESCE_SLOTS] = [const { CoalesceSlot::new() }; MAX_COALESCE_SLOTS];
static SLOT_ALLOCATED: AtomicU64 = AtomicU64::new(0);
/// One bit per slot, updated under that slot's lock.
static COALESCE_PENDING: AtomicU64 = AtomicU64::new(0);
static PAGE_OWNER: [AtomicU8; PAGE_BUCKETS] = [const { AtomicU8::new(0) }; PAGE_BUCKETS];

#[cfg(test)]
static COALESCE_FLUSHES: AtomicU64 = AtomicU64::new(0);

#[cold]
#[inline(never)]
fn allocate_coalesce_slot() -> usize {
    let mut cur = SLOT_ALLOCATED.load(Ordering::Relaxed);
    loop {
        let free = !cur;
        if free == 0 {
            return NO_COALESCE_SLOT;
        }
        let idx = free.trailing_zeros() as usize;
        let bit = 1u64 << idx;
        match SLOT_ALLOCATED.compare_exchange_weak(cur, cur | bit, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return idx,
            Err(next) => cur = next,
        }
    }
}

struct CoalesceTls(std::cell::Cell<usize>);

impl Drop for CoalesceTls {
    fn drop(&mut self) {
        let idx = self.0.get();
        if idx != NO_COALESCE_SLOT {
            flush_slot(idx);
            SLOT_ALLOCATED.fetch_and(!(1u64 << idx), Ordering::Release);
        }
    }
}

#[inline]
fn my_coalesce_slot(allocate: bool) -> usize {
    thread_local! {
        static TLS: CoalesceTls = const { CoalesceTls(std::cell::Cell::new(NO_COALESCE_SLOT)) };
    }
    TLS.try_with(|tls| {
        if allocate && tls.0.get() == NO_COALESCE_SLOT {
            tls.0.set(allocate_coalesce_slot());
        }
        tls.0.get()
    }).unwrap_or(NO_COALESCE_SLOT)
}

/// Drain in FIFO order before releasing page ownership.
#[inline(never)]
fn flush_slot_locked(slot_idx: usize, buf: &mut CoalesceBuf) {
    let my_tid = (slot_idx + 1) as u8;
    if buf.run_count == 0 {
        buf.release_owned_pages(my_tid);
        return;
    }
    let mapped = buf.mapped_base as *mut u8;
    let _guard = enter_epoch_with_shard(slot_idx);
    dirty();
    buf.drain_runs(|vram_off, bytes| {
        // SAFETY: `mapped` covers `[heap_start, heap_stop)` of persistently
        // mapped ReBAR `GPU_UPLOAD` VRAM and `vram_off + bytes.len() <= heap_stop - heap_start`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(vram_off), bytes.len());
        }
    });
    fence_writes();
    drop(_guard);
    #[cfg(test)]
    COALESCE_FLUSHES.fetch_add(1, Ordering::Relaxed);
    buf.release_owned_pages(my_tid);
    COALESCE_PENDING.fetch_and(!(1u64 << slot_idx), Ordering::Release);
}

#[inline(never)]
fn flush_slot(slot_idx: usize) {
    let mut buf = COALESCE_SLOTS[slot_idx].lock();
    flush_slot_locked(slot_idx, &mut buf);
}

#[inline]
pub(crate) fn flush_current_thread() {
    let idx = my_coalesce_slot(false);
    if idx != NO_COALESCE_SLOT && (COALESCE_PENDING.load(Ordering::Acquire) & (1u64 << idx)) != 0 {
        flush_slot(idx);
    }
}

#[inline(never)]
pub(crate) fn flush_all_coalesce() {
    let mut mask = COALESCE_PENDING.load(Ordering::Acquire);
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        flush_slot(k);
    }
}

/// Large bypasses flush all slots to bound the page scan.
#[inline(never)]
fn flush_overlapping_slots(off: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first_page = off >> PAGE_SHIFT;
    let last_page = off.saturating_add(len - 1) >> PAGE_SHIFT;
    let num_pages = last_page - first_page + 1;
    if num_pages > 64 {
        flush_all_coalesce();
        return;
    }
    let mut flushed_mask = 0u64;
    for page in first_page..=last_page {
        let owner = PAGE_OWNER[hash_page(page)].load(Ordering::Acquire);
        if owner != 0 {
            let slot = (owner - 1) as usize;
            let bit = 1u64 << slot;
            if flushed_mask & bit == 0 {
                flush_slot(slot);
                flushed_mask |= bit;
            }
        }
    }
}

#[inline]
fn try_coalesce_rebar(start: usize, stop: usize, mapped_base: usize, a: usize, n: usize) -> bool {
    let slot_idx = my_coalesce_slot(true);
    if slot_idx == NO_COALESCE_SLOT {
        return false;
    }
    let my_tid = (slot_idx + 1) as u8;
    let vram_off = a - start;
    let p0 = page_bucket(vram_off);
    let p1 = page_bucket(vram_off + n - 1);
    'retry: for _ in 0..4 {
        let mut buf = COALESCE_SLOTS[slot_idx].lock();
        if buf.run_count > 0 && (buf.mapped_base != mapped_base || buf.heap_start != start
            || buf.heap_stop != stop || !buf.can_fit(vram_off, n, p0, p1, my_tid))
        {
            flush_slot_locked(slot_idx, &mut buf);
        }
        // Never take another slot's lock while holding ours.
        let pages = [p0, p1];
        let pages = &pages[..if p0 == p1 { 1 } else { 2 }];
        for &p in pages {
            let owner = PAGE_OWNER[p].load(Ordering::Acquire);
            if owner != 0 && owner != my_tid {
                drop(buf);
                flush_slot((owner - 1) as usize);
                continue 'retry;
            }
        }
        for &p in pages {
            if PAGE_OWNER[p].load(Ordering::Acquire) == my_tid {
                continue;
            }
            if let Err(other) = PAGE_OWNER[p].compare_exchange(0, my_tid, Ordering::AcqRel, Ordering::Acquire) {
                if buf.run_count == 0 {
                    buf.release_owned_pages(my_tid);
                }
                drop(buf);
                flush_slot((other - 1) as usize);
                continue 'retry;
            }
            buf.record_owned_page(p as u16);
        }
        let was_empty = buf.run_count == 0;
        if was_empty {
            buf.mapped_base = mapped_base;
            buf.heap_start = start;
            buf.heap_stop = stop;
        }
        buf.insert_with(vram_off, n, |dst, len| take(a, dst, len));
        if was_empty {
            COALESCE_PENDING.fetch_or(1u64 << slot_idx, Ordering::Release);
        }
        return true;
    }
    false
}

/// Park after a short spin to avoid starving lower-priority writers.
#[inline]
fn wait_in_flight(slot: usize) {
    if !any_in_flight(slot) {
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        if !any_in_flight(slot) {
            return;
        }
    }
    WAITERS.fetch_add(1, Ordering::SeqCst);
    let mut g = WAIT_MTX.lock().unwrap_or_else(|e| e.into_inner());
    while any_in_flight(slot) {
        g = WAIT_CV.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    drop(g);
    WAITERS.fetch_sub(1, Ordering::Release);
}

static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Exclude transient pages still being recorded from flip comparisons.
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

const CPU_CONSTANT_POOLS: usize = u8::BITS as usize;
const FIRST_CONSTANT_SLAB: usize = 2;
pub const CONSTANT_SLABS: usize = CPU_CONSTANT_POOLS - FIRST_CONSTANT_SLAB;
static CPU_CONSTANTS: [OnceLock<(u64, u64)>; CPU_CONSTANT_POOLS] = [const { OnceLock::new() }; CPU_CONSTANT_POOLS];
static CPU_CONSTANTS_DECERTIFIED: [AtomicBool; CPU_CONSTANT_POOLS] = [const { AtomicBool::new(false) }; CPU_CONSTANT_POOLS];
pub(crate) static CPU_CONSTANTS_MOVED: AtomicU64 = AtomicU64::new(0);
pub(crate) static INLINE_BIND_WAITS: AtomicU64 = AtomicU64::new(0);
static CERTIFIED_ALIAS_VIEWS: AtomicU64 = AtomicU64::new(0);
static CERTIFIED_STORE_OVERLAPS: AtomicU64 = AtomicU64::new(0);
static CERTIFIED_ALIAS_UNAUDITED: AtomicU64 = AtomicU64::new(0);
static UNCERTIFIED_FED_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn certified_alias_unaudited() -> u64 {
    CERTIFIED_ALIAS_UNAUDITED.load(Ordering::Relaxed)
}

pub(crate) fn uncertified_fed_snapshots() -> u64 {
    UNCERTIFIED_FED_SNAPSHOTS.load(Ordering::Relaxed)
}

pub(crate) fn note_fed_snapshot(va: u64, len: u64) {
    if !p3::tracks_gpu_writes() && !cpu_constants(va, len) {
        UNCERTIFIED_FED_SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn may_hold_gpu_write(va: u64, len: u64) -> bool {
    !cpu_constants(va, len)
        && (!p3::tracks_gpu_writes() || p3::overlaps_gpu_write(va as usize, va.saturating_add(len) as usize))
}

static CONSTANT_SLAB_ALLOCS: AtomicU64 = AtomicU64::new(0);
static CONSTANT_SLAB_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
static CONSTANT_SLAB_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static CONSTANT_SLAB_UNARMED_FLIPS: AtomicU64 = AtomicU64::new(0);

pub fn note_constant_slab_retired(allocs: u64, bytes: u64) {
    CONSTANT_SLAB_ALLOCS.fetch_add(allocs, Ordering::Relaxed);
    CONSTANT_SLAB_PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
}

#[cold]
pub fn note_constant_slab_overflow() {
    CONSTANT_SLAB_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

#[cold]
pub fn note_constant_slab_unarmed() {
    CONSTANT_SLAB_UNARMED_FLIPS.fetch_add(1, Ordering::Relaxed);
}

pub fn constant_slab_counts() -> [u64; 4] {
    [&CONSTANT_SLAB_ALLOCS, &CONSTANT_SLAB_PEAK_BYTES, &CONSTANT_SLAB_OVERFLOW, &CONSTANT_SLAB_UNARMED_FLIPS]
        .map(|count| count.load(Ordering::Relaxed))
}

pub(crate) fn log_constant_slab() {
    let [allocs, peak_bytes, overflow, unarmed_flips] = constant_slab_counts();
    tracing::info!(
        constant_slab_allocs = allocs,
        constant_slab_peak_bytes = peak_bytes,
        constant_slab_overflow = overflow,
        constant_slab_unarmed_flips = unarmed_flips,
        constant_slabs = CPU_CONSTANTS[FIRST_CONSTANT_SLAB..].iter().filter(|slab| slab.get().is_some()).count(),
        certified_alias_unaudited = certified_alias_unaudited(),
        uncertified_fed_snapshots = uncertified_fed_snapshots(),
        "frame heap constant slab"
    );
}

pub(crate) fn certified_alias_views() -> u64 {
    CERTIFIED_ALIAS_VIEWS.load(Ordering::Relaxed)
}

pub(crate) fn certified_store_overlaps() -> u64 {
    CERTIFIED_STORE_OVERLAPS.load(Ordering::Relaxed)
}

pub(crate) fn pool_decertified_mask() -> u8 {
    CPU_CONSTANTS_DECERTIFIED.iter().enumerate().fold(0, |mask, (slot, flag)| {
        mask | (u8::from(flag.load(Ordering::Relaxed)) << slot)
    })
}

fn decertify_cpu_constants(which: usize) {
    CPU_CONSTANTS_DECERTIFIED[which].store(true, Ordering::Relaxed);
}

fn publish_cpu_constant(
    slot: &OnceLock<(u64, u64)>, moved: &AtomicU64, range: (u64, u64),
) -> Option<(u64, u64)> {
    if range.0 == 0 || range.0 >= range.1 {
        return None;
    }
    let previous = *slot.get_or_init(|| range);
    if previous == range {
        return None;
    }
    moved.fetch_add(1, Ordering::Relaxed);
    Some(previous)
}

pub fn publish_transient_cpu_constants(base: usize, bytes: usize) {
    let Some(end) = base.checked_add(bytes).filter(|&end| base != 0 && base < end) else {
        return;
    };
    if !crate::regions::in_execute_read(base, bytes) {
        if CPU_CONSTANTS[0].get().is_some() {
            decertify_cpu_constants(0);
        }
        static REPORTED: std::sync::Once = std::sync::Once::new();
        REPORTED.call_once(|| {
            tracing::error!(base, bytes, "transient cpu constants lack an execute-read reservation");
        });
        return;
    }
    publish_cpu_constants(0, (base as u64, end as u64));
}

pub fn publish_material_cpu_constants(range: (u64, u64)) {
    publish_cpu_constants(1, range);
}

pub fn publish_constant_slab(slot_index: usize, base: u64, len: u64) {
    if slot_index < CONSTANT_SLABS {
        publish_cpu_constants(FIRST_CONSTANT_SLAB + slot_index, (base, base.saturating_add(len)));
    }
}

fn publish_cpu_constants(which: usize, range: (u64, u64)) {
    if let Some(previous) = publish_cpu_constant(&CPU_CONSTANTS[which], &CPU_CONSTANTS_MOVED, range) {
        decertify_cpu_constants(which);
        tracing::error!(which, ?previous, ?range, "cpu constants range moved");
    }
}

fn contains((from, to): (u64, u64), va: u64, end: u64) -> bool {
    from != 0 && va >= from && end <= to
}

fn cpu_constant_range(ranges: &[OnceLock<(u64, u64)>], va: u64, len: u64) -> Option<usize> {
    let end = va.checked_add(len)?;
    if len == 0 {
        return None;
    }
    ranges.iter().position(|range| range.get().is_some_and(|&range| contains(range, va, end)))
}

#[inline]
pub fn cpu_constants(va: u64, len: u64) -> bool {
    let Some(end) = va.checked_add(len).filter(|_| len != 0) else {
        return false;
    };
    CPU_CONSTANTS.iter().zip(&CPU_CONSTANTS_DECERTIFIED).any(|(range, flag)| {
        range.get().is_some_and(|&range| contains(range, va, end))
            && !flag.load(Ordering::Relaxed)
    })
}

pub fn note_inline_bind_wait() {
    INLINE_BIND_WAITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn overlaps_cpu_constants(va: u64, len: u64) -> bool {
    let end = va.saturating_add(len);
    len != 0 && CPU_CONSTANTS.iter().filter_map(OnceLock::get).any(|&(from, to)| va < to && from < end)
}

#[inline]
pub(crate) fn root_uav_may_touch_cpu_constants(va: u64) -> bool {
    va != 0 && CPU_CONSTANTS.iter().filter_map(OnceLock::get).any(|&(_, to)| va < to)
}

#[derive(Clone, Copy)]
pub(crate) struct StoreWriter<'a> {
    pub(crate) pipeline: &'a str,
    pub(crate) can_store: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum ConstantStoreSite<'a> {
    TableUav { writer: StoreWriter<'a>, slot: u8 },
    RootUav { pipeline: &'a str, slot: u8 },
    ShadowWrite { writer: Option<StoreWriter<'a>> },
    Directory,
}

const AUDITED_ALIAS_PIPELINES: [&str; 27] = [
    "[compute 038bdace6570bb21]",
    "[compute 07139fa076867d69]",
    "[compute 0b3e34ae77f616b4]",
    "[compute 17af15c4015cb4b6]",
    "[compute 1c4b3c0547e3e6fa]",
    "[compute 21f7ad7863620328]",
    "[compute 42f717f1b4d18e94]",
    "[compute 508bd37c5156bbe2]",
    "[compute 55679a0547649d0b]",
    "[compute 642c992aea44f66d]",
    "[compute 651c3e09492461e5]",
    "[compute 67988243e32ad516]",
    "[compute 6b638f32efd6f858]",
    "[compute 762e01e4d6e652e1]",
    "[compute 7c9a6a83826cdfac]",
    "[compute 88a12330273d9aa5]",
    "[compute 89d08e561897d4e5]",
    "[compute 904e1f56f1746c7a]",
    "[compute 9209777e8face9dd]",
    "[compute a15ad6b6288a52ae]",
    "[compute a80875c42562d595]",
    "[compute b596b079cd2b9654]",
    "[compute da96a8117d87567a]",
    "[compute e7ba950e6f1e07a1]",
    "[compute ec34a3f2e09aed11]",
    "[compute ed69c79e3b511b2d]",
    "[compute fdd56d97a806bcca]",
];

impl StoreWriter<'_> {
    fn is_audited(&self) -> bool {
        !self.can_store || AUDITED_ALIAS_PIPELINES.contains(&self.pipeline)
    }
}

impl ConstantStoreSite<'_> {
    fn is_audited(&self) -> bool {
        match self {
            Self::TableUav { writer, .. } => writer.is_audited(),
            Self::RootUav { pipeline, .. } => AUDITED_ALIAS_PIPELINES.contains(pipeline),
            Self::ShadowWrite { writer } => writer.is_some_and(|writer| writer.is_audited()),
            Self::Directory => true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstantStoreReach {
    Bounded,
    Alias { is_audited: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ConstantStoreLog {
    kind: &'static str,
    pipeline_hash: Option<blake3::Hash>,
    slot: Option<u8>,
    va: u64,
    len: u64,
    shadow_alias: bool,
}

static CONSTANT_STORE_LOG: Mutex<[Option<ConstantStoreLog>; 64]> = Mutex::new([None; 64]);

#[inline]
pub(crate) fn note_bounded_constant_store(site: ConstantStoreSite<'_>, va: u64, len: u64, view: bool) {
    let end = va.saturating_add(len);
    if len == 0 {
        return;
    }
    let ranges = CPU_CONSTANTS.each_ref().map(OnceLock::get);
    let pools = ranges.iter().enumerate().fold(0, |mask, (slot, range)| {
        mask | (u8::from(range.is_some_and(|&(from, to)| va < to && from < end)) << slot)
    });
    if pools != 0 {
        let covers_every_pool = ranges.into_iter().flatten().all(|&(from, to)| va <= from && to <= end);
        let reach = if view && covers_every_pool {
            ConstantStoreReach::Alias { is_audited: site.is_audited() }
        } else {
            ConstantStoreReach::Bounded
        };
        record_constant_store(site, va, len, pools, reach);
    }
}

#[inline]
pub(crate) fn note_root_constant_store(site: ConstantStoreSite<'_>, va: u64, heap: (u64, u64)) {
    if va == 0 || va < heap.0 || va >= heap.1 {
        return;
    }
    let (mut pools, mut ahead) = (0, 0);
    for (slot, range) in CPU_CONSTANTS.iter().enumerate() {
        if let Some(&(from, to)) = range.get() {
            if from <= va && va < to {
                pools |= 1 << slot;
            } else if va < from && to <= heap.1 {
                ahead |= 1 << slot;
            }
        }
    }
    if pools != 0 {
        record_constant_store(site, va, 0, pools, ConstantStoreReach::Bounded);
    }
    if ahead != 0 {
        let reach = ConstantStoreReach::Alias { is_audited: site.is_audited() };
        record_constant_store(site, va, 0, ahead, reach);
    }
}

#[cold]
fn record_constant_store(site: ConstantStoreSite<'_>, va: u64, len: u64, pools: u8, reach: ConstantStoreReach) {
    let alias = reach != ConstantStoreReach::Bounded;
    if reach == (ConstantStoreReach::Alias { is_audited: true }) {
        CERTIFIED_ALIAS_VIEWS.fetch_add(1, Ordering::Relaxed);
    } else {
        for slot in 0..CPU_CONSTANTS.len() {
            if pools & (1 << slot) != 0 {
                decertify_cpu_constants(slot);
            }
        }
        let count = if alias { &CERTIFIED_ALIAS_UNAUDITED } else { &CERTIFIED_STORE_OVERLAPS };
        count.fetch_add(1, Ordering::Relaxed);
    }
    let (kind, shaders, slot) = match site {
        ConstantStoreSite::TableUav { writer, slot } => ("table_uav", Some(writer.pipeline), Some(slot)),
        ConstantStoreSite::RootUav { pipeline, slot } => ("root_uav", Some(pipeline), Some(slot)),
        ConstantStoreSite::ShadowWrite { writer } => ("shadow_write", writer.map(|writer| writer.pipeline), None),
        ConstantStoreSite::Directory => ("directory", None, None),
    };
    let pipeline_hash = shaders.map(|name| blake3::hash(name.as_bytes()));
    let key = ConstantStoreLog { kind, pipeline_hash, slot, va, len, shadow_alias: slot.is_none() && alias };
    {
        let mut reported = CONSTANT_STORE_LOG.lock().unwrap_or_else(|e| e.into_inner());
        match reported.iter_mut().find(|entry| entry.is_none() || **entry == Some(key)) {
            Some(entry @ None) => *entry = Some(key),
            _ => return,
        }
    }
    tracing::warn!(
        kind,
        pipeline_hash = pipeline_hash.as_ref().map(tracing::field::display),
        shaders,
        slot,
        va = format_args!("{va:#x}"),
        len = format_args!("{len:#x}"),
        pools,
        alias,
        audited = reach == ConstantStoreReach::Alias { is_audited: true },
        "cpu constants gpu write declaration"
    );
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum ColorCbvMemory {
    Transient,
    Matcb,
    ConstantSlab,
    FrameHeap0,
    FrameHeap1,
    FrameHeap2,
    FrameHeap3,
    FrameHeap4,
    FrameHeap5,
    GpuPool,
    Other,
    NullOrEnded,
}

impl ColorCbvMemory {
    pub(crate) const COUNT: usize = Self::NullOrEnded as usize + 1;
}

const CBV_REGIONS: usize = 6 * 3 + 1;
static CBV_REGION_EPOCH: AtomicU64 = AtomicU64::new(0);
static CBV_REGION_BOUNDS: [[AtomicU64; 2]; CBV_REGIONS] =
    [const { [AtomicU64::new(0), AtomicU64::new(0)] }; CBV_REGIONS];

pub fn publish_cbv_regions(frame_heaps: [[(u64, u64); 3]; 6], gpupool: (u64, u64)) {
    let ranges = frame_heaps.into_iter().flatten().chain([gpupool]);
    let started = loop {
        let epoch = CBV_REGION_EPOCH.load(Ordering::Acquire);
        if epoch & 1 == 0 {
            let same = CBV_REGION_BOUNDS.iter().zip(ranges.clone()).all(|([from, to], (start, end))| {
                from.load(Ordering::Relaxed) == start && to.load(Ordering::Relaxed) == end
            });
            if same && CBV_REGION_EPOCH.load(Ordering::Acquire) == epoch {
                return;
            }
            if CBV_REGION_EPOCH.compare_exchange_weak(epoch, epoch + 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                break epoch;
            }
        }
        std::hint::spin_loop();
    };
    for ([from, to], (start, end)) in CBV_REGION_BOUNDS.iter().zip(ranges) {
        from.store(start, Ordering::Relaxed);
        to.store(end, Ordering::Relaxed);
    }
    CBV_REGION_EPOCH.store(started + 2, Ordering::Release);
}

pub(crate) fn color_cbv_memory(va: u64, len: u64) -> ColorCbvMemory {
    use ColorCbvMemory::*;
    let Some(end) = va.checked_add(len).filter(|_| va != 0 && len != 0) else {
        return NullOrEnded;
    };
    if let Some(slot) = cpu_constant_range(&CPU_CONSTANTS, va, len) {
        return match slot {
            0 => Transient,
            1 => Matcb,
            _ => ConstantSlab,
        };
    }
    let kinds =
        [FrameHeap0, FrameHeap1, FrameHeap2, FrameHeap3, FrameHeap4, FrameHeap5, GpuPool];
    loop {
        let epoch = CBV_REGION_EPOCH.load(Ordering::Acquire);
        if epoch & 1 == 0 {
            let region = CBV_REGION_BOUNDS.iter().position(|[from, to]| {
                contains((from.load(Ordering::Relaxed), to.load(Ordering::Relaxed)), va, end)
            });
            std::sync::atomic::fence(Ordering::Acquire);
            if CBV_REGION_EPOCH.load(Ordering::Relaxed) == epoch {
                return region.map_or(Other, |at| kinds[at / 3]);
            }
        }
        std::hint::spin_loop();
    }
}

#[cfg(test)]
#[test]
fn mesh_g0_cpu_constant_whitelist_uses_fixed_half_open_ranges() {
    let ranges = [const { OnceLock::new() }; 2];
    let moved = AtomicU64::new(0);
    let find = |va, len| cpu_constant_range(&ranges, va, len);
    assert_eq!(find(0x20, 1), None);
    assert_eq!(publish_cpu_constant(&ranges[0], &moved, (0, 0x40)), None);
    assert_eq!(find(0x20, 1), None);
    for (slot, from) in [(0, 0x20), (1, 0x60)] {
        let to = from + 0x10;
        assert_eq!(publish_cpu_constant(&ranges[slot], &moved, (from, to)), None);
        assert_eq!(find(from, 1), Some(slot));
        assert_eq!(find(to - 1, 1), Some(slot));
        assert_eq!(find(from - 1, 1), None);
        assert_eq!(find(from - 1, 2), None);
        assert_eq!(find(to, 1), None);
        assert_eq!(find(to - 1, 2), None);
        assert_eq!(find(from, to - from), Some(slot));
        assert_eq!(find(from, u64::MAX), None);
        assert_eq!(find(from, 0), None);
        assert_eq!(publish_cpu_constant(&ranges[slot], &moved, (from, to)), None);
    }
    assert_eq!(find(u64::MAX, 1), None);
    assert_eq!(moved.load(Ordering::Relaxed), 0);
    assert_eq!(publish_cpu_constant(&ranges[0], &moved, (0x40, 0x50)), Some((0x20, 0x30)));
    assert_eq!(moved.load(Ordering::Relaxed), 1);
    assert_eq!(find(0x20, 1), Some(0));
    assert_eq!(find(0x40, 1), None);
}

#[cfg(test)]
pub(crate) fn test_cpu_constant_pools(base: u64) -> [u64; 2] {
    let transient = base + 0x1000;
    let material = base + 0x3000;
    crate::regions::reserved(transient as usize, 0x100, 0, 0, 0x8404, false);
    publish_transient_cpu_constants(transient as usize, 0x100);
    publish_material_cpu_constants((material, material + 0x100));
    assert!(cpu_constants(transient, 0x100));
    assert!(cpu_constants(material, 0x100));
    [transient, material]
}

#[cfg(test)]
mod cpu_constant_store_tests {
    use super::*;

    const BASE: u64 = 0x7fff_fedc_0000;
    const AUDITED: &str = "[compute 1c4b3c0547e3e6fa]";
    const UNAUDITED: &str = "[compute 1c4b3c0547e3e6fb]";
    const WRITER: StoreWriter<'_> = StoreWriter { pipeline: AUDITED, can_store: true };
    const TABLE: ConstantStoreSite<'_> = ConstantStoreSite::TableUav { writer: WRITER, slot: 3 };
    const ROOT: ConstantStoreSite<'_> = ConstantStoreSite::RootUav { pipeline: AUDITED, slot: 7 };

    fn both_routes(writer: StoreWriter<'_>) -> [ConstantStoreSite<'_>; 2] {
        [ConstantStoreSite::TableUav { writer, slot: 0 }, ConstantStoreSite::ShadowWrite { writer: Some(writer) }]
    }

    #[test]
    fn table_alias_covers_both_pools_and_logs_each_tuple_once() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::table_alias_covers_both_pools_and_logs_each_tuple_once"), None, || {
            let [transient, material] = test_cpu_constant_pools(BASE);
            for _ in 0..2 {
                note_bounded_constant_store(TABLE, BASE, 0x5000, true);
            }
            assert_eq!(certified_alias_views(), 2);
            assert_eq!(certified_store_overlaps(), 0);
            assert_eq!(pool_decertified_mask(), 0);
            assert!(cpu_constants(transient, 0x100));
            assert!(cpu_constants(material, 0x100));
            let entries = || CONSTANT_STORE_LOG.lock().unwrap().iter().flatten().count();
            assert_eq!(entries(), 1);
            for slot in 0..=64 {
                let writer = StoreWriter { pipeline: AUDITED_ALIAS_PIPELINES[1], can_store: true };
                let site = ConstantStoreSite::TableUav { writer, slot };
                note_bounded_constant_store(site, BASE, 0x5000, true);
            }
            assert_eq!(entries(), 64);
        });
    }

    #[test]
    fn shadow_alias_does_not_hide_a_bounded_write_with_the_same_span() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::shadow_alias_does_not_hide_a_bounded_write_with_the_same_span"), None, || {
                test_cpu_constant_pools(BASE);
                for view in [true, false, false] {
                    note_bounded_constant_store(ConstantStoreSite::ShadowWrite { writer: Some(WRITER) }, BASE, 0x5000, view);
                }
                let logged = CONSTANT_STORE_LOG.lock().unwrap();
                let mut entries = logged.iter().flatten().map(|entry| entry.shadow_alias);
                assert_eq!(entries.next(), Some(true));
                assert_eq!(entries.next(), Some(false));
                assert_eq!(entries.next(), None);
                assert_eq!(pool_decertified_mask(), 3);
            },
        );
    }

    #[test]
    fn a_whole_heap_view_is_judged_by_the_pools_published_so_far() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_whole_heap_view_is_judged_by_the_pools_published_so_far"), None, || {
            note_bounded_constant_store(TABLE, BASE, 0x5000, true);
            assert_eq!((certified_alias_views(), certified_store_overlaps()), (0, 0));
            let material = BASE + 0x3000;
            publish_material_cpu_constants((material, material + 0x100));
            note_bounded_constant_store(TABLE, BASE, 0x5000, true);
            assert_eq!((certified_alias_views(), certified_store_overlaps()), (1, 0));
            assert!(cpu_constants(material, 0x100));
            publish_constant_slab(0, BASE + 0x6000, 0x100);
            note_bounded_constant_store(TABLE, BASE, 0x5000, true);
            assert_eq!((certified_alias_views(), certified_store_overlaps()), (1, 1));
            assert_eq!(pool_decertified_mask(), 2);
            assert!(!cpu_constants(material, 0x100));
        });
    }

    #[test]
    fn only_the_twenty_seven_audited_shaders_may_store_through_the_whole_heap() {
        let name = concat!(module_path!(), "::only_the_twenty_seven_audited_shaders_may_store_through_the_whole_heap");
        crate::cardmem::isolated_gpu_test(name, None, || {
            let pools = test_cpu_constant_pools(BASE);
            let audited: [u64; 27] = [
                0x038bdace6570bb21_u64, 0x07139fa076867d69, 0x0b3e34ae77f616b4, 0x17af15c4015cb4b6,
                0x1c4b3c0547e3e6fa, 0x21f7ad7863620328, 0x42f717f1b4d18e94, 0x508bd37c5156bbe2,
                0x55679a0547649d0b, 0x642c992aea44f66d, 0x651c3e09492461e5, 0x67988243e32ad516,
                0x6b638f32efd6f858, 0x762e01e4d6e652e1, 0x7c9a6a83826cdfac, 0x88a12330273d9aa5,
                0x89d08e561897d4e5, 0x904e1f56f1746c7a, 0x9209777e8face9dd, 0xa15ad6b6288a52ae,
                0xa80875c42562d595, 0xb596b079cd2b9654, 0xda96a8117d87567a, 0xe7ba950e6f1e07a1,
                0xec34a3f2e09aed11, 0xed69c79e3b511b2d, 0xfdd56d97a806bcca,
            ];
            for hash in audited {
                let pipeline = format!("[compute {hash:016x}]");
                for site in both_routes(StoreWriter { pipeline: &pipeline, can_store: true }) {
                    note_bounded_constant_store(site, BASE, 0x5000, true);
                }
            }
            assert_eq!((certified_alias_views(), certified_alias_unaudited(), pool_decertified_mask()), (54, 0, 0));
            note_bounded_constant_store(ConstantStoreSite::Directory, BASE, 0x5000, true);
            assert_eq!((certified_alias_views(), certified_alias_unaudited(), pool_decertified_mask()), (55, 0, 0));
            assert!(pools.iter().all(|&pool| cpu_constants(pool, 0x100)));
            let [unlisted, _] = both_routes(StoreWriter { pipeline: UNAUDITED, can_store: true });
            note_bounded_constant_store(unlisted, BASE, 0x5000, true);
            assert_eq!((certified_alias_views(), certified_alias_unaudited()), (55, 1));
            assert_eq!((pool_decertified_mask(), certified_store_overlaps()), (3, 0));
            assert!(pools.iter().all(|&pool| !cpu_constants(pool, 0x100)));
        });
    }

    #[test]
    fn a_shader_that_cannot_store_may_view_the_whole_heap_unlisted() {
        let name = concat!(module_path!(), "::a_shader_that_cannot_store_may_view_the_whole_heap_unlisted");
        crate::cardmem::isolated_gpu_test(name, None, || {
            let pools = test_cpu_constant_pools(BASE);
            let pipeline = "[compute a83a0864ccef9b67]";
            for site in both_routes(StoreWriter { pipeline, can_store: false }) {
                note_bounded_constant_store(site, BASE, 0x5000, true);
            }
            assert_eq!((certified_alias_views(), certified_alias_unaudited(), pool_decertified_mask()), (2, 0, 0));
            assert!(pools.iter().all(|&pool| cpu_constants(pool, 0x100)));
            for (unaudited, site) in (1..).zip(both_routes(StoreWriter { pipeline, can_store: true })) {
                note_bounded_constant_store(site, BASE, 0x5000, true);
                assert_eq!((certified_alias_views(), certified_alias_unaudited()), (2, unaudited));
                assert_eq!((pool_decertified_mask(), certified_store_overlaps()), (3, 0));
            }
            assert!(pools.iter().all(|&pool| !cpu_constants(pool, 0x100)));
        });
    }

    #[test]
    fn an_audited_shader_still_loses_a_pool_it_binds_directly() {
        let name = concat!(module_path!(), "::an_audited_shader_still_loses_a_pool_it_binds_directly");
        crate::cardmem::isolated_gpu_test(name, None, || {
            let [transient, material] = test_cpu_constant_pools(BASE);
            let slabs = [BASE + 0x8000, BASE + 0x9000];
            for (slot, slab) in slabs.into_iter().enumerate() {
                publish_constant_slab(slot, slab, 0x100);
            }
            let pools = [transient, material, slabs[0], slabs[1]];
            let sites = [true, false].map(|can_store| both_routes(StoreWriter { pipeline: "[compute 17af15c4015cb4b6]", can_store }));
            for (at, site) in sites.into_iter().flatten().enumerate() {
                note_bounded_constant_store(site, pools[at], 0x100, true);
                assert_eq!((certified_alias_views(), certified_store_overlaps()), (0, at as u64 + 1));
                assert_eq!(pool_decertified_mask(), (1 << (at + 1)) - 1);
                for (other, &pool) in pools.iter().enumerate() {
                    assert_eq!(cpu_constants(pool, 0x100), other > at);
                }
            }
        });
    }

    #[test]
    fn a_root_view_of_no_size_ahead_of_the_pools_is_audited_too() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_root_view_of_no_size_ahead_of_the_pools_is_audited_too"), None, || {
            test_cpu_constant_pools(BASE);
            let heap = (BASE, BASE + 0x5000);
            note_root_constant_store(ConstantStoreSite::RootUav { pipeline: UNAUDITED, slot: 7 }, BASE + 0x2000, heap);
            assert_eq!((certified_alias_views(), certified_alias_unaudited()), (0, 1));
            assert_eq!(pool_decertified_mask(), 2, "only the pool past the view");
        });
    }

    #[test]
    fn a_root_view_of_no_size_inside_a_pool_reaches_every_pool_after_it() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_root_view_of_no_size_inside_a_pool_reaches_every_pool_after_it"), None, || {
            let [transient, material] = test_cpu_constant_pools(BASE);
            let slab = BASE + 0x4000;
            publish_constant_slab(0, slab, 0x800);
            let heap = (BASE, BASE + 0x5000);
            note_root_constant_store(ConstantStoreSite::RootUav { pipeline: UNAUDITED, slot: 7 }, transient + 0x40, heap);
            assert_eq!((certified_store_overlaps(), certified_alias_unaudited(), certified_alias_views()), (1, 1, 0));
            assert_eq!(pool_decertified_mask(), 0b111);
            assert!([transient, material, slab].into_iter().all(|pool| !cpu_constants(pool, 0x100)));
        });
    }

    #[test]
    fn a_bounded_store_into_a_slab_withdraws_that_slab_alone() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_bounded_store_into_a_slab_withdraws_that_slab_alone"), None, || {
            let pools = test_cpu_constant_pools(BASE);
            let slabs = [BASE + 0x8000, BASE + 0x9000];
            for (slot, slab) in slabs.into_iter().enumerate() {
                for _ in 0..2 {
                    publish_constant_slab(slot, slab, 0x800);
                }
                assert!(cpu_constants(slab, 0x800));
                assert!(!cpu_constants(slab, 0x801));
                assert!(matches!(color_cbv_memory(slab, 0x100), ColorCbvMemory::ConstantSlab));
            }
            publish_constant_slab(CONSTANT_SLABS, BASE + 0xa000, 0x800);
            assert!(!cpu_constants(BASE + 0xa000, 0x800));
            assert_eq!(CPU_CONSTANTS_MOVED.load(Ordering::Relaxed), 0);
            note_bounded_constant_store(TABLE, slabs[0] - 0x40, 0x40, true);
            note_bounded_constant_store(TABLE, slabs[0] + 0x800, 0x40, true);
            assert_eq!(pool_decertified_mask(), 0);
            note_bounded_constant_store(TABLE, slabs[0] + 0x7fc, 0x40, true);
            assert_eq!(pool_decertified_mask(), 1 << FIRST_CONSTANT_SLAB);
            assert!(!cpu_constants(slabs[0], 0x100));
            assert!(cpu_constants(slabs[1], 0x100));
            assert!(pools.iter().all(|&pool| cpu_constants(pool, 0x100)));
            publish_constant_slab(0, slabs[0], 0x800);
            assert!(!cpu_constants(slabs[0], 0x100), "a withdrawn slab stays withdrawn");
            publish_constant_slab(1, slabs[1] + 0x1000, 0x800);
            assert_eq!(CPU_CONSTANTS_MOVED.load(Ordering::Relaxed), 1);
            assert!(!cpu_constants(slabs[1], 0x100), "a slab that moved is withdrawn");
        });
    }

    #[test]
    fn a_fed_snapshot_is_counted_only_outside_the_certified_pools() {
        crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_fed_snapshot_is_counted_only_outside_the_certified_pools"), None, || {
            assert!(!p3::tracks_gpu_writes());
            let [transient, _] = test_cpu_constant_pools(BASE);
            note_fed_snapshot(transient, 0x100);
            assert_eq!(uncertified_fed_snapshots(), 0);
            note_fed_snapshot(transient, 0x101);
            note_fed_snapshot(BASE, 16);
            assert_eq!(uncertified_fed_snapshots(), 2);
        });
    }

    #[test]
    fn fed_bytes_outside_the_certified_pools_may_be_the_cards_unless_every_write_is_tracked() {
        let name = concat!(module_path!(), "::fed_bytes_outside_the_certified_pools_may_be_the_cards_unless_every_write_is_tracked");
        crate::cardmem::isolated_gpu_test(name, None, || {
            let [transient, material] = test_cpu_constant_pools(BASE);
            let outside = BASE + 0x2000;
            {
                let _off = p3::TestScope::enter(p3::Mode::Off);
                assert!(!may_hold_gpu_write(transient, 0x100));
                assert!(!may_hold_gpu_write(material + 0x80, 0x80));
                assert!(may_hold_gpu_write(outside, 16));
                assert!(may_hold_gpu_write(transient, 0x101), "the last byte is past the pool");
            }
            let _tracked = p3::TestScope::enter(p3::Mode::WholeAux);
            assert!(!may_hold_gpu_write(outside, 16));
            let _writes = [outside, transient].map(|from| p3::gpu_write(from as usize, from as usize + 16).unwrap());
            assert!(may_hold_gpu_write(outside, 16));
            assert!(!may_hold_gpu_write(outside + 16, 16));
            assert!(!may_hold_gpu_write(transient, 16), "a certified pool is the CPU's");
        });
    }

    #[test]
    fn root_uav_alias_requires_the_fed_heap_and_a_base_below_a_pool() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::root_uav_alias_requires_the_fed_heap_and_a_base_below_a_pool"), None, || {
                let [transient, material] = test_cpu_constant_pools(BASE);
                let heap = (BASE, BASE + 0x5000);
                for address in [0, BASE - 1, material + 0x100, heap.1] {
                    note_root_constant_store(ROOT, address, heap);
                }
                assert_eq!(certified_alias_views(), 0);
                assert_eq!(certified_store_overlaps(), 0);
                note_root_constant_store(ROOT, BASE, heap);
                assert_eq!(certified_alias_views(), 1);
                assert_eq!(pool_decertified_mask(), 0);
                assert!(cpu_constants(transient, 0x100));
                assert!(cpu_constants(material, 0x100));

                note_root_constant_store(ROOT, transient, heap);
                assert_eq!(certified_store_overlaps(), 1);
                assert_eq!(certified_alias_views(), 2, "the audited shader reaches the later pool as an alias");
                assert_eq!(pool_decertified_mask(), 1);
                assert!(!cpu_constants(transient, 0x100));
                assert!(cpu_constants(material, 0x100));
            },
        );
    }

    #[test]
    fn transient_publication_requires_full_execute_read_coverage() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::transient_publication_requires_full_execute_read_coverage"), None, || {
                let base = BASE as usize;
                let va = base as u64;
                publish_transient_cpu_constants(base, 0x100);
                assert!(CPU_CONSTANTS[0].get().is_none());
                crate::regions::reserved(base, 0x100, 0, 0, 0x2404, false);
                publish_transient_cpu_constants(base, 0x100);
                assert!(CPU_CONSTANTS[0].get().is_none());
                crate::regions::reserved(base, 0x100, 0, 0, 0x8404, false);
                publish_transient_cpu_constants(base, 0x101);
                assert!(CPU_CONSTANTS[0].get().is_none());
                publish_transient_cpu_constants(base, 0x100);
                assert!(cpu_constants(va, 0x100));

                crate::regions::reserved(base, 0x100, 0, 0, 0x2404, false);
                publish_transient_cpu_constants(base, 0x100);
                assert_eq!(pool_decertified_mask(), 1);
                crate::regions::reserved(base, 0x100, 0, 0, 0x8404, false);
                publish_transient_cpu_constants(base, 0x100);
                assert!(!cpu_constants(va, 0x100));
            },
        );
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

#[cfg(not(feature = "diagnostics"))]
pub(crate) fn check_on() -> bool { false }

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    keep::sweep();
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.uploads.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static QUEUED: AtomicBool = AtomicBool::new(false);

/// Event counts and bytes, then refused, dropped, faults and lock time.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

#[inline]
fn heapfeed_fast_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled("LARP_HEAPFEED_FAST", &ON)
}

#[inline]
fn dirty() {
    if !heapfeed_fast_on() || !DIRECT_DIRTY.load(Ordering::Relaxed) {
        DIRECT_DIRTY.store(true, Ordering::Release);
    }
}

#[inline]
fn fence_writes() {
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::x86_64::_mm_sfence() }
}

struct LocalCounts {
    counts: [std::cell::Cell<u64>; 2 * EVENTS + 6],
    adds: std::cell::Cell<u32>,
}

thread_local! {
    static LOCAL_COUNTS: LocalCounts = const {
        LocalCounts {
            counts: [const { std::cell::Cell::new(0) }; 2 * EVENTS + 6],
            adds: std::cell::Cell::new(0),
        }
    };
}

#[inline]
fn count(at: usize, n: u64) {
    if !heapfeed_fast_on() {
        COUNTS[at].fetch_add(n, Ordering::Relaxed);
        return;
    }
    LOCAL_COUNTS.with(|l| {
        let c = &l.counts[at];
        c.set(c.get().wrapping_add(n));
        let adds = l.adds.get().wrapping_add(1);
        if adds >= 256 {
            l.adds.set(0);
            for (total, mine) in COUNTS.iter().zip(&l.counts) {
                let v = mine.replace(0);
                if v != 0 {
                    total.fetch_add(v, Ordering::Relaxed);
                }
            }
        } else {
            l.adds.set(adds);
        }
    });
}

fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    read_or_zero(src, dst, len);
}

fn read_or_zero(src: usize, dst: *mut u8, len: usize) {
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread until its writer guard is dropped.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

impl Uploads {
    fn push(&mut self, piece: Piece, src: usize, at: u64, len: u64, counted: bool) -> QueuedTake {
        let Piece { buffer, offset, data, arena } = piece;
        self.queued.push(Queued { buffer, offset, arena, at, len, counted });
        QUEUED.store(true, Ordering::Release);
        QueuedTake { src, dst: data, len: len as usize, gap: 0 }
    }

    fn reserve(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>,
               chunk: Option<&[(usize, usize)]>) -> Result<QueuedTake, Want> {
        let len = (to - from) as u64;
        let at = (from - start) as u64;
        let Some(own) = chunk else {
            let piece = self.staging.cut_from(len, made)?;
            return Ok(self.push(piece, from, at, len, true));
        };
        TAIL.with(|slot| {
            let mut slot = slot.borrow_mut();
            let live = slot.as_mut().filter(|t| t.generation == self.generation);
            if let Some(tail) = live
                && let Some(index) = tail.entry
                && let Some(last) = self.queued.get(index)
                && last.offset + last.len == tail.offset + tail.used
                && let Some(gap) =
                    joins((last.at, last.len), self.queued[index + 1..].iter().map(|q| (q.at, q.len)), at, len, gap_most())
                && tail.used + gap + len <= CHUNK
                && (gap == 0
                    || (!overlaps(own, from - gap as usize, from)
                        && !p3::overlaps_gpu_write(from - gap as usize, from)))
            {
                // SAFETY: inside the thread's chunk.
                let dst = unsafe { tail.data.add(tail.used as usize) };
                tail.used += gap + len;
                self.queued[index].len += gap + len;
                return Ok(QueuedTake { src: from - gap as usize, dst, len: (gap + len) as usize, gap: gap as usize });
            }
            if len > CHUNK_PIECE_MOST {
                let piece = self.staging.cut_from(len, made)?;
                if let Some(tail) = slot.as_mut() {
                    tail.entry = None;
                }
                return Ok(self.push(piece, from, at, len, true));
            }
            let tail = slot.get_or_insert_with(Tail::default);
            if tail.generation != self.generation || tail.data.is_null() || tail.used.next_multiple_of(16) + len > CHUNK {
                let piece = self.staging.cut_from(CHUNK, made)?;
                // Re-clipping after allocation can shrink a dedicated request to a small slice.
                let Some(arena) = piece.arena else {
                    tail.entry = None;
                    return Ok(self.push(piece, from, at, len, true));
                };
                *tail = Tail { generation: self.generation, arena, offset: piece.offset, data: piece.data, ..Tail::default() };
            }
            let begin = tail.used.next_multiple_of(16);
            let piece = Piece {
                buffer: self.staging.buffer(tail.arena),
                offset: tail.offset + begin,
                // SAFETY: begin + len fits in the current generation's chunk.
                data: unsafe { tail.data.add(begin as usize) },
                arena: Some(tail.arena),
            };
            tail.entry = Some(self.queued.len());
            tail.used = begin + len;
            Ok(self.push(piece, from, at, len, begin == 0))
        })
    }

    fn freeze(&mut self, number: u64) -> Vec<Queued> {
        QUEUED.store(false, Ordering::Release);
        self.generation += 1;
        let queued = std::mem::take(&mut self.queued);
        for q in queued.iter().filter(|q| q.counted) {
            self.staging.taken(q.arena, number);
        }
        queued
    }
}

impl QueuedTake {
    fn mapped(start: usize, mapped: usize, src: usize, end: usize) -> Self {
        Self { src, dst: (mapped + (src - start)) as *mut u8, len: end - src, gap: 0 }
    }

    fn snapshot(self, start: usize, model: Option<&mut [u8]>) {
        if let Some(model) = model {
            let at = self.src - start;
            let bytes = &mut model[at..at + self.len];
            take(self.src, bytes.as_mut_ptr(), self.len);
            // SAFETY: the model is separate from the reserved upload or mapped range.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.dst, self.len) };
        } else {
            self.run();
        }
    }
}

fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// First fill is exclusive. Allocate outside FEED and recheck the winner on retry.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mapped = shadow.fed_mapped;
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            return false;
        }
        let first = if mapped != 0 {
            QueuedTake::mapped(start, mapped, start, end)
        } else {
            match feed.uploads.reserve(start, start, end, &mut made, None) {
                Ok(pt) => pt,
                Err(want) => {
                    drop(feed);
                    drop(made.take());
                    made = want.make();
                    if made.is_none() {
                        no_upload_memory();
                        return false;
                    }
                    continue;
                }
            }
        };
        #[cfg(feature = "diagnostics")]
        let model = check_on().then(|| feed.model.insert(vec![0; end - start]).as_mut_slice());
        #[cfg(not(feature = "diagnostics"))]
        let model = None;
        first.snapshot(start, model);
        if mapped != 0 {
            fence_writes();
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone(), mapped });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        MAPPED_BASE.store(mapped, Ordering::Release);
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        tell_fed();
        drop(feed);
        drop(made);
        if mapped != 0 {
            tracing::info!(
                "the title's graphics heap {start:#x}+{len:#x}: direct ReBAR GPU_UPLOAD VRAM (LARP_REBAR_FED_HEAP=1); zero staging copies, zero copy-queue sync"
            );
        } else {
            tracing::info!(
                "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
                 title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
            );
        }
        return true;
    }
}

pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    copy_holding(start, len).cloned()
}

pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

static ON_FED: OnceLock<fn(u64, u64)> = OnceLock::new();

/// Gives `told` the start and the bytes of the fed heap, at once or when there is one.
pub fn on_fed(told: fn(u64, u64)) {
    let _ = ON_FED.set(told);
    tell_fed();
}

fn tell_fed() {
    std::sync::atomic::fence(Ordering::SeqCst);
    if let (Some(told), Some((_, start, bytes))) = (ON_FED.get(), card_buffer_ref()) {
        told(start, bytes);
    }
}

/// Published before RANGE and retained for the lifetime of the feed.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

pub(crate) fn fed_copy() -> Option<&'static Arc<Shadow>> {
    let (_, start, bytes) = card_buffer_ref()?;
    copy_holding(start, bytes)
}

/// Lock-free reference to the fed heap card buffer and `(start, bytes)` once initialized.
/// `FED` is written before `RANGE[1]` (`Release`), so `RANGE[1]` (`Acquire`) guarantees both
/// `RANGE[0]` and `FED.get()` are live for the rest of the run with zero mutex/COM ref churn.
#[inline]
pub(crate) fn card_buffer_ref() -> Option<(&'static ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Relaxed);
    let shadow = FED.get()?;
    Some((&shadow.buffer, start, end.saturating_sub(start)))
}

pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    if let Some((buf, start, len)) = card_buffer_ref() {
        return Some((buf.clone(), start, len));
    }
    let feed = feed();
    let heap = feed.heap.as_ref()?;
    Some((heap.shadow.buffer.clone(), heap.start as u64, (heap.end - heap.start) as u64))
}

fn overlaps(own: &[(usize, usize)], from: usize, to: usize) -> bool {
    let i = own.partition_point(|&(_, b)| b <= from);
    own.get(i).is_some_and(|&(a, _)| a < to)
}

fn outside(mut at: usize, to: usize, skip: &[(usize, usize)]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut skip = skip.iter();
    std::iter::from_fn(move || {
        while at < to {
            let from = at;
            let &(a, b) = skip.next().unwrap_or(&(to, to));
            at = at.max(b);
            if a > from {
                return Some((from, a.min(to)));
            }
        }
        None
    })
}

/// The producer already owns the announced ranges until this callback ends.
pub fn direct_batch_on() -> bool {
    on() && MAPPED_BASE.load(Ordering::Acquire) != 0 && !check_on()
}

/// Group direct writes, sharing only disjoint, page-independent copies.
pub fn written_all(ranges: &[(usize, usize, Event)]) {
    let direct = routed(ranges, |r| direct_batch_on() && written_direct_all(r), written);
    #[cfg(feature = "diagnostics")]
    if !direct {
        fastcopy::tally(false, batch_bytes(ranges));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = direct;
}

fn routed(ranges: &[(usize, usize, Event)], shared: impl FnOnce(&[(usize, usize, Event)]) -> bool, mut each: impl FnMut(usize, usize, Event)) -> bool {
    if shared(ranges) {
        return true;
    }
    for &(address, len, event) in ranges {
        each(address, len, event);
    }
    false
}

fn batch_bytes(ranges: &[(usize, usize, Event)]) -> usize {
    ranges.iter().fold(0usize, |sum, r| sum.saturating_add(r.1))
}

fn shares(stop: usize, mapped: usize, checking: bool, bytes: usize, min: usize) -> bool {
    stop != 0 && mapped != 0 && !checking && bytes >= min
}

fn written_direct_all(ranges: &[(usize, usize, Event)]) -> bool {
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    let start = RANGE[0].load(Ordering::Acquire) as usize;
    let mapped_base = MAPPED_BASE.load(Ordering::Acquire);
    if stop == 0 || mapped_base == 0 || check_on() {
        return false;
    }
    let heap = (start, stop, mapped_base);
    if !fast_copy_on() || !shares(stop, mapped_base, false, batch_bytes(ranges), fastcopy::min_bytes()) {
        for group in ranges.chunks(8) {
            let mut batch = DirectWriteBatch::default();
            with_cards_own_here(|own| {
                let p3_gpu = p3::has_gpu_writes().then(p3::declared_gpu_spans);
                for &(address, len, event) in group {
                    let from = address.max(start);
                    let to = address.saturating_add(len).min(stop);
                    if from < to {
                        if let Some(gpu) = &p3_gpu {
                            let skip = p3::exclusions(from, to, own, gpu);
                            write_rebar_range(heap, from, to, event, &skip, &mut batch);
                        } else {
                            write_rebar_range(heap, from, to, event, own, &mut batch);
                        }
                    }
                }
            });
        }
        #[cfg(feature = "diagnostics")]
        fastcopy::tally(false, batch_bytes(ranges));
        return true;
    }
    if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
        flush_all_coalesce();
    }
    let mut batch = DirectWriteBatch::default();
    // Admission precedes planning against the ownership snapshot.
    batch.begin();
    let mut plan = Plan::default();
    with_cards_own_here(|own| {
        if p3::has_gpu_writes() {
            let skip = p3::combined_exclusions(start, stop, own);
            direct_plan(ranges, heap, &skip, &mut plan)
        } else {
            direct_plan(ranges, heap, own, &mut plan)
        }
    });
    let copier = Copiers { in_place: copy_in_place, read_or_zero };
    let shared = land(&plan, fastcopy::min_bytes(), fastcopy::shared(), copier, count);
    #[cfg(feature = "diagnostics")]
    fastcopy::tally(shared == Some(true), plan.pieces.iter().map(|p| p.len).sum());
    #[cfg(not(feature = "diagnostics"))]
    let _ = shared;
    true
}

fn copy_in_place(src: usize, dst: *mut u8, len: usize) -> bool {
    crate::safecopy::copy_known(src as *const u8, dst, len)
}

fn copy_in_place_stream(src: usize, dst: *mut u8, len: usize) -> bool {
    crate::safecopy::copy_known_stream(src as *const u8, dst, len)
}

/// Classification of a single `0x2678250` write-back pool range for opt-in timing
/// diagnostics (`LARP_WRITEBACK_TIMING=1`) and batch fast-path reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritebackPath {
    ZeroLen,
    OutOfRange,
    FastRebar,
    FastRebarParallel,
    Fallback,
}

#[doc(hidden)]
pub fn safecopy_sites_engaged() -> bool {
    crate::safecopy::copy_sites_engaged()
}

#[doc(hidden)]
pub fn report_safecopy_sites_on_exit() {
    crate::safecopy::report_copy_sites("shutdown");
}

/// Logs the write-back configuration once per process; true on the call that logged it.
pub fn writeback_banner(fast: bool) -> bool {
    fastcopy::writeback_banner(fast)
}

/// Select the writeback bridge for explicitly requested variants.
pub fn writeback_override() -> bool {
    p3::mode().is_sparse() || fastcopy::writeback_inline_requested()
}

/// Lock-free classification of `[address, address + len)` against the current
/// fed-heap bounds (`RANGE`), ReBAR mapping (`MAPPED_BASE`), and `check_on()`.
/// Used only when `LARP_WRITEBACK_TIMING=1` is active.
#[inline]
pub fn classify_writeback(address: usize, len: usize) -> (bool, WritebackPath) {
    if len == 0 {
        return (false, WritebackPath::ZeroLen);
    }
    if !on() {
        return (false, WritebackPath::Fallback);
    }
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    let start = RANGE[0].load(Ordering::Acquire) as usize;
    if stop == 0 {
        return (false, WritebackPath::Fallback);
    }
    let end = address.saturating_add(len);
    if address >= stop || end <= start {
        return (false, WritebackPath::OutOfRange);
    }
    let mapped_base = MAPPED_BASE.load(Ordering::Acquire);
    if mapped_base != 0 && !check_on() {
        (true, WritebackPath::FastRebar)
    } else {
        (true, WritebackPath::Fallback)
    }
}

/// Splits `[a, b)` into destination-4 KiB-aligned chunks of approximately
/// `chunk_bytes`, merging tiny trailing tails (`<= chunk_bytes / 4`).
fn push_chunked_pieces(plan: &mut Plan, start: usize, mapped: usize, a: usize, b: usize, chunk_bytes: usize) {
    let chunk = chunk_bytes.max(64 << 10);
    let min_tail = chunk / 4;
    let mut cur = a;
    while cur < b {
        let rem = b - cur;
        let next = if rem <= chunk.saturating_add(min_tail) {
            b
        } else {
            let cur_dst = mapped + (cur - start);
            let end_dst = mapped + (b - start);
            let aligned_dst = (cur_dst + chunk) & !4095usize;
            if aligned_dst > cur_dst && aligned_dst < end_dst {
                cur + (aligned_dst - cur_dst)
            } else {
                cur + chunk
            }
        };
        plan.steps.push(Step::Copy(plan.pieces.len()));
        plan.pieces.push(fastcopy::Piece {
            src: cur,
            dst: mapped + (cur - start),
            len: next - cur,
        });
        cur = next;
    }
}

fn shareable_writeback(pieces: &[fastcopy::Piece], min: usize) -> bool {
    pieces.len() >= 2
        && pieces.iter().map(|p| p.len).sum::<usize>() >= min
        && !fastcopy::shares_cache_line(pieces)
}

fn plan_writeback_batch(
    ranges: &[(usize, usize)],
    heap: (usize, usize, usize),
    own: &[(usize, usize)],
    chunk_bytes: usize,
    plan: &mut Plan,
    paths: &mut [WritebackPath; 4],
) -> bool {
    let (start, stop, mapped) = heap;
    let mut met = false;
    for (idx, &(address, len)) in ranges.iter().enumerate() {
        if len == 0 {
            if idx < paths.len() {
                paths[idx] = WritebackPath::ZeroLen;
            }
            continue;
        }
        let end = address.saturating_add(len);
        let (from, to) = (address.max(start), end.min(stop));
        if from >= to {
            if idx < paths.len() {
                paths[idx] = WritebackPath::OutOfRange;
            }
            continue;
        }
        met = true;
        if idx < paths.len() {
            paths[idx] = WritebackPath::FastRebar;
        }
        let mut kept = 0;
        for (a, b) in outside(from, to, own) {
            push_chunked_pieces(plan, start, mapped, a, b, chunk_bytes);
            kept += b - a;
            plan.steps.push(Step::Count(2 * Event::WriteBack as usize, 1));
            plan.steps.push(Step::Count(2 * Event::WriteBack as usize + 1, (b - a) as u64));
        }
        if kept < to - from {
            plan.steps.push(Step::Count(REFUSED, 1));
            plan.steps.push(Step::Count(REFUSED + 1, (to - from - kept) as u64));
        }
    }
    met
}

fn land_writeback(
    plan: &Plan,
    min: usize,
    pool: &'static fastcopy::Pool,
    copier: Copiers,
    mut tally: impl FnMut(usize, u64),
) -> Option<bool> {
    const PREFETCH_AHEAD: usize = 6;
    let landed = if pool.has_helpers() && shareable_writeback(&plan.pieces, min) {
        pool.run(&plan.pieces, copier.in_place)
    } else {
        None
    };
    if landed.is_none() {
        for p in plan.pieces.iter().take(PREFETCH_AHEAD) {
            crate::safecopy::prefetch_range(p.src as *const u8, p.len);
        }
    }
    for &step in &plan.steps {
        match step {
            Step::Copy(i) => {
                let p = plan.pieces[i];
                let fell = match &landed {
                    Some(landed) => landed.faulted[i],
                    None => {
                        if let Some(ahead) = plan.pieces.get(i + PREFETCH_AHEAD) {
                            crate::safecopy::prefetch_range(ahead.src as *const u8, ahead.len);
                        }
                        !(copier.in_place)(p.src, p.dst as *mut u8, p.len)
                    }
                };
                if fell {
                    // Helper stores were fenced before completion. An
                    // inline fault may have left a partially written chunk.
                    if landed.is_none() {
                        fence_writes();
                    }
                    tally(FAULTED, 1);
                    (copier.read_or_zero)(p.src, p.dst as *mut u8, p.len);
                }
            }
            Step::Count(at, n) => tally(at, n),
        }
    }
    landed.map(|l| l.helped)
}

/// Batched, chunk-parallel, non-temporal ReBAR write-back for `0x2678250`
/// (`LARP_WRITEBACK_FAST=1`). Flushes `COALESCE_PENDING` once, enters a single
/// submission epoch across all helpers, splits multi-MB pools into 4 KiB-aligned
/// chunks, and issues `_mm_sfence()` before retiring the epoch guard.
///
/// Falls back cleanly to serial [`written`] when ReBAR direct mapping is off,
/// `LARP_HEAP_CHECK=1` is active, or the fed heap is not yet initialized.
pub fn written_writeback_batch(ranges: &[(usize, usize)]) -> ([WritebackPath; 4], bool) {
    let mut paths = [WritebackPath::ZeroLen; 4];
    if !on() {
        for (i, &(a, n)) in ranges.iter().enumerate() {
            if i < paths.len() {
                paths[i] = if n == 0 { WritebackPath::ZeroLen } else { WritebackPath::Fallback };
            }
            if n > 0 {
                written(a, n, Event::WriteBack);
            }
        }
        return (paths, false);
    }
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    let start = RANGE[0].load(Ordering::Acquire) as usize;
    let mapped_base = MAPPED_BASE.load(Ordering::Acquire);
    if stop == 0 || mapped_base == 0 || check_on() {
        for (i, &(a, n)) in ranges.iter().enumerate() {
            let (_, path) = classify_writeback(a, n);
            if i < paths.len() {
                paths[i] = path;
            }
            if n > 0 {
                written(a, n, Event::WriteBack);
            }
        }
        return (paths, false);
    }
    if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
        flush_all_coalesce();
    }
    let mut batch = DirectWriteBatch::default();
    batch.begin();
    let heap = (start, stop, mapped_base);
    let chunk_bytes = fastcopy::writeback_chunk_bytes();
    let mut plan = Plan::default();
    with_cards_own_here(|own| {
        if p3::has_gpu_writes() {
            let skip = p3::combined_exclusions(start, stop, own);
            plan_writeback_batch(ranges, heap, &skip, chunk_bytes, &mut plan, &mut paths)
        } else {
            plan_writeback_batch(ranges, heap, own, chunk_bytes, &mut plan, &mut paths)
        }
    });
    let copier = Copiers { in_place: copy_in_place_stream, read_or_zero };
    let helped = land_writeback(
        &plan,
        fastcopy::writeback_min_bytes(),
        fastcopy::writeback_pool(),
        copier,
        count,
    );
    let parallel = helped == Some(true);
    if parallel {
        for p in &mut paths {
            if *p == WritebackPath::FastRebar {
                *p = WritebackPath::FastRebarParallel;
            }
        }
    }
    (paths, parallel)
}

/// State for the native sparse R4 writeback bridge.
#[doc(hidden)]
pub mod p3 {
    use super::*;
    use std::cell::Cell;
    use std::sync::RwLock;

    const LINE: usize = 256;
    const SCRATCH: usize = 16 << 10;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        Off,
        WholeAux,
        DiffAux,
        Audit,
    }

    impl Mode {
        pub fn is_sparse(self) -> bool {
            matches!(self, Self::WholeAux | Self::DiffAux)
        }

        pub fn records_gpu_writes(self) -> bool {
            self != Self::Off
        }

        pub fn enforces_gpu_writes(self) -> bool {
            self.is_sparse()
        }
    }

    #[cfg(test)]
    static TEST_MODE: AtomicU8 = AtomicU8::new(0);

    pub fn mode() -> Mode {
        #[cfg(test)]
        match TEST_MODE.load(Ordering::Acquire) {
            1 => return Mode::Off,
            2 => return Mode::WholeAux,
            3 => return Mode::DiffAux,
            4 => return Mode::Audit,
            _ => {}
        }
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("LARP_P3_DIRTY_WRITEBACK").as_deref() {
            Ok("1" | "on") => Mode::WholeAux,
            Ok("aux_diff") => Mode::DiffAux,
            Ok("audit") => Mode::Audit,
            _ => Mode::Off,
        })
    }

    /// Fallible exact-length read of guest/title metadata for `p3` probes.
    pub fn read_checked(src: usize, dst: &mut [u8]) -> bool {
        crate::safecopy::read_exact_for_p3_audit(src, dst)
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Pool {
        pub descriptor: usize,
        pub start: usize,
        pub stride: usize,
        pub slots: usize,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Layout {
        pub pools: [Pool; 24],
        /// Half-open ranges, in title order.
        pub aux: [(usize, usize); 4],
    }

    struct DirtyLines {
        lines: Box<[AtomicU64]>,
        summary: Box<[AtomicU64]>,
    }

    impl DirtyLines {
        fn new(len: usize) -> Self {
            let words = len.div_ceil(LINE * 64);
            Self {
                lines: (0..words).map(|_| AtomicU64::new(0)).collect(),
                summary: (0..words.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            }
        }

        fn mark(&self, start: usize, end: usize) {
            let (lo, hi) = (start / LINE, (end - 1) / LINE);
            for word in lo / 64..=hi / 64 {
                let head = if word == lo / 64 { u64::MAX << (lo % 64) } else { u64::MAX };
                let tail = if word == hi / 64 { u64::MAX >> (63 - hi % 64) } else { u64::MAX };
                if self.lines[word].fetch_or(head & tail, Ordering::Relaxed) == 0 {
                    self.summary[word / 64].fetch_or(1 << (word % 64), Ordering::Relaxed);
                }
            }
        }

        // Exclusive cut lease. New producers start with an empty bitmap.
        fn take(&self, start: usize, end: usize, ranges: &mut Vec<(usize, usize)>) {
            for (group, summary) in self.summary.iter().enumerate() {
                let mut marked = summary.swap(0, Ordering::Relaxed);
                while marked != 0 {
                    let word = group * 64 + marked.trailing_zeros() as usize;
                    marked &= marked - 1;
                    let mut lines = self.lines[word].swap(0, Ordering::Relaxed);
                    while lines != 0 {
                        let head = lines.trailing_zeros() as usize;
                        let count = (lines >> head).trailing_ones() as usize;
                        let from = start + (word * 64 + head) * LINE;
                        append(ranges, from, end.min(from + count * LINE));
                        lines &= !(u64::MAX >> (64 - count) << head);
                    }
                }
            }
        }
    }

    fn append(ranges: &mut Vec<(usize, usize)>, from: usize, to: usize) {
        if let Some(last) = ranges.last_mut()
            && last.1 == from
        {
            last.1 = to;
        } else {
            ranges.push((from, to));
        }
    }

    pub struct Tracker {
        start: usize,
        end: usize,
        mapped: usize,
        layout: Layout,
        dirty: DirtyLines,
        reclaimed: Mutex<Vec<Handoff>>,
        seed: bool,
        aux_shadow: Vec<u8>,
        excluded: Vec<(usize, usize)>,
    }

    impl Tracker {
        pub fn mark(&self, pool: usize, geometry: Pool, index: usize) -> bool {
            if self.layout.pools.get(pool) != Some(&geometry) || index >= geometry.slots {
                return false;
            }
            let Some(slot_off) = geometry.stride.checked_mul(index) else {
                return false;
            };
            let Some(slot_from) = geometry.start.checked_add(slot_off) else {
                return false;
            };
            let Some(slot_to) = slot_from.checked_add(geometry.stride) else {
                return false;
            };
            if slot_from < self.start || slot_to > self.end || slot_from >= slot_to {
                return false;
            }
            if mode() == Mode::Audit {
                let from = slot_from - self.start;
                self.dirty.mark(from, from + geometry.stride);
            }
            if HAS_GPU_WRITES.load(Ordering::Acquire)
                && let Some(seen) = SEEN.with(Cell::get)
            {
                let writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
                let handoffs: Vec<Handoff> = writes
                    .submitted
                    .iter()
                    .filter(|s| s.from < slot_to && slot_from < s.to && seen.before(s))
                    .map(|s| Handoff { from: s.from.max(slot_from), to: s.to.min(slot_to), span: *s })
                    .collect();
                drop(writes);
                if !handoffs.is_empty() {
                    self.reclaimed.lock().unwrap_or_else(|e| e.into_inner()).extend(handoffs);
                }
            }
            true
        }

        fn aux_source(&self, address: usize) -> usize {
            let mut offset = 0;
            for (from, to) in self.layout.aux {
                if (from..to).contains(&address) {
                    return self.aux_shadow.as_ptr() as usize + offset + (address - from);
                }
                offset += to - from;
            }
            unreachable!("aux runs are clipped to a captured arena");
        }

        fn aux_runs(&mut self, mode: Mode, excludes: &[(usize, usize)], runs: &mut Vec<(usize, usize)>) -> bool {
            if mode == Mode::WholeAux {
                for (a, b) in self.layout.aux {
                    runs.extend(outside(a, b, excludes));
                }
                return true;
            }
            #[cfg(target_arch = "x86_64")]
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let avx2 = false;
            let mut scratch = [0u8; SCRATCH];
            let bytes = self.layout.aux.iter().map(|&(a, b)| b - a).sum();
            self.aux_shadow.resize(bytes, 0);
            let mut offset = 0;
            for (a, b) in self.layout.aux {
                for (from, to) in outside(a, b, excludes) {
                    let mut at = from;
                    while at < to {
                        let n = (to - at).min(scratch.len());
                        let captured = if mode == Mode::Audit {
                            read_checked(at, &mut scratch[..n])
                        } else {
                            copy_in_place(at, scratch.as_mut_ptr(), n)
                        };
                        if !captured {
                            return false;
                        }
                        let old = &mut self.aux_shadow[offset + (at - a)..][..n];
                        for (i, (old, new)) in old.chunks_mut(LINE).zip(scratch[..n].chunks(LINE)).enumerate() {
                            if self.seed || !same_line(old, new, avx2) {
                                let line = at + i * LINE;
                                append(runs, line, line + new.len());
                                old.copy_from_slice(new);
                            }
                        }
                        at += n;
                    }
                }
                offset += b - a;
            }
            true
        }
    }

    fn same_line(a: &[u8], b: &[u8], avx2: bool) -> bool {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = avx2;
        #[cfg(target_arch = "x86_64")]
        if a.len() == LINE && avx2 {
            // SAFETY: AVX2 is available and both lines are exactly LINE bytes.
            return unsafe { same_line_avx2(a.as_ptr(), b.as_ptr()) };
        }
        a == b
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn same_line_avx2(a: *const u8, b: *const u8) -> bool {
        use std::arch::x86_64::*;
        let mut diff = _mm256_setzero_si256();
        for i in (0..LINE).step_by(32) {
            // SAFETY: each 32-byte unaligned load fits in the supplied line.
            let (x, y) = unsafe { (_mm256_loadu_si256(a.add(i).cast()), _mm256_loadu_si256(b.add(i).cast())) };
            diff = _mm256_or_si256(diff, _mm256_xor_si256(x, y));
        }
        _mm256_testz_si256(diff, diff) != 0
    }

    impl Tracker {
        fn new(start: usize, end: usize, mapped: usize, layout: Layout) -> Self {
            Self {
                start,
                end,
                mapped,
                layout,
                dirty: DirtyLines::new(end - start),
                reclaimed: Mutex::new(Vec::new()),
                seed: true,
                aux_shadow: Vec::new(),
                excluded: Vec::new(),
            }
        }

        fn matches(&self, start: usize, end: usize, mapped: usize, layout: &Layout) -> bool {
            (self.start, self.end, self.mapped, &self.layout) == (start, end, mapped, layout)
        }
    }

    static STATE: RwLock<Option<Tracker>> = RwLock::new(None);
    type FallbackReasons = std::collections::BTreeMap<(&'static str, &'static str), u64>;
    static REASONS: Mutex<FallbackReasons> =
        Mutex::new(std::collections::BTreeMap::new());

    fn reason(key: &'static str) {
        reason_at("cut", key);
    }

    fn reason_at(stage: &'static str, key: &'static str) {
        *REASONS.lock().unwrap_or_else(|e| e.into_inner()).entry((stage, key)).or_default() += 1;
    }

    fn reasons() -> FallbackReasons {
        REASONS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    static UNKNOWN: AtomicBool = AtomicBool::new(false);
    static CUTS: AtomicU64 = AtomicU64::new(0);
    static FALLBACKS: AtomicU64 = AtomicU64::new(0);
    static HAS_GPU_WRITES: AtomicBool = AtomicBool::new(false);
    static GPU_SUBMIT_SEQ: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy)]
    struct SubmittedSpan {
        from: usize,
        to: usize,
        fence: crate::host::QueueFence,
        submit_seq: u64,
    }

    impl SubmittedSpan {
        fn same(&self, other: &SubmittedSpan) -> bool {
            self.submit_seq == other.submit_seq
                && self.fence.queue == other.fence.queue
                && self.fence.value == other.fence.value
        }
    }

    #[derive(Clone, Copy)]
    struct Handoff {
        from: usize,
        to: usize,
        span: SubmittedSpan,
    }

    #[derive(Clone, Copy)]
    struct Seen {
        seq: u64,
        done: [(usize, u64); 8],
        queues: usize,
    }

    impl Seen {
        fn reached(&self, fence: crate::host::QueueFence) -> bool {
            self.done[..self.queues].iter().any(|&(queue, value)| queue == fence.queue && value >= fence.value)
        }

        fn before(&self, span: &SubmittedSpan) -> bool {
            span.submit_seq <= self.seq && self.reached(span.fence)
        }

        fn note(&mut self, fence: crate::host::QueueFence) {
            if let Some(done) = self.done[..self.queues].iter_mut().find(|(queue, _)| *queue == fence.queue) {
                done.1 = done.1.max(fence.value);
            } else if self.queues < self.done.len() {
                self.done[self.queues] = (fence.queue, fence.value);
                self.queues += 1;
            }
        }
    }

    fn seen_complete(fence_complete: impl Fn(crate::host::QueueFence) -> bool) -> Option<Seen> {
        if !any_gpu_writes() {
            return None;
        }
        let writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = Seen { seq: GPU_SUBMIT_SEQ.load(Ordering::Acquire), done: [(0, 0); 8], queues: 0 };
        for span in &writes.submitted {
            if !seen.reached(span.fence) && fence_complete(span.fence) {
                seen.note(span.fence);
            }
        }
        Some(seen)
    }

    const LIST_SPANS: usize = 128;
    static LISTED_SPANS: AtomicUsize = AtomicUsize::new(0);

    pub(crate) struct ListWrites {
        spans: Box<[(AtomicUsize, AtomicUsize); LIST_SPANS]>,
        len: AtomicUsize,
        ended: AtomicBool,
    }

    impl ListWrites {
        #[inline]
        pub(crate) fn declare(&self, from: usize, to: usize) -> bool {
            let len = self.len.load(Ordering::Relaxed);
            let held = |(a, b): &(AtomicUsize, AtomicUsize)| {
                a.load(Ordering::Relaxed) <= from && to <= b.load(Ordering::Relaxed)
            };
            if from >= to || self.spans[..len].iter().rev().any(held) {
                return true;
            }
            let Some((a, b)) = self.spans.get(len).filter(|_| !self.ended.load(Ordering::Acquire)) else { return false };
            LISTED_SPANS.fetch_add(1, Ordering::AcqRel);
            a.store(from, Ordering::Relaxed);
            b.store(to, Ordering::Relaxed);
            self.len.store(len + 1, Ordering::Release);
            true
        }

        fn listed(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
            self.spans[..self.len.load(Ordering::Acquire)]
                .iter()
                .map(|(a, b)| (a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)))
        }
    }

    pub(crate) struct ListedWrites(std::sync::Arc<ListWrites>);

    impl ListedWrites {
        pub(crate) fn submitted(self, fence: crate::host::QueueFence) {
            let mut writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            for (from, to) in self.0.listed() {
                writes.submit(from, to, fence);
            }
            self.end(&mut writes);
        }

        fn end(&self, writes: &mut GpuWrites) {
            if self.0.ended.swap(true, Ordering::AcqRel) {
                return;
            }
            writes.listed.retain(|listed| !std::sync::Arc::ptr_eq(listed, &self.0));
            LISTED_SPANS.fetch_sub(self.0.len.load(Ordering::Acquire), Ordering::AcqRel);
        }
    }

    impl Drop for ListedWrites {
        fn drop(&mut self) {
            self.end(&mut GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    pub(crate) fn list_writes() -> (std::sync::Arc<ListWrites>, ListedWrites) {
        let writes = std::sync::Arc::new(ListWrites {
            spans: Box::new([const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; LIST_SPANS]),
            len: AtomicUsize::new(0),
            ended: AtomicBool::new(false),
        });
        GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner()).listed.push(std::sync::Arc::clone(&writes));
        (std::sync::Arc::clone(&writes), ListedWrites(writes))
    }

    struct GpuWrites {
        next: u64,
        pending: std::collections::BTreeMap<u64, (usize, usize)>,
        listed: Vec<std::sync::Arc<ListWrites>>,
        submitted: Vec<SubmittedSpan>,
        backing: (usize, usize, usize),
    }

    static GPU_WRITES: Mutex<GpuWrites> = Mutex::new(GpuWrites {
        next: 0,
        pending: std::collections::BTreeMap::new(),
        listed: Vec::new(),
        submitted: Vec::new(),
        backing: (0, 0, 0),
    });

    impl GpuWrites {
        fn pending_spans(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
            self.pending.values().copied().chain(self.listed.iter().flat_map(|listed| listed.listed()))
        }

        fn submit(&mut self, from: usize, to: usize, fence: crate::host::QueueFence) {
            let submit_seq = GPU_SUBMIT_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
            // Keep exact per-span fence precision; only subsume older entries
            // on the same queue completely covered by this newer fence.
            self.submitted.retain(|s| {
                !(s.fence.queue == fence.queue
                    && s.fence.value <= fence.value
                    && s.from >= from
                    && s.to <= to)
            });
            self.submitted.push(SubmittedSpan { from, to, fence, submit_seq });
            HAS_GPU_WRITES.store(true, Ordering::Release);
        }
    }

    #[inline]
    fn any_gpu_writes() -> bool {
        HAS_GPU_WRITES.load(Ordering::Acquire) || LISTED_SPANS.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub(super) fn has_gpu_writes() -> bool {
        tracks_gpu_writes() && any_gpu_writes()
    }

    pub(crate) fn overlaps_gpu_write(from: usize, to: usize) -> bool {
        if from >= to || !has_gpu_writes() {
            return false;
        }
        let gpu = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        gpu.submitted.iter().any(|s| s.from < to && from < s.to)
            || gpu.pending_spans().any(|(a, b)| a < to && from < b)
    }

    pub(super) fn declared_gpu_spans() -> Vec<(usize, usize)> {
        let gpu = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        declared_in(&gpu)
    }

    pub(super) fn combined_exclusions(from: usize, to: usize, own: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let declared = declared_gpu_spans();
        exclusions(from, to, own, &declared)
    }

    fn declared_in(gpu: &GpuWrites) -> Vec<(usize, usize)> {
        gpu.submitted.iter().map(|s| (s.from, s.to)).chain(gpu.pending_spans()).collect()
    }

    fn retire_gpu_writes(
        gpu: &mut GpuWrites,
        backing: (usize, usize, usize),
        handoffs: &[Handoff],
        fence_complete: impl Fn(crate::host::QueueFence) -> bool,
    ) {
        if gpu.backing != backing {
            if gpu.backing != (0, 0, 0) {
                gpu.submitted.clear();
                HAS_GPU_WRITES.store(!gpu.pending.is_empty(), Ordering::Release);
            }
            gpu.backing = backing;
        }
        if !handoffs.is_empty() && !gpu.submitted.is_empty() {
            let pending_spans: Vec<(usize, usize)> = gpu.pending_spans().collect();
            let pending_merged = exclusions(0, usize::MAX, &[], &pending_spans);
            let mut next_submitted = Vec::with_capacity(gpu.submitted.len());
            for span in gpu.submitted.drain(..) {
                let mut pieces = vec![(span.from, span.to)];
                if fence_complete(span.fence) {
                    for handoff in handoffs {
                        if !handoff.span.same(&span) || handoff.to <= span.from || handoff.from >= span.to {
                            continue;
                        }
                        for (a, b) in outside(handoff.from, handoff.to, &pending_merged) {
                            let mut updated = Vec::with_capacity(pieces.len() + 1);
                            for (pf, pt) in pieces {
                                if b <= pf || a >= pt {
                                    updated.push((pf, pt));
                                } else {
                                    if pf < a {
                                        updated.push((pf, a));
                                    }
                                    if b < pt {
                                        updated.push((b, pt));
                                    }
                                }
                            }
                            pieces = updated;
                            if pieces.is_empty() {
                                break;
                            }
                        }
                        if pieces.is_empty() {
                            break;
                        }
                    }
                }
                for (pf, pt) in pieces {
                    next_submitted.push(SubmittedSpan { from: pf, to: pt, ..span });
                }
            }
            gpu.submitted = next_submitted;
            HAS_GPU_WRITES.store(!gpu.pending.is_empty() || !gpu.submitted.is_empty(), Ordering::Release);
        }
    }

    pub(crate) struct GpuWrite(u64);

    impl GpuWrite {
        pub(crate) fn submitted(self, fence: crate::host::QueueFence) {
            let mut writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((from, to)) = writes.pending.remove(&self.0) {
                writes.submit(from, to, fence);
            } else {
                HAS_GPU_WRITES.store(
                    !writes.pending.is_empty() || !writes.submitted.is_empty(),
                    Ordering::Release,
                );
            }
        }
    }

    impl Drop for GpuWrite {
        fn drop(&mut self) {
            let mut writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            if writes.pending.remove(&self.0).is_some() {
                HAS_GPU_WRITES.store(
                    !writes.pending.is_empty() || !writes.submitted.is_empty(),
                    Ordering::Release,
                );
            }
        }
    }

    thread_local! {
        static PRODUCING: Cell<bool> = const { Cell::new(false) };
        static SEEN: Cell<Option<Seen>> = const { Cell::new(None) };
    }

    struct ProducerExit<'a>(&'a Cell<bool>);

    impl Drop for ProducerExit<'_> {
        fn drop(&mut self) {
            SEEN.with(|seen| seen.set(None));
            self.0.set(false);
        }
    }

    pub fn unknown(stage: &'static str, key: &'static str) {
        reason_at(stage, key);
        UNKNOWN.store(true, Ordering::Relaxed);
    }

    /// Enclose the title producer itself, including the original call.
    pub fn producing<R>(produce: impl FnOnce(Option<&Tracker>) -> R) -> R {
        producing_with(crate::host::QueueFence::is_complete, produce)
    }

    fn producing_with<R>(
        fence_complete: impl Fn(crate::host::QueueFence) -> bool,
        produce: impl FnOnce(Option<&Tracker>) -> R,
    ) -> R {
        if mode() == Mode::Off {
            return produce(None);
        }
        PRODUCING.with(|active| {
            if active.replace(true) {
                // A nested original is covered by its outer producer's lease.
                unknown("producer", "nested_producer");
                return produce(None);
            }
            let _exit = ProducerExit(active);
            let tracker = STATE.read().unwrap_or_else(|e| e.into_inner());
            if tracker.is_some() {
                SEEN.with(|seen| seen.set(seen_complete(fence_complete)));
            }
            produce(tracker.as_ref())
        })
    }

    #[inline]
    pub(crate) fn tracks_gpu_writes() -> bool {
        mode().enforces_gpu_writes()
    }

    #[inline]
    pub(crate) fn records_gpu_writes() -> bool {
        mode().records_gpu_writes()
    }

    // Until the command list signals, its pending range excludes any p3
    // replacement (even before the first cut or across extent resizes).
    // An abandoned list drops the token and its exclusion. Submitted ranges
    // keep their queue fence and retire only on a verified CPU handoff after
    // GPU completion.
    pub(crate) fn gpu_write(from: usize, to: usize) -> Option<GpuWrite> {
        if !records_gpu_writes() || from >= to {
            return None;
        }
        let mut writes = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        writes.next = writes.next.checked_add(1).expect("p3 GPU-write sequence exhausted");
        let key = writes.next;
        writes.pending.insert(key, (from, to));
        HAS_GPU_WRITES.store(true, Ordering::Release);
        Some(GpuWrite(key))
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn hold_for_test() -> impl Sized {
        GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) struct TestScope {
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    #[cfg(test)]
    impl TestScope {
        pub(crate) fn enter(mode: Mode) -> Self {
            static LOCK: Mutex<()> = Mutex::new(());
            let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_for_test();
            TEST_MODE.store(
                match mode {
                    Mode::Off => 1,
                    Mode::WholeAux => 2,
                    Mode::DiffAux => 3,
                    Mode::Audit => 4,
                },
                Ordering::Release,
            );
            Self { _lock: lock }
        }

        pub(crate) fn tracked_spans(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
            exclusions(from, to, &[], &declared_gpu_spans())
        }
    }

    #[cfg(test)]
    impl Drop for TestScope {
        fn drop(&mut self) {
            reset_for_test();
            TEST_MODE.store(0, Ordering::Release);
        }
    }

    #[cfg(test)]
    fn reset_for_test() {
        *STATE.write().unwrap_or_else(|e| e.into_inner()) = None;
        UNKNOWN.store(false, Ordering::Relaxed);
        REASONS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *AUDIT.lock().unwrap_or_else(|e| e.into_inner()) = Audit::default();
        SEEN.with(|seen| seen.set(None));
        let mut gpu = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        gpu.pending.clear();
        for listed in std::mem::take(&mut gpu.listed) {
            if !listed.ended.swap(true, Ordering::AcqRel) {
                LISTED_SPANS.fetch_sub(listed.len.load(Ordering::Acquire), Ordering::AcqRel);
            }
        }
        gpu.submitted.clear();
        gpu.backing = (0, 0, 0);
        HAS_GPU_WRITES.store(false, Ordering::Release);
    }

    pub(super) fn exclusions(from: usize, to: usize, own: &[(usize, usize)], gpu: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut spans: Vec<_> = own.iter().chain(gpu).filter_map(|&(a, b)| {
            let (a, b) = (a.max(from), b.min(to));
            (a < b).then_some((a, b))
        }).collect();
        spans.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for (a, b) in spans {
            if let Some(last) = joined.last_mut()
                && a <= last.1
            {
                last.1 = last.1.max(b);
            } else {
                joined.push((a, b));
            }
        }
        joined
    }

    const POOL_COUNT: usize = 24;
    const AUX_COUNT: usize = 4;
    const PADDING: usize = POOL_COUNT + AUX_COUNT;

    #[derive(Clone, Copy, Default)]
    struct Changes {
        actual: u64,
        missed: u64,
    }

    #[derive(Default)]
    struct Audit {
        extent: Option<(usize, usize, usize)>,
        shadow: Vec<u8>,
        cuts: u64,
        compared: u64,
        fallbacks: u64,
        totals: [Changes; PADDING + 1],
        would_drop: u64,
        gpu_declared: (u64, u64),
    }

    static AUDIT: Mutex<Audit> = Mutex::new(Audit {
        extent: None,
        shadow: Vec::new(),
        cuts: 0,
        compared: 0,
        fallbacks: 0,
        totals: [Changes { actual: 0, missed: 0 }; PADDING + 1],
        would_drop: 0,
        gpu_declared: (0, 0),
    });

    fn span_bytes(spans: &[(usize, usize)]) -> u64 {
        spans.iter().map(|&(a, b)| (b - a) as u64).sum()
    }

    fn audit_regions(start: usize, end: usize, layout: &Layout) -> Vec<(usize, usize, usize)> {
        let mut regions: Vec<_> = layout.pools.iter().enumerate()
            .filter(|(_, pool)| pool.slots != 0)
            .map(|(kind, pool)| (pool.start, pool.start + pool.stride * pool.slots, kind))
            .chain(layout.aux.into_iter().enumerate().map(|(i, (a, b))| (a, b, POOL_COUNT + i)))
            .collect();
        regions.sort_unstable();
        let covered: Vec<_> = regions.iter().map(|&(a, b, _)| (a, b)).collect();
        regions.extend(outside(start, end, &covered).map(|(a, b)| (a, b, PADDING)));
        regions.sort_unstable();
        regions
    }

    fn byte_changes(old: &[u8], new: &[u8]) -> u64 {
        old.chunks(LINE).zip(new.chunks(LINE)).map(|(a, b)| {
            if a == b { 0 } else { a.iter().zip(b).filter(|(x, y)| x != y).count() as u64 }
        }).sum()
    }

    impl Audit {
        fn scan(
            &mut self,
            (start, end, mapped): (usize, usize, usize),
            regions: &[(usize, usize, usize)],
            excluded: &[(usize, usize)],
            gpu: &[(usize, usize)],
            covered: &[(usize, usize)],
        ) -> bool {
            let seeded = self.extent == Some((start, end, mapped));
            self.extent = None;
            self.shadow.resize(end - start, 0);
            let mut scratch = [0; SCRATCH];
            let mut changes = [Changes::default(); PADDING + 1];
            let mut would_drop = 0;
            for (chunk, old) in self.shadow.chunks_mut(SCRATCH).enumerate() {
                let from = start + chunk * SCRATCH;
                let to = from + old.len();
                let new = &mut scratch[..old.len()];
                if !read_checked(from, new) {
                    return false;
                }
                if seeded && old != new {
                    let first = regions.partition_point(|&(_, b, _)| b <= from);
                    for &(a, b, kind) in regions[first..].iter().take_while(|&&(a, _, _)| a < to) {
                        let (a, b) = (a.max(from), b.min(to));
                        let delta = |a, b| byte_changes(&old[a - from..b - from], &new[a - from..b - from]);
                        let first_excluded = excluded.partition_point(|&(_, end)| end <= a);
                        for (a, b) in outside(a, b, &excluded[first_excluded..]) {
                            let actual = delta(a, b);
                            if actual != 0 {
                                let first = covered.partition_point(|&(_, end)| end <= a);
                                changes[kind].actual += actual;
                                changes[kind].missed += outside(a, b, &covered[first..])
                                    .map(|(a, b)| delta(a, b)).sum::<u64>();
                                let first = gpu.partition_point(|&(_, end)| end <= a);
                                would_drop += gpu[first..].iter().take_while(|&&(from, _)| from < b)
                                    .map(|&(from, to)| delta(from.max(a), to.min(b))).sum::<u64>();
                            }
                        }
                    }
                }
                old.copy_from_slice(new);
            }
            self.extent = Some((start, end, mapped));
            if seeded && !regions.is_empty() {
                self.compared += 1;
                self.would_drop += would_drop;
                for (total, delta) in self.totals.iter_mut().zip(changes) {
                    total.actual += delta.actual;
                    total.missed += delta.missed;
                }
            }
            true
        }

        fn report(&self) {
            let actual_dirty_kb = self.totals.map(|n| n.actual as f64 / 1024.0);
            let missed_kb = self.totals.map(|n| n.missed as f64 / 1024.0);
            tracing::info!(
                cuts = self.cuts,
                compared = self.compared,
                would_fallback = self.fallbacks,
                pool_actual_dirty_kb = ?&actual_dirty_kb[..POOL_COUNT],
                pool_missed_kb = ?&missed_kb[..POOL_COUNT],
                aux_actual_dirty_kb = ?&actual_dirty_kb[POOL_COUNT..PADDING],
                aux_missed_kb = ?&missed_kb[POOL_COUNT..PADDING],
                padding_actual_dirty_kb = actual_dirty_kb[PADDING],
                padding_missed_kb = missed_kb[PADDING],
                gpu_declared_kb = (self.gpu_declared.0 + self.gpu_declared.1) as f64 / 1024.0,
                gpu_declared_in_extent_kb = self.gpu_declared.0 as f64 / 1024.0,
                gpu_declared_out_of_extent_kb = self.gpu_declared.1 as f64 / 1024.0,
                cpu_write_would_drop_kb = self.would_drop as f64 / 1024.0,
                fallback_reasons = ?reasons(),
                "p3_audit"
            );
        }
    }

    pub fn report_audit_on_exit() {
        let audit = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
        if audit.cuts != 0 {
            audit.report();
        }
    }

    /// Observe the title bytes and the old sparse candidate at the cut.
    /// The caller still uses the ordinary full writeback, even if a probe fails.
    pub fn audit(address: usize, len: usize, read_layout: impl FnOnce() -> Result<Layout, &'static str>) {
        let heap = (
            RANGE[0].load(Ordering::Acquire) as usize,
            RANGE[1].load(Ordering::Acquire) as usize,
            MAPPED_BASE.load(Ordering::Acquire),
        );
        audit_with(address, len, heap, read_layout, crate::host::QueueFence::is_complete);
    }

    fn audit_with(
        address: usize,
        len: usize,
        (start, stop, mapped): (usize, usize, usize),
        read_layout: impl FnOnce() -> Result<Layout, &'static str>,
        fence_complete: impl Fn(crate::host::QueueFence) -> bool,
    ) {
        if PRODUCING.with(Cell::get) {
            unknown("cut", "nested_cut");
            return;
        }
        let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
        let mut audit = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
        audit.cuts += 1;
        let Some(end) = address.checked_add(len).filter(|&end| len != 0 && start <= address && end <= stop) else {
            reason("audit_extent");
            audit.extent = None;
            *state = None;
            audit.fallbacks += 1;
            if audit.cuts == 1 || audit.cuts.is_multiple_of(300) {
                audit.report();
            }
            return;
        };
        let layout = read_layout().inspect_err(|&key| reason_at("layout", key));
        let handoffs = state
            .as_ref()
            .map(|s| {
                let mut r = s.reclaimed.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *r)
            })
            .unwrap_or_default();
        let declared = {
            let mut gpu = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            retire_gpu_writes(&mut gpu, (start, stop, mapped), &handoffs, fence_complete);
            declared_in(&gpu)
        };
        let mut full = UNKNOWN.swap(false, Ordering::Relaxed);
        let (excluded, own) =
            with_cards_own_here(|own| (exclusions(address, end, own, &declared), exclusions(address, end, own, &[])));
        let gpu = exclusions(address, end, &[], &declared);
        let in_extent = span_bytes(&gpu);
        audit.gpu_declared = (in_extent, span_bytes(&exclusions(0, usize::MAX, &[], &declared)) - in_extent);
        let (mut regions, mut covered) = (Vec::new(), Vec::new());
        if let Ok(layout) = layout {
            if state.as_ref().is_none_or(|s| !s.matches(address, end, mapped, &layout)) {
                reason("layout_seed");
                *state = Some(Tracker::new(address, end, mapped, layout));
            }
            let s = state.as_mut().expect("audit tracker has a layout");
            if s.excluded != excluded {
                reason("exclusions_changed");
                s.seed = true;
            }
            full |= s.seed;
            let mut marked = Vec::new();
            s.dirty.take(address, end, &mut marked);
            let no_pool = exclusions(address, end, &excluded, &s.layout.aux);
            marked = marked.into_iter().flat_map(|(a, b)| outside(a, b, &no_pool)).collect();
            let mut aux = Vec::new();
            if !s.aux_runs(Mode::Audit, &excluded, &mut aux) {
                reason("aux_read");
                aux.clear();
                s.seed = true;
                full = true;
            } else {
                s.seed = false;
            }
            s.excluded = excluded;
            regions = audit_regions(address, end, &s.layout);
            covered = exclusions(address, end, &exclusions(address, end, &marked, &aux), &gpu);
        } else {
            *state = None;
            full = true;
        }

        let already_missed = audit.totals.iter().any(|n| n.missed != 0);
        if !audit.scan((address, end, mapped), &regions, &own, &gpu, &covered) {
            reason("audit_shadow_read");
            full = true;
        }
        audit.fallbacks += u64::from(full);
        if audit.cuts == 1 || audit.cuts.is_multiple_of(300)
            || (!already_missed && audit.totals.iter().any(|n| n.missed != 0))
        {
            audit.report();
        }
    }

    /// Read layout after the title's update barrier. The cut lease also
    /// excludes observed record rebuilds throughout the scan and copy.
    pub fn writeback(address: usize, len: usize, read_layout: impl FnOnce() -> Result<Layout, &'static str>) -> WritebackPath {
        let heap = (
            RANGE[0].load(Ordering::Acquire) as usize,
            RANGE[1].load(Ordering::Acquire) as usize,
            MAPPED_BASE.load(Ordering::Acquire),
        );
        if PRODUCING.with(Cell::get) {
            // A nested title cut cannot close the producer that called it.
            unknown("cut", "nested_cut");
            written_clear_of_gpu(address, len, heap);
            return classify_writeback(address, len).1;
        }
        if check_on() {
            reason("checked_copy");
            let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
            if let Some(tracker) = state.as_mut() {
                tracker.seed = true;
            }
            drop(state);
            written_clear_of_gpu(address, len, heap);
            return classify_writeback(address, len).1;
        }
        writeback_with(address, len, heap, read_layout, crate::host::QueueFence::is_complete)
    }

    fn written_clear_of_gpu(address: usize, len: usize, (start, stop, mapped): (usize, usize, usize)) {
        let end = address.saturating_add(len);
        if len == 0 || (stop != 0 && (address >= stop || end <= start)) {
            return;
        }
        if stop != 0 && mapped != 0 && !check_on() {
            let (from, to) = (address.max(start), end.min(stop));
            let mut batch = DirectWriteBatch::default();
            with_cards_own_here(|own| {
                if has_gpu_writes() {
                    let skip = combined_exclusions(from, to, own);
                    write_rebar_range((start, stop, mapped), from, to, Event::WriteBack, &skip, &mut batch);
                } else {
                    write_rebar_range((start, stop, mapped), from, to, Event::WriteBack, own, &mut batch);
                }
            });
            return;
        }
        written_fallback(address, len, end, Event::WriteBack, keep::make);
    }

    fn writeback_with(
        address: usize,
        len: usize,
        (start, stop, mapped): (usize, usize, usize),
        read_layout: impl FnOnce() -> Result<Layout, &'static str>,
        fence_complete: impl Fn(crate::host::QueueFence) -> bool,
    ) -> WritebackPath {
        let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
        let Some(end) = address.checked_add(len) else {
            reason("cut_extent_overflow");
            return WritebackPath::Fallback;
        };
        if address < start || end > stop || mapped == 0 || len == 0 {
            reason("cut_extent_or_mapping");
            if let Some(tracker) = state.as_mut() {
                tracker.seed = true;
            }
            drop(state);
            written_clear_of_gpu(address, len, (start, stop, mapped));
            return classify_writeback(address, len).1;
        }
        let layout = read_layout().inspect_err(|&key| reason_at("layout", key));
        let changed = match &layout {
            Ok(layout) => state.as_ref().is_none_or(|s| !s.matches(address, end, mapped, layout)),
            Err(_) => state.is_some(),
        };
        let handoffs = state
            .as_ref()
            .map(|s| {
                let mut r = s.reclaimed.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *r)
            })
            .unwrap_or_default();
        let mut gpu = GPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        retire_gpu_writes(&mut gpu, (start, stop, mapped), &handoffs, fence_complete);
        if changed {
            if layout.is_ok() {
                reason("layout_seed");
            }
            *state = layout.ok().map(|layout| Tracker::new(address, end, mapped, layout));
        }

        if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
            flush_all_coalesce();
        }
        let mut batch = DirectWriteBatch::default();
        batch.begin();
        let began = std::time::Instant::now();
        let mode = mode();
        let declared = declared_in(&gpu);
        let excluded = with_cards_own_here(|own| exclusions(address, end, own, &declared));
        let mut full = UNKNOWN.swap(false, Ordering::Relaxed);
        let mut aux_runs = Vec::new();
        let mut aux_ok = false;
        if let Some(s) = state.as_mut() {
            if s.excluded != excluded {
                reason("exclusions_changed");
                s.seed = true;
            }
            full |= s.seed;
            aux_ok = s.aux_runs(mode, &excluded, &mut aux_runs);
            if !aux_ok {
                reason("aux_read");
                full = true;
            }
            s.excluded = excluded.clone();
        } else {
            full = true;
        }

        let mut pool_bytes = 0;
        let mut aux_bytes = 0;
        let mut runs = 0;
        let mut fault = false;
        let mut copy = |src, a, b| {
            let dst = (mapped + (a - start)) as *mut u8;
            let n = b - a;
            if !copy_in_place_stream(src, dst, n) {
                // The protected copy may fault after issuing NT stores.
                fence_writes();
                count(FAULTED, 1);
                read_or_zero(a, dst, n);
                fault = true;
            }
            record(2 * Event::WriteBack as usize, n);
        };
        if !full {
            let tracker = state.as_ref().expect("a sparse cut has a layout");
            let no_pool = exclusions(address, end, &excluded, &tracker.layout.aux);
            // 0x5244e6d can overwrite the free-list link in any of the
            // 24 pools outside record_rebuilt. Copy all non-aux bytes.
            for (a, b) in outside(address, end, &no_pool) {
                copy(a, a, b);
                pool_bytes += b - a;
                runs += 1;
            }
            for (a, b) in aux_runs {
                let src = if mode == Mode::DiffAux { tracker.aux_source(a) } else { a };
                copy(src, a, b);
                aux_bytes += b - a;
                runs += 1;
            }
        } else {
            let aux = state.as_ref().map(|s| s.layout.aux).unwrap_or_default();
            let seed_from_snapshot = mode == Mode::DiffAux && aux_ok;
            let omit = if seed_from_snapshot {
                exclusions(address, end, &excluded, &aux)
            } else {
                excluded.clone()
            };
            for (a, b) in outside(address, end, &omit) {
                copy(a, a, b);
                pool_bytes += b - a;
                runs += 1;
            }
            for (a, b) in aux.into_iter().flat_map(|(a, b)| outside(a, b, &excluded)) {
                if seed_from_snapshot {
                    let src = state.as_ref().expect("an aux snapshot has a layout").aux_source(a);
                    copy(src, a, b);
                    runs += 1;
                } else {
                    pool_bytes -= b - a;
                }
                aux_bytes += b - a;
            }
        }
        batch.finish();
        if fault {
            reason("rebar_copy_fault");
        }
        if let Some(s) = state.as_mut() {
            s.seed = fault || !aux_ok;
        }
        let cuts = CUTS.fetch_add(1, Ordering::Relaxed) + 1;
        let fallbacks = FALLBACKS.fetch_add(u64::from(full || fault), Ordering::Relaxed) + u64::from(full || fault);
        if cuts == 1 || cuts.is_multiple_of(300) || fault {
            tracing::info!(
                pool_dirty_kb = pool_bytes as f64 / 1024.0,
                aux_dirty_kb = aux_bytes as f64 / 1024.0,
                runs, fallbacks, fallback_reasons = ?reasons(), inline_us = began.elapsed().as_micros() as u64,
                "p3_dirty"
            );
        }
        WritebackPath::FastRebar
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn writeback_p3_dirty_lines_merge_and_reuse_across_cuts() {
            let start = 0x10080;
            let len = LINE * 65 + 17;
            let map = DirtyLines::new(len);
            map.mark(LINE * 63 + 1, LINE * 65 + 17);
            map.mark(LINE * 64 + 8, LINE * 65 + 4);
            let mut runs = Vec::new();
            map.take(start, start + len, &mut runs);
            assert_eq!(runs, [(start + LINE * 63, start + len)]);
            runs.clear();
            map.take(start, start + len, &mut runs);
            assert!(runs.is_empty());
            map.mark(8, 16);
            map.take(start, start + len, &mut runs);
            assert_eq!(runs, [(start, start + LINE)]);
        }

        #[test]
        fn writeback_p3_aux_diff_and_recycled_slot_preserve_cpu_owned_parity() {
            let _scope = TestScope::enter(Mode::Audit);
            let mut title = vec![0x5au8; LINE * 12];
            let start = title.as_ptr() as usize;
            let mut tracker = Tracker {
                start,
                end: start + title.len(),
                mapped: 0,
                layout: Layout {
                    pools: [Pool::default(); 24],
                    aux: [(start + LINE * 3, start + LINE * 5), (start + LINE * 6, start + LINE * 7),
                          (start + LINE * 9, start + LINE * 10), (start + LINE * 11, start + LINE * 12)],
                },
                dirty: DirtyLines::new(title.len()),
                reclaimed: Mutex::new(Vec::new()),
                seed: true,
                aux_shadow: Vec::new(),
                excluded: Vec::new(),
            };
            let geometry = Pool { descriptor: 1, start, stride: 96, slots: 8 };
            tracker.layout.pools[0] = geometry;
            let exclusion = [(start + LINE * 3 + 41, start + LINE * 3 + 57)];
            let mut runs = Vec::new();
            assert!(tracker.aux_runs(Mode::DiffAux, &exclusion, &mut runs));
            assert_eq!(tracker.aux_shadow.len(), LINE * 5);
            assert_eq!(runs.iter().map(|&(a, b)| b - a).sum::<usize>(), LINE * 5 - 16);
            tracker.seed = false;
            runs.clear();
            assert!(tracker.aux_runs(Mode::DiffAux, &exclusion, &mut runs));
            assert!(runs.is_empty());

            // Reclaim slot 2, reuse the very same index, and publish its new
            // payload while the adjacent released slot stays CPU free-list data.
            title[192..288].fill(0x21);
            assert!(tracker.mark(0, geometry, 2));
            assert!(!tracker.mark(0, geometry, 8));
            tracker.dirty.take(start, tracker.end, &mut runs);
            assert_eq!(runs, [(start, start + LINE * 2)]);
            runs.clear();

            title[LINE * 3 + 45] = 0x33;
            title[LINE * 6 + 11] = 0x63;
            assert!(tracker.aux_runs(Mode::DiffAux, &exclusion, &mut runs));
            assert_eq!(runs, [(start + LINE * 6, start + LINE * 7)]);
            let snapshot = tracker.aux_source(runs[0].0);
            // SAFETY: This range points into the current aux snapshot.
            assert_eq!(unsafe { ((snapshot + 11) as *const u8).read() }, 0x63);
        }

        fn test_layout(start: usize, len: usize) -> Layout {
            let mut pools = [Pool::default(); 24];
            pools[0] = Pool { descriptor: 1, start, stride: 96, slots: 8 };
            let aux = [
                (start + LINE * 4, start + LINE * 5),
                (start + LINE * 5, start + LINE * 6),
                (start + LINE * 6, start + LINE * 7),
                (start + LINE * 7, start + len.min(LINE * 8)),
            ];
            Layout { pools, aux }
        }

        #[test]
        fn p3_sparse_modes_publish_untracked_pool_and_padding_changes() {
            for mode in [Mode::WholeAux, Mode::DiffAux] {
                let _scope = TestScope::enter(mode);
                let mut title = vec![0x11u8; LINE * 8];
                let mut card = vec![0xAAu8; title.len()];
                let start = title.as_ptr() as usize;
                let len = title.len();
                let heap = (start, start + len, card.as_mut_ptr() as usize);
                let layout = test_layout(start, len);
                assert_eq!(writeback_with(start, len, heap, || Ok(layout.clone()), |_| false), WritebackPath::FastRebar);
                assert_eq!(card, title);

                // Deferred free writes the link without a rebuild hook. Also
                // cover the padding between the last slot and the first aux arena.
                title[96..100].copy_from_slice(&[0x23, 0x45, 0x01, 0x00]);
                title[LINE * 3 + 23] = 0x59;
                for (i, (a, _)) in layout.aux.into_iter().enumerate() {
                    title[a - start + 7] = 0x40 + i as u8;
                }
                assert_eq!(writeback_with(start, len, heap, || Ok(layout), |_| false), WritebackPath::FastRebar);
                assert_eq!(card, title);
            }
        }

        #[test]
        fn p3_audit_attributes_exact_missed_bytes_and_uses_untrimmed_full_batch() {
            const CHILD: &str = "LARP_TEST_P3_AUDIT_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let name = concat!(module_path!(), "::p3_audit_attributes_exact_missed_bytes_and_uses_untrimmed_full_batch")
                    .split_once("::").unwrap().1;
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, "1")
                    .env("LARP_HEAP_CHECK", "0")
                    .env("LARP_P3_DIRTY_WRITEBACK", "audit")
                    .output().unwrap();
                assert!(
                    result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr),
                );
                return;
            }
            assert_eq!(mode(), Mode::Audit);
            assert!(!mode().is_sparse());
            assert!(records_gpu_writes() && !tracks_gpu_writes());
            hooked();

            let mut title = vec![0x11u8; LINE * 8];
            let mut card = vec![0xAAu8; title.len()];
            let start = title.as_ptr() as usize;
            let len = title.len();
            RANGE[0].store(start as u64, Ordering::Release);
            RANGE[1].store((start + len) as u64, Ordering::Release);
            MAPPED_BASE.store(card.as_mut_ptr() as usize, Ordering::Release);
            cards_own(&[]);

            let mut layout = test_layout(start, len);
            layout.pools[17] = Pool { descriptor: 2, start: start + LINE * 3, stride: 172, slots: 1 };
            let ranges = [(0, 0), (0, 0), (0, 0), (start, len)];
            let cut = || {
                audit(start, len, || Ok(layout.clone()));
                assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            };
            cut();
            assert_eq!(card, title);

            title[10] = 0x77;
            producing(|tracker| assert!(tracker.unwrap().mark(0, layout.pools[0], 0)));
            title[LINE * 3 + 20..LINE * 3 + 23].copy_from_slice(&[0x23, 0x45, 0x67]);
            title[LINE * 3 + 180] = 0x89;
            for (i, (a, _)) in layout.aux.into_iter().enumerate() {
                title[a - start + 7] = 0x40 + i as u8;
            }
            card.fill(0xAA);
            cut();
            assert_eq!(card, title, "audit must copy unchanged and missed bytes too");

            let audit = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(audit.compared, 1);
            assert_eq!(audit.fallbacks, 1);
            let pair = |i: usize| (audit.totals[i].actual, audit.totals[i].missed);
            assert_eq!(pair(0), (1, 0));
            assert_eq!(pair(17), (3, 3));
            assert_eq!(pair(PADDING), (1, 1));
            for i in POOL_COUNT..PADDING {
                assert_eq!(pair(i), (1, 0));
            }
        }

        #[test]
        fn p3_audit_records_gpu_spans_without_clipping_and_retires_after_verified_handoff() {
            const CHILD: &str = "LARP_TEST_P3_AUDIT_GPU_OWNERSHIP_CHILD";
            if std::env::var_os(CHILD).is_none() {
                // Verify bare-env default Mode::Off keeps GPU tracking completely disabled.
                {
                    let _off = TestScope::enter(Mode::Off);
                    assert!(!mode().is_sparse());
                    assert!(!tracks_gpu_writes() && !records_gpu_writes());
                    assert!(gpu_write(0x1000, 0x2000).is_none());
                    assert!(!has_gpu_writes());
                }
                let name = concat!(module_path!(), "::p3_audit_records_gpu_spans_without_clipping_and_retires_after_verified_handoff")
                    .split_once("::").unwrap().1;
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, "1")
                    .env("LARP_HEAP_CHECK", "0")
                    .env("LARP_P3_DIRTY_WRITEBACK", "audit")
                    .output().unwrap();
                let log = String::from_utf8_lossy(&result.stdout);
                println!("{log}");
                assert!(
                    result.status.success() && log.contains("1 passed"),
                    "{log}{}", String::from_utf8_lossy(&result.stderr),
                );
                return;
            }
            assert_eq!(mode(), Mode::Audit);
            assert!(!mode().is_sparse());
            assert!(records_gpu_writes() && !tracks_gpu_writes());
            hooked();

            let mut title = vec![0x11u8; LINE * 8];
            let mut card = vec![0x00u8; title.len()];
            let start = title.as_ptr() as usize;
            let len = title.len();
            let heap = (start, start + len, card.as_mut_ptr() as usize);
            RANGE[0].store(start as u64, Ordering::Release);
            RANGE[1].store((start + len) as u64, Ordering::Release);
            MAPPED_BASE.store(card.as_mut_ptr() as usize, Ordering::Release);
            cards_own(&[]);
            with_cards_own_here(|own| assert!(own.is_empty()));

            let mut layout = test_layout(start, len);
            layout.pools[17] = Pool { descriptor: 2, start: start + LINE * 3, stride: 172, slots: 1 };
            let geom = layout.pools[0];
            let (slot2_off, slot2_end) = (geom.stride * 2, geom.stride * 3);
            let (slot4_off, slot4_end) = (geom.stride * 4, geom.stride * 5);
            let ranges = [(0, 0), (0, 0), (0, 0), (start, len)];

            // Cut 1: seed initial CPU bytes to card via untrimmed full batch.
            audit_with(start, len, heap, || Ok(layout.clone()), |_| false);
            assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            assert_eq!(card, title);

            // Track submitted + pending GPU writes outside empty cards_own.
            let submitted = gpu_write(start + slot2_off, start + slot2_end).expect("submitted GPU write");
            submitted.submitted(crate::host::QueueFence { queue: 0, value: 10 });
            card[slot2_off..slot2_end].fill(0xAA);
            let pending = gpu_write(start + slot4_off, start + slot4_end).expect("pending GPU write");
            card[slot4_off..slot4_end].fill(0xBB);

            title[slot2_off..slot2_end].fill(0x22);
            title[slot4_off..slot4_end].fill(0x24);
            title[slot2_off - 1] = 0x51;
            title[slot2_end] = 0x53;
            title[slot4_off - 1] = 0x54;
            title[slot4_end] = 0x55;
            title[LINE * 3 + 20..LINE * 3 + 22].copy_from_slice(&[0x61, 0x62]);
            producing_with(|f| f.value <= 9, |tracker| {
                let t = tracker.expect("audit tracker");
                assert!(t.mark(0, geom, 1));
                assert!(t.mark(0, geom, 2));
                assert!(t.mark(0, geom, 3));
                assert!(t.mark(0, geom, 5));
            });
            audit_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 9);
            assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            assert!(HAS_GPU_WRITES.load(Ordering::Acquire) && !has_gpu_writes());
            assert_eq!(card, title, "audit must not clip recorded GPU spans out of the CPU writeback");
            let stride = geom.stride as u64;
            {
                let a = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
                assert_eq!((a.totals[0].actual, a.totals[0].missed), (4 + 2 * stride, 0));
                assert_eq!((a.totals[17].actual, a.totals[17].missed), (2, 2), "real unmarked CPU bytes still attributed");
                assert_eq!(a.would_drop, 2 * stride, "CPU bytes inside recorded GPU spans are what sparse would drop");
                assert_eq!(a.gpu_declared, (2 * stride, 0));
            }

            title[slot2_off..slot2_end].fill(0x25);
            title[slot4_off..slot4_end].fill(0x26);
            title[slot2_end + 1] = 0x56;
            producing_with(|f| f.value <= 9, |tracker| {
                let t = tracker.expect("audit tracker");
                assert!(t.mark(0, geom, 2));
                assert!(t.mark(0, geom, 3));
            });
            audit_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10);
            card.fill(0xAA);
            assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            assert_eq!(card, title, "audit batch copies CPU bytes over unretired GPU spans");
            card.fill(0xAA);
            written(start, len, Event::WriteBack);
            flush_current_thread();
            assert_eq!(card, title, "audit serial written() copies CPU bytes over unretired GPU spans");
            {
                let a = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
                assert_eq!(a.totals[0].missed, 0);
                assert_eq!(a.would_drop, 4 * stride);
            }

            title[slot2_off..slot2_end].fill(0x33);
            producing_with(|f| f.value <= 10, |tracker| {
                assert!(tracker.expect("audit tracker").mark(0, geom, 2));
            });
            drop(pending);
            title[slot4_off..slot4_end].fill(0x44);
            producing_with(|f| f.value <= 10, |tracker| {
                assert!(tracker.expect("audit tracker").mark(0, geom, 4));
            });
            audit_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10);
            assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            assert_eq!(card, title);
            assert!(!HAS_GPU_WRITES.load(Ordering::Acquire), "audit retires recorded spans after a verified handoff");
            {
                let a = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
                assert_eq!(a.gpu_declared, (0, 0));
                assert_eq!(a.would_drop, 4 * stride, "retired spans no longer count as dropped");
            }

            // Cut 5: retired slot stays CPU-owned on subsequent cuts.
            title[slot2_off..slot2_end].fill(0x77);
            producing_with(|f| f.value <= 10, |tracker| {
                assert!(tracker.expect("audit tracker").mark(0, geom, 2));
            });
            audit_with(start, len, heap, || Ok(layout), |f| f.value <= 10);
            assert_eq!(written_writeback_batch(&ranges).0[3], WritebackPath::FastRebar);
            assert!(card[slot2_off..slot2_end].iter().all(|&b| b == 0x77));
            {
                let a = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
                assert_eq!(a.totals[0].missed, 0);
            }

            let clip_title = vec![0x11u8; LINE * 16];
            let mut clip_card = vec![0xAAu8; LINE * 16];
            let clip_start = clip_title.as_ptr() as usize;
            let clip_heap = (clip_start, clip_start + clip_title.len(), clip_card.as_mut_ptr() as usize);
            RANGE[0].store(clip_start as u64, Ordering::Release);
            RANGE[1].store((clip_start + clip_title.len()) as u64, Ordering::Release);
            MAPPED_BASE.store(clip_card.as_mut_ptr() as usize, Ordering::Release);
            cards_own(&[]);
            with_cards_own_here(|own| assert!(own.is_empty()));
            let clip_submitted = gpu_write(clip_start + LINE * 9, clip_start + LINE * 10)
                .expect("clipped submitted GPU write");
            clip_submitted.submitted(crate::host::QueueFence { queue: 0, value: 20 });
            let clip_pending = gpu_write(clip_start + LINE * 12 + 64, clip_start + LINE * 13)
                .expect("clipped pending GPU write");
            audit_with(clip_start + LINE * 8, LINE * 16, clip_heap, || unreachable!("audit_extent skips layout"), |_| false);
            let clip_ranges = [(0, 0), (0, 0), (0, 0), (clip_start + LINE * 8, LINE * 16)];
            assert_eq!(written_writeback_batch(&clip_ranges).0[3], WritebackPath::FastRebar);
            assert!(clip_card[..LINE * 8].iter().all(|&b| b == 0xAA), "bytes before clipped audit cut stay untouched");
            assert!(clip_card[LINE * 8..].iter().all(|&b| b == 0x11), "clipped audit batch copies CPU bytes over GPU spans");
            assert_eq!(
                declared_gpu_spans(),
                [(clip_start + LINE * 9, clip_start + LINE * 10), (clip_start + LINE * 12 + 64, clip_start + LINE * 13)],
                "audit_extent keeps live GPU tokens",
            );
            drop(clip_pending);

            let a = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
            println!("p3_audit_gpu_ownership: skipped=0 cuts={}", a.cuts);
        }

        #[cfg(windows)]
        #[test]
        fn p3_audit_reads_count_under_their_own_copy_site() {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            const CHILD: &str = "LARP_TEST_P3_AUDIT_SITE_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let name = concat!(module_path!(), "::p3_audit_reads_count_under_their_own_copy_site")
                    .split_once("::").unwrap().1;
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, "1")
                    .env("LARP_SAFECOPY_SITES", "1")
                    .output().unwrap();
                assert!(
                    result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr),
                );
                return;
            }
            const LEN: usize = 64 * 1024;
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!base.is_null());
            unsafe { base.cast::<u8>().write_bytes(0x5A, LEN) };
            let at = base as usize;
            crate::regions::reserved(at, LEN, MEM_RESERVE | MEM_COMMIT, 0x183, 0x2_0000 | PAGE_READWRITE, false);
            assert!(crate::regions::in_committed_heap(at, LEN));
            let sites = || ["heapfeed", "other", "p3_audit"].map(crate::safecopy::copy_site_protected);
            assert_eq!(sites(), [(0, 0); 3]);
            let mut thirteen = [0u8; 13];
            assert!(read_checked(at + 64, &mut thirteen));
            assert_eq!(thirteen, [0x5A; 13]);
            assert_eq!(sites(), [(0, 0), (0, 0), (1, 13)], "p3 audit reads count under p3_audit alone");
        }

        #[test]
        fn p3_extent_change_preserves_intersecting_live_gpu_tokens() {
            let _scope = TestScope::enter(Mode::WholeAux);
            let mut title = vec![0x11u8; LINE * 16];
            let mut card = vec![0xAAu8; LINE * 16];
            let heap_start = title.as_ptr() as usize;
            let heap_stop = heap_start + title.len();
            let mapped = card.as_mut_ptr() as usize;
            let heap = (heap_start, heap_stop, mapped);

            // Track GPU writes BEFORE the first cut!
            let pre_submitted = gpu_write(heap_start + LINE * 2, heap_start + LINE * 3)
                .expect("submitted GPU write before first cut");
            pre_submitted.submitted(crate::host::QueueFence { queue: 0, value: 1 });
            let pre_pending = gpu_write(heap_start + LINE * 4, heap_start + LINE * 6)
                .expect("pending GPU write before first cut");
            let outside_submitted = gpu_write(heap_start, heap_start + LINE)
                .expect("early submitted GPU write");
            outside_submitted.submitted(crate::host::QueueFence { queue: 0, value: 1 });

            // First cut covers `[0..10*LINE)`: all three pre-cut tokens intersect.
            let cut1_start = heap_start;
            let cut1_len = LINE * 10;
            assert_eq!(
                writeback_with(cut1_start, cut1_len, heap, || Ok(test_layout(cut1_start, cut1_len)), |_| false),
                WritebackPath::FastRebar,
            );
            assert!(card[0..LINE].iter().all(|&b| b == 0xAA), "pre-cut submitted token excluded");
            assert!(card[LINE * 2..LINE * 3].iter().all(|&b| b == 0xAA), "pre-cut submitted token excluded");
            assert!(card[LINE * 4..LINE * 6].iter().all(|&b| b == 0xAA), "pre-cut pending token excluded");
            assert!(card[LINE..LINE * 2].iter().all(|&b| b == 0x11), "non-excluded bytes copied");

            // Resize / shift extent to `[2*LINE..14*LINE)`:
            // - `[2*LINE..3*LINE)` (submitted) and `[4*LINE..6*LINE)` (pending) intersect and MUST survive!
            card.fill(0xBB);
            title.fill(0x22);
            let cut2_start = heap_start + LINE * 2;
            let cut2_len = LINE * 12;
            assert_eq!(
                writeback_with(cut2_start, cut2_len, heap, || Ok(test_layout(cut2_start, cut2_len)), |_| false),
                WritebackPath::FastRebar,
            );
            assert!(
                card[LINE * 2..LINE * 3].iter().all(|&b| b == 0xBB),
                "intersecting submitted token must survive extent change",
            );
            assert!(
                card[LINE * 4..LINE * 6].iter().all(|&b| b == 0xBB),
                "intersecting pending token must survive extent change",
            );
            assert!(
                card[LINE * 3..LINE * 4].iter().all(|&b| b == 0x22),
                "unexcluded bytes inside new extent are copied",
            );

            // Dropping the pending token removes its exclusion on the next cut.
            drop(pre_pending);
            title[LINE * 4..LINE * 6].fill(0x33);
            assert_eq!(
                writeback_with(cut2_start, cut2_len, heap, || Ok(test_layout(cut2_start, cut2_len)), |_| false),
                WritebackPath::FastRebar,
            );
            assert!(
                card[LINE * 4..LINE * 6].iter().all(|&b| b == 0x33),
                "abandoned pending token no longer excludes bytes",
            );
            assert!(
                card[LINE * 2..LINE * 3].iter().all(|&b| b == 0xBB),
                "submitted token remains excluded",
            );

            card.fill(0xCC);
            title.fill(0x44);
            assert_eq!(
                writeback_with(cut1_start, cut1_len, heap, || Ok(test_layout(cut1_start, cut1_len)), |_| false),
                WritebackPath::FastRebar,
            );
            assert!(
                card[0..LINE].iter().all(|&b| b == 0xCC),
                "submitted span outside the previous extent stays excluded after the extent returns",
            );
            assert!(card[LINE * 2..LINE * 3].iter().all(|&b| b == 0xCC));
            assert!(card[LINE..LINE * 2].iter().all(|&b| b == 0x44));
            assert!(card[LINE * 3..LINE * 10].iter().all(|&b| b == 0x44));
            assert!(card[LINE * 10..].iter().all(|&b| b == 0xCC));
        }

        #[test]
        fn p3_fallback_copy_respects_gpu_exclusions_with_empty_frame_ownership() {
            let _scope = TestScope::enter(Mode::WholeAux);
            let title = vec![0x11u8; LINE * 16];
            let mut card = vec![0xAAu8; LINE * 16];
            let heap_start = title.as_ptr() as usize;
            let heap = (heap_start, heap_start + title.len(), card.as_mut_ptr() as usize);
            let submitted = gpu_write(heap_start + LINE * 9, heap_start + LINE * 10).expect("submitted GPU write");
            submitted.submitted(crate::host::QueueFence { queue: 0, value: 1 });
            let pending = gpu_write(heap_start + LINE * 12 + 64, heap_start + LINE * 13).expect("pending GPU write");
            with_cards_own_here(|own| assert!(own.is_empty()));

            let path = writeback_with(heap_start + LINE * 8, LINE * 16, heap, || unreachable!(), |_| false);
            assert_ne!(path, WritebackPath::FastRebar);
            assert!(card[..LINE * 8].iter().all(|&b| b == 0xAA), "bytes before the cut stay untouched");
            assert!(card[LINE * 8..LINE * 9].iter().all(|&b| b == 0x11), "clipped fallback copies CPU bytes");
            assert!(card[LINE * 9..LINE * 10].iter().all(|&b| b == 0xAA), "submitted GPU span stays excluded");
            assert!(card[LINE * 10..LINE * 12 + 64].iter().all(|&b| b == 0x11));
            assert!(card[LINE * 12 + 64..LINE * 13].iter().all(|&b| b == 0xAA), "pending GPU span stays excluded");
            assert!(card[LINE * 13..].iter().all(|&b| b == 0x11), "fallback reaches the heap end");
            drop(pending);
        }

        #[test]
        fn p3_mark_before_fence_completion_does_not_retire_when_fence_completes_before_cut() {
            let _scope = TestScope::enter(Mode::WholeAux);
            let mut title = vec![0x11u8; LINE * 8];
            let mut card = vec![0x00u8; LINE * 8];
            let start = title.as_ptr() as usize;
            let len = title.len();
            let heap = (start, start + len, card.as_mut_ptr() as usize);
            let layout = test_layout(start, len);
            let geom = layout.pools[0];
            let (from, to) = (geom.stride * 2, geom.stride * 3);
            assert_eq!(writeback_with(start, len, heap, || Ok(layout.clone()), |_| false), WritebackPath::FastRebar);

            gpu_write(start + from, start + to)
                .expect("gpu write")
                .submitted(crate::host::QueueFence { queue: 0, value: 10 });
            card[from..to].fill(0xAA);

            title[from..to].fill(0x22);
            producing_with(|f| f.value <= 9, |tracker| assert!(tracker.expect("tracker").mark(0, geom, 2)));
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10),
                WritebackPath::FastRebar,
            );
            assert!(
                card[from..to].iter().all(|&b| b == 0xAA),
                "a rebuild that started before completion must not retire the later GPU bytes",
            );
            assert_eq!(_scope.tracked_spans(start, start + len), [(start + from, start + to)]);

            title[from..to].fill(0x33);
            producing_with(|f| f.value <= 10, |tracker| assert!(tracker.expect("tracker").mark(0, geom, 2)));
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10),
                WritebackPath::FastRebar,
            );
            assert!(card[from..to].iter().all(|&b| b == 0x33), "a rebuild after completion retires and uploads");
            assert!(_scope.tracked_spans(start, start + len).is_empty());
        }

        #[test]
        fn p3_same_slot_cpu_reuse_after_gpu_completion_retires_exclusion_and_copies_new_bytes() {
            let _scope = TestScope::enter(Mode::WholeAux);
            let mut title = vec![0x11u8; LINE * 8];
            let mut card = vec![0x00u8; LINE * 8];
            let start = title.as_ptr() as usize;
            let len = title.len();
            let mapped = card.as_mut_ptr() as usize;
            let heap = (start, start + len, mapped);
            let layout = test_layout(start, len);
            let geom = layout.pools[0];
            let slot2_off = geom.stride * 2;
            let slot2_end = slot2_off + geom.stride;

            // Cut 1: seed initial CPU bytes to card.
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |_| false),
                WritebackPath::FastRebar,
            );
            assert!(card[slot2_off..slot2_end].iter().all(|&b| b == 0x11));

            // GPU writes slot 2 and signals fence 10; card now holds GPU data `0xAA`.
            let write = gpu_write(start + slot2_off, start + slot2_end).expect("gpu write");
            write.submitted(crate::host::QueueFence { queue: 0, value: 10 });
            card[slot2_off..slot2_end].fill(0xAA);

            // Cut 2 (fence incomplete: completed=9) even if CPU marks slot 2,
            // in-flight GPU ownership must NOT retire.
            title[slot2_off..slot2_end].fill(0x22);
            producing_with(|f| f.value <= 9, |tracker| {
                assert!(tracker.expect("tracker").mark(0, geom, 2));
            });
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 9),
                WritebackPath::FastRebar,
            );
            assert!(
                card[slot2_off..slot2_end].iter().all(|&b| b == 0xAA),
                "incomplete GPU fence must keep slot excluded",
            );

            // Cut 3 (fence complete: completed=10, NO new CPU handoff): GPU ownership
            // must NOT retire without a verified CPU handoff.
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10),
                WritebackPath::FastRebar,
            );
            assert!(
                card[slot2_off..slot2_end].iter().all(|&b| b == 0xAA),
                "completed GPU fence without CPU handoff must keep slot excluded",
            );

            // Cut 4: verified CPU reuse of the same slot AFTER GPU completion retires
            // the GPU exclusion and copies the new CPU bytes (`0x33`) to the card.
            title[slot2_off..slot2_end].fill(0x33);
            producing_with(|f| f.value <= 10, |tracker| {
                assert!(tracker.expect("tracker").mark(0, geom, 2));
            });
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10),
                WritebackPath::FastRebar,
            );
            assert!(
                card[slot2_off..slot2_end].iter().all(|&b| b == 0x33),
                "verified CPU reuse after GPU completion must retire exclusion and copy new bytes",
            );

            // Cut 5: subsequent CPU update to slot 2 continues copying cleanly.
            title[slot2_off..slot2_end].fill(0x44);
            producing_with(|f| f.value <= 10, |tracker| {
                assert!(tracker.expect("tracker").mark(0, geom, 2));
            });
            assert_eq!(
                writeback_with(start, len, heap, || Ok(layout.clone()), |f| f.value <= 10),
                WritebackPath::FastRebar,
            );
            assert!(
                card[slot2_off..slot2_end].iter().all(|&b| b == 0x44),
                "slot remains CPU-owned after retirement",
            );
        }

        #[test]
        fn p3_staged_merge_does_not_rejoin_gpu_owned_gap() {
            const CHILD: &str = "LARP_TEST_P3_STAGED_MERGE_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        concat!(module_path!(), "::p3_staged_merge_does_not_rejoin_gpu_owned_gap")
                            .split_once("::")
                            .unwrap()
                            .1,
                        "--nocapture",
                    ])
                    .env(CHILD, "1")
                    .env("LARP_REBAR_FED_HEAP", "0")
                    .env("LARP_OPT_FEED_MERGE", "1")
                    .env("LARP_HEAP_CHECK", "0")
                    .env("LARP_P3_DIRTY_WRITEBACK", "1")
                    .output()
                    .unwrap();
                let log = String::from_utf8_lossy(&result.stdout);
                println!("{log}");
                assert!(
                    result.status.success() && log.contains("1 passed"),
                    "{log}{}",
                    String::from_utf8_lossy(&result.stderr)
                );
                return;
            }
            assert!(opt_feed_merge(), "LARP_OPT_FEED_MERGE=1 must enable staging gap merge");
            assert_eq!(gap_most(), GAP_MOST);
            assert!(!check_on(), "LARP_HEAP_CHECK=0 must disable checking");
            assert_eq!(mode(), Mode::WholeAux, "LARP_P3_DIRTY_WRITEBACK=1 must enable p3");
            hooked();
            let Some((base, fed)) = crate::shadow::copy_memo_precedence_tests::fed_heap() else { return };
            assert_eq!(fed.fed_mapped, 0, "LARP_REBAR_FED_HEAP=0 must use staged destination");
            let (first, _) = take_for_send(1).expect("initial fill queued");
            assert_eq!((first.len(), first[0].at, first[0].len), (1, 0, 4096));
            cards_own(&[]);
            with_cards_own_here(|own| assert!(own.is_empty()));

            let start = base as usize;
            // SAFETY: `fed_heap` reserved and committed a 4096-byte writable range at `start`.
            unsafe {
                std::ptr::write_bytes(start as *mut u8, 0x11, 256);
                std::ptr::write_bytes((start + 256) as *mut u8, 0x99, 256);
                std::ptr::write_bytes((start + 512) as *mut u8, 0x22, 256);
                std::ptr::write_bytes((start + 768) as *mut u8, 0x33, 768);
            }
            let submitted = gpu_write(start + 256, start + 512).expect("p3 GPU write");
            submitted.submitted(crate::host::QueueFence { queue: 0, value: u64::MAX });

            // Cut [0, 768) around incomplete submission [256, 512).
            let path = writeback(start, 768, || unreachable!("staged fallback must not read layout"));
            assert_eq!(path, WritebackPath::Fallback);
            let (batch, _) = take_for_send(2).expect("staged uploads queued");
            let spans: Vec<(u64, u64)> = batch.iter().map(|q| (q.at, q.len)).collect();
            assert_eq!(
                spans,
                vec![(0, 256), (512, 256)],
                "staging gap merge must never rejoin GPU-owned [256, 512) into [0, 768)",
            );
            let mut landed = vec![0xCCu8; 768];
            for q in &batch {
                let mut data = std::ptr::null_mut();
                // SAFETY: retained staging buffer owns the mapped slice until Unmap.
                unsafe {
                    q.buffer.Map(0, None, Some(&mut data)).unwrap();
                    std::ptr::copy_nonoverlapping(
                        data.cast::<u8>().add(q.offset as usize),
                        landed.as_mut_ptr().add(q.at as usize),
                        q.len as usize,
                    );
                    q.buffer.Unmap(0, None);
                }
            }
            assert!(landed[0..256].iter().all(|&b| b == 0x11));
            assert!(landed[256..512].iter().all(|&b| b == 0xCC), "GPU-owned middle must stay untouched");
            assert!(landed[512..768].iter().all(|&b| b == 0x22));

            // Two separate written() calls spanning [256, 512) must also refuse gap bridging.
            written(start, 256, Event::WriteBack);
            written(start + 512, 256, Event::WriteBack);
            let (batch2, _) = take_for_send(3).expect("separate staged uploads queued");
            let spans2: Vec<(u64, u64)> = batch2.iter().map(|q| (q.at, q.len)).collect();
            assert_eq!(
                spans2,
                vec![(0, 256), (512, 256)],
                "separate staged writes must not bridge across GPU-owned gap [256, 512)",
            );

            cards_own(&[(start + 1024, start + 1280)]);
            with_cards_own_here(|own| assert_eq!(own, &[(start + 1024, start + 1280)][..]));
            written(start + 768, 256, Event::WriteBack);
            written(start + 1280, 256, Event::WriteBack);
            let (mixed, _) = take_for_send(4).expect("mixed-ownership staged uploads queued");
            let mixed_spans: Vec<(u64, u64)> = mixed.iter().map(|q| (q.at, q.len)).collect();
            assert_eq!(
                mixed_spans,
                vec![(768, 256), (1280, 256)],
                "staging gap merge must not bridge frame-owned [1024, 1280) while p3 tracks [256, 512) elsewhere",
            );
            cards_own(&[]);
            with_cards_own_here(|own| assert!(own.is_empty()));

            // Positive control: an unexcluded 256-byte gap [1024, 1280) still merges under OPT_FEED_MERGE=1.
            written(start + 768, 256, Event::WriteBack);
            written(start + 1280, 256, Event::WriteBack);
            let (batch3, _) = take_for_send(5).expect("unexcluded merge queued");
            let spans3: Vec<(u64, u64)> = batch3.iter().map(|q| (q.at, q.len)).collect();
            assert_eq!(
                spans3,
                vec![(768, 768)],
                "unexcluded gap must still merge when LARP_OPT_FEED_MERGE=1",
            );
        }

        #[test]
        fn p3_ordinary_written_clips_against_active_gpu_spans() {
            const CHILD: &str = "LARP_TEST_P3_ORDINARY_WRITTEN_CHILD";
            let mode_arg = std::env::var(CHILD).ok();
            if mode_arg.is_none() {
                let test_name = concat!(module_path!(), "::p3_ordinary_written_clips_against_active_gpu_spans")
                    .split_once("::")
                    .unwrap()
                    .1;
                for kind in ["rebar", "staged"] {
                    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                    cmd.args(["--exact", test_name, "--nocapture"])
                        .env(CHILD, kind)
                        .env("LARP_HEAP_CHECK", "0")
                        .env("LARP_P3_DIRTY_WRITEBACK", "1");
                    if kind == "staged" {
                        cmd.env("LARP_REBAR_FED_HEAP", "0").env("LARP_OPT_FEED_MERGE", "0");
                    }
                    let result = cmd.output().unwrap();
                    let log = String::from_utf8_lossy(&result.stdout);
                    println!("{log}");
                    assert!(
                        result.status.success() && log.contains("1 passed"),
                        "[{kind}] {log}{}",
                        String::from_utf8_lossy(&result.stderr)
                    );
                }
                return;
            }
            assert!(!check_on(), "LARP_HEAP_CHECK=0 must disable checking");
            assert_eq!(mode(), Mode::WholeAux, "LARP_P3_DIRTY_WRITEBACK=1 must enable p3");
            hooked();

            match mode_arg.as_deref() {
                Some("rebar") => {
                    let mut title = vec![0u8; 4096];
                    title[0..256].fill(0x11);
                    title[256..512].fill(0x99);
                    title[512..768].fill(0x22);
                    title[768..1024].fill(0x88);
                    title[1024..1280].fill(0x33);
                    let mut card = vec![0xAAu8; 4096];
                    let start = title.as_ptr() as usize;
                    let stop = start + title.len();
                    let mapped = card.as_mut_ptr() as usize;
                    RANGE[0].store(start as u64, Ordering::Release);
                    RANGE[1].store(stop as u64, Ordering::Release);
                    MAPPED_BASE.store(mapped, Ordering::Release);
                    cards_own(&[]);
                    with_cards_own_here(|own| assert!(own.is_empty()));

                    let submitted = gpu_write(start + 256, start + 512).expect("submitted GPU write");
                    submitted.submitted(crate::host::QueueFence { queue: 0, value: u64::MAX });
                    let pending = gpu_write(start + 768, start + 1024).expect("pending GPU write");

                    written(start, 1280, Event::WriteBack);
                    flush_current_thread();
                    assert!(card[0..256].iter().all(|&b| b == 0x11), "rebar prefix uploaded");
                    assert!(card[256..512].iter().all(|&b| b == 0xAA), "rebar submitted P3 span untouched");
                    assert!(card[512..768].iter().all(|&b| b == 0x22), "rebar middle uploaded");
                    assert!(card[768..1024].iter().all(|&b| b == 0xAA), "rebar pending P3 span untouched");
                    assert!(card[1024..1280].iter().all(|&b| b == 0x33), "rebar suffix uploaded");
                    assert!(card[1280..].iter().all(|&b| b == 0xAA), "bytes past write range untouched");

                    // Also exercise small (< COALESCE_MAX) clipped pieces around [256, 512).
                    title[128..256].fill(0x44);
                    title[512..640].fill(0x55);
                    written(start + 128, 512, Event::Material);
                    flush_current_thread();
                    assert!(card[128..256].iter().all(|&b| b == 0x44));
                    assert!(card[256..512].iter().all(|&b| b == 0xAA));
                    assert!(card[512..640].iter().all(|&b| b == 0x55));
                    drop(pending);
                }
                Some("staged") => {
                    let Some((base, fed)) = crate::shadow::copy_memo_precedence_tests::fed_heap() else { return };
                    assert_eq!(fed.fed_mapped, 0, "LARP_REBAR_FED_HEAP=0 must use staged destination");
                    let (first, _) = take_for_send(1).expect("initial fill queued");
                    assert_eq!((first.len(), first[0].at, first[0].len), (1, 0, 4096));
                    cards_own(&[]);
                    with_cards_own_here(|own| assert!(own.is_empty()));

                    let start = base as usize;
                    // SAFETY: `fed_heap` reserved and committed a 4096-byte writable range at `start`.
                    unsafe {
                        std::ptr::write_bytes(start as *mut u8, 0x11, 256);
                        std::ptr::write_bytes((start + 256) as *mut u8, 0x99, 256);
                        std::ptr::write_bytes((start + 512) as *mut u8, 0x22, 256);
                        std::ptr::write_bytes((start + 768) as *mut u8, 0x88, 256);
                        std::ptr::write_bytes((start + 1024) as *mut u8, 0x33, 256);
                    }
                    let submitted = gpu_write(start + 256, start + 512).expect("submitted GPU write");
                    submitted.submitted(crate::host::QueueFence { queue: 0, value: u64::MAX });
                    let pending = gpu_write(start + 768, start + 1024).expect("pending GPU write");

                    written(start, 1280, Event::WriteBack);
                    let (batch, _) = take_for_send(2).expect("staged uploads queued");
                    let spans: Vec<(u64, u64)> = batch.iter().map(|q| (q.at, q.len)).collect();
                    assert_eq!(
                        spans,
                        vec![(0, 256), (512, 256), (1024, 256)],
                        "staged ordinary written() must clip against submitted and pending P3 GPU spans",
                    );
                    let mut landed = vec![0xAAu8; 1280];
                    for q in &batch {
                        let mut data = std::ptr::null_mut();
                        // SAFETY: retained staging buffer owns the mapped slice until Unmap.
                        unsafe {
                            q.buffer.Map(0, None, Some(&mut data)).unwrap();
                            std::ptr::copy_nonoverlapping(
                                data.cast::<u8>().add(q.offset as usize),
                                landed.as_mut_ptr().add(q.at as usize),
                                q.len as usize,
                            );
                            q.buffer.Unmap(0, None);
                        }
                    }
                    assert!(landed[0..256].iter().all(|&b| b == 0x11));
                    assert!(landed[256..512].iter().all(|&b| b == 0xAA), "staged submitted P3 span untouched");
                    assert!(landed[512..768].iter().all(|&b| b == 0x22));
                    assert!(landed[768..1024].iter().all(|&b| b == 0xAA), "staged pending P3 span untouched");
                    assert!(landed[1024..1280].iter().all(|&b| b == 0x33));
                    drop(pending);
                }
                other => panic!("unexpected child mode: {other:?}"),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Copy(usize),
    Count(usize, u64),
}

#[derive(Default)]
struct Plan {
    pieces: Vec<fastcopy::Piece>,
    steps: Vec<Step>,
}

#[derive(Clone, Copy)]
struct Copiers {
    in_place: fastcopy::Copier,
    read_or_zero: fn(usize, *mut u8, usize),
}

fn shareable(pieces: &[fastcopy::Piece], min: usize) -> bool {
    pieces.len() >= 2
        && pieces.iter().map(|p| p.len).sum::<usize>() >= min
        && !fastcopy::overlapping(pieces)
        && !fastcopy::sharing_a_page(pieces)
}

fn land(plan: &Plan, min: usize, pool: &'static fastcopy::Pool, copier: Copiers, mut tally: impl FnMut(usize, u64)) -> Option<bool> {
    const PREFETCH_AHEAD: usize = 6;
    let landed = if shareable(&plan.pieces, min) { pool.run(&plan.pieces, copier.in_place) } else { None };
    if landed.is_none() {
        for p in plan.pieces.iter().take(PREFETCH_AHEAD) {
            crate::safecopy::prefetch_range(p.src as *const u8, p.len);
        }
    }
    for &step in &plan.steps {
        match step {
            Step::Copy(i) => {
                let p = plan.pieces[i];
                let fell = match &landed {
                    Some(landed) => landed.faulted[i],
                    None => {
                        if let Some(ahead) = plan.pieces.get(i + PREFETCH_AHEAD) {
                            crate::safecopy::prefetch_range(ahead.src as *const u8, ahead.len);
                        }
                        !(copier.in_place)(p.src, p.dst as *mut u8, p.len)
                    }
                };
                if fell {
                    tally(FAULTED, 1);
                    (copier.read_or_zero)(p.src, p.dst as *mut u8, p.len);
                }
            }
            Step::Count(at, n) => tally(at, n),
        }
    }
    landed.map(|l| l.helped)
}

fn direct_plan(ranges: &[(usize, usize, Event)], heap: (usize, usize, usize), own: &[(usize, usize)], plan: &mut Plan) -> bool {
    let (start, stop, mapped) = heap;
    let mut met = false;
    for &(address, len, event) in ranges {
        let end = address.saturating_add(len);
        let (from, to) = (address.max(start), end.min(stop));
        if len == 0 || from >= to {
            continue;
        }
        met = true;
        let mut kept = 0usize;
        for (a, b) in outside(from, to, own) {
            plan.steps.push(Step::Copy(plan.pieces.len()));
            plan.pieces.push(fastcopy::Piece { src: a, dst: mapped + (a - start), len: b - a });
            kept += b - a;
            plan.steps.push(Step::Count(2 * event as usize, 1));
            plan.steps.push(Step::Count(2 * event as usize + 1, (b - a) as u64));
        }
        if kept < to - from {
            plan.steps.push(Step::Count(REFUSED, 1));
            plan.steps.push(Step::Count(REFUSED + 1, (to - from - kept) as u64));
        }
    }
    met
}

/// Snapshot announced bytes now. A concurrent first fill covers earlier writes.
#[inline]
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    let start = RANGE[0].load(Ordering::Acquire) as usize;
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    let mapped_base = MAPPED_BASE.load(Ordering::Acquire);
    if stop != 0 && mapped_base != 0 && !check_on() {
        let from = address.max(start);
        let to = end.min(stop);
        if from < to {
            written_rebar_fast(start, stop, mapped_base, from, to, event);
        }
        return;
    }
    written_fallback(address, len, end, event, keep::make);
}

/// Zeroes the 16 bytes at `address` in the card's copy of the heap, in memory the card owns too; `false` where the copy
/// is not mapped.
pub fn clear_tail(address: u64) -> bool {
    type Tail = [u8; 16];
    let mapped = MAPPED_BASE.load(Ordering::Acquire);
    if mapped == 0 || check_on() {
        return false;
    }
    let stop = RANGE[1].load(Ordering::Acquire);
    let start = RANGE[0].load(Ordering::Relaxed);
    if stop == 0 || address < start || address.saturating_add(size_of::<Tail>() as u64) > stop {
        return false;
    }
    let guard = enter_epoch();
    dirty();
    let past = (address - start) as usize;
    unsafe { ((mapped + past) as *mut Tail).write_unaligned([0; 16]) };
    fence_writes();
    drop(guard);
    true
}

#[inline]
fn written_rebar_fast(start: usize, stop: usize, mapped: usize, from: usize, to: usize, event: Event) {
    let mut batch = DirectWriteBatch::default();
    with_cards_own_here(|own| {
        if p3::has_gpu_writes() {
            let skip = p3::combined_exclusions(from, to, own);
            write_rebar_range((start, stop, mapped), from, to, event, &skip, &mut batch);
        } else {
            write_rebar_range((start, stop, mapped), from, to, event, own, &mut batch);
        }
    });
}

fn write_rebar_range(
    (start, stop, mapped): (usize, usize, usize),
    from: usize,
    to: usize,
    event: Event,
    own: &[(usize, usize)],
    batch: &mut DirectWriteBatch,
) {
    let mut kept = 0;
    for (a, b) in outside(from, to, own) {
        let len = b - a;
        kept += len;
        if len < COALESCE_MAX && coalesce_on() {
            batch.finish();
            if try_coalesce_rebar(start, stop, mapped, a, len) {
                record(2 * event as usize, len);
                continue;
            }
        }
        if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
            batch.finish();
            flush_overlapping_slots(a - start, len);
        }
        batch.begin_piece();
        // SAFETY: the live mapping covers the clipped fed-heap range.
        let dst = unsafe { (mapped as *mut u8).add(a - start) };
        batch.copy((start, stop, mapped), a, dst, len);
        record(2 * event as usize, len);
    }
    if kept < to - from {
        record(REFUSED, to - from - kept);
    }
}

#[inline]
fn record(index: usize, bytes: usize) {
    count(index, 1);
    count(index + 1, bytes as u64);
}

#[cold]
#[inline(never)]
fn written_fallback(
    address: usize,
    len: usize,
    end: usize,
    event: Event,
    mut allocate: impl FnMut(Want) -> Option<Made>,
) {
    let mut at = address;
    let mut made: Option<Made> = None;
    let mut refused = false;
    let measure_held = tracing::enabled!(tracing::Level::DEBUG);
    loop {
        let mut inline = [QueuedTake::default(); 8];
        let mut used = 0;
        let mut spill = Vec::new();
        let mut writer = None;
        let mut retry = None;
        let mut feed = feed();
        let held = measure_held.then(std::time::Instant::now);
        let Some(heap) = &feed.heap else {
            drop(feed);
            record(DROPPED, len);
            return;
        };
        let (start, from, to, mapped) = (heap.start, at.max(heap.start), end.min(heap.end), heap.mapped);
        let mut kept = 0;
        let Feed {
            uploads, cards_own,
            #[cfg(feature = "diagnostics")]
            model,
            #[cfg(feature = "diagnostics")]
            follow,
            ..
        } = &mut *feed;
        #[cfg(feature = "diagnostics")]
        let checking = model.is_some();
        #[cfg(not(feature = "diagnostics"))]
        let checking = false;
        let combined = p3::has_gpu_writes().then(|| p3::combined_exclusions(from, to, cards_own));
        let skip = combined.as_deref().unwrap_or(cards_own.as_slice());
        for (a, b) in outside(from, to, skip) {
            let pt = if mapped != 0 {
                QueuedTake::mapped(start, mapped, a, b)
            } else {
                let chunk = (!checking).then_some(cards_own.as_slice());
                match uploads.reserve(start, a, b, &mut made, chunk) {
                    Ok(pt) => pt,
                    Err(want) => {
                        retry = Some((want, a));
                        break;
                    }
                }
            };
            if mapped != 0 || !checking {
                writer.get_or_insert_with(enter_epoch);
            }
            kept += b - a;
            record(2 * event as usize, b - a);
            #[cfg(feature = "diagnostics")]
            if let Some(model) = model {
                pt.snapshot(start, Some(model));
                follow.stated(a, b, event, model, start);
                continue;
            }
            if used < inline.len() {
                inline[used] = pt;
                used += 1;
            } else {
                spill.push(pt);
            }
        }
        let passed = retry.as_ref().map_or(to, |w| w.1).saturating_sub(from);
        if kept < passed {
            if !refused {
                count(REFUSED, 1);
                refused = true;
            }
            count(REFUSED + 1, (passed - kept) as u64);
        }
        if mapped != 0 && writer.is_some() {
            DIRECT_DIRTY.store(true, Ordering::Release);
        }
        drop(feed);
        if let Some(held) = held {
            count(HELD_US, held.elapsed().as_micros() as u64);
        }

        const AHEAD: usize = 4;
        let copies = inline[..used].iter().chain(&spill);
        let mut ahead = copies.clone();
        let prefetch = |pt: &QueuedTake| crate::safecopy::prefetch_range(pt.src as *const u8, pt.len);
        ahead.by_ref().take(AHEAD).for_each(prefetch);
        for pt in copies {
            if let Some(next) = ahead.next() {
                prefetch(next);
            }
            pt.run();
        }
        if mapped != 0 && writer.is_some() {
            fence_writes();
        }
        drop(writer);
        // Retry only the unreserved suffix, with current card ownership.
        drop(made.take());
        let Some((want, resume)) = retry else { return };
        made = allocate(want);
        if made.is_none() {
            no_upload_memory();
            return;
        }
        at = resume;
    }
}

pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// Publish the card-owned ranges after flushing older snapshots.
pub fn cards_own(ranges: &[(usize, usize)]) {
    if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
        flush_all_coalesce();
    }
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let snap: Arc<[(usize, usize)]> = Arc::from(joined.as_slice());
    feed().cards_own = joined;
    *CARDS_SNAP.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
    CARDS_GEN.fetch_add(1, Ordering::Release);
}

pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// Flips, differing bytes, differing pages and differing bytes in card-owned ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// Each distinct read at its first bind, compared with the model on submission.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    recorded: u64,
}

#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    pub(super) const WIDEST: u64 = 1 << 20;
    pub(super) const SAID_MOST: u32 = 8;
    pub(super) const SAID_IN_ALL: usize = 1024;
    pub(super) const READERS_SAID: usize = 16;
}

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// Ranges logged since startup and per-part quotas since the last report.
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// Stop following a differing range after this many flips.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    landed: bool,
    flips: u64,
    same: bool,
}

/// A run tracks the first later announcement covering its first byte.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

#[cfg(feature = "diagnostics")]
struct Followed {
    id: u64,
    said: bool,
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    flip: u64,
    runs: Vec<Run>,
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// Before completion, before the next flip, or later, each split by byte match, then unstated.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// First byte, range index, run index.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own);
        if overlaps(cards_own, from, to) {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    crate::safecopy::report_copy_sites("frame");
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    fastcopy::line(frames);
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0, w.1, f.0, f.1, r.0, r.1, k.0, k.1, t.0, t.1,
        m.0, m.1, p.0, p.1, i.0, i.1, l.0, l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
    crate::heapahead::report(frames);
}

/// Distribution of overlap, adjacency and gaps sorted by destination.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8] / 1e3, c[9], c[0] + c[9],
    );
}

/// Whether copies or direct ReBAR BAR1 writes wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
        || DIRECT_DIRTY.load(Ordering::Acquire)
        || COALESCE_PENDING.load(Ordering::Acquire) != 0
        || (MAPPED_BASE.load(Ordering::Acquire) != 0 && active_shards().iter()
            .any(|s| s.0.iter().any(|c| c.load(Ordering::Acquire) != 0)))
}

pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let drain = DRAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if COALESCE_PENDING.load(Ordering::Acquire) != 0 {
        flush_all_coalesce();
    }
    // Hold FEED across the staged cut and epoch switch. Mapped heaps never
    // stage. Even an empty drain must join writers before publishing.
    let mut staged = (MAPPED_BASE.load(Ordering::Acquire) == 0 || QUEUED.load(Ordering::Acquire)).then(feed);
    let batch = staged.as_mut().and_then(|state| {
        let queued = state.uploads.freeze(number);
        if queued.is_empty() {
            return None;
        }
        Some((queued, state.heap.as_ref()?.shadow.buffer.clone()))
    });
    if staged.is_some() {
        DIRECT_DIRTY.swap(false, Ordering::AcqRel);
    } else {
        DIRECT_DIRTY.store(false, Ordering::Release);
    }
    let slot = EPOCH.fetch_xor(1, Ordering::SeqCst);
    drop(staged);
    wait_in_flight(slot);
    drop(drain);
    let (queued, buffer) = batch?;
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let Some((queued, buffer)) = take_for_send(number) else { return };
    let copies: Vec<CopyUp> = queued
        .iter()
        .map(|q| CopyUp {
            class: CopyClass::Heap,
            to: buffer.clone(),
            from: q.buffer.clone(),
            offset: q.offset,
            at: q.at,
            len: q.len,
            upload_guard: None,
        })
        .collect();
    host.copy_send(number, &copies);
    // A buffer of its own is kept in the upload pool or retired until this
    // submission has finished; an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none()
            && let Some(buf) = keep::keep(q.buffer, number)
        {
            crate::host::retire_release(0, buf);
        }
    }
}

#[cfg(test)]
mod fast_copy_tests {
    use super::*;
    use std::time::Duration;

    const PAGE: usize = 4096;

    fn plain_copy(src: usize, dst: *mut u8, len: usize) {
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, len) };
    }

    fn plain_in_place(src: usize, dst: *mut u8, len: usize) -> bool {
        plain_copy(src, dst, len);
        true
    }

    const PLAIN: Copiers = Copiers { in_place: plain_in_place, read_or_zero: plain_copy };

    static BUDGETS: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());

    fn readable(src: usize, len: usize) -> bool {
        let mut budgets = BUDGETS.lock().unwrap();
        for page in src / PAGE..=(src + len - 1) / PAGE {
            if let Some(b) = budgets.iter_mut().find(|b| b.0 == page && b.1 > 0) {
                b.1 -= 1;
                return false;
            }
        }
        true
    }

    fn oracle_in_place(src: usize, dst: *mut u8, len: usize) -> bool {
        if readable(src, len) {
            return plain_in_place(src, dst, len);
        }
        unsafe { std::ptr::write_bytes(dst, 0xee, len / 2) };
        false
    }

    fn oracle_read_or_zero(src: usize, dst: *mut u8, len: usize) {
        if readable(src, len) {
            plain_copy(src, dst, len);
        } else {
            unsafe { std::ptr::write_bytes(dst, 0, len) };
        }
    }

    const ORACLE: Copiers = Copiers { in_place: oracle_in_place, read_or_zero: oracle_read_or_zero };

    fn noise(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect()
    }

    fn serial_direct(
        ranges: &[(usize, usize, Event)],
        (start, stop, mapped): (usize, usize, usize),
        own: &[(usize, usize)],
        copier: Copiers,
        tally: &mut Vec<(usize, u64)>,
    ) {
        for &(address, len, event) in ranges {
            if len == 0 {
                continue;
            }
            let end = address.saturating_add(len);
            if address >= stop || end <= start {
                continue;
            }
            let (from, to) = (address.max(start), end.min(stop));
            let mut kept = 0usize;
            for (a, b) in outside(from, to, own) {
                let dst = (mapped + (a - start)) as *mut u8;
                if !(copier.in_place)(a, dst, b - a) {
                    tally.push((FAULTED, 1));
                    (copier.read_or_zero)(a, dst, b - a);
                }
                kept += b - a;
                tally.push((2 * event as usize, 1));
                tally.push((2 * event as usize + 1, (b - a) as u64));
            }
            if kept < to - from {
                tally.push((REFUSED, 1));
                tally.push((REFUSED + 1, (to - from - kept) as u64));
            }
        }
    }

    struct Case {
        title: Vec<u8>,
        own: Vec<(usize, usize)>,
        ranges: Vec<(usize, usize, Event)>,
    }

    fn case(seed: u64) -> Case {
        let title = noise(3 << 20, seed);
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = |most: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as usize) % most
        };
        let mut own = Vec::new();
        let mut at = start + next(1 << 16);
        while at < stop - (1 << 16) {
            let len = PAGE + next(40_000);
            own.push((at, (at + len).min(stop)));
            at += len + 1 + next(400_000);
        }
        let events = [Event::TransientRelease, Event::TransientRetired, Event::WriteBack];
        let mut ranges = Vec::new();
        let mut at = start - 100;
        while at < stop - 300_000 {
            let len = 1 + next(300_000);
            ranges.push((at, len, events[ranges.len() % 3]));
            at += len + PAGE + next(50_000);
        }
        ranges.push((at, 200_000, Event::TransientRelease));
        ranges.push((start - 8192, 4096, Event::TransientRetired));
        ranges.push((stop + 300_000, 4096, Event::TransientRetired));
        ranges.push((start + 77, 0, Event::TransientRelease));
        for i in (1..ranges.len()).rev() {
            ranges.swap(i, next(i + 1));
        }
        Case { title, own, ranges }
    }

    fn heap_of(c: &Case, card: &mut [u8]) -> (usize, usize, usize) {
        let start = c.title.as_ptr() as usize;
        (start, start + c.title.len(), card.as_mut_ptr() as usize)
    }

    fn shared_land(c: &Case, pool: &'static fastcopy::Pool, copier: Copiers) -> (Vec<u8>, Vec<(usize, u64)>, bool, Option<bool>) {
        let mut card = vec![0x5au8; c.title.len()];
        let heap = heap_of(c, &mut card);
        let mut plan = Plan::default();
        let met = direct_plan(&c.ranges, heap, &c.own, &mut plan);
        let mut tally = Vec::new();
        let shared = land(&plan, 0, pool, copier, |at, n| tally.push((at, n)));
        (card, tally, met, shared)
    }

    fn serial_land(c: &Case, copier: Copiers) -> (Vec<u8>, Vec<(usize, u64)>) {
        let mut card = vec![0x5au8; c.title.len()];
        let heap = heap_of(c, &mut card);
        let mut tally = Vec::new();
        serial_direct(&c.ranges, heap, &c.own, copier, &mut tally);
        (card, tally)
    }

    fn leaked(helpers: usize) -> &'static fastcopy::Pool {
        Box::leak(Box::new(fastcopy::Pool::new(helpers, Duration::from_micros(50))))
    }

    fn plan_of(c: &Case) -> Plan {
        let mut plan = Plan::default();
        let start = c.title.as_ptr() as usize;
        direct_plan(&c.ranges, (start, start + c.title.len(), 0x1000), &c.own, &mut plan);
        plan
    }

    #[test]
    fn shared_landing_matches_the_serial_fast_path_byte_for_byte_and_count_for_count() {
        for helpers in [0, 1, 3] {
            let pool = leaked(helpers);
            for seed in 1..5u64 {
                let c = case(seed);
                assert!(!fastcopy::overlapping(&plan_of(&c).pieces));
                let (want, want_tally) = serial_land(&c, PLAIN);
                let (got, got_tally, met, shared) = shared_land(&c, pool, PLAIN);
                assert!(met);
                assert_eq!(shared.is_some(), helpers > 0, "helpers {helpers} seed {seed}");
                assert!(want == got, "helpers {helpers} seed {seed}: card bytes differ");
                assert_eq!(want_tally, got_tally, "helpers {helpers} seed {seed}: counts differ");
            }
        }
    }

    #[test]
    fn shared_landing_through_the_fault_safe_copier_matches_the_serial_one() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pool = leaked(2);
        let real = Copiers { in_place: copy_in_place, read_or_zero };
        for seed in 7..9u64 {
            let c = case(seed);
            let (want, want_tally) = serial_land(&c, real);
            let (got, got_tally, _, shared) = shared_land(&c, pool, real);
            assert!(shared.is_some());
            assert!(want == got, "seed {seed}: card bytes differ");
            assert_eq!(want_tally, got_tally);
        }
    }

    fn with_budgets<R>(budgets: &[(usize, u32)], f: impl FnOnce() -> R) -> R {
        *BUDGETS.lock().unwrap() = budgets.to_vec();
        let r = f();
        BUDGETS.lock().unwrap().clear();
        r
    }

    #[test]
    fn a_faulted_piece_gets_one_in_place_attempt_then_its_fallback_in_serial_order() {
        let c = case(21);
        let plan = plan_of(&c);
        let mut big = plan.pieces.iter().filter(|p| p.len > 8 * PAGE).map(|p| p.src);
        let (one, two, three) = (big.next().unwrap(), big.next().unwrap(), big.next().unwrap());
        let page = |a: usize| a / PAGE;
        let fail_once = [(page(one + 2 * PAGE), 1)];
        let fail_twice = [(page(one + 2 * PAGE), 2)];
        let scenarios: [&[(usize, u32)]; 4] = [
            &fail_once,
            &fail_twice,
            &[(page(one + 2 * PAGE), u32::MAX)],
            &[(page(one + 2 * PAGE), 1), (page(two), 2), (page(three + PAGE), 1), (page(three + 5 * PAGE), 1)],
        ];
        let (clean, _) = serial_land(&c, PLAIN);
        let once = with_budgets(&fail_once, || serial_land(&c, ORACLE).0);
        let twice = with_budgets(&fail_twice, || serial_land(&c, ORACLE).0);
        assert!(once == clean && twice != clean, "fail-once must land the bytes and fail-twice zeros");
        for helpers in [0, 2] {
            let pool = leaked(helpers);
            for (k, budgets) in scenarios.iter().enumerate() {
                let (want, want_tally) = with_budgets(budgets, || serial_land(&c, ORACLE));
                let (got, got_tally, _, shared) = with_budgets(budgets, || shared_land(&c, pool, ORACLE));
                assert!(want_tally.contains(&(FAULTED, 1)), "scenario {k}: nothing faulted");
                assert_eq!(shared.is_some(), helpers > 0);
                assert!(want == got, "helpers {helpers} scenario {k}: card bytes differ");
                assert_eq!(want_tally, got_tally, "helpers {helpers} scenario {k}: counts differ");
            }
        }
        let mut doubled = case(22);
        let first = (doubled.title.as_ptr() as usize + 0x10_0000, 16 * PAGE, Event::TransientRetired);
        doubled.ranges = vec![first, (first.0 + PAGE, PAGE, Event::TransientRetired), first];
        doubled.own.clear();
        let budgets = [(page(first.0 + PAGE), 2)];
        let pool = leaked(2);
        let (want, want_tally) = with_budgets(&budgets, || serial_land(&doubled, ORACLE));
        let (got, got_tally, _, shared) = with_budgets(&budgets, || shared_land(&doubled, pool, ORACLE));
        assert!(shared.is_none(), "a batch writing one byte twice is not shared");
        assert!(want == got && want_tally == got_tally);
    }

    #[test]
    fn only_two_or_more_pieces_apart_in_card_and_title_pages_reaching_min_are_shareable() {
        let at = |o: usize, len: usize| fastcopy::Piece { src: 0x10_0000 + o, dst: 0x90_0000 + o, len };
        assert!(!shareable(&[], 0));
        assert!(!shareable(&[at(0, 1 << 20)], 0));
        assert!(shareable(&[at(0, 300), at(PAGE, 700)], 1000));
        assert!(!shareable(&[at(0, 300), at(PAGE, 700)], 1001));
        assert!(!shareable(&[at(0, 300), at(300, 700)], 0));
        let far = fastcopy::Piece { src: 0x20_0000, dst: 0x90_0000 + 299, len: 10 };
        assert!(!shareable(&[at(0, 300), far], 0));
        assert!(shareable(&[at(0, 299), far], 0));
    }

    #[test]
    fn a_batch_not_shared_goes_range_by_range_in_order_and_a_shared_one_not_again() {
        let ranges = [
            (0x1000, 0x400, Event::TransientRelease),
            (0x9000, 0, Event::TransientRetired),
            (0x1000, 0x400, Event::TransientRetired),
        ];
        let mut sent = Vec::new();
        assert!(!routed(&ranges, |_| false, |a, n, e| sent.push((a, n, e))));
        assert_eq!(sent, ranges.to_vec());
        let mut offered = Vec::new();
        sent.clear();
        assert!(routed(&ranges, |r| {
            offered.extend_from_slice(r);
            true
        }, |a, n, e| sent.push((a, n, e))));
        assert_eq!(offered, ranges.to_vec());
        assert!(sent.is_empty());
    }

    #[test]
    fn only_a_direct_unchecked_batch_of_at_least_min_bytes_is_shared() {
        assert!(shares(0x2000, 0x9000, false, 1000, 1000));
        assert!(shares(0x2000, 0x9000, false, 1001, 1000));
        assert!(!shares(0x2000, 0x9000, false, 999, 1000));
        assert!(!shares(0, 0x9000, false, 1 << 30, 1000));
        assert!(!shares(0x2000, 0, false, 1 << 30, 1000));
        assert!(!shares(0x2000, 0x9000, true, 1 << 30, 1000));
        assert_eq!(batch_bytes(&[(0, usize::MAX, Event::Layer), (0, 5, Event::Layer)]), usize::MAX);
        assert_eq!(batch_bytes(&[(0, 7, Event::Layer), (0, 5, Event::Layer)]), 12);
    }

    #[test]
    fn ranges_wholly_outside_the_heap_meet_nothing_and_copy_nothing() {
        let title = noise(1 << 16, 3);
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let ranges = [
            (start - 4096, 4096, Event::TransientRetired),
            (stop, 1 << 20, Event::TransientRelease),
            (start + 64, 0, Event::TransientRelease),
        ];
        let mut plan = Plan::default();
        assert!(!direct_plan(&ranges, (start, stop, 0x1000), &[], &mut plan));
        assert!(plan.pieces.is_empty() && plan.steps.is_empty());
    }

    #[test]
    fn a_range_under_the_cards_own_memory_is_refused_there_and_counted() {
        let start = 0x100_0000usize;
        let stop = start + 0x10_0000;
        let mapped = 0x900_0000usize;
        let own = [(start + 0x100, start + 0x200), (start + 0x800, start + 0x900)];
        let mut plan = Plan::default();
        assert!(direct_plan(&[(start, 0x1000, Event::TransientRetired)], (start, stop, mapped), &own, &mut plan));
        assert_eq!(
            plan.pieces,
            vec![
                fastcopy::Piece { src: start, dst: mapped, len: 0x100 },
                fastcopy::Piece { src: start + 0x200, dst: mapped + 0x200, len: 0x600 },
                fastcopy::Piece { src: start + 0x900, dst: mapped + 0x900, len: 0x700 },
            ]
        );
        let e = 2 * Event::TransientRetired as usize;
        let (c, n) = (Step::Copy, Step::Count);
        assert_eq!(
            plan.steps,
            vec![c(0), n(e, 1), n(e + 1, 0x100), c(1), n(e, 1), n(e + 1, 0x600), c(2), n(e, 1), n(e + 1, 0x700), n(REFUSED, 1), n(REFUSED + 1, 0x200)]
        );
    }
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;
    use std::sync::{Barrier, mpsc};

    fn isolated() -> std::sync::MutexGuard<'static, ()> {
        let lock = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        flush_all_coalesce();
        lock
    }

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 3)) as u8)).collect()
    }

    fn replay(writes: impl IntoIterator<Item = (usize, usize)>, expected_batches: &[(usize, usize)]) {
        let mut buf = CoalesceBuf::new();
        let mut card = vec![0xa5; 64 * 1024];
        let mut expected = card.clone();
        let mut batches = Vec::new();
        let flush = |buf: &mut CoalesceBuf, card: &mut [u8], batches: &mut Vec<_>| {
            batches.push((buf.run_count, buf.data_used));
            buf.drain_runs(|off, data| card[off..off + data.len()].copy_from_slice(data));
        };
        for (i, (off, n)) in writes.into_iter().enumerate() {
            if !buf.can_fit_data(off, n) {
                flush(&mut buf, &mut card, &mut batches);
                assert_eq!(card, expected);
            }
            let bytes = pattern(n, i as u8);
            expected[off..off + n].copy_from_slice(&bytes);
            buf.insert_with(off, n, |dst, len| unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len) });
        }
        flush(&mut buf, &mut card, &mut batches);
        assert_eq!(batches, expected_batches);
        assert_eq!(card, expected);
    }

    #[test]
    fn coalesce_buf_contiguous_merges_into_single_run() {
        replay((0..16).map(|i| (128 + i * 64, 64)), &[(1, 1024)]);
    }

    #[test]
    fn coalesce_buf_overlapping_overwrites_preserve_exact_order() {
        replay([(100, 128), (132, 64), (196, 64), (240, 60), (80, 70), (1024, 64), (120, 90), (210, 40)],
               &[(4, 200 + 70 + 64 + 130)]);
    }

    #[test]
    fn coalesce_buf_preserves_unannounced_gaps_and_flushes_on_run_overflow() {
        replay((0..=64).map(|i| (i * 256, 64)), &[(64, 4096), (1, 64)]);
    }

    #[test]
    fn coalesce_buf_ring_byte_overflow_flushes_and_preserves_all_bytes() {
        replay((0..70).map(|i| (i * 255, 255)), &[(1, 64 * 255), (1, 6 * 255)]);
    }

    #[test]
    fn empty_drain_waits_for_direct_writers_and_only_the_old_epoch() {
        let _lock = isolated();
        check_handoff();
    }

    fn check_handoff() {
        let before = EPOCH.load(Ordering::SeqCst);
        let old = enter_epoch();
        let (tx, rx) = mpsc::channel();
        let drain = std::thread::spawn(move || tx.send(take_for_send(1).is_none()).unwrap());
        let timeout = std::time::Duration::from_secs(5);
        let start = std::time::Instant::now();
        while EPOCH.load(Ordering::SeqCst) == before || WAITERS.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < timeout);
            std::thread::yield_now();
        }
        assert!(rx.try_recv().is_err());
        let later = enter_epoch();
        dirty();
        drop(old);
        assert!(rx.recv_timeout(timeout).unwrap());
        drain.join().unwrap();
        assert!(queued());
        drop(later);
        assert!(take_for_send(2).is_none());
        assert!(!queued());
    }

    #[test]
    fn fed_endpoint_dispatch_copies_exact_width_and_refuses_uncertified_spans() {
        let mut source = [0u8; 320];
        for (i, b) in source.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut card = [0x77u8; 320];
        let start = source.as_ptr() as usize;
        let mapped = card.as_mut_ptr() as usize;
        let fed = FedEndpoints {
            start,
            stop: start + source.len(),
            mapped,
            kernel: crate::safecopy::FedKernel::select_raw(),
            _reading: None,
        };
        for len in [1, 12, 24, 31, 32, 36, 64, 92, 255, 256] {
            card.fill(0x77);
            assert_eq!(fed.copy(start + 7, (mapped + 7) as *mut u8, len), FedCopy::Copied);
            assert_eq!(&card[7..7 + len], &source[7..7 + len]);
            assert!(card[..7].iter().chain(&card[7 + len..]).all(|&b| b == 0x77));
        }
        card.fill(0x77);
        assert_eq!(fed.copy(start - 1, mapped as *mut u8, 1), FedCopy::Ineligible);
        assert_eq!(fed.copy(start + 319, (mapped + 319) as *mut u8, 2), FedCopy::Ineligible);
        assert_eq!(fed.copy(start, (mapped + 1) as *mut u8, 12), FedCopy::Ineligible);
        assert_eq!(fed.copy(usize::MAX - 1, mapped as *mut u8, 12), FedCopy::Ineligible);
        assert_eq!(fed.copy(start, (usize::MAX - 1) as *mut u8, 12), FedCopy::Ineligible);
        let overlap = FedEndpoints { mapped: start + 1, ..fed };
        assert_eq!(overlap.copy(start, (start + 1) as *mut u8, 12), FedCopy::Ineligible);
        assert!(card.iter().all(|&b| b == 0x77));
    }

    #[test]
    fn fed_endpoint_decommitted_middle_page_view_faults_safely_and_falls_back() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _lock = isolated();
        const PAGE: usize = 4096;
        const LEN: usize = 64 * 1024;
        // SAFETY: Allocate a 64 KiB view-backed region, register it in `titleviews`,
        // then decommit its middle page (matching `safecopy.rs:1786`).
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let start = base as usize;
        let stop = start + LEN;
        unsafe {
            std::ptr::write_bytes(base.cast::<u8>(), 0x5A, LEN);
        }
        crate::titleviews::title_memory_view(start, LEN, start, 0);
        assert!(crate::titleviews::shown(start, LEN));
        assert!(!crate::regions::in_committed_heap(start, LEN));

        // Decommit the middle page while the registered view remains shown.
        assert_ne!(unsafe { VirtualFree((start + PAGE) as *mut _, PAGE, MEM_DECOMMIT) }, 0);

        let mut card = vec![0xCCu8; LEN];
        let mapped = card.as_mut_ptr() as usize;
        let heap = (start, stop, mapped);

        // Actual endpoint acquisition must select the VEH-protected (non-raw) kernel.
        let acquired = FedEndpoints::acquire_for((start, LEN as u64, mapped), heap)
            .expect("shown view-backed fed heap acquires protected endpoint");
        assert!(!acquired.kernel.is_raw(), "view-backed fed endpoint must never bypass VEH");
        drop(acquired);

        // Dispatch a 256-byte direct write crossing the decommitted page boundary:
        // must fault inside VEH, fall back cleanly via `read_or_zero` (zero-filled),
        // and leave neighboring readable pages copyable.
        let mut batch = DirectWriteBatch::default();
        batch.begin();
        batch.copy_with(heap, start, card.as_mut_ptr(), 256, || {
            FedEndpoints::acquire_for((start, LEN as u64, mapped), heap)
        });
        assert!(card[..256].iter().all(|&b| b == 0x5A), "readable first page copied cleanly");

        let cross_off = PAGE - 128;
        batch.copy_with(heap, start + cross_off, unsafe { card.as_mut_ptr().add(cross_off) }, 256, || {
            FedEndpoints::acquire_for((start, LEN as u64, mapped), heap)
        });
        assert!(
            card[cross_off..cross_off + 256].iter().all(|&b| b == 0),
            "256-byte write across decommitted middle page must fault safely and zero-fill",
        );

        let after_off = 2 * PAGE;
        batch.copy_with(heap, start + after_off, unsafe { card.as_mut_ptr().add(after_off) }, 256, || {
            FedEndpoints::acquire_for((start, LEN as u64, mapped), heap)
        });
        assert!(
            card[after_off..after_off + 256].iter().all(|&b| b == 0x5A),
            "readable page after hole still copies cleanly",
        );
        batch.finish();

        crate::watch::title_memory_remapped(start, LEN);
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn fed_endpoint_page_guard_reservation_is_rejected_without_fault() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        let _lock = isolated();
        const GPU_COHERENT: u32 = 0x2_0000;
        const LEN: usize = 64 * 1024;
        // SAFETY: Allocate a live `PAGE_READWRITE | PAGE_GUARD` reservation and
        // register it through `regions::reserved` with `GPU_COHERENT`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        unsafe { base.cast::<u8>().write_bytes(0x5A, LEN) };
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(base, LEN, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);
        let still_guarded = || {
            crate::watch::region(base as usize).is_some_and(|mbi| mbi.Protect & PAGE_GUARD != 0)
        };
        let start = base as usize;
        let stop = start + LEN;
        crate::regions::reserved(
            start,
            LEN,
            MEM_RESERVE | MEM_COMMIT,
            0x183,
            GPU_COHERENT | PAGE_READWRITE | PAGE_GUARD,
            false,
        );
        assert!(!crate::regions::in_committed_heap(start, LEN), "PAGE_GUARD must not enter COMMITTED");
        assert!(crate::regions::meets_guarded(start, 256), "PAGE_GUARD must be flagged by regions");

        let mut card = vec![0xCCu8; LEN];
        let mapped = card.as_mut_ptr() as usize;
        let heap = (start, stop, mapped);

        // Acquisition must reject guarded reservations completely.
        assert!(
            FedEndpoints::acquire_for((start, LEN as u64, mapped), heap).is_none(),
            "PAGE_GUARD reservation must be rejected by FedEndpoints::acquire_for",
        );
        // Ordinary protected/read assembly paths must also reject guarded spans without crashing.
        assert!(!crate::safecopy::copy_known_direct(start as *const u8, card.as_mut_ptr(), 256));
        assert!(!crate::safecopy::read(start as *const u8, card.as_mut_ptr(), 256));

        // DirectWriteBatch dispatch must not crash and must fall back cleanly.
        let mut batch = DirectWriteBatch::default();
        batch.begin();
        batch.copy_with(heap, start, card.as_mut_ptr(), 256, || {
            FedEndpoints::acquire_for((start, LEN as u64, mapped), heap)
        });
        batch.finish();
        assert!(card[..256].iter().all(|&b| b == 0), "guarded span falls back cleanly without faulting");
        assert!(still_guarded(), "the batch fallback must keep PAGE_GUARD");

        let mut probe = [0xEEu8; 8];
        assert!(!p3::read_checked(start, &mut probe), "a p3 probe must refuse a guarded page");
        assert_eq!(probe, [0xEE; 8]);
        assert!(still_guarded(), "the p3 probe must keep PAGE_GUARD");
        card[..256].fill(0xCC);
        read_or_zero(start, card.as_mut_ptr(), 256);
        assert!(card[..256].iter().all(|&b| b == 0));
        assert!(still_guarded(), "the kernel read fallback must keep PAGE_GUARD");
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn direct_batch_drain_joins_out_of_order_old_writers_and_fences_fault_retry() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _lock = isolated();
        let timeout = std::time::Duration::from_secs(5);
        let page = 4096;
        // SAFETY: Reserve two pages and commit only the first. The NT
        // routine can write part of the destination before reading page 2.
        let source = unsafe { VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!source.is_null());
        let committed = unsafe { VirtualAlloc(source, page, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, source);
        unsafe { source.cast::<u8>().write_bytes(0x15, page) };
        let src = source as usize;
        let mut bytes = vec![0x33u8; 2 * page];
        let dest = bytes.as_mut_ptr() as usize;
        let before = EPOCH.load(Ordering::SeqCst);
        let ready = Barrier::new(3);
        let release_first = Barrier::new(2);
        let release_second = Barrier::new(2);
        let (second_done, finished_second) = mpsc::channel();
        let (drained, drain_result) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut batch = DirectWriteBatch::default();
                batch.begin();
                ready.wait();
                release_first.wait();
                // SAFETY: Source and destination are live allocations,
                // and the protected copier handles the uncommitted suffix.
                let plan = Plan {
                    pieces: vec![fastcopy::Piece { src, dst: dest, len: 2 * page }],
                    steps: vec![Step::Copy(0)],
                };
                let copier = Copiers {
                    in_place: copy_in_place_stream,
                    read_or_zero: |_, dst, len| unsafe { dst.write_bytes(0x72, len) },
                };
                static NO_HELPERS: OnceLock<fastcopy::Pool> = OnceLock::new();
                let mut faults = 0;
                land_writeback(&plan, usize::MAX, NO_HELPERS.get_or_init(|| fastcopy::Pool::new(0, Default::default())),
                    copier, |event, n| {
                        if event == FAULTED {
                            faults += n;
                        }
                    });
                assert_eq!(faults, 1);
            });
            scope.spawn(|| {
                let mut batch = DirectWriteBatch::default();
                batch.begin();
                ready.wait();
                release_second.wait();
                drop(batch);
                second_done.send(()).unwrap();
            });
            ready.wait();
            scope.spawn(move || {
                let _drain = DRAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let old = EPOCH.fetch_xor(1, Ordering::SeqCst);
                wait_in_flight(old);
                // SAFETY: All old-bank issuers have retired and no later
                // batch writes this destination.
                let copied = unsafe { std::slice::from_raw_parts(dest as *const u8, 2 * page) };
                drained.send(copied.iter().all(|&b| b == 0x72)).unwrap();
            });
            let start = std::time::Instant::now();
            while EPOCH.load(Ordering::SeqCst) == before || WAITERS.load(Ordering::SeqCst) == 0 {
                assert!(start.elapsed() < timeout);
                std::thread::yield_now();
            }
            let mut new_bank = DirectWriteBatch::default();
            new_bank.begin();
            release_second.wait();
            finished_second.recv_timeout(timeout).unwrap();
            assert!(drain_result.try_recv().is_err());
            release_first.wait();
            assert!(drain_result.recv_timeout(timeout).unwrap());
            assert!(any_in_flight(1 - before));
        });
        DIRECT_DIRTY.store(false, Ordering::Release);
        assert_ne!(unsafe { VirtualFree(source, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn fed_fallback_missing_hooks_pressure_and_card_clipping() {
        const CHILD: &str = "LARP_TEST_HEAPFEED_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", concat!(module_path!(), "::fed_fallback_missing_hooks_pressure_and_card_clipping")
                    .split_once("::").unwrap().1, "--nocapture"])
                .env(CHILD, "1").env("LARP_REBAR_FED_HEAP", "0")
                .env("LARP_HEAP_CHECK", "0").output().unwrap();
            let log = String::from_utf8_lossy(&result.stdout);
            println!("{log}");
            assert!(result.status.success() && log.contains("1 passed"), "{log}{}", String::from_utf8_lossy(&result.stderr));
            return;
        }
        let mut card = [0u8; 64];
        MAPPED_BASE.store(card.as_mut_ptr() as usize, Ordering::Release);
        check_handoff();
        MAPPED_BASE.store(0, Ordering::Release);
        assert!(!feeding(0, 4096));
        hooked();
        assert!(!on() && !feeding(0, 4096));
        NOT_FED.store(false, Ordering::Release);
        let Some((base, fed)) = crate::shadow::copy_memo_precedence_tests::fed_heap() else { return };
        println!("testing DEFAULT staging with a D3D12 device");
        assert_eq!(fed.fed_mapped, 0);
        assert!(!fill(&fed));
        let (first, _) = take_for_send(1).unwrap();
        assert_eq!((first.len(), first[0].at, first[0].len), (1, 0, 4096));
        let start = base as usize;
        let own: Vec<_> = (0..10).map(|i| (start + 16 + 32 * i, start + 32 + 32 * i)).collect();
        cards_own(&own);
        let mut failed = false;
        feed().uploads.staging = Staging::new("test pressure", |_, _| {});
        written_fallback(start, 400, start + 400, Event::Material, |_| {
            assert!(FEED.try_lock().is_ok());
            failed = true;
            None
        });
        assert!(failed && !queued() && take_for_send(2).is_none());
        let title = pattern(400, 17);
        // SAFETY: fed_heap reserved and committed this writable test range.
        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr(), start as *mut u8, title.len()) };
        written(start, title.len(), Event::Material);
        unsafe { std::ptr::write_bytes(start as *mut u8, 0, title.len()) };
        let (batch, _) = take_for_send(3).unwrap();
        assert_eq!(batch.len(), 11);
        assert_eq!(batch.iter().filter(|q| q.counted).count(), 1);
        let mut landed = vec![0xccu8; title.len()];
        for q in batch {
            assert!(q.at + q.len <= landed.len() as u64);
            let mut data = std::ptr::null_mut();
            // SAFETY: the retained upload owns the mapped slice until Unmap.
            unsafe {
                q.buffer.Map(0, None, Some(&mut data)).unwrap();
                std::ptr::copy_nonoverlapping(data.cast::<u8>().add(q.offset as usize),
                    landed.as_mut_ptr().add(q.at as usize), q.len as usize);
                q.buffer.Unmap(0, None);
            }
        }
        let mut expected = title;
        for &(a, b) in &own {
            expected[a - start..b - start].fill(0xcc);
        }
        assert_eq!(landed, expected);
        written(start, 16, Event::Material);
        assert!(take_for_send(4).unwrap().0[0].counted);

        let large = feed().uploads.staging.cut(5 << 20).err().unwrap();
        let mut made = Some(large.make().unwrap());
        feed().uploads.reserve(start, start, start + 16, &mut made, Some(&own)).ok().unwrap().run();
        let (small, _) = take_for_send(5).unwrap();
        assert_eq!((small.len(), small[0].arena, small[0].len), (1, None, 16));
    }

    #[test]
    fn rebar_fast_coalesces_snapshots_handles_range_mismatch_and_explicit_flush() {
        let _lock = isolated();
        let mut title = pattern(64 * 1024, 0x21);
        let mut card_a = vec![0xCCu8; 64 * 1024];
        let mut card_b = vec![0xDDu8; 64 * 1024];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped_a = card_a.as_mut_ptr() as usize;
        let mapped_b = card_b.as_mut_ptr() as usize;

        let before_flushes = COALESCE_FLUSHES.load(Ordering::Relaxed);

        let snapshot_0_1024 = title[0..1024].to_vec();
        for i in 0..16usize {
            let addr = start + i * 64;
            written_rebar_fast(start, stop, mapped_a, addr, addr + 64, Event::WriteBack);
        }
        title[0..1024].fill(0xFF);

        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), before_flushes, "writes must remain buffered");
        assert!(COALESCE_PENDING.load(Ordering::Acquire) != 0, "COALESCE_PENDING must reflect buffered data");
        assert!(queued(), "queued() must return true while coalesce slot is pending");
        assert!(card_a[0..1024].iter().all(|&b| b == 0xCC), "VRAM should not be written before flush");

        flush_current_thread();
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), before_flushes + 1);
        assert_eq!(&card_a[0..1024], &snapshot_0_1024[..]);
        assert!(card_a[1024..2048].iter().all(|&b| b == 0xCC), "untouched bytes must remain sentinel");

        let f1 = COALESCE_FLUSHES.load(Ordering::Relaxed);
        written_rebar_fast(start, stop, mapped_a, start + 4096, start + 4096 + 92, Event::WriteBack);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f1);
        written_rebar_fast(start, stop, mapped_b, start + 8192, start + 8192 + 48, Event::RecordPool);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f1 + 1, "mapping mismatch must flush prior slot");
        assert_eq!(&card_a[4096..4096 + 92], &title[4096..4096 + 92]);
        assert!(card_b[8192..8192 + 48].iter().all(|&b| b == 0xDD), "new write to card_b stays buffered");

        flush_current_thread();
        assert_eq!(&card_b[8192..8192 + 48], &title[8192..8192 + 48]);
    }

    #[test]
    fn rebar_fast_256_byte_bypass_and_overlap_coherence() {
        let _lock = isolated();
        let mut title = pattern(512 * 1024, 0x37);
        let mut card = vec![0xBBu8; 512 * 1024];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;

        let f0 = COALESCE_FLUSHES.load(Ordering::Relaxed);

        written_rebar_fast(start, stop, mapped, start + 0, start + 255, Event::Material);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f0);
        assert!(card[0..255].iter().all(|&b| b == 0xBB));

        let disjoint_off = 16 * 1024;
        written_rebar_fast(start, stop, mapped, start + disjoint_off, start + disjoint_off + 256, Event::WriteBack);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f0, "disjoint >=256 B bypass must not flush unrelated slot");
        assert_eq!(&card[disjoint_off..disjoint_off + 256], &title[disjoint_off..disjoint_off + 256]);
        assert!(card[0..255].iter().all(|&b| b == 0xBB), "unrelated 255 B write remains buffered");
        title[0..256].fill(0x99);
        written_rebar_fast(start, stop, mapped, start + 0, start + 256, Event::WriteBack);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f0 + 1, "overlapping >=256 B bypass must flush colliding slot first");
        assert!(card[0..256].iter().all(|&b| b == 0x99));

        flush_current_thread();
        assert!(card[0..256].iter().all(|&b| b == 0x99));

        let f1 = COALESCE_FLUSHES.load(Ordering::Relaxed);
        written_rebar_fast(start, stop, mapped, start + 64, start + 128, Event::Material);
        title[0..300 * 1024].fill(0x42);
        written_rebar_fast(start, stop, mapped, start, start + 300 * 1024, Event::Flip);
        assert_eq!(COALESCE_FLUSHES.load(Ordering::Relaxed), f1 + 1);
        assert!(card[0..300 * 1024].iter().all(|&b| b == 0x42));
        flush_all_coalesce();
        assert!(card[0..300 * 1024].iter().all(|&b| b == 0x42));
    }

    #[test]
    fn rebar_fast_submit_flushes_parked_non_submitting_worker_thread() {
        let _lock = isolated();
        let title = pattern(16 * 1024, 0x51);
        let mut card = vec![0xAAu8; 16 * 1024];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;

        let (done_tx, done_rx) = mpsc::channel();
        let (exit_tx, exit_rx) = mpsc::channel();

        let worker = std::thread::spawn(move || {
            written_rebar_fast(start, stop, mapped, start + 128, start + 128 + 92, Event::WriteBack);
            written_rebar_fast(start, stop, mapped, start + 4096, start + 4096 + 48, Event::RecordPool);
            done_tx.send(()).unwrap();
            exit_rx.recv().unwrap();
        });
        done_rx.recv().unwrap();
        assert!(COALESCE_PENDING.load(Ordering::Acquire) != 0);
        assert!(queued(), "queued() must see parked worker's pending writes");

        assert!(take_for_send(1).is_none());
        assert_eq!(COALESCE_PENDING.load(Ordering::Acquire), 0);
        assert_eq!(&card[128..128 + 92], &title[128..128 + 92]);
        assert_eq!(&card[4096..4096 + 48], &title[4096..4096 + 48]);
        exit_tx.send(()).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn rebar_fast_thread_exit_drop_flushes_and_reuses_slots_beyond_64_threads() {
        let _lock = isolated();
        let threads = MAX_COALESCE_SLOTS + 16; // 80 sequential threads > 64 slot cap
        let stride = 128usize;
        let title = pattern(threads * stride, 0x73);
        let mut card = vec![0x00u8; threads * stride];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;

        for t in 0..threads {
            let off = t * stride;
            let addr = start + off;
            std::thread::spawn(move || {
                written_rebar_fast(start, stop, mapped, addr, addr + 92, Event::WriteBack);
            })
            .join()
            .expect("worker thread must not panic during TLS Drop flush");
        }

        assert_eq!(COALESCE_PENDING.load(Ordering::Acquire), 0, "all exiting threads must flush on Drop");
        for t in 0..threads {
            let off = t * stride;
            assert_eq!(&card[off..off + 92], &title[off..off + 92], "thread {t} bytes missing after TLS Drop");
            assert!(card[off + 92..off + stride].iter().all(|&b| b == 0x00), "thread {t} gap clobbered");
        }
        for page in 0..=((threads * stride - 1) >> PAGE_SHIFT) {
            assert_eq!(PAGE_OWNER[hash_page(page)].load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn rebar_fast_cross_thread_happens_before_overwrite_never_reorders() {
        let _lock = isolated();
        let mut title = vec![0u8; 8192];
        let mut card = vec![0u8; 8192];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;

        for round in 0..120u8 {
            let (tx1, rx1) = mpsc::channel();
            let (tx2, rx2) = mpsc::channel();
            let off = ((round as usize) % 2) * 4096 + 64;
            let setter_len = if round % 3 == 0 { 512 } else { 128 };
            let old_val = round.wrapping_mul(3).wrapping_add(1);
            let new_val = old_val ^ 0xFF;
            let title_ptr = title.as_mut_ptr() as usize;
            let binder = std::thread::spawn(move || {
                unsafe { std::ptr::write_bytes((title_ptr + off) as *mut u8, old_val, setter_len) };
                written_rebar_fast(start, stop, mapped, start + off, start + off + 128, Event::Material);
                tx1.send(()).unwrap();
                rx2.recv().unwrap();
                flush_current_thread();
            });
            let setter = std::thread::spawn(move || {
                rx1.recv().unwrap();
                unsafe { std::ptr::write_bytes((title_ptr + off) as *mut u8, new_val, setter_len) };
                written_rebar_fast(start, stop, mapped, start + off, start + off + setter_len, Event::Material);
                tx2.send(()).unwrap();
            });
            binder.join().unwrap();
            setter.join().unwrap();
            flush_all_coalesce();
            assert!(
                card[off..off + setter_len].iter().all(|&b| b == new_val),
                "round {round} (setter_len={setter_len}): stale V_old overwrote newer V_new!"
            );
        }
    }

    fn concurrent(threads: usize, work: impl Fn(usize) + Sync) {
        let barrier = Barrier::new(threads);
        let run = |i| {
            barrier.wait();
            work(i);
        };
        std::thread::scope(|scope| {
            for i in 0..threads {
                let run = &run;
                scope.spawn(move || run(i));
            }
        });
        flush_all_coalesce();
        assert_eq!(COALESCE_PENDING.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rebar_fast_8_thread_concurrent_stress_matches_ground_truth() {
        let _lock = isolated();
        const THREADS: usize = 8;
        const REGION: usize = 64 * 1024;
        let title = pattern(THREADS * REGION, 0x19);
        let mut card = vec![0xA5u8; THREADS * REGION];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;
        concurrent(THREADS, |tid| {
            let base = tid * REGION;
            let mut x = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = |m: usize| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x as usize) % m
            };
            let mut cursor = 0usize;
            while cursor < REGION {
                let remain = REGION - cursor;
                let step = match next(5) {
                    0 => remain.min(1 + next(64)),
                    1 => remain.min(92),
                    2 => remain.min(255),
                    3 => remain.min(256 + next(512)),
                    _ => remain.min(48),
                };
                let addr = start + base + cursor;
                written_rebar_fast(start, stop, mapped, addr, addr + step, Event::WriteBack);
                if cursor >= 32 && next(8) == 0 {
                    let ov_len = (REGION - (cursor - 32)).min(96);
                    let ov_addr = start + base + cursor - 32;
                    written_rebar_fast(start, stop, mapped, ov_addr, ov_addr + ov_len, Event::Material);
                }
                if next(32) == 0 {
                    flush_current_thread();
                }
                cursor += step;
            }
            if tid % 2 == 0 {
                flush_current_thread();
            }
        });
        assert_eq!(card, title, "concurrent multi-thread ReBAR output must match title bytes exactly");
    }

    #[test]
    fn rebar_fast_same_page_high_contention_no_deadlock_or_lost_bytes() {
        let _lock = isolated();
        const THREADS: usize = 4;
        const ITERS: usize = 500;
        let mut title = vec![0u8; 8192];
        let mut card = vec![0xFFu8; 8192];
        let start = title.as_ptr() as usize;
        let stop = start + title.len();
        let mapped = card.as_mut_ptr() as usize;
        let title_ptr = title.as_mut_ptr() as usize;
        concurrent(THREADS, |tid| {
            let off_a = tid * 128;
            let off_b = 4096 - 128 + tid * 64; // straddles or borders 4 KiB boundary
            for iter in 0..ITERS {
                let val = ((tid * 53 + iter) & 0xFE) as u8;
                unsafe {
                    std::ptr::write_bytes((title_ptr + off_a) as *mut u8, val, 92);
                    std::ptr::write_bytes((title_ptr + off_b) as *mut u8, val ^ 1, 64);
                }
                written_rebar_fast(start, stop, mapped, start + off_a, start + off_a + 92, Event::WriteBack);
                written_rebar_fast(start, stop, mapped, start + off_b, start + off_b + 64, Event::Material);
            }
        });
        for tid in 0..THREADS {
            let final_val = ((tid * 53 + (ITERS - 1)) & 0xFE) as u8;
            let off_a = tid * 128;
            let off_b = 4096 - 128 + tid * 64;
            assert!(
                card[off_a..off_a + 92].iter().all(|&b| b == final_val),
                "thread {tid} page-0 slice lost final write"
            );
            assert!(
                card[off_b..off_b + 64].iter().all(|&b| b == (final_val ^ 1)),
                "thread {tid} straddle slice lost final write"
            );
        }
    }

    #[test]
    fn writeback_chunk_planner_splits_large_pools_with_disjoint_cache_lines_and_respects_cards_own() {
        let start = 0x1000_0000usize;
        let stop = start + (32 << 20);
        let mapped = 0x2000_0000usize;
        let ranges = [
            (start + 0x1000, 128 << 10),         // pool 0: fh1 (128 KiB)
            (start + (1 << 20), 600 << 10),      // pool 1: fh2 (600 KiB -> splits)
            (start + (3 << 20), 0),              // pool 2: fh3 (empty)
            (start + (4 << 20) + 128, 8 << 20),  // pool 3: gpupool (8 MiB, 128B aligned)
        ];
        // Punch a cards_own hole inside pool 1 to confirm exclusion parity.
        let own = [(start + (1 << 20) + (200 << 10), start + (1 << 20) + (264 << 10))];
        let mut plan = Plan::default();
        let mut paths = [WritebackPath::ZeroLen; 4];
        assert!(plan_writeback_batch(&ranges, (start, stop, mapped), &own, 256 << 10, &mut plan, &mut paths));
        assert_eq!(paths, [
            WritebackPath::FastRebar,
            WritebackPath::FastRebar,
            WritebackPath::ZeroLen,
            WritebackPath::FastRebar,
        ]);
        assert!(plan.pieces.len() >= 30, "expected >=30 chunks for 8.7 MiB, got {}", plan.pieces.len());
        assert!(!fastcopy::shares_cache_line(&plan.pieces));
        assert!(shareable_writeback(&plan.pieces, 128 << 10));

        let total_copied: usize = plan.pieces.iter().map(|p| p.len).sum();
        let expected_bytes = (128 << 10) + ((600 - 64) << 10) + (8 << 20);
        assert_eq!(total_copied, expected_bytes);
    }

    #[test]
    fn writeback_parallel_stream_matches_serial_byte_for_byte_over_multi_mb_pools() {
        let total = 16 << 20; // 16 MiB synthetic R4 slab
        let mut src = vec![0u8; total];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 7) ^ 0x5A) & 0xFF) as u8;
        }
        let mut dst_serial = vec![0xEEu8; total];
        let mut dst_parallel = vec![0xEEu8; total];

        let start = src.as_ptr() as usize;
        let stop = start + total;
        let pools = [
            (start + 0x0000_0080, 384 << 10),          // fh1: 384 KiB (128B aligned)
            (start + 0x0010_0000, 1024 << 10),         // fh2: 1 MiB
            (start + 0x0028_0080, (512 << 10) + 19),     // fh3: 512 KiB + 19 B (unaligned end)
            (start + 0x0040_0000, 12 << 20),           // gpupool: 12 MiB
        ];
        let own = [(start + 0x0014_0000, start + 0x0016_0000)]; // 128 KiB card-owned hole

        // Serial baseline using copy_in_place (matches written_rebar_fast).
        let t_serial = std::time::Instant::now();
        for &(addr, len) in &pools {
            let from = addr.max(start);
            let to = addr.saturating_add(len).min(stop);
            for (a, b) in outside(from, to, &own) {
                let dst = unsafe { dst_serial.as_mut_ptr().add(a - start) };
                assert!(copy_in_place(a, dst, b - a));
            }
        }
        let serial_us = t_serial.elapsed().as_micros();

        // Parallel chunked NT stream path using dedicated 3-helper pool (4 threads total).
        let pool: &'static fastcopy::Pool = Box::leak(Box::new(fastcopy::Pool::new(
            3,
            std::time::Duration::from_micros(20),
        )));
        // Warm helper threads once so benchmark measures steady-state frame copy.
        let mut warm_plan = Plan::default();
        let mut warm_paths = [WritebackPath::ZeroLen; 4];
        plan_writeback_batch(
            &pools,
            (start, stop, dst_parallel.as_mut_ptr() as usize),
            &own,
            256 << 10,
            &mut warm_plan,
            &mut warm_paths,
        );
        let copier = Copiers { in_place: copy_in_place_stream, read_or_zero };
        let _ = land_writeback(&warm_plan, 128 << 10, pool, copier, |_, _| {});
        fence_writes();

        dst_parallel.fill(0xEE);
        let t_par = std::time::Instant::now();
        let mut plan = Plan::default();
        let mut paths = [WritebackPath::ZeroLen; 4];
        assert!(plan_writeback_batch(
            &pools,
            (start, stop, dst_parallel.as_mut_ptr() as usize),
            &own,
            256 << 10,
            &mut plan,
            &mut paths,
        ));
        let mut counted_events = 0u64;
        let mut counted_bytes = 0u64;
        let helped = land_writeback(&plan, 128 << 10, pool, copier, |at, n| {
            if at == 2 * Event::WriteBack as usize {
                counted_events += n;
            } else if at == 2 * Event::WriteBack as usize + 1 {
                counted_bytes += n;
            }
        });
        fence_writes();
        let par_us = t_par.elapsed().as_micros();

        assert_eq!(helped, Some(true), "expected parallel helpers to participate");
        assert_eq!(dst_parallel, dst_serial, "parallel NT writeback bytes diverged from serial");
        // Hole must remain untouched sentinel 0xEE.
        assert!(dst_parallel[0x0014_0000..0x0016_0000].iter().all(|&b| b == 0xEE));
        assert_eq!(counted_events, 5, "fh2 split around hole yields 2 spans + 3 other pools = 5");
        let expected_bytes: usize = pools.iter().map(|p| p.1).sum::<usize>() - (128 << 10);
        assert_eq!(counted_bytes as usize, expected_bytes);
        println!(
            "writeback_parallel_stream_bench: bytes={} serial_us={} parallel_us={} pieces={}",
            expected_bytes, serial_us, par_us, plan.pieces.len()
        );

        // Overlapping pools must refuse parallel dispatch and preserve exact serial overwrite order.
        let overlap_pools = [
            (start + 0x0000_0000, 512 << 10),
            (start + 0x0004_0000, 512 << 10),
        ];
        let mut overlap_plan = Plan::default();
        let mut overlap_paths = [WritebackPath::ZeroLen; 4];
        assert!(plan_writeback_batch(
            &overlap_pools,
            (start, stop, dst_parallel.as_mut_ptr() as usize),
            &[],
            256 << 10,
            &mut overlap_plan,
            &mut overlap_paths,
        ));
        assert!(!shareable_writeback(&overlap_plan.pieces, 128 << 10));
        let overlap_helped = land_writeback(&overlap_plan, 128 << 10, pool, copier, |_, _| {});
        assert_eq!(overlap_helped, None, "overlapping pools must run serially");
    }
}
