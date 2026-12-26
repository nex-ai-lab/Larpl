//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned and uploaded `DEFAULT` copies), placed in shared
//! 4–8 MiB producer-segregated heaps (`f6426ea` + `41441a0` F1/A1 + `f5377c8` #2008).
//!
//! CPU-visible mirrors use their own backing, and
//! small (`<= 48 KiB`) ReBAR `Taken`/`Uploaded` buffers continue using
//! `crate::directslab`. This module covers the remaining `DEFAULT` buffers up
//! to `1 MiB` (`Plan::Owned`, `48 KiB..1 MiB` `Taken`/`Uploaded`, and
//! `Taken` readback buffers `<= 1 MiB`) so they no longer fall back to
//! per-buffer `CreateCommittedResource`.
//!
//! Safety invariants:
//! 1. **F1 Fence Retirement (`41441a0`):** A resource's private COM tag
//!    (`SlotTag`) retires its `Slot` through `crate::host::retire` on final
//!    COM release. Freed sub-ranges are NEVER returned to `ReuseHeap::free`
//!    while any GPU submission could still read or write those bytes.
//! 2. **Multi-Queue Copy Zero-Fill Ordering:** Reused ranges queue a
//!    copy-queue `CopyBufferRegion` zero-fill (`PENDING_ZEROS`) BEFORE the
//!    resource is returned to callers. `Host::flush_slab_zeros` flushes clears
//!    in their own `ExecuteCommandLists` ahead of uploads and marks BOTH
//!    `GRAPHICS` and `COMPUTE` queues (plus `CopyWaits::Untracked` under
//!    `LARP_PRECISE_COPY_WAIT`) as requiring a wait on `copy_fence`.
//! 3. **A1 Ungated Growth (`41441a0`):** Refusing a 4 MiB slab falls back to
//!    dozens of 64 KiB `CreateCommittedResource` allocations, fragmenting WDDM
//!    worse than one placed slab. Budget gating stays opt-in
//!    (`LARP_COPY_SLAB_BUDGET=1`).

use crate::directslab::FreeRuns;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};

/// Legacy bump-mode heap capacity (used only when `LARP_COPY_SLAB_REUSE=0`).
const HEAP: u64 = 16 << 20;
/// Maximum buffer size eligible for placement (`1 MiB`).
pub(crate) const LARGEST: u64 = 1 << 20;
/// D3D12 placed-buffer alignment (`64 KiB`).
const ALIGN: u64 = 1 << 16;
/// Growth slack past twice live copy bytes (`may_grow`).
const SLACK: u64 = 64 << 20;

/// Live copy bytes, published heap bytes, and in-flight reserved heap bytes.
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
    // Includes unpublished heaps during CreateHeap. Never use as a DXGI
    // baseline: the driver may not have allocated them yet.
    reserved: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`/`Counts::reserved`, credited on drop.
struct Book {
    counts: &'static Counts,
    capacity: u64,
    published: bool,
}

impl Drop for Book {
    fn drop(&mut self) {
        if self.published {
            self.counts.kept.fetch_sub(self.capacity, Relaxed);
        }
        self.counts.reserved.fetch_sub(self.capacity, Relaxed);
    }
}

/// Lifetime charge for bump placements (`LARP_COPY_SLAB_REUSE=0`).
/// Reusable slots are owned by the resource's private COM `SlotTag` so
/// descriptor/list pins keep the range live until final COM release + `F1`
/// fence retirement.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

fn fit(next: u64, size: u64, capacity: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= capacity).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with `live`
/// bytes of copies alive and `kept` bytes of heaps reserved/kept.
fn may_grow(live: u64, kept: u64, size: u64, capacity: u64) -> bool {
    kept.saturating_add(capacity)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

const CLASSES: usize = (LARGEST / ALIGN) as usize;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Legacy,
    Owned,
    Uploaded,
}

impl Kind {
    fn bin(self, bytes: u64) -> usize {
        match self {
            Self::Legacy => 0,
            Self::Owned => (bytes / ALIGN - 1) as usize,
            Self::Uploaded => CLASSES + (bytes / ALIGN - 1) as usize,
        }
    }

    // Adapted from #2008: shrink new bump heaps as slack rises.
    fn capacity(self, bytes: u64, slack: u64) -> u64 {
        if matches!(self, Self::Legacy) {
            return HEAP;
        }
        let slots = if slack >= 128 << 20 { 2 } else if slack >= 64 << 20 { 4 } else { 8 };
        bytes * slots.min((2 << 20) / bytes)
    }
}

struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
    last_used: u64,
}

impl<H: Clone> Now<H> {
    fn place(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let (at, end) = fit(self.next, bytes, self.book.capacity)?;
        self.next = end;
        self.last_used = crate::host::moment();
        self.book.counts.live.fetch_add(bytes, Relaxed);
        Some((self.heap.clone(), at, Placed { book: self.book.clone(), bytes }))
    }
}

struct Slabs<H> {
    counts: &'static Counts,
    bins: [Option<Now<H>>; CLASSES * 2],
}

impl<H> Slabs<H> {
    const fn new(counts: &'static Counts) -> Self {
        Self { counts, bins: [const { None }; CLASSES * 2] }
    }
}

/// Bump-mode allocator (`LARP_COPY_SLAB_REUSE=0`). Never holds the lock across
/// `CreateHeap` or final driver heap release.
fn allocate<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    kind: Kind,
    allow: impl FnOnce(u64) -> bool,
    make: impl FnOnce(u64) -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let index = kind.bin(bytes);
    let mut locked = slabs.lock().unwrap_or_else(|e| e.into_inner());
    let counts = locked.counts;
    let bin = &mut locked.bins[index];
    if let Some(hit) = bin.as_mut().and_then(|n| n.place(bytes)) {
        let full = bin.take_if(|n| n.next == n.book.capacity);
        drop(locked);
        drop(full);
        return Some(hit);
    }
    let gone = bin.take().map(|n| n.heap);
    let live = counts.live.load(Relaxed);
    let reserved = counts.reserved.load(Relaxed);
    let capacity = kind.capacity(bytes, reserved.saturating_sub(live));
    let admitted = may_grow(live, reserved, bytes, capacity) && allow(capacity);
    let reservation = admitted.then(|| {
        counts.reserved.fetch_add(capacity, Relaxed);
        Book { counts, capacity, published: false }
    });
    drop(locked);
    drop(gone);
    let mut book = reservation?;
    let heap = make(capacity)?;
    let mut locked = slabs.lock().unwrap_or_else(|e| e.into_inner());
    let bin = &mut locked.bins[index];
    if let Some(hit) = bin.as_mut().and_then(|n| n.place(bytes)) {
        let full = bin.take_if(|n| n.next == n.book.capacity);
        drop(locked);
        drop(full);
        return Some(hit);
    }
    counts.kept.fetch_add(capacity, Relaxed);
    book.published = true;
    let mut now = Now { heap, next: 0, book: Arc::new(book), last_used: 0 };
    let placed = now.place(bytes);
    let replaced = bin.replace(now);
    drop(locked);
    drop(replaced);
    placed
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new(&COUNTS));

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Owned = 0,
    Uploaded = 1,
}

struct ReuseHeap<H> {
    id: u64,
    heap: H,
    size: u64,
    zeroed_hwm: u64,
    free: FreeRuns,
    live_bytes: u64,
    free_bytes: u64,
    empty_since: Option<u64>,
    _book: Book,
}

impl<H> ReuseHeap<H> {
    fn candidate(&self, bytes: u64, can_zero: bool) -> Option<u64> {
        if self.size - self.zeroed_hwm >= bytes {
            return Some(self.zeroed_hwm);
        }
        if !can_zero {
            return None;
        }
        self.free.candidate(bytes)
    }

    fn take(&mut self, offset: u64, bytes: u64) -> bool {
        let needs_zero = offset < self.zeroed_hwm;
        if needs_zero {
            self.free.take_at(offset, bytes);
        } else {
            self.zeroed_hwm += bytes;
        }
        self.empty_since = None;
        self.live_bytes += bytes;
        self.free_bytes -= bytes;
        needs_zero
    }

    fn give(&mut self, offset: u64, bytes: u64) {
        self.free.give(offset, bytes);
        self.live_bytes -= bytes;
        self.free_bytes += bytes;
        if self.live_bytes == 0 {
            self.empty_since = Some(crate::host::moment());
        }
    }
}

struct ReuseSlabs<H> {
    pools: Mutex<[Vec<ReuseHeap<H>>; 2]>,
    counts: &'static Counts,
    over_budget: fn() -> bool,
}

static REUSE_SLABS: ReuseSlabs<ID3D12Heap> = ReuseSlabs::new(&COUNTS, crate::cardmem::tight_over_budget);

fn reuse_capacity(tight: bool) -> u64 {
    if tight { 4 << 20 } else { 8 << 20 }
}

// A1 (`41441a0`): refusing a 4 MiB slab sends each buffer to a separate
// committed allocation, costing more WDDM overhead than growing even under a
// tight budget. Only gate growth when `LARP_COPY_SLAB_BUDGET=1` is explicit.
fn growth_allowed(explicit: bool, cap: u64, may_grow: impl FnOnce(u64) -> bool) -> bool {
    !explicit || may_grow(cap)
}

impl<H> ReuseSlabs<H> {
    const fn new(counts: &'static Counts, over_budget: fn() -> bool) -> Self {
        Self { pools: Mutex::new([Vec::new(), Vec::new()]), counts, over_budget }
    }

    fn sweep(&self, idle: impl Fn(u64) -> bool) {
        let mut gone = Vec::new();
        let Ok(mut pools) = self.pools.try_lock() else { return };
        for pool in pools.iter_mut() {
            gone.extend(pool.extract_if(.., |h| h.empty_since.is_some_and(&idle)));
        }
        drop(pools);
        drop(gone);
    }
}

impl<H: Clone> ReuseSlabs<H> {
    fn allocate(
        &'static self,
        pool: PoolKind,
        size: u64,
        capacity: u64,
        can_zero: bool,
        allow: impl FnOnce(u64) -> bool,
        make: impl FnOnce(u64) -> Option<H>,
    ) -> Option<Slot<H>> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        let place = |heaps: &mut Vec<ReuseHeap<H>>| {
            // Fullest-heap-first drains sparse heaps so they empty and release.
            let (h, offset) = heaps
                .iter_mut()
                .filter(|h| h.free_bytes >= bytes)
                .filter_map(|h| h.candidate(bytes, can_zero).map(|at| (h, at)))
                .min_by_key(|(h, _)| h.free_bytes)?;
            let needs_zero = h.take(offset, bytes);
            counts.live.fetch_add(bytes, Relaxed);
            Some(Slot { slabs: self, pool, heap: h.heap.clone(), heap_id: h.id, offset, bytes, needs_zero })
        };
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = place(&mut pools[pool as usize]) {
            return Some(hit);
        }
        if !may_grow(counts.live.load(Relaxed), counts.reserved.load(Relaxed), bytes, capacity)
            || !allow(capacity)
        {
            return None;
        }
        counts.reserved.fetch_add(capacity, Relaxed);
        let mut book = Book { counts, capacity, published: false };
        drop(pools);
        let heap = make(capacity)?;
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[pool as usize];
        if let Some(hit) = place(heaps) {
            drop(pools);
            drop(heap);
            return Some(hit);
        }
        counts.kept.fetch_add(capacity, Relaxed);
        book.published = true;
        heaps.push(ReuseHeap {
            id: crate::host::fresh_id(),
            heap,
            size: capacity,
            zeroed_hwm: 0,
            free: FreeRuns::default(),
            live_bytes: 0,
            free_bytes: capacity,
            empty_since: None,
            _book: book,
        });
        place(heaps)
    }
}

/// Moved into the COM `SlotTag` on successful placement. Failed resource
/// creation (before any GPU queue can observe the resource) drops the `Slot`
/// synchronously. Once attached to a resource, `SlotTag::release` routes this
/// `Slot` through `crate::host::retire` (F1) so the range cannot be reused or
/// cleared while GPU submissions remain in flight.
struct Slot<H: 'static> {
    slabs: &'static ReuseSlabs<H>,
    pool: PoolKind,
    heap: H,
    heap_id: u64,
    offset: u64,
    bytes: u64,
    needs_zero: bool,
}

impl<H> Drop for Slot<H> {
    fn drop(&mut self) {
        let mut pools = self.slabs.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[self.pool as usize];
        let Some(index) = heaps.iter().position(|h| h.id == self.heap_id) else { return };
        heaps[index].give(self.offset, self.bytes);
        self.slabs.counts.live.fetch_sub(self.bytes, Relaxed);
        if heaps[index].live_bytes != 0 {
            return;
        }
        let other = heaps.iter().position(|h| h.id != self.heap_id && h.live_bytes == 0);
        let gone = other.is_some().then(|| heaps.swap_remove(index));
        drop(pools);
        drop(gone);
        if !(self.slabs.over_budget)() {
            return;
        }
        // Reclaim the last empty spare when tight and over budget, querying
        // cardmem outside the pool lock to preserve lock ordering.
        let mut pools = self.slabs.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[self.pool as usize];
        let spare = heaps.iter().position(|h| h.live_bytes == 0).map(|i| heaps.swap_remove(i));
        drop(pools);
        drop(spare);
    }
}

const SLOT_TAG_GUID: GUID = GUID::from_u128(0x5a91_6b22_1939_4f86_a8da_561b_e265_cd84);

#[repr(C)]
struct SlotTag<H: 'static> {
    methods: &'static IUnknown_Vtbl,
    refs: AtomicU32,
    retire: fn(Slot<H>),
    slot: Slot<H>,
}

impl<H: Send + Sync> SlotTag<H> {
    const METHODS: IUnknown_Vtbl = IUnknown_Vtbl {
        QueryInterface: Self::query,
        AddRef: Self::add_ref,
        Release: Self::release,
    };

    fn unknown(slot: Slot<H>) -> IUnknown {
        Self::unknown_with(slot, crate::host::retire)
    }

    fn unknown_with(slot: Slot<H>, retire: fn(Slot<H>)) -> IUnknown {
        let tag = Box::new(Self {
            methods: &Self::METHODS,
            refs: AtomicU32::new(1),
            retire,
            slot,
        });
        // SAFETY: repr(C) with the IUnknown vtable first, one owned reference.
        unsafe { IUnknown::from_raw(Box::into_raw(tag).cast()) }
    }

    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: the caller supplies a live tag and interface pointers.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Self::add_ref(this);
                *out = this;
                return S_OK;
            }
            *out = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live tag of this vtable's type.
        unsafe { &*this.cast::<Self>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: this call consumes one owned tag reference.
        let left = unsafe { &*this.cast::<Self>() }.refs.fetch_sub(1, AcqRel) - 1;
        if left == 0 {
            // SAFETY: last reference to the Box allocated by unknown.
            let tag = unsafe { Box::from_raw(this.cast::<Self>()) };
            // F1 (`41441a0`): Slot owns both the range and the heap. A new
            // copy-queue clear must wait for every in-flight submission that
            // could still read or write these bytes.
            (tag.retire)(tag.slot);
        }
        left
    }
}

static ZERO_SOURCE: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
static PENDING_ZEROS: Mutex<Vec<(ID3D12Resource, u64)>> = Mutex::new(Vec::new());
static ZEROS_WAITING: AtomicBool = AtomicBool::new(false);

pub(crate) fn zero_source() -> Option<&'static ID3D12Resource> {
    ZERO_SOURCE
        .get_or_init(|| {
            let buffer = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, LARGEST)?;
            crate::host::name(&buffer, || "copy slab zero source".to_owned());
            Some(buffer)
        })
        .as_ref()
}

fn queue_zero<T: Clone>(
    pending: &Mutex<Vec<(T, u64)>>,
    waiting: &AtomicBool,
    needs_zero: bool,
    dst: &T,
    size: u64,
) {
    if needs_zero {
        let mut queue = pending.lock().unwrap_or_else(|e| e.into_inner());
        queue.push((dst.clone(), size));
        waiting.store(true, Release);
    }
}

pub(crate) fn zeros_waiting() -> bool {
    ZEROS_WAITING.load(Acquire)
}

pub(crate) fn take_pending_zeros() -> Vec<(ID3D12Resource, u64)> {
    let mut queue = PENDING_ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    ZEROS_WAITING.store(false, Release);
    std::mem::take(&mut *queue)
}

pub(crate) fn stats() -> (u64, u64) {
    (COUNTS.live.load(Relaxed), COUNTS.kept.load(Relaxed))
}

pub(crate) fn reserved() -> u64 {
    COUNTS.reserved.load(Relaxed)
}

fn trim_idle<H>(slabs: &Mutex<Slabs<H>>, idle: impl Fn(u64) -> bool) {
    let Ok(mut locked) = slabs.try_lock() else { return };
    let mut gone = Vec::new();
    for bin in &mut locked.bins {
        if let Some(now) = bin.take_if(|n| Arc::strong_count(&n.book) == 1 && idle(n.last_used)) {
            gone.push(now);
        }
    }
    drop(locked);
    drop(gone);
}

/// Called by the once-per-second host sweep. External resource references
/// still retain their heap through `poolheap::hold` or their `SlotTag`.
pub(crate) fn sweep() {
    if !enabled() {
        return;
    }
    let Some(f) = crate::cardmem::figures_readonly(false).filter(|f| f.budget != 0) else {
        return;
    };
    let (ms, frames) = if f.used > f.target() {
        (2_000, 60)
    } else if f.tight_budget() {
        (10_000, 300)
    } else {
        return;
    };
    let idle = |stamp| crate::host::long_ago(stamp, ms, frames);
    if reuse_enabled() {
        REUSE_SLABS.sweep(|stamp| f.over_budget() || idle(stamp));
    } else {
        trim_idle(&SLABS, idle);
    }
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(&ON, "LARP_COPY_SLAB", "owned-copy slab heaps")
}

fn reuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(&ON, "LARP_COPY_SLAB_REUSE", "reuse freed copy-slab slots")
}

fn bins_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_off(&ON, "LARP_COPY_SLAB_BINS", "bin bump copy slabs by producer and size")
}

fn budget_gate_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_off(&ON, "LARP_COPY_SLAB_BUDGET", "gate copy slab growth on card budget")
}

pub(crate) fn log_mode() {
    enabled();
    reuse_enabled();
    bins_enabled();
    budget_gate_enabled();
}

impl PoolKind {
    fn place(self, heap: &ID3D12Heap, offset: u64, size: u64) -> Option<ID3D12Resource> {
        let host = crate::host::host()?;
        match self {
            Self::Owned => host.owned_title_buffer(size, Some((heap, offset))),
            Self::Uploaded => host.uav_buffer_from(heap, offset, size),
        }
    }
}

fn reuse_buffer(size: u64, pool: PoolKind) -> Option<ID3D12Resource> {
    let tight = crate::cardmem::tight_budget();
    let slot = REUSE_SLABS.allocate(
        pool,
        size,
        reuse_capacity(tight),
        !matches!(ZERO_SOURCE.get(), Some(None)),
        |cap| growth_allowed(budget_gate_enabled(), cap, crate::cardmem::may_grow),
        make,
    )?;
    let needs_zero = slot.needs_zero;
    if needs_zero {
        zero_source()?;
    }
    let buffer = pool.place(&slot.heap, slot.offset, size)?;
    let unknown = SlotTag::unknown(slot);
    // SAFETY: the resource retains the tag through its final COM release.
    if let Err(error) = unsafe { buffer.SetPrivateDataInterface(&SLOT_TAG_GUID, &unknown) } {
        // Quarantine the range and its heap even if the driver kept a reference.
        std::mem::forget(unknown);
        tracing::warn!(%error, "copy slab tag refused, retiring slot permanently");
        return None;
    }
    // Clear only the resource width. Padding to the next slot is inaccessible.
    // Must happen BEFORE returning the resource so any later submission sees
    // `zeros_waiting() == true`.
    queue_zero(&PENDING_ZEROS, &ZEROS_WAITING, needs_zero, &buffer, size);
    Some(buffer)
}

/// Bump allocations carry a charge. Reusable ones pin their slot through
/// the resource's COM tag until the last reference and GPU fence retire.
pub(crate) fn buffer(size: u64, pool: PoolKind) -> Option<(ID3D12Resource, Option<Placed>)> {
    if !enabled() || size == 0 || size > LARGEST {
        return None;
    }
    let (buffer, charge) = if reuse_enabled() {
        (reuse_buffer(size, pool)?, None)
    } else {
        let kind = match (bins_enabled(), pool) {
            (false, _) => Kind::Legacy,
            (_, PoolKind::Owned) => Kind::Owned,
            (_, PoolKind::Uploaded) => Kind::Uploaded,
        };
        let gate = budget_gate_enabled();
        let allow = |cap| growth_allowed(gate, cap, crate::cardmem::may_grow);
        let (heap, offset, placed) = allocate(&SLABS, size, kind, allow, make)?;
        let buffer = pool.place(&heap, offset, size)?;
        if !crate::poolheap::hold(&buffer, &heap) {
            return None;
        }
        (buffer, Some(placed))
    };
    crate::host::note_buffer("unordered access", &buffer, size);
    Some((buffer, charge))
}

fn make(capacity: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: capacity,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.err(),
                "host copies: no heap to place them in: each is made on its own (said once)"
            )
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    crate::host::name(&heap, || "GPU buffer copies".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + capacity) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy<H: Clone>(
        slabs: &Mutex<Slabs<H>>,
        size: u64,
        make: impl FnOnce() -> Option<H>,
    ) -> Option<(H, u64, Placed)> {
        allocate(slabs, size, Kind::Legacy, |_| true, |_| make())
    }

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    fn reusable<H>(over: fn() -> bool) -> &'static ReuseSlabs<H> {
        Box::leak(Box::new(ReuseSlabs::new(counts(), over)))
    }

    fn slot(slabs: &'static ReuseSlabs<u64>, pool: PoolKind, bytes: u64) -> Slot<u64> {
        slabs
            .allocate(pool, bytes, 4 * ALIGN, true, |_| true, |_| Some(crate::host::fresh_id()))
            .unwrap()
    }

    #[test]
    fn growth_stays_within_twice_the_live_bytes_plus_slack() {
        assert!(may_grow(0, 0, ALIGN, SLACK));
        assert!(!may_grow(0, ALIGN, 0, SLACK));
        assert!(may_grow(ALIGN, SLACK, 0, 2 * ALIGN));
        assert!(!may_grow(ALIGN, SLACK, 0, 2 * ALIGN + 1));
        assert!(may_grow(u64::MAX, u64::MAX, u64::MAX, 1));
    }

    #[test]
    fn reused_slot_queues_zero_and_virgin_slot_does_not() {
        let slabs = reusable(|| false);
        let pending = Mutex::new(Vec::new());
        let waiting = AtomicBool::new(false);
        let first = slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let id = first.heap_id;
        drop(first);
        let tail = slot(slabs, PoolKind::Owned, 2 * ALIGN);
        assert_eq!((tail.heap_id, tail.offset), (id, 2 * ALIGN));
        queue_zero(&pending, &waiting, tail.needs_zero, &tail.offset, tail.bytes);
        assert!(!waiting.load(Acquire));
        // A failed zero-source allocation disables reuse, including holes large enough for the request.
        assert!(
            slabs
                .allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, false, |_| false, |_| unreachable!())
                .is_none()
        );
        let reused = slot(slabs, PoolKind::Owned, ALIGN);
        assert_eq!((reused.heap_id, reused.offset), (id, 0));
        queue_zero(&pending, &waiting, reused.needs_zero, &reused.offset, reused.bytes);
        assert!(waiting.load(Acquire));
        assert_eq!(*pending.lock().unwrap(), [(0, ALIGN)]);
        let split = slot(slabs, PoolKind::Owned, ALIGN);
        assert_eq!((split.heap_id, split.offset, split.needs_zero), (id, ALIGN, true));
    }

    #[test]
    fn slot_tag_f1_retires_before_reuse_until_gpu_fence_signals() {
        // Simulate an in-flight GPU submission holding retired slots until fence completion.
        static PENDING_RETIRE: Mutex<Vec<Slot<u64>>> = Mutex::new(Vec::new());
        fn fake_retire(slot: Slot<u64>) {
            PENDING_RETIRE.lock().unwrap().push(slot);
        }

        let slabs = reusable(|| false);
        let a = slot(slabs, PoolKind::Owned, ALIGN);
        let b = slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let c = slot(slabs, PoolKind::Owned, ALIGN);
        let (id, b_offset) = (b.heap_id, b.offset);

        let resource = SlotTag::unknown_with(b, fake_retire);
        let descriptor = resource.cast::<IUnknown>().unwrap();
        let list_ref = descriptor.clone();
        drop((a, c, resource, descriptor));

        // Still pinned by list_ref: cannot reuse b's 2*ALIGN range.
        assert_eq!(slabs.counts.live.load(Relaxed), 2 * ALIGN);
        assert!(
            slabs
                .allocate(PoolKind::Owned, 2 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                .is_none()
        );

        // Drop final COM ref: F1 MUST queue into retirement instead of freeing immediately!
        drop(list_ref);
        assert_eq!(PENDING_RETIRE.lock().unwrap().len(), 1, "F1 must retire Slot instead of immediate Drop");
        assert_eq!(slabs.counts.live.load(Relaxed), 2 * ALIGN, "slot must remain live while GPU fence is in flight");
        assert!(
            slabs
                .allocate(PoolKind::Owned, 2 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                .is_none(),
            "slot MUST NOT be reused before GPU fence completion"
        );

        // Signal simulated GPU fence and drain retired slots.
        let retired = std::mem::take(&mut *PENDING_RETIRE.lock().unwrap());
        drop(retired);
        assert_eq!(slabs.counts.live.load(Relaxed), 0);

        // Now all 4*ALIGN coalesced and are reusable with needs_zero == true.
        let reused = slabs
            .allocate(PoolKind::Owned, 4 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
            .expect("slot must become reusable after GPU fence signals");
        assert_eq!((reused.heap_id, reused.offset, reused.needs_zero), (id, 0, true));
        assert!(b_offset >= ALIGN);
    }

    #[test]
    fn slot_tag_f1_host_retire_holds_slot_while_submission_is_in_flight() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::slot_tag_f1_host_retire_holds_slot_while_submission_is_in_flight"),
            None,
            || {
                let slabs = reusable(|| false);
                let first = slot(slabs, PoolKind::Owned, 4 * ALIGN);
                let id = first.heap_id;
                let tag = SlotTag::unknown(first);

                let flight = crate::host::test_begin_in_flight();
                drop(tag);
                // Submission is still in flight: SlotTag::release -> host::retire MUST NOT drop Slot yet.
                assert_eq!(slabs.counts.live.load(Relaxed), 4 * ALIGN);
                assert!(
                    slabs
                        .allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                        .is_none(),
                    "in-flight F1 retirement must block premature slot reuse"
                );

                // Completing the flight and burying retired entries releases the slot.
                crate::host::test_finish_in_flight(flight);
                assert_eq!(slabs.counts.live.load(Relaxed), 0);
                let second = slabs
                    .allocate(PoolKind::Owned, 4 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                    .expect("slot reusable after host::bury");
                assert_eq!((second.heap_id, second.offset, second.needs_zero), (id, 0, true));
            },
        );
    }

    #[test]
    fn slot_only_returns_after_last_ref_drop_and_coalesces_off_lock() {
        let slabs = reusable(|| false);
        let a = slot(slabs, PoolKind::Owned, ALIGN);
        let b = slot(slabs, PoolKind::Owned, ALIGN);
        let id = b.heap_id;
        let c = slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let resource = SlotTag::unknown_with(b, drop);
        let descriptor = resource.cast::<IUnknown>().unwrap();
        let list = descriptor.clone();
        drop((a, c, resource, descriptor));
        assert_eq!(slabs.counts.live.load(Relaxed), ALIGN);
        assert!(
            slabs
                .allocate(PoolKind::Owned, 3 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                .is_none()
        );
        drop(list);
        assert_eq!(slabs.counts.live.load(Relaxed), 0);
        let all = slot(slabs, PoolKind::Owned, 4 * ALIGN);
        assert_eq!((all.heap_id, all.offset, all.needs_zero), (id, 0, true));
        slabs.sweep(|_| true);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        drop(all);
        slabs.sweep(|_| false);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        slabs.sweep(|_| true);
        assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
    }

    struct Probe(&'static ReuseSlabs<Arc<Probe>>, Arc<AtomicU64>);

    impl Drop for Probe {
        fn drop(&mut self) {
            assert!(self.0.pools.try_lock().is_ok(), "final heap release under lock");
            self.1.fetch_add(1, Relaxed);
        }
    }

    #[test]
    fn fullest_heap_first_drains_sparse_heaps_and_releases_empty_off_lock() {
        let slabs = reusable(|| false);
        let releases = Arc::new(AtomicU64::new(0));
        let take = |n| {
            slabs
                .allocate(PoolKind::Uploaded, n * ALIGN, 4 * ALIGN, true, |_| true, |_| {
                    Some(Arc::new(Probe(slabs, releases.clone())))
                })
                .unwrap()
        };
        let sparse = take(1);
        let gone = take(3);
        let full = take(3);
        drop(gone);
        let fill = take(1);
        assert_eq!(fill.heap_id, full.heap_id);
        assert_ne!(fill.heap_id, sparse.heap_id);
        drop(sparse);
        assert_eq!(releases.load(Relaxed), 0);
        drop((full, fill));
        assert_eq!(releases.load(Relaxed), 1);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        slabs.sweep(|_| true);
        assert_eq!(releases.load(Relaxed), 2);
        assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
    }

    #[test]
    fn reuse_growth_rolls_back_failure_and_losing_creator_off_lock() {
        let slabs = reusable(|| false);
        let c = slabs.counts;
        let releases = Arc::new(AtomicU64::new(0));
        let make = || Some(Arc::new(Probe(slabs, releases.clone())));
        assert!(slabs.allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, true, |_| true, |_| None).is_none());
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed), c.reserved.load(Relaxed)), (0, 0, 0));
        let mut winner = None;
        let loser = slabs
            .allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, true, |_| true, |_| {
                winner = slabs.allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, true, |_| true, |_| make());
                make()
            })
            .unwrap();
        let winner = winner.unwrap();
        assert_eq!(loser.heap_id, winner.heap_id);
        assert_eq!(releases.load(Relaxed), 1);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed), c.reserved.load(Relaxed)), (2 * ALIGN, 4 * ALIGN, 4 * ALIGN));
        drop((winner, loser));
        assert_eq!(releases.load(Relaxed), 1);
        slabs.sweep(|_| true);
        assert_eq!(releases.load(Relaxed), 2);
        assert_eq!(c.reserved.load(Relaxed), 0);
    }

    #[test]
    fn producer_pools_are_separate_and_over_budget_reclaims_last_empty_spare() {
        let slabs = reusable(|| true);
        let owned = slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let uploaded = slot(slabs, PoolKind::Uploaded, 2 * ALIGN);
        assert_ne!(owned.heap_id, uploaded.heap_id);
        assert_eq!(slabs.counts.kept.load(Relaxed), 8 * ALIGN);
        drop(owned);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        drop(uploaded);
        assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
    }

    #[test]
    fn budget_gate_only_checks_new_heap_growth() {
        let slabs = reusable(|| true);
        for tight in [false, true] {
            let cap = reuse_capacity(tight);
            assert_eq!(cap, if tight { 4 << 20 } else { 8 << 20 });
            let first = slabs
                .allocate(PoolKind::Owned, ALIGN, cap, true, |n| growth_allowed(true, n, |bytes| bytes == cap), Some)
                .unwrap();
            let more = slabs
                .allocate(PoolKind::Owned, ALIGN, cap, true, |_| unreachable!(), |_| unreachable!())
                .unwrap();
            assert_eq!(more.heap_id, first.heap_id);
            drop((first, more));
            assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
        }
    }

    #[test]
    fn tight_over_budget_still_grows_unless_explicitly_gated() {
        let slabs = reusable(|| true);
        let cap = reuse_capacity(true);
        let allocate = |explicit| {
            slabs.allocate(PoolKind::Owned, ALIGN, cap, true, |n| growth_allowed(explicit, n, |_| false), Some)
        };
        assert!(allocate(true).is_none());
        let first = allocate(false).unwrap();
        assert_eq!(first.heap, 4 << 20);
        assert_eq!(slabs.counts.reserved.load(Relaxed), first.heap);
    }

    fn check_zero_fill(pool: PoolKind, pattern: u8, compute: bool) {
        use crate::hostmem::Pool;
        let host = crate::host::host().expect("D3D12 device");
        let (upload, data) = host.upload_buffer(Pool::Copies, LARGEST).unwrap();
        let readback = host.read_back_buffer(Pool::Copies, LARGEST).unwrap();
        // SAFETY: mapped upload is CPU-owned until the first copy.
        unsafe { data.write_bytes(pattern, LARGEST as usize) };
        let check = |expected: u8| {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: the copy helper waits for GPU completion.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), LARGEST as usize);
                let matches = bytes.iter().all(|&v| v == expected);
                readback.Unmap(0, None);
                assert!(matches, "expected every byte to be {expected:#x}");
            }
        };
        let take = || reuse_buffer(LARGEST, pool).unwrap();
        let first = take();
        let _pins: Vec<_> = (1..reuse_capacity(crate::cardmem::tight_budget()) / LARGEST).map(|_| take()).collect();
        assert!(!zeros_waiting());
        // SAFETY: the other placements keep the heap live.
        let address = unsafe { first.GetGPUVirtualAddress() };
        host.slab_test_copy(&upload, &first, LARGEST);
        host.slab_test_copy(&first, &readback, LARGEST);
        check(pattern);
        drop(first);
        let second = take();
        // SAFETY: a live placed buffer.
        assert_eq!(unsafe { second.GetGPUVirtualAddress() }, address);
        assert!(zeros_waiting());
        if compute {
            // Waiting on GRAPHICS first must not consume the COMPUTE wait.
            host.slab_test_compute_read(&second, &readback, LARGEST);
        } else {
            host.slab_test_copy(&second, &readback, LARGEST);
        }
        assert!(!zeros_waiting());
        check(0);
    }

    #[test]
    #[ignore = "requires a D3D12 hardware device, run alone"]
    fn reuse_slot_zero_fill_clears_prior_bytes_on_d3d12() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::reuse_slot_zero_fill_clears_prior_bytes_on_d3d12"),
            None,
            || check_zero_fill(PoolKind::Uploaded, 0xa5, false),
        );
    }

    #[test]
    #[ignore = "requires a D3D12 hardware device, run alone"]
    fn reuse_slot_zero_fill_orders_compute_queue_on_d3d12() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::reuse_slot_zero_fill_orders_compute_queue_on_d3d12"),
            None,
            || check_zero_fill(PoolKind::Owned, 0x5a, true),
        );
    }

    #[test]
    fn class_and_capacity_follow_producer_size_and_slack() {
        for i in 1..=16 {
            let bytes = i * ALIGN;
            assert_eq!(Kind::Owned.bin(bytes), (i - 1) as usize);
            assert_eq!(Kind::Uploaded.bin(bytes), (i - 1) as usize + CLASSES);
            for (gap, slots) in [(0, 8), ((64 << 20) - 1, 8), (64 << 20, 4), (128 << 20, 2), (u64::MAX, 2)] {
                let cap = Kind::Owned.capacity(bytes, gap);
                assert_eq!(cap, Kind::Uploaded.capacity(bytes, gap));
                assert_eq!(cap, slots.min((2 << 20) / bytes) * bytes);
                assert!((2 * bytes..=2 << 20).contains(&cap));
            }
        }
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::new(c));
        let a = legacy(&slabs, 1, || Some(1)).unwrap();
        let b = legacy(&slabs, ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (3 * ALIGN, HEAP));
        assert!(legacy(&slabs, LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.lock().unwrap().bins[0] = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN, HEAP), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1, HEAP), None);
        assert_eq!(fit(HEAP, 1, HEAP), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN, HEAP), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST, HEAP), Some((0, LARGEST)));
    }

    #[test]
    fn concurrent_churn_never_hands_out_overlapping_live_ranges() {
        let slabs = reusable(|| false);
        let live = Arc::new(Mutex::new(std::collections::BTreeSet::<(u64, u64, u64)>::new()));
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let live = live.clone();
                s.spawn(move || {
                    for i in 0..200u64 {
                        let bytes = ALIGN * (1 + (t + i) % 3);
                        let held = slabs
                            .allocate(PoolKind::Owned, bytes, 16 * ALIGN, true, |_| true, |_| Some(crate::host::fresh_id()))
                            .unwrap();
                        let key = (held.heap_id, held.offset, held.offset + held.bytes);
                        {
                            let mut set = live.lock().unwrap();
                            let clash = set.iter().any(|&(h, a, b)| h == key.0 && a < key.2 && key.1 < b);
                            assert!(!clash, "overlapping live range {key:?}");
                            set.insert(key);
                        }
                        std::thread::yield_now();
                        live.lock().unwrap().remove(&key);
                        drop(held);
                    }
                });
            }
        });
        assert_eq!(slabs.counts.live.load(Relaxed), 0);
    }
}
