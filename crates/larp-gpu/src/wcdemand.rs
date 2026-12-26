//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are kept committed up to the LRU budget (64 MiB by default)
//! or given back ([`freeing`]). The process then holds what the title has
//! allocated plus a bounded hot page cache, eliminating kernel commit/decommit
//! churn.
//!
//! By default, non-readback, non-ring `Taken(None)` allocations with no
//! initial data skip eager commit for
//! strictly interior cold 4 KiB pages while boundary pages and pre-committed
//! LRU pages remain committed. Real CPU consumers materialize missing interior
//! pages proactively via [`ensure_committed`], while unexpected first touches
//! commit on demand in the VEH handler.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualQuery,
};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
static FAST: OnceLock<bool> = OnceLock::new();
static LAZY_WIRED: AtomicBool = AtomicBool::new(false);
static LAZY_TAKEN: OnceLock<bool> = OnceLock::new();
static SPARSE_PTR: AtomicPtr<SparsePages> = AtomicPtr::new(std::ptr::null_mut());

#[cfg(test)]
static TEST_LAZY_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
static TEST_KEEP_BUDGET: AtomicUsize = AtomicUsize::new(usize::MAX);
#[cfg(test)]
static TEST_FAULT_RETRIES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

#[cfg(test)]
pub(crate) static TEST_WC_LOCK: Mutex<()> = Mutex::new(());

fn parse_lazy_taken(raw: Option<&str>) -> bool {
    crate::perf_flags::flag_on_default_on(raw)
}

/// Lets a runtime whose buffer creation commits deferred pages use lazy commit; call before [`reserved`].
pub fn wire_lazy_taken() {
    LAZY_WIRED.store(true, Release);
}

/// Lazy interior commit for `Taken(None)` buffers defaults on outside the
/// harvest. Set `LARP_WCDEMAND_LAZY_TAKEN=0` to opt out.
pub fn lazy_taken_enabled() -> bool {
    #[cfg(test)]
    match TEST_LAZY_OVERRIDE.load(Acquire) {
        1 => return false,
        2 => return off_beside_harvest(true),
        _ => {}
    }
    LAZY_WIRED.load(Acquire) && *LAZY_TAKEN.get_or_init(|| {
        let asked = parse_lazy_taken(std::env::var("LARP_WCDEMAND_LAZY_TAKEN").ok().as_deref());
        let on = off_beside_harvest(asked);
        if on {
            tracing::info!(
                "write-combined heap: lazy interior commit for Taken(None) buffers armed (default on, LARP_WCDEMAND_LAZY_TAKEN=0 opts out)"
            );
        } else if !asked && !crate::uma_harvest::on() {
            tracing::info!(
                "write-combined heap: lazy interior commit for Taken(None) buffers disabled (LARP_WCDEMAND_LAZY_TAKEN=0)"
            );
        }
        on
    })
}

fn off_beside_harvest(asked: bool) -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let harvesting = asked && crate::uma_harvest::on();
    if harvesting {
        SAID.call_once(|| {
            tracing::warn!(
                "write-combined heap: LARP_WCDEMAND_LAZY_TAKEN is disabled while the harvest is active \
                 (LARP_UMA_HARVEST or LARP_WRITE_WINDOW_CHECK): every page is committed at its allocation"
            );
        });
    }
    asked && !harvesting
}

struct LazyStats {
    candidates: AtomicU64,
    confirmed: AtomicU64,
    fallback_commits: AtomicU64,
    fallback_commit_pages: AtomicU64,
    avoided_commit_pages: AtomicU64,
    proactive_commits: AtomicU64,
    proactive_commit_pages: AtomicU64,
    veh_commit_pages: AtomicU64,
    veh_faults: AtomicU64,
}

impl LazyStats {
    const fn new() -> Self {
        Self {
            candidates: AtomicU64::new(0),
            confirmed: AtomicU64::new(0),
            fallback_commits: AtomicU64::new(0),
            fallback_commit_pages: AtomicU64::new(0),
            avoided_commit_pages: AtomicU64::new(0),
            proactive_commits: AtomicU64::new(0),
            proactive_commit_pages: AtomicU64::new(0),
            veh_commit_pages: AtomicU64::new(0),
            veh_faults: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    fn reset(&self) {
        self.candidates.store(0, Relaxed);
        self.confirmed.store(0, Relaxed);
        self.fallback_commits.store(0, Relaxed);
        self.fallback_commit_pages.store(0, Relaxed);
        self.avoided_commit_pages.store(0, Relaxed);
        self.proactive_commits.store(0, Relaxed);
        self.proactive_commit_pages.store(0, Relaxed);
        self.veh_commit_pages.store(0, Relaxed);
        self.veh_faults.store(0, Relaxed);
    }
}

static LAZY_STATS: LazyStats = LazyStats::new();

/// Logs the one-line `wcdemand_lazy_taken` exit summary when lazy commit is enabled.
pub fn log_lazy_taken_exit_summary() {
    if !lazy_taken_enabled() {
        return;
    }
    let mib = |pages: u64| (pages * PAGE as u64) as f64 / (1024.0 * 1024.0);
    let live_sparse_pages = sparse_map().map_or(0, |m| m.live_sparse_pages.load(Acquire));
    tracing::info!(
        candidates = LAZY_STATS.candidates.load(Relaxed),
        confirmed = LAZY_STATS.confirmed.load(Relaxed),
        fallback_commits = LAZY_STATS.fallback_commits.load(Relaxed),
        fallback_commit_mib = format_args!("{:.3}", mib(LAZY_STATS.fallback_commit_pages.load(Relaxed))),
        avoided_commit_mib = format_args!("{:.3}", mib(LAZY_STATS.avoided_commit_pages.load(Relaxed))),
        proactive_commits = LAZY_STATS.proactive_commits.load(Relaxed),
        proactive_commit_mib = format_args!("{:.3}", mib(LAZY_STATS.proactive_commit_pages.load(Relaxed))),
        veh_commit_mib = format_args!("{:.3}", mib(LAZY_STATS.veh_commit_pages.load(Relaxed))),
        veh_faults = LAZY_STATS.veh_faults.load(Relaxed),
        live_sparse_mib = format_args!("{:.3}", mib(live_sparse_pages)),
        refused_uploads = crate::wcheap::refused_uploads(),
        "wcdemand_lazy_taken"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageState {
    Reserved,
    Sparse,
    Touched,
    Committed,
    Stray,
    Moving,
}

const CLAIM_MAX: u64 = 0xFFFF;
const STATE_SHIFT: u32 = 16;
const CLOSED: u64 = 1 << 19;
const GENERATION_SHIFT: u32 = 20;
const GEN_MASK: u64 = u64::MAX >> GENERATION_SHIFT;
const FIRST_GENERATION: u64 = 1;
const FAULT_RETRIES: u32 = 1 << 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageWord(u64);

impl PageWord {
    #[inline]
    fn claims(self) -> u64 {
        self.0 & CLAIM_MAX
    }

    #[inline]
    fn identity(self) -> u64 {
        (self.0 & !CLOSED) >> STATE_SHIFT
    }

    #[inline]
    fn generation(self) -> u64 {
        self.0 >> GENERATION_SHIFT
    }

    #[inline]
    fn retiring(self) -> bool {
        self.0 & CLOSED != 0 || self.state() == PageState::Moving
    }

    #[inline]
    fn closed(self) -> Self {
        Self(self.0 | CLOSED)
    }

    #[inline]
    fn reopened(self) -> Self {
        Self(self.0 & !CLOSED)
    }

    #[inline]
    fn claimed(self) -> Option<Self> {
        (!self.retiring() && self.claims() < CLAIM_MAX).then(|| Self(self.0 + 1))
    }

    #[inline]
    fn state(self) -> PageState {
        match self.identity() & 0x7 {
            1 => PageState::Sparse,
            2 => PageState::Touched,
            3 => PageState::Committed,
            4 => PageState::Stray,
            5 => PageState::Moving,
            _ => PageState::Reserved,
        }
    }

    #[inline]
    fn deferred_by(self, generation: u64) -> bool {
        self.identity() == self.entering(PageState::Sparse, generation).identity()
    }

    #[inline]
    fn entering(self, state: PageState, generation: u64) -> Self {
        Self((generation << GENERATION_SHIFT) | ((state as u64) << STATE_SHIFT) | self.claims())
    }

    #[inline]
    fn published(self, state: PageState, generation: u64) -> Self {
        Self(self.entering(state, generation).0 | (self.0 & CLOSED))
    }

    #[inline]
    fn touched(self) -> Self {
        self.published(PageState::Touched, self.generation())
    }
}

enum Admission {
    Pinned { word: PageWord, waited: bool },
    Refused,
    Unsettled,
}

fn back_off(waits: u32) {
    match waits {
        0..=64 => std::hint::spin_loop(),
        65..=1024 => std::thread::yield_now(),
        _ => std::thread::sleep(std::time::Duration::from_micros(100)),
    }
}

struct SparsePages {
    base: usize,
    end: usize,
    page_count: usize,
    words: Box<[AtomicU64]>,
    live_sparse_pages: AtomicU64,
}

impl SparsePages {
    fn new(base: usize, len: usize) -> Self {
        let page_count = len / PAGE;
        Self {
            base,
            end: base.saturating_add(page_count.saturating_mul(PAGE)),
            page_count,
            words: (0..page_count).map(|_| AtomicU64::new(0)).collect(),
            live_sparse_pages: AtomicU64::new(0),
        }
    }

    #[inline]
    fn page_index(&self, addr: usize) -> Option<usize> {
        if addr < self.base || addr >= self.end {
            return None;
        }
        let idx = (addr - self.base) / PAGE;
        (idx < self.page_count).then_some(idx)
    }

    fn indices(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        let index = |at: usize| (at.clamp(self.base, self.end) - self.base) / PAGE;
        index(from)..index(to)
    }

    #[inline]
    fn load(&self, idx: usize) -> PageWord {
        PageWord(self.words[idx].load(Acquire))
    }

    fn admit_fault(&self, idx: usize, retries: u32) -> Admission {
        let mut waited = false;
        for waits in 0..retries {
            match self.try_admit(idx, &mut waited, false) {
                Admission::Unsettled => back_off(waits),
                settled => return settled,
            }
        }
        #[cfg(test)]
        probe::reach(probe::Point::BudgetSpent, self.base + idx * PAGE);
        self.try_admit(idx, &mut waited, true)
    }

    fn try_admit(&self, idx: usize, waited: &mut bool, last: bool) -> Admission {
        let word = self.load(idx);
        if word.retiring() {
            #[cfg(test)]
            if !*waited {
                probe::WAITING.fetch_add(1, AcqRel);
            }
            *waited = true;
            return Admission::Unsettled;
        }
        if (*waited || last) && word.state() == PageState::Reserved {
            return Admission::Refused;
        }
        let Some(claimed) = word.claimed() else { return Admission::Refused };
        #[cfg(test)]
        probe::outrun(self.base + idx * PAGE, &self.words[idx]);
        if self.swap(idx, word, claimed) {
            Admission::Pinned { word, waited: *waited }
        } else {
            Admission::Unsettled
        }
    }

    #[inline]
    fn unpin(&self, idx: usize) {
        self.words[idx].fetch_sub(1, Release);
    }

    fn swap(&self, idx: usize, from: PageWord, to: PageWord) -> bool {
        if self.words[idx].compare_exchange(from.0, to.0, AcqRel, Acquire).is_err() {
            return false;
        }
        if from.state() == PageState::Sparse && to.state() != PageState::Sparse {
            #[cfg(test)]
            probe::reach(probe::Point::SparseCleared, self.base + idx * PAGE);
            self.live_sparse_pages.fetch_sub(1, Release);
        }
        true
    }

    fn advance(&self, idx: usize, next: impl Fn(PageWord) -> Option<PageWord>) -> Option<PageWord> {
        loop {
            let word = self.load(idx);
            let to = next(word)?;
            if self.swap(idx, word, to) {
                return Some(word);
            }
        }
    }

    fn settle(&self, idx: usize, next: impl Fn(PageWord) -> PageWord) -> PageWord {
        let mut waits = 0u32;
        loop {
            let word = self.load(idx);
            if word.claims() == 0 {
                let to = next(word.reopened());
                if to == word || self.swap(idx, word, to) {
                    return word.reopened();
                }
            } else if !word.retiring() {
                self.swap(idx, word, word.closed());
            } else {
                waits = waits.saturating_add(1);
                back_off(waits);
            }
        }
    }

    fn defer(&self, page: usize, generation: u64) -> bool {
        let Some(idx) = self.page_index(page) else { return false };
        let word = self.load(idx);
        if word.claims() != 0 || word.state() != PageState::Reserved || generation >= GEN_MASK {
            return false;
        }
        self.live_sparse_pages.fetch_add(1, Release);
        #[cfg(test)]
        probe::reach(probe::Point::BeforeSparsePublished, page);
        let deferred = self.swap(idx, word, word.entering(PageState::Sparse, generation));
        if !deferred {
            self.live_sparse_pages.fetch_sub(1, Release);
        }
        deferred
    }

    fn claim_deferred(&self, page: usize, generation: u64) -> bool {
        self.page_index(page).is_some_and(|idx| {
            self.advance(idx, |word| word.claimed().filter(|_| word.deferred_by(generation))).is_some()
        })
    }

    fn publish_touch(&self, idx: usize) -> bool {
        self.advance(idx, |word| match word.state() {
            PageState::Sparse => Some(word.touched()),
            PageState::Reserved => Some(word.published(PageState::Stray, 0)),
            _ => None,
        })
        .is_some_and(|was| was.state() == PageState::Sparse)
    }

    fn begin_commit(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.settle(idx, |word| match word.state() {
                PageState::Committed => word,
                _ => word.entering(PageState::Moving, 0),
            });
        }
    }

    fn abandon_move(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.advance(idx, |word| {
                (word.state() == PageState::Moving).then(|| word.entering(PageState::Stray, 0))
            });
        }
    }

    fn finish_commit(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.advance(idx, |word| {
                (!matches!(word.state(), PageState::Sparse | PageState::Committed))
                    .then(|| word.entering(PageState::Committed, word.generation()))
            });
        }
    }

    fn begin_decommit(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.settle(idx, |word| word.entering(PageState::Moving, 0));
        }
    }

    fn finish_decommit(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.advance(idx, |word| {
                (word.state() == PageState::Moving).then(|| word.entering(PageState::Reserved, 0))
            });
        }
    }

    fn retire_deferred(&self, from: usize, to: usize) {
        for idx in self.indices(from, to) {
            self.settle(idx, |word| match word.state() {
                PageState::Sparse => word.entering(PageState::Reserved, 0),
                _ => word,
            });
        }
    }

    #[inline]
    fn is_sparse_addr(&self, addr: usize) -> bool {
        self.page_index(addr).is_some_and(|idx| self.load(idx).state() == PageState::Sparse)
    }

    fn overlaps_sparse(&self, at: usize, len: usize) -> bool {
        if len == 0 || self.live_sparse_pages.load(Acquire) == 0 {
            return false;
        }
        let end = at.saturating_add(len);
        let lo = at.max(self.base);
        let hi = end.min(self.end);
        if lo >= hi {
            return false;
        }
        let first = (lo - self.base) / PAGE;
        let last = (hi - 1 - self.base) / PAGE;
        (first..=last).any(|idx| self.load(idx).state() == PageState::Sparse)
    }

    fn count_sparse(&self, from: usize, to: usize) -> u64 {
        self.indices(from, to).filter(|&idx| self.load(idx).state() == PageState::Sparse).count() as u64
    }
}

fn page_runs(from: usize, to: usize, mut wanted: impl FnMut(usize) -> bool) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut run_start: Option<usize> = None;
    for p in (from..to).step_by(PAGE) {
        match (run_start, wanted(p)) {
            (None, true) => run_start = Some(p),
            (Some(rs), false) => {
                runs.push((rs, p));
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(rs) = run_start {
        runs.push((rs, to));
    }
    runs
}

#[inline]
fn sparse_map() -> Option<&'static SparsePages> {
    let ptr = SPARSE_PTR.load(Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `SPARSE_PTR` points to a leaked `Box<SparsePages>` alive for
        // the lifetime of the reservation (and never freed while referenced).
        Some(unsafe { &*ptr })
    }
}

/// Whether any byte of `[at, at + len)` overlaps a currently-uncommitted
/// deferred WC page. Lock-free; fast-exits in one atomic load when inactive.
#[inline]
pub(crate) fn overlaps_sparse(at: usize, len: usize) -> bool {
    let Some(map) = sparse_map() else {
        return false;
    };
    map.overlaps_sparse(at, len)
}

#[derive(Clone, Copy, Debug)]
struct PendingDefer {
    at: usize,
    len: usize,
    generation: u64,
    accepted: Option<(usize, usize)>,
    rejected: bool,
}

#[derive(Clone, Copy, Debug)]
struct DeferTls {
    create_depth: u32,
    alloc_armed: bool,
    expected_len: usize,
    pending: Option<PendingDefer>,
}

impl DeferTls {
    const fn new() -> Self {
        Self {
            create_depth: 0,
            alloc_armed: false,
            expected_len: 0,
            pending: None,
        }
    }
}

thread_local! {
    static DEFER_TLS: Cell<DeferTls> = const { Cell::new(DeferTls::new()) };
}

/// RAII scope guarding a single `gbuf_create_resource` call on the current thread.
/// Tracks nesting depth so nested creations never defer, and guarantees fallback
/// commit on early return or unwind if a pending deferral was never confirmed.
pub struct CreateGuard {
    active: bool,
}

/// Enters a depth-aware creation scope for `gbuf_create_resource`.
/// Zero-cost when `LARP_WCDEMAND_LAZY_TAKEN` is off.
pub fn enter_create_scope() -> CreateGuard {
    if !lazy_taken_enabled() {
        return CreateGuard { active: false };
    }
    let outer_pending = DEFER_TLS.with(|cell| {
        let mut tls = cell.get();
        tls.create_depth = tls.create_depth.saturating_add(1);
        let mut flush = None;
        if tls.create_depth > 1 {
            // Nested creation: never allow deferral, and eagerly commit any
            // unconfirmed outer pending allocation before inner creation touches TLS.
            tls.alloc_armed = false;
            tls.expected_len = 0;
            flush = tls.pending.take();
        }
        cell.set(tls);
        flush
    });
    if let Some(p) = outer_pending
        && !fallback_commit_token(p)
    {
        store_pending(PendingDefer { rejected: p.accepted.is_none(), ..p });
    }
    CreateGuard { active: true }
}

impl Drop for CreateGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let leftover = DEFER_TLS.with(|cell| {
            let mut tls = cell.get();
            tls.create_depth = tls.create_depth.saturating_sub(1);
            if tls.create_depth == 0 {
                tls.alloc_armed = false;
                tls.expected_len = 0;
                let pending = tls.pending.take();
                cell.set(tls);
                pending
            } else {
                cell.set(tls);
                None
            }
        });
        if let Some(p) = leftover {
            fallback_commit_token(p);
        }
    }
}

/// RAII one-shot defer scope wrapping the exact `alloc_gpu_memory` call inside
/// `gbuf_create_resource`. Always disarms on drop.
pub struct AllocDeferGuard {
    armed: bool,
}

/// Arms one-shot interior-page deferral for the immediately following
/// `alloc_gpu_memory` call at creation depth 1.
/// `expected_len` is the exact size that call asks of the heap's allocator.
pub fn arm_alloc_defer(expected_len: usize) -> AllocDeferGuard {
    if !lazy_taken_enabled() || expected_len < PAGE {
        return AllocDeferGuard { armed: false };
    }
    let armed = DEFER_TLS.with(|cell| {
        let mut tls = cell.get();
        if tls.create_depth == 1 && !tls.alloc_armed && tls.pending.is_none() {
            tls.alloc_armed = true;
            tls.expected_len = expected_len;
            cell.set(tls);
            true
        } else {
            false
        }
    });
    AllocDeferGuard { armed }
}

impl AllocDeferGuard {
    /// Ends the scope with the address the wrapped call returned; a deferral
    /// made for any other allocation is committed at once.
    pub fn returned(self, memory: usize) {
        let armed = self.armed;
        drop(self);
        if armed
            && let Some(p) = take_pending()
        {
            if p.at == memory {
                store_pending(p);
            } else {
                reject_token(p);
            }
        }
    }
}

impl Drop for AllocDeferGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        DEFER_TLS.with(|cell| {
            let mut tls = cell.get();
            tls.alloc_armed = false;
            tls.expected_len = 0;
            cell.set(tls);
        });
    }
}

fn consume_alloc_defer(len: usize) -> bool {
    if !lazy_taken_enabled() {
        return false;
    }
    DEFER_TLS.with(|cell| {
        let mut tls = cell.get();
        if tls.create_depth == 1 && tls.alloc_armed && len == tls.expected_len && tls.pending.is_none() {
            tls.alloc_armed = false;
            tls.expected_len = 0;
            cell.set(tls);
            true
        } else {
            false
        }
    })
}

fn store_pending(p: PendingDefer) {
    DEFER_TLS.with(|cell| {
        let mut tls = cell.get();
        tls.pending = Some(p);
        cell.set(tls);
    });
}

fn take_pending() -> Option<PendingDefer> {
    DEFER_TLS.with(|cell| {
        let mut tls = cell.get();
        if tls.create_depth > 1 {
            return None;
        }
        let p = tls.pending.take();
        cell.set(tls);
        p
    })
}

fn deferred_bounds(p: &PendingDefer) -> Option<(usize, usize)> {
    live().ranges.get(&p.at).filter(|r| r.generation == p.generation)?.sparse_bounds
}

/// Called by `wcheap::registering` when the creation under way on this thread
/// is accepted as an owned, non-ring, no-initial-data, non-readback `Taken(None)`
/// allocation at `[start, start + reg_len)`.
pub(crate) fn confirm_pending_taken(start: usize, reg_len: usize) -> bool {
    let Some(mut p) = take_pending() else {
        return true;
    };
    let valid_span = (!p.rejected && p.at == start && reg_len > 0 && reg_len <= p.len)
        .then(|| interior_pages(start, reg_len))
        .flatten();
    let Some((reg_lo, reg_hi)) = valid_span else {
        return reject_token(p);
    };
    let (Some(map), Some((s_lo, s_hi))) = (sparse_map(), deferred_bounds(&p)) else {
        return true;
    };
    let (keep_lo, keep_hi) = (s_lo.max(reg_lo), s_hi.min(reg_hi));
    if keep_lo >= keep_hi {
        return reject_token(p);
    }
    let padding = [(s_lo, keep_lo), (keep_hi, s_hi)];
    if padding.iter().any(|&(lo, hi)| lo < hi) {
        materialize(map, &padding.map(|(lo, hi)| Span { at: p.at, generation: p.generation, lo, hi }));
    }
    if padding.iter().any(|&(lo, hi)| map.overlaps_sparse(lo, hi - lo)) {
        return reject_token(p);
    }
    if let Some(range) = live().ranges.get_mut(&p.at).filter(|r| r.generation == p.generation) {
        range.sparse_bounds = Some((keep_lo, keep_hi));
    }
    p.accepted = Some((start, reg_len));
    store_pending(p);
    true
}

/// Immediately commits any pending deferred interior pages on this thread
/// (used on rejected takes, readbacks, rings, borrowed/piece overlaps, or
/// D3D-free creations).
pub fn reject_pending() -> bool {
    take_pending().is_none_or(reject_token)
}

fn reject_token(p: PendingDefer) -> bool {
    let committed = fallback_commit_token(p);
    if !committed {
        store_pending(PendingDefer { accepted: None, rejected: true, ..p });
    }
    committed
}

/// Whether the creation under way on this thread may hand out its memory: its
/// deferral was accepted, or every page it deferred is committed by now.
pub fn creation_committed() -> bool {
    let Some(p) = take_pending() else {
        return true;
    };
    if p.accepted.is_some_and(|(start, reg_len)| crate::regions::in_taken(start, reg_len)) {
        store_pending(p);
        return true;
    }
    reject_token(p)
}

/// Called by `wcheap::create_ended(ok)` to either finalize an accepted
/// `Taken(None)` deferral or fallback-commit any unconfirmed pending pages.
pub(crate) fn finalize_create(ok: bool) -> bool {
    let Some(p) = take_pending() else {
        return true;
    };
    if ok
        && let Some((start, reg_len)) = p.accepted
        && crate::regions::in_taken(start, reg_len)
    {
        if let (Some((s_lo, s_hi)), Some(map)) = (deferred_bounds(&p), sparse_map()) {
            LAZY_STATS.confirmed.fetch_add(1, Relaxed);
            LAZY_STATS.avoided_commit_pages.fetch_add(map.count_sparse(s_lo, s_hi), Relaxed);
        }
        return true;
    }
    fallback_commit_token(p)
}

fn fallback_commit_token(p: PendingDefer) -> bool {
    let (Some(map), Some((lo, hi))) = (sparse_map(), deferred_bounds(&p)) else {
        return true;
    };
    let committed = materialize(map, &[Span { at: p.at, generation: p.generation, lo, hi }]);
    if committed > 0 {
        LAZY_STATS.fallback_commits.fetch_add(1, Relaxed);
        LAZY_STATS.fallback_commit_pages.fetch_add(committed as u64, Relaxed);
    }
    let mut state = live();
    let Live { ranges, kept, .. } = &mut *state;
    let Some(range) = ranges.get_mut(&p.at).filter(|r| r.generation == p.generation) else {
        return true;
    };
    if map.overlaps_sparse(lo, hi - lo) {
        return false;
    }
    with_kept(FAST.get().copied().unwrap_or(false), kept, |kept| credit_touched(map, kept, range, lo, hi));
    range.sparse_bounds = None;
    true
}

#[derive(Clone, Copy)]
struct Span {
    at: usize,
    generation: u64,
    lo: usize,
    hi: usize,
}

fn materialize(map: &SparsePages, spans: &[Span]) -> usize {
    let mut committed = 0;
    for span in spans {
        #[cfg(test)]
        probe::reach(probe::Point::BeforeClaim, span.lo);
        for (from, to) in page_runs(span.lo, span.hi, |page| map.claim_deferred(page, span.generation)) {
            committed += commit_claimed(map, from, to);
        }
    }
    let fast = FAST.get().copied().unwrap_or(false);
    let mut state = live();
    let Live { ranges, kept, .. } = &mut *state;
    with_kept(fast, kept, |kept| {
        for span in spans {
            if let Some(range) = ranges.get_mut(&span.at).filter(|r| r.generation == span.generation) {
                credit_touched(map, kept, range, span.lo, span.hi);
            }
        }
    });
    committed
}

fn commit_claimed(map: &SparsePages, from: usize, to: usize) -> usize {
    #[cfg(test)]
    probe::reach(probe::Point::AfterClaim, from);
    let done = commit_pages(from, to, "deferred pages");
    let mut committed = 0;
    for idx in map.indices(from, to) {
        if done && map.publish_touch(idx) {
            committed += 1;
        }
        map.unpin(idx);
    }
    committed
}

fn credit_touched(map: &SparsePages, kept: &mut Kept, range: &mut LiveRange, lo: usize, hi: usize) {
    let mut added = 0u64;
    for page in (lo..hi).step_by(PAGE) {
        let touched = map.page_index(page).is_some_and(|idx| map.load(idx).state() == PageState::Touched);
        if touched && absorb_commit(map, kept, page) {
            added += PAGE as u64;
        }
    }
    if added > 0 {
        range.credited += added;
        let now = COUNTS[0].fetch_add(added, Relaxed) + added;
        COUNTS[1].fetch_max(now, Relaxed);
    }
}

fn absorb_commit(map: &SparsePages, kept: &mut Kept, page: usize) -> bool {
    let Some(idx) = map.page_index(page) else {
        return kept.is_committed(page);
    };
    match map.load(idx).state() {
        PageState::Touched => {}
        PageState::Stray => {
            map.settle(idx, |word| word.entering(PageState::Moving, 0));
            if query_page_state(page).is_none_or(|(state, _)| state != MEM_COMMIT) {
                map.finish_decommit(page, page + PAGE);
                return false;
            }
        }
        _ => return kept.is_committed(page),
    }
    map.finish_commit(page, page + PAGE);
    kept.mark(page, page + PAGE, true);
    true
}

fn commit_pages(from: usize, to: usize, what: &'static str) -> bool {
    let started = std::time::Instant::now();
    let done = host_commit(from, to - from, PROTECT.load(Relaxed) as u32);
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    if !done {
        let error = std::io::Error::last_os_error();
        let refused = COUNTS[3].fetch_add(1, Relaxed) + 1;
        if refused.is_power_of_two() {
            tracing::error!(
                at = format_args!("{from:#x}"),
                len = to - from,
                what,
                refused,
                %error,
                "write-combined heap: a commit was refused"
            );
        }
    }
    done
}

fn host_commit(from: usize, len: usize, protect: u32) -> bool {
    #[cfg(test)]
    if probe::refuses(from, from + len) {
        return false;
    }
    !unsafe { VirtualAlloc(from as *const _, len, MEM_COMMIT, protect) }.is_null()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Uncovered {
    pub(crate) committed: usize,
}

#[inline]
pub(crate) fn any_sparse() -> bool {
    sparse_map().is_some_and(|map| map.live_sparse_pages.load(Acquire) != 0)
}

/// Proactively commits any owned deferred sparse pages overlapping
/// `[at, at + len)` in coalesced runs, off GPU locks and off `LIVE`.
///
/// Fast-exits in one atomic load when no sparse pages exist.
/// `Ok` only when no page of the span is left deferred, with the number of
/// pages newly committed by this call.
pub(crate) fn ensure_committed(at: usize, len: usize) -> Result<usize, Uncovered> {
    let Some(map) = sparse_map() else {
        return Ok(0);
    };
    if !map.overlaps_sparse(at, len) {
        return Ok(0);
    }
    let req_from = at & !(PAGE - 1);
    let Some(req_to) = at.checked_add(len).and_then(|end| end.checked_next_multiple_of(PAGE)) else {
        return Err(Uncovered { committed: 0 });
    };
    let spans: Vec<Span> = {
        let state = live();
        let pred = state
            .ranges
            .range(..req_from)
            .next_back()
            .filter(|(a, r)| a.saturating_add(r.len) > at);
        pred.into_iter()
            .chain(state.ranges.range(req_from..req_to))
            .filter_map(|(&r_at, r)| {
                let (s_lo, s_hi) = r.sparse_bounds?;
                let (lo, hi) = (s_lo.max(req_from), s_hi.min(req_to));
                (lo < hi).then_some(Span { at: r_at, generation: r.generation, lo, hi })
            })
            .collect()
    };
    let committed = materialize(map, &spans);
    if committed > 0 {
        LAZY_STATS.proactive_commits.fetch_add(1, Relaxed);
        LAZY_STATS.proactive_commit_pages.fetch_add(committed as u64, Relaxed);
    }
    if map.overlaps_sparse(at, len) {
        return Err(Uncovered { committed });
    }
    Ok(committed)
}

/// Strictly interior full 4 KiB pages of `[at, at + len)`, excluding any
/// partial leading/trailing boundary pages.
fn interior_pages(at: usize, len: usize) -> Option<(usize, usize)> {
    let end = at.checked_add(len)?;
    let lo = at.checked_add(PAGE - 1)? & !(PAGE - 1);
    let hi = end & !(PAGE - 1);
    (lo < hi).then_some((lo, hi))
}

/// Strictly interior full 4 KiB pages of `[at, at + len)` that no other live
/// range in `ranges` reaches.
fn exclusive_interior(ranges: &BTreeMap<usize, LiveRange>, at: usize, len: usize) -> Option<(usize, usize)> {
    let (int_lo, int_hi) = interior_pages(at, len)?;
    let below = ranges
        .range(..at)
        .next_back()
        .map_or(0, |(&a, r)| a.saturating_add(r.len));
    let above = ranges
        .range((Bound::Excluded(at), Bound::Unbounded))
        .next()
        .map_or(usize::MAX, |(&a, _)| a);
    let below_end = below.checked_add(PAGE - 1).map_or(usize::MAX, |v| v & !(PAGE - 1));
    let above_start = above & !(PAGE - 1);
    let lo = int_lo.max(below_end);
    let hi = int_hi.min(above_start);
    (lo < hi).then_some((lo, hi))
}

struct LiveRange {
    len: usize,
    generation: u64,
    credited: u64,
    /// Page-aligned bounds `[s_lo, s_hi)` where this allocation may hold
    /// deferred sparse pages (`None` for eager allocations).
    sparse_bounds: Option<(usize, usize)>,
}

struct Live {
    ranges: BTreeMap<usize, LiveRange>,
    next: u64,
    kept: Kept,
}

impl Live {
    fn add(&mut self, at: usize, len: usize, counters: &[AtomicU64; 8]) -> u64 {
        let generation = self.next;
        self.next = self.next.saturating_add(1);
        if let Some(old) = self.ranges.insert(
            at,
            LiveRange { len, generation, credited: 0, sparse_bounds: None },
        ) {
            counters[0].fetch_sub(old.credited, Relaxed);
            if let (Some((s_lo, s_hi)), Some(map)) = (old.sparse_bounds, sparse_map()) {
                map.retire_deferred(s_lo, s_hi);
            }
        }
        generation
    }

    fn credit(&mut self, at: usize, generation: u64, bytes: u64, counters: &[AtomicU64; 8]) -> bool {
        let Some(range) = self.ranges.get_mut(&at).filter(|r| r.generation == generation) else {
            return false;
        };
        range.credited += bytes;
        let now = counters[0].fetch_add(bytes, Relaxed) + bytes;
        counters[1].fetch_max(now, Relaxed);
        true
    }
}

/// A live allocation protects its pages from eviction even while an eager
/// commit is underway. The fast path also owns the LRU under this same guard.
static LIVE: Mutex<Live> = Mutex::new(Live { ranges: BTreeMap::new(), next: FIRST_GENERATION, kept: Kept::new() });
/// Bytes committed now and at most, pages committed by the handler, and
/// commits the host refused; then, since [`figures`] last took them, the
/// commits of [`allocated`], nanoseconds in them, the decommits of
/// [`freeing`] and nanoseconds in them (each under the live allocations'
/// lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    crate::perf_flags::env_bool_default_on(&FAST, "LARP_WCDEMAND_FAST", "off-lock WC eager commit");
    let lazy = lazy_taken_enabled();
    if lazy && len >= PAGE {
        let map = Box::into_raw(Box::new(SparsePages::new(base, len)));
        SPARSE_PTR.store(map, Release);
    }
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Release);
    install();
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Acquire);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, Live> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn decommit_range(from: usize, to: usize) {
    let map = sparse_map();
    if let Some(map) = map {
        map.begin_decommit(from, to);
        #[cfg(test)]
        probe::reach(probe::Point::Decommitting, from);
    }
    let started = std::time::Instant::now();
    // SAFETY: whole pages of the heap's reservation that no live
    // allocation reaches; the allocator has not freed the range yet,
    // so none is handed it meanwhile.
    let done = unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) } != 0;
    COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    match map {
        Some(map) if done => map.finish_decommit(from, to),
        Some(map) => map.abandon_move(from, to),
        None => {}
    }
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address (unless lazy commit
/// defers strictly interior cold pages for an eligible `Taken(None)` candidate).
/// False when a deferring allocation's own pages were refused: the caller is
/// to give the allocation back.
pub fn allocated(allocator: usize, at: usize, len: usize) -> bool {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return true;
    }
    let len = len.max(1);
    let Some(end) = at.checked_add(len) else {
        return true;
    };
    let from = at & !(PAGE - 1);
    let Some(to) = end.checked_add(PAGE - 1).map(|v| v & !(PAGE - 1)) else {
        return true;
    };
    let map = sparse_map();
    if let Some(map) = map
        && consume_alloc_defer(len)
    {
        return allocated_deferred(at, len, from, to, map);
    }
    let fast = FAST.get().copied().unwrap_or(false);
    let keep = keep_budget_bytes() != 0;
    let track_bits = keep || map.is_some();

    let mut state = Some(live());
    let active = state.as_mut().expect("live lock acquired");
    let generation = active.add(at, len, &COUNTS);
    if track_bits {
        let all = with_kept(fast, &mut active.kept, |kept| {
            if let Some(map) = map {
                for p in (from..to).step_by(PAGE) {
                    absorb_commit(map, kept, p);
                }
            }
            if keep {
                kept.take(from, to);
            }
            kept.all(from, to)
        });
        if all {
            active.credit(at, generation, (to - from) as u64, &COUNTS);
            return true;
        }
    }
    if let Some(map) = map {
        map.begin_commit(from, to);
    }
    if fast {
        // Free and trim cannot decommit pages reached by this live entry.
        // The allocator only hands the caller its address after we return.
        drop(state.take());
    }
    let started = std::time::Instant::now();
    // SAFETY: pages of the heap's reservation; committing a committed page
    // leaves it as it is.
    let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    if done.is_null() {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
        if let Some(map) = map {
            map.abandon_move(from, to);
        }
        return true;
    }
    let mut state = state.unwrap_or_else(live);
    if state.credit(at, generation, (to - from) as u64, &COUNTS) {
        if let Some(map) = map {
            map.finish_commit(from, to);
        }
        if track_bits {
            with_kept(fast, &mut state.kept, |kept| kept.mark(from, to, true));
        }
    } else if let Some(map) = map {
        map.abandon_move(from, to);
    }
    true
}

fn allocated_deferred(at: usize, len: usize, from: usize, to: usize, map: &SparsePages) -> bool {
    let fast = FAST.get().copied().unwrap_or(false);
    let mut state = Some(live());
    let active = state.as_mut().expect("live lock acquired");
    let generation = active.add(at, len, &COUNTS);
    let interior = exclusive_interior(&active.ranges, at, len);
    let (deferred, need, pre_committed) = with_kept(fast, &mut active.kept, |kept| {
        for p in (from..to).step_by(PAGE) {
            absorb_commit(map, kept, p);
        }
        if keep_budget_bytes() != 0 {
            kept.take(from, to);
        }
        let mut deferred = 0usize;
        if let Some((lo, hi)) = interior {
            deferred = (lo..hi).step_by(PAGE).filter(|&p| !kept.is_committed(p) && map.defer(p, generation)).count();
        }
        let need = page_runs(from, to, |p| !kept.is_committed(p) && !map.is_sparse_addr(p));
        let pre_committed = (from..to).step_by(PAGE).filter(|&p| kept.is_committed(p)).count() * PAGE;
        (deferred, need, pre_committed)
    });
    if deferred > 0
        && let Some(range) = active.ranges.get_mut(&at)
    {
        range.sparse_bounds = interior;
    }
    for &(lo, hi) in &need {
        map.begin_commit(lo, hi);
    }
    if fast {
        drop(state.take());
    }
    let runs: Vec<(usize, usize, bool)> =
        need.into_iter().map(|(lo, hi)| (lo, hi, commit_pages(lo, hi, "boundary pages"))).collect();

    let mut state = state.unwrap_or_else(live);
    let newly_committed: usize = runs.iter().filter(|r| r.2).map(|&(lo, hi, _)| hi - lo).sum();
    let owned = state.credit(at, generation, (pre_committed + newly_committed) as u64, &COUNTS);
    with_kept(fast, &mut state.kept, |kept| {
        for &(lo, hi, done) in &runs {
            if done && owned {
                map.finish_commit(lo, hi);
                kept.mark(lo, hi, true);
            } else {
                map.abandon_move(lo, hi);
            }
        }
    });
    drop(state);
    if runs.iter().any(|r| !r.2) {
        return false;
    }
    if owned && deferred > 0 {
        LAZY_STATS.candidates.fetch_add(1, Relaxed);
        store_pending(PendingDefer { at, len, generation, accepted: None, rejected: false });
    }
    true
}

/// The allocator object `allocator` is about to free the allocation at
/// `at`: the pages no live neighbour shares are kept up to the LRU budget
/// (or given back when `LARP_WC_KEEP=0`).
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut state = live();
    let Live { ranges, kept, .. } = &mut *state;
    let Some(LiveRange { len, credited, sparse_bounds, .. }) = ranges.remove(&at) else {
        return;
    };
    let below = ranges.range(..at).next_back().map_or(0, |(&a, r)| a.saturating_add(r.len));
    let above = ranges.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let from = (at & !(PAGE - 1)).max(below.next_multiple_of(PAGE));
    let to = (at + len).next_multiple_of(PAGE).min(above & !(PAGE - 1));
    // Failed eager commits and VEH first-touch commits record no live credit.
    COUNTS[0].fetch_sub(credited, Relaxed);
    let map = sparse_map();
    if let (Some((lo, hi)), Some(map)) = (sparse_bounds, map) {
        map.retire_deferred(lo, hi);
    }
    if from < to {
        let budget = keep_budget_bytes();
        let fast = FAST.get().copied().unwrap_or(false);
        if let Some(map) = map {
            with_kept(fast, kept, |kept| {
                for (lo, hi) in page_runs(from, to, |p| absorb_commit(map, kept, p)) {
                    if budget != 0 {
                        keep_range(kept, ranges, lo, hi, budget);
                    } else {
                        kept.mark(lo, hi, false);
                        decommit_range(lo, hi);
                    }
                }
            });
            return;
        }
        if budget != 0 {
            with_kept(fast, kept, |kept| {
                keep_range(kept, ranges, from, to, budget);
            });
            return;
        }
        decommit_range(from, to);
    }
}

/// Bytes of the heap committed for live allocations now and at most (a
/// page two allocations share counted for each), successful commits by
/// the handler, and eager commits the host
/// refused; then per frame since the last call, commits, milliseconds in
/// them, decommits and milliseconds in them. `None` while the heap is the
/// title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS { n / 1e6 } else { n }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

fn parse_keep_budget(raw: Option<&str>) -> usize {
    let mib = match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => 0,
        Some(value) => value.parse::<u64>().ok()
            .filter(|&mib| mib >= 2)
            .map_or(64, |mib| mib.min(256)),
        None => 64,
    };
    (mib as usize) << 20
}

/// Bytes of freed pages kept committed at most (`LARP_WC_KEEP`).
fn keep_budget_bytes() -> usize {
    #[cfg(test)]
    if let budget @ 0..usize::MAX = TEST_KEEP_BUDGET.load(Acquire) {
        return budget;
    }
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let raw = std::env::var("LARP_WC_KEEP")
            .ok();
        let budget = parse_keep_budget(raw.as_deref());
        tracing::info!(
            on = budget != 0,
            budget_mb = budget >> 20,
            "write-combined heap: freed pages kept committed up to LRU budget to avoid VirtualAlloc/VirtualFree churn (LARP_WC_KEEP)"
        );
        budget
    })
}

/// The kept ranges, under the live allocations' lock always (that lock
/// first, then this).
struct Kept {
    /// The reservation's start, 0 until [`Kept::reserve`].
    base: usize,
    /// Pages of the reservation known committed, a bit each from its start.
    bits: Vec<u64>,
    /// Kept ranges by start: end and age.
    ranges: BTreeMap<usize, (usize, u64)>,
    /// The same by age: (age, start).
    ages: std::collections::BTreeSet<(u64, usize)>,
    bytes: usize,
    next: u64,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::new());

fn kept() -> std::sync::MutexGuard<'static, Kept> {
    let mut k = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    k.reserve(RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    k
}

fn with_kept<T>(fast: bool, inline: &mut Kept, work: impl FnOnce(&mut Kept) -> T) -> T {
    if fast {
        inline.reserve(RANGE[0].load(Acquire), RANGE[1].load(Relaxed));
        work(inline)
    } else {
        work(&mut kept())
    }
}

impl Kept {
    const fn new() -> Kept {
        Kept {
            base: 0,
            bits: Vec::new(),
            ranges: BTreeMap::new(),
            ages: std::collections::BTreeSet::new(),
            bytes: 0,
            next: 0,
        }
    }

    /// Room for a bit per page of `[base, end)`, once.
    fn reserve(&mut self, base: usize, end: usize) {
        if !self.bits.is_empty() || end <= base {
            return;
        }
        self.base = base;
        self.bits = vec![0; ((end - base) / PAGE).div_ceil(64)];
    }

    /// Bit numbers of the pages of `[from, to)`.
    fn pages(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        let most = self.bits.len() * 64;
        let page = |at: usize| (at.saturating_sub(self.base) / PAGE).min(most);
        page(from)..page(to)
    }

    fn mark(&mut self, from: usize, to: usize, on: bool) {
        for i in self.pages(from, to) {
            if on {
                self.bits[i / 64] |= 1 << (i % 64);
            } else {
                self.bits[i / 64] &= !(1 << (i % 64));
            }
        }
    }

    /// Whether a single page at `page` is known committed.
    fn is_committed(&self, page: usize) -> bool {
        if page < self.base || self.bits.is_empty() {
            return false;
        }
        let i = (page - self.base) / PAGE;
        i < self.bits.len() * 64 && (self.bits[i / 64] >> (i % 64)) & 1 != 0
    }

    /// Whether every page of `[from, to)` is known committed.
    fn all(&self, from: usize, to: usize) -> bool {
        let mut pages = self.pages(from, to);
        from >= self.base && pages.len() == (to - from) / PAGE && pages.all(|i| self.bits[i / 64] >> (i % 64) & 1 != 0)
    }

    fn insert(&mut self, start: usize, end: usize, age: u64) {
        self.ranges.insert(start, (end, age));
        self.ages.insert((age, start));
        self.bytes += end - start;
    }

    /// Takes `[from, to)` out of the kept ranges (what is kept either side
    /// stays, with its age).
    fn take(&mut self, from: usize, to: usize) {
        let mut hit: Vec<(usize, usize, u64)> = Vec::new();
        if let Some((&s, &(e, age))) = self.ranges.range(..from).next_back()
            && e > from
        {
            hit.push((s, e, age));
        }
        hit.extend(self.ranges.range(from..to).map(|(&s, &(e, age))| (s, e, age)));
        for (s, e, age) in hit {
            self.ranges.remove(&s);
            self.ages.remove(&(age, s));
            self.bytes -= e - s;
            if s < from {
                self.insert(s, from, age);
            }
            if e > to {
                self.insert(to, e, age);
            }
        }
    }

    /// `[from, to)` kept, the youngest.
    fn keep(&mut self, from: usize, to: usize) {
        self.take(from, to);
        let age = self.next;
        self.next += 1;
        self.insert(from, to, age);
    }

    fn oldest(&mut self) -> Option<(usize, usize)> {
        let (_, start) = self.ages.pop_first()?;
        let (end, _) = self.ranges.remove(&start)?;
        self.bytes -= end - start;
        Some((start, end))
    }

    /// Past `budget`, the oldest kept ranges let go: those to decommit
    /// (marked not committed here), and how many a live allocation of
    /// `live` still reaches (left committed, never expected).
    fn trim(&mut self, budget: usize, live: &BTreeMap<usize, LiveRange>) -> (Vec<(usize, usize)>, usize) {
        let (mut out, mut under_live) = (Vec::new(), 0);
        while self.bytes > budget {
            let Some((s, e)) = self.oldest() else { break };
            if live.range(..e).next_back().is_some_and(|(&a, r)| (a + r.len).next_multiple_of(PAGE) > s) {
                under_live += 1;
                continue;
            }
            self.mark(s, e, false);
            out.push((s, e));
        }
        (out, under_live)
    }
}

/// A free's pages `[from, to)` kept; past the budget the oldest kept are
/// decommitted. `live` is the live allocations (their lock held).
fn keep_range(k: &mut Kept, live: &BTreeMap<usize, LiveRange>, from: usize, to: usize, budget: usize) {
    k.keep(from, to);
    let (gone, under_live) = k.trim(budget, live);
    if under_live != 0 {
        tracing::warn!(under_live, "write-combined heap: a kept range under a live allocation; left committed");
    }
    for (s, e) in gone {
        decommit_range(s, e);
    }
}

/// The fault path only commits an already reserved page. It does not update
/// the allocator's eager-commit credits or the LRU's known-committed bits.
fn commit_fault_page(page: usize, protect: u32) -> bool {
    host_commit(page, PAGE, protect)
}

/// Queries host page state on the cold fault path (read-only syscall, no locks
/// or allocations).
fn query_page_state(page: usize) -> Option<(u32, u32)> {
    #[cfg(test)]
    probe::QUERIES.fetch_add(1, Relaxed);
    host_page_state(page)
}

fn host_page_state(page: usize) -> Option<(u32, u32)> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is valid writable stack storage of `size_of_val(&info)` bytes.
    let n = unsafe { VirtualQuery(page as *const _, &mut info, std::mem::size_of_val(&info)) };
    (n != 0).then_some((info.State, info.Protect))
}

#[inline]
fn is_plain_rw(page_protect: u32, expected_protect: u32) -> bool {
    let expected = expected_protect & 0xff;
    (page_protect & PAGE_GUARD) == 0 && (page_protect & 0xff) == if expected != 0 { expected } else { PAGE_READWRITE }
}

fn fault_retries() -> u32 {
    #[cfg(test)]
    match TEST_FAULT_RETRIES.load(Acquire) {
        u32::MAX => {}
        retries => return retries,
    }
    FAULT_RETRIES
}

thread_local! {
    static LAST_COMMITTED_RETRY: Cell<(usize, usize, usize, u64)> = const { Cell::new((0, 0, 0, 0)) };
}

#[derive(Clone, Copy)]
struct Fault {
    rip: usize,
    at: usize,
    what: usize,
}

impl Fault {
    fn first_against(self, word: PageWord) -> bool {
        let this = (self.rip, self.at, self.what, word.identity());
        LAST_COMMITTED_RETRY.replace(this) != this
    }
}

fn resolve_fault(map: &SparsePages, idx: usize, page: usize, fault: Fault) -> bool {
    #[cfg(test)]
    probe::reach(probe::Point::BeforeAdmission, page);
    let (mut seen, mut progressed) = match map.admit_fault(idx, fault_retries()) {
        Admission::Pinned { word, waited } => (word, waited),
        Admission::Refused | Admission::Unsettled => return false,
    };
    let resolved = loop {
        let host = query_page_state(page);
        #[cfg(test)]
        probe::reach(probe::Point::AfterQuery, page);
        let word = map.load(idx);
        if word.identity() == seen.identity() {
            break host.is_some_and(|host| resolve_stable_fault(map, idx, page, fault, (word, progressed), host));
        }
        progressed = true;
        seen = word;
    };
    map.unpin(idx);
    resolved
}

fn resolve_stable_fault(
    map: &SparsePages,
    idx: usize,
    page: usize,
    fault: Fault,
    (word, progressed): (PageWord, bool),
    (state, page_protect): (u32, u32),
) -> bool {
    let protect = PROTECT.load(Relaxed) as u32;
    let deferred = word.state() == PageState::Sparse;
    if state == MEM_RESERVE {
        if !commit_fault_page(page, protect) {
            return false;
        }
        #[cfg(test)]
        probe::reach(probe::Point::FaultCommitted, page);
        COUNTS[2].fetch_add(1, Relaxed);
    } else {
        let readable = page_protect & PAGE_GUARD == 0 && page_protect & 0xff == PAGE_READONLY;
        let accessible = is_plain_rw(page_protect, protect) || (fault.what == 0 && readable);
        let competing_commit = match word.state() {
            PageState::Reserved => word.claims() > 1,
            PageState::Committed => {
                progressed
                    || (word.generation() != 0
                        && (state, page_protect) == (MEM_COMMIT, PAGE_READWRITE)
                        && fault.first_against(word))
            }
            _ => true,
        };
        if state != MEM_COMMIT || !accessible || !competing_commit {
            return false;
        }
        if !deferred {
            return true;
        }
    }
    if map.publish_touch(idx) {
        LAZY_STATS.veh_commit_pages.fetch_add(1, Relaxed);
    }
    if deferred {
        LAZY_STATS.veh_faults.fetch_add(1, Relaxed);
    }
    true
}

unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
    // Only handle read (0) or write (1); never claim execute (8).
    if what > 1 || !in_range(at) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let page = at & !(PAGE - 1);
    let Some(map) = sparse_map() else {
        if !commit_fault_page(page, PROTECT.load(Relaxed) as u32) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        COUNTS[2].fetch_add(1, Relaxed);
        return EXCEPTION_CONTINUE_EXECUTION;
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `ContextRecord` is valid for the faulting thread.
    if crate::safecopy::is_in_place_rip(unsafe { (*(*info).ContextRecord).Rip }) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault = Fault { rip: r.ExceptionAddress as usize, at, what };
    match map.page_index(page) {
        Some(idx) if resolve_fault(map, idx, page, fault) => EXCEPTION_CONTINUE_EXECUTION,
        _ => EXCEPTION_CONTINUE_SEARCH,
    }
}

/// Installs the handler for an access of the heap outside a live
/// allocation or on an owned deferred sparse page, once.
fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}


#[cfg(test)]
mod probe {
    use super::*;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Point {
        AfterQuery = 1,
        FaultCommitted,
        BeforeSparsePublished,
        SparseCleared,
        BeforeClaim,
        AfterClaim,
        Decommitting,
        BeforeAdmission,
        BudgetSpent,
    }

    const IDLE: usize = 0;
    const ARMED: usize = 1;
    const REACHED: usize = 2;
    const RELEASED: usize = 3;
    const PATIENCE: Duration = Duration::from_secs(10);

    static POINT: AtomicUsize = AtomicUsize::new(0);
    static AT: AtomicUsize = AtomicUsize::new(0);
    static STAGE: AtomicUsize = AtomicUsize::new(IDLE);
    static REFUSED: AtomicUsize = AtomicUsize::new(0);
    pub(super) static QUERIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static WAITING: AtomicU64 = AtomicU64::new(0);
    static OUTRUN: AtomicUsize = AtomicUsize::new(0);
    static LOSSES_LEFT: AtomicU64 = AtomicU64::new(0);

    fn wait_for(stage: usize) -> bool {
        let started = Instant::now();
        while STAGE.load(Acquire) != stage {
            if started.elapsed() > PATIENCE {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    pub(super) fn reach(point: Point, page: usize) {
        if POINT.load(Acquire) == point as usize
            && AT.load(Acquire) == page
            && STAGE.compare_exchange(ARMED, REACHED, AcqRel, Acquire).is_ok()
        {
            wait_for(RELEASED);
        }
    }

    pub(super) struct Pause;

    impl Pause {
        pub(super) fn at(point: Point, page: usize) -> Self {
            STAGE.store(IDLE, Release);
            POINT.store(point as usize, Release);
            AT.store(page, Release);
            STAGE.store(ARMED, Release);
            Self
        }

        pub(super) fn wait_until_reached(&self) {
            assert!(wait_for(REACHED), "no thread reached the pause point");
        }

        pub(super) fn release(&self) {
            STAGE.store(RELEASED, Release);
        }
    }

    impl Drop for Pause {
        fn drop(&mut self) {
            STAGE.store(RELEASED, Release);
            POINT.store(0, Release);
        }
    }

    pub(super) struct Rival;

    impl Rival {
        pub(super) fn of(page: usize, losses: u64) -> Self {
            LOSSES_LEFT.store(losses, Release);
            OUTRUN.store(page, Release);
            Self
        }

        pub(super) fn losses_left(&self) -> u64 {
            LOSSES_LEFT.load(Acquire)
        }
    }

    impl Drop for Rival {
        fn drop(&mut self) {
            OUTRUN.store(0, Release);
        }
    }

    pub(super) fn outrun(page: usize, word: &AtomicU64) {
        if OUTRUN.load(Acquire) != page {
            return;
        }
        match LOSSES_LEFT.load(Acquire) {
            0 => return,
            left if left % 2 == 0 => word.fetch_add(1, AcqRel),
            _ => word.fetch_sub(1, AcqRel),
        };
        LOSSES_LEFT.fetch_sub(1, AcqRel);
    }

    pub(super) struct Refusal;

    impl Refusal {
        pub(super) fn of(page: usize) -> Self {
            REFUSED.store(page, Release);
            Self
        }
    }

    impl Drop for Refusal {
        fn drop(&mut self) {
            REFUSED.store(0, Release);
        }
    }

    pub(super) fn refuses(from: usize, to: usize) -> bool {
        (from..to).contains(&REFUSED.load(Acquire))
    }
}

#[cfg(test)]
mod keep_tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn keep_budget_accepts_mib_and_legacy_switches() {
        for (raw, mib) in [
            (None, 64),
            (Some(""), 64),
            (Some(" "), 64),
            (Some("1"), 64),
            (Some(" On "), 64),
            (Some("true"), 64),
            (Some("yes"), 64),
            (Some("0"), 0),
            (Some("OFF"), 0),
            (Some("false"), 0),
            (Some("no"), 0),
            (Some("2"), 2),
            (Some(" 16 "), 16),
            (Some("32"), 32),
            (Some("512"), 256),
            (Some("18446744073709551615"), 256),
            (Some("invalid"), 64),
            (Some("-16"), 64),
        ] {
            assert_eq!(parse_keep_budget(raw), mib << 20, "{raw:?}");
        }
    }

    fn reserved() -> Kept {
        let mut k = Kept::new();
        k.reserve(0x10000, 0x10000 + 64 * PAGE);
        k
    }

    #[test]
    fn kept_ranges_split_and_age() {
        let mut k = Kept::new();
        k.keep(0x1000, 0x5000);
        k.keep(0x8000, 0x9000);
        assert_eq!(k.bytes, 0x5000);
        k.take(0x2000, 0x3000);
        assert_eq!(k.bytes, 0x4000);
        assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
        assert_eq!(k.oldest(), Some((0x3000, 0x5000)));
        assert_eq!(k.oldest(), Some((0x8000, 0x9000)));
        assert_eq!((k.oldest(), k.bytes), (None, 0));
        k.keep(0x1000, 0x3000);
        k.keep(0x2000, 0x4000);
        assert_eq!(k.bytes, 0x3000);
        assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
    }

    #[test]
    fn committed_pages_serve_an_allocation_again() {
        let mut k = reserved();
        let (a, b) = (0x10000 + 4 * PAGE, 0x10000 + 8 * PAGE);
        assert!(!k.all(a, b));
        k.mark(a, b, true);
        k.keep(a, b);
        k.take(a, b);
        assert_eq!(k.bytes, 0);
        assert!(k.all(a, b));
        assert!(!k.all(a, b + PAGE));
        assert!(!k.all(0x1000, 0x3000));
    }

    #[test]
    fn past_the_budget_the_oldest_are_let_go() {
        let mut k = reserved();
        let page = |n: usize| 0x10000 + n * PAGE;
        for n in [0, 2, 4] {
            k.mark(page(n), page(n + 2), true);
            k.keep(page(n), page(n + 2));
        }
        let none = BTreeMap::new();
        assert_eq!(k.trim(6 * PAGE, &none), (vec![], 0));
        assert_eq!(k.trim(4 * PAGE, &none), (vec![(page(0), page(2))], 0));
        assert_eq!(k.bytes, 4 * PAGE);
        assert!(!k.all(page(0), page(2)));
        assert!(k.all(page(2), page(6)));
        let live = BTreeMap::from([(page(3), LiveRange { len: 16, generation: 0, credited: 0, sparse_bounds: None })]);
        assert_eq!(k.trim(0, &live), (vec![(page(4), page(6))], 1));
        assert_eq!(k.bytes, 0);
        assert!(k.all(page(2), page(4)));
    }

    #[test]
    fn stale_commit_cannot_credit_an_address_reused_after_a_failed_commit() {
        let counters = [const { AtomicU64::new(0) }; 8];
        let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept: reserved() });
        let at = 0x12000;
        let old = state.lock().unwrap().add(at, 64, &counters);
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                let mut state = state.lock().unwrap();
                assert!(!state.credit(at, old, PAGE as u64, &counters));
            });
            let mut state = state.lock().unwrap();
            let reused = state.add(at, 64, &counters);
            assert!(state.credit(at, reused, PAGE as u64, &counters));
            drop(state);
            barrier.wait();
        });
        assert_eq!(counters[0].load(Relaxed), PAGE as u64);
        assert_eq!(counters[1].load(Relaxed), PAGE as u64);
    }

    #[test]
    fn concurrent_first_touches_commit_reserved_pages_without_live_metadata() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGES: usize = 64;
        // SAFETY: the test owns this reservation until all threads join.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        struct Reservation(usize);
        impl Drop for Reservation {
            fn drop(&mut self) {
                // SAFETY: the reservation belongs to this test.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _reservation = Reservation(base);
        std::thread::scope(|scope| {
            for worker in 0..8 {
                scope.spawn(move || {
                    for page in (0..PAGES).cycle().take(PAGES * 4) {
                        let address = base + page * PAGE;
                        assert!(commit_fault_page(address, PAGE_READWRITE));
                        // SAFETY: the page was committed and each worker owns
                        // a distinct byte, even when the commits overlap.
                        unsafe { ((address + worker) as *mut u8).write((worker + 1) as u8) };
                    }
                });
            }
        });
        for page in 0..PAGES {
            // SAFETY: each byte was initialized before the threads joined.
            let bytes = unsafe { std::slice::from_raw_parts((base + page * PAGE) as *const u8, 8) };
            assert_eq!(bytes, &[1, 2, 3, 4, 5, 6, 7, 8]);
        }
    }
}

#[cfg(test)]
pub(crate) mod lazy_taken_tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicU32};
    use windows_sys::Win32::Foundation::EXCEPTION_GUARD_PAGE;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, EXCEPTION_RECORD, RemoveVectoredExceptionHandler,
    };
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_NOACCESS, VirtualProtect};

    pub(crate) struct TestWcHeap {
        _guard: std::sync::MutexGuard<'static, ()>,
        pub(crate) base: usize,
        pub(crate) allocator: usize,
        prev_alloc: usize,
        prev_range: [usize; 2],
        prev_protect: usize,
        prev_sparse: AtomicPtr<SparsePages>,
    }

    impl TestWcHeap {
        pub(crate) fn new(pages: usize) -> Self {
            Self::with(pages, true, None)
        }

        fn with(pages: usize, lazy: bool, keep_budget: Option<usize>) -> Self {
            let guard = TEST_WC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let len = pages * PAGE;
            // SAFETY: test-owned virtual reservation released on Drop.
            let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0, "VirtualAlloc MEM_RESERVE failed");

            let prev_alloc = ALLOCATOR.load(Relaxed);
            let prev_range = [RANGE[0].load(Relaxed), RANGE[1].load(Relaxed)];
            let prev_protect = PROTECT.load(Relaxed);
            let prev_sparse = AtomicPtr::new(SPARSE_PTR.load(Acquire));

            {
                let mut st = live();
                st.ranges.clear();
                st.next = FIRST_GENERATION;
                st.kept = Kept::new();
                st.kept.reserve(base, base + len);
            }
            {
                let mut k = KEPT.lock().unwrap_or_else(|e| e.into_inner());
                *k = Kept::new();
                k.reserve(base, base + len);
            }
            LAZY_STATS.reset();
            DEFER_TLS.with(|c| c.set(DeferTls::new()));
            LAST_COMMITTED_RETRY.set((0, 0, 0, 0));
            TEST_LAZY_OVERRIDE.store(if lazy { 2 } else { 1 }, Release);
            TEST_KEEP_BUDGET.store(keep_budget.unwrap_or(usize::MAX), Release);
            SPARSE_PTR.store(std::ptr::null_mut(), Release);

            let allocator = 0xDEAD_BEEFusize;
            arm(allocator);
            reserved(base, len, PAGE_READWRITE);

            Self {
                _guard: guard,
                base,
                allocator,
                prev_alloc,
                prev_range,
                prev_protect,
                prev_sparse,
            }
        }

        pub(crate) fn page(&self, idx: usize) -> usize {
            self.base + idx * PAGE
        }

        pub(crate) fn state_of(&self, addr: usize) -> (u32, u32) {
            host_page_state(addr & !(PAGE - 1)).expect("VirtualQuery failed")
        }
    }

    impl Drop for TestWcHeap {
        fn drop(&mut self) {
            DEFER_TLS.with(|c| c.set(DeferTls::new()));
            RANGE[0].store(self.prev_range[0], Release);
            RANGE[1].store(self.prev_range[1], Release);
            PROTECT.store(self.prev_protect, Relaxed);
            ALLOCATOR.store(self.prev_alloc, Relaxed);
            SPARSE_PTR.store(self.prev_sparse.load(Relaxed), Release);
            TEST_LAZY_OVERRIDE.store(0, Release);
            TEST_KEEP_BUDGET.store(usize::MAX, Release);
            TEST_FAULT_RETRIES.store(u32::MAX, Release);
            {
                let mut st = live();
                st.ranges.clear();
                st.kept = Kept::new();
            }
            {
                let mut k = KEPT.lock().unwrap_or_else(|e| e.into_inner());
                *k = Kept::new();
            }
            // SAFETY: reservation owned exclusively by this guard.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn lazy_taken_env_parser_and_default_on() {
        for (raw, want) in [
            (None, true),
            (Some(""), true),
            (Some("0"), false),
            (Some("false"), false),
            (Some(" OFF "), false),
            (Some("no"), false),
            (Some("invalid"), true),
            (Some("1"), true),
            (Some("true"), true),
            (Some("ON"), true),
            (Some(" yes "), true),
        ] {
            assert_eq!(parse_lazy_taken(raw), want, "{raw:?}");
        }
    }

    #[test]
    fn lazy_taken_defaults_on_except_during_harvest() {
        const CHILD: &str = "LARP_TEST_LAZY_TAKEN_EXPECTED";
        const LAZY: &str = "LARP_WCDEMAND_LAZY_TAKEN";
        const HARVEST: &str = "LARP_UMA_HARVEST";
        const WINDOW: &str = "LARP_WRITE_WINDOW_CHECK";
        if let Ok(expected) = std::env::var(CHILD) {
            assert!(!lazy_taken_enabled());
            wire_lazy_taken();
            assert_eq!(lazy_taken_enabled(), expected == "on");
            assert!(!overlaps_sparse(0x1_0000, PAGE));
            return;
        }
        let name = std::thread::current().name().unwrap().to_owned();
        for setting in [
            None,
            Some((LAZY, "0")),
            Some((LAZY, "off")),
            Some((LAZY, "false")),
            Some((LAZY, "no")),
            Some((HARVEST, "1")),
            Some((WINDOW, "1")),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", &name])
                .env_remove(LAZY)
                .env_remove(HARVEST)
                .env_remove(WINDOW);
            if let Some((key, value)) = setting {
                cmd.env(key, value);
            }
            let child = cmd
                .env(CHILD, if setting.is_none() { "on" } else { "off" })
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&child.stdout);
            assert!(
                child.status.success() && stdout.contains("1 passed"),
                "{setting:?}: {stdout}"
            );
        }
    }

    #[test]
    fn an_unwired_process_commits_at_allocation_and_keeps_no_page_map() {
        const CHILD: &str = "LARP_TEST_LAZY_TAKEN_UNWIRED";
        const LAZY: &str = "LARP_WCDEMAND_LAZY_TAKEN";
        const ALLOCATOR: usize = 0xDEAD_BEEF;
        const PAGES: usize = 16;
        if std::env::var_os(CHILD).is_some() {
            let base = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0);
            arm(ALLOCATOR);
            reserved(base, PAGES * PAGE, PAGE_READWRITE);
            assert!(!lazy_taken_enabled());
            assert!(LAZY_TAKEN.get().is_none());
            assert!(sparse_map().is_none());

            let at = base + 4 * PAGE;
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(4 * PAGE);
            assert!(allocated(ALLOCATOR, at, 4 * PAGE));
            alloc.returned(at);
            for page in 0..4 {
                assert_eq!(host_page_state(at + page * PAGE).unwrap().0, MEM_COMMIT);
            }
            assert!(!any_sparse() && !overlaps_sparse(at, 4 * PAGE));
            assert_eq!(LAZY_STATS.candidates.load(Relaxed), 0);
            freeing(ALLOCATOR, at);
            return;
        }
        let name = std::thread::current().name().unwrap().to_owned();
        for setting in [None, Some("1")] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", &name]).env(CHILD, "1").env_remove(LAZY);
            for harvest in ["LARP_UMA_HARVEST", "LARP_WRITE_WINDOW_CHECK"] {
                cmd.env_remove(harvest);
            }
            if let Some(value) = setting {
                cmd.env(LAZY, value);
            }
            let child = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&child.stdout);
            assert!(child.status.success() && stdout.contains("1 passed"), "{setting:?}: {stdout}");
        }
    }

    #[test]
    fn two_unequal_allocations_sharing_both_boundary_pages_and_veh_touches() {
        let heap = TestWcHeap::new(16);
        let a = heap.allocator;
        let base = heap.base;

        // Alloc A: [0x0000..0x0800) (normal eager, occupies lower half of page 0)
        allocated(a, base, 0x0800);
        // Alloc C: [0x4400..0x5000) (normal eager, occupies upper part of page 4)
        allocated(a, base + 0x4400, 0x0C00);

        // Write sentinel bytes to both neighbors before Alloc B is created.
        unsafe {
            (base as *mut u8).write_volatile(0x11);
            ((base + 0x4500) as *mut u8).write_volatile(0x22);
        }

        // Alloc B: [0x0800..0x4400) — shares page 0 with A and page 4 with C;
        // strictly interior full pages are pages 1, 2, 3 ([0x1000..0x4000)).
        let b_start = base + 0x0800;
        let b_len = 0x3C00;
        assert!(crate::regions::take(b_start, b_len));
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(b_len);
                allocated(a, b_start, b_len);
            }
            confirm_pending_taken(b_start, b_len);
            finalize_create(true);
        }

        // Boundary pages 0 and 4 MUST stay committed; interior pages 1, 2, 3 MUST stay MEM_RESERVE.
        assert_eq!(heap.state_of(heap.page(0)).0, MEM_COMMIT, "lower boundary page 0 must stay committed");
        assert_eq!(heap.state_of(heap.page(1)).0, MEM_RESERVE, "interior page 1 must be deferred");
        assert_eq!(heap.state_of(heap.page(2)).0, MEM_RESERVE, "interior page 2 must be deferred");
        assert_eq!(heap.state_of(heap.page(3)).0, MEM_RESERVE, "interior page 3 must be deferred");
        assert_eq!(heap.state_of(heap.page(4)).0, MEM_COMMIT, "upper boundary page 4 must stay committed");

        // Neighbors unaffected and not flagged sparse; interior pages ARE flagged sparse.
        assert_eq!(unsafe { (base as *const u8).read_volatile() }, 0x11);
        assert_eq!(unsafe { ((base + 0x4500) as *const u8).read_volatile() }, 0x22);
        assert!(!overlaps_sparse(base, 0x0800));
        assert!(!overlaps_sparse(base + 0x4400, 0x0C00));
        assert!(overlaps_sparse(heap.page(1), 16));
        assert!(overlaps_sparse(heap.page(2), 16));
        assert!(overlaps_sparse(heap.page(3), 16));
        assert_eq!(LAZY_STATS.candidates.load(Relaxed), 1);
        assert_eq!(LAZY_STATS.confirmed.load(Relaxed), 1);
        assert_eq!(LAZY_STATS.avoided_commit_pages.load(Relaxed), 3);
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 3);

        // First CPU write touch to interior page 1 -> VEH commits exact page 1 and preserves data.
        unsafe { ((heap.page(1) + 0x123) as *mut u8).write_volatile(0x7E) };
        assert_eq!(heap.state_of(heap.page(1)).0, MEM_COMMIT);
        assert_eq!(heap.state_of(heap.page(2)).0, MEM_RESERVE);
        assert_eq!(heap.state_of(heap.page(3)).0, MEM_RESERVE);
        assert_eq!(unsafe { ((heap.page(1) + 0x123) as *const u8).read_volatile() }, 0x7E);
        assert_eq!(LAZY_STATS.veh_commit_pages.load(Relaxed), 1);
        assert_eq!(LAZY_STATS.veh_faults.load(Relaxed), 1);
        assert!(!overlaps_sparse(heap.page(1), PAGE));
        assert!(overlaps_sparse(heap.page(2), PAGE));
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 2);

        // Later touch to page 1 does NOT fault again and preserves bytes.
        unsafe { ((heap.page(1) + 0x124) as *mut u8).write_volatile(0x55) };
        assert_eq!(unsafe { ((heap.page(1) + 0x123) as *const u8).read_volatile() }, 0x7E);
        assert_eq!(unsafe { ((heap.page(1) + 0x124) as *const u8).read_volatile() }, 0x55);
        assert_eq!(LAZY_STATS.veh_faults.load(Relaxed), 1);

        // First CPU read touch to interior page 2 -> VEH commits exact page 2 (zeroed), page 3 untouched.
        assert_eq!(unsafe { ((heap.page(2) + 0x40) as *const u8).read_volatile() }, 0);
        assert_eq!(heap.state_of(heap.page(2)).0, MEM_COMMIT);
        assert_eq!(heap.state_of(heap.page(3)).0, MEM_RESERVE);
        assert_eq!(LAZY_STATS.veh_commit_pages.load(Relaxed), 2);
        assert_eq!(LAZY_STATS.veh_faults.load(Relaxed), 2);
        assert!(!overlaps_sparse(heap.page(2), PAGE));
        assert!(overlaps_sparse(heap.page(3), PAGE));
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 1);

        // Free Alloc B: must intersect committed bits — pages 1 & 2 enter Kept LRU,
        // uncommitted hole page 3 MUST NOT be marked committed in Kept!
        crate::regions::untake(b_start);
        freeing(a, b_start);
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 0);
        assert!(!overlaps_sparse(b_start, b_len));
        {
            let mut st = live();
            let fast = FAST.get().copied().unwrap_or(false);
            with_kept(fast, &mut st.kept, |k| {
                assert!(k.is_committed(heap.page(1)), "VEH-committed page 1 must enter Kept");
                assert!(k.is_committed(heap.page(2)), "VEH-committed page 2 must enter Kept");
                assert!(!k.is_committed(heap.page(3)), "uncommitted hole page 3 must NOT enter Kept");
            });
        }
        // Neighbors A and C still intact on shared boundary pages 0 and 4.
        assert_eq!(unsafe { (base as *const u8).read_volatile() }, 0x11);
        assert_eq!(unsafe { ((base + 0x4500) as *const u8).read_volatile() }, 0x22);
        freeing(a, base);
        freeing(a, base + 0x4400);

        // Standalone unaligned allocation with NO pre-existing neighbors on its partial
        // leading/trailing boundary pages (pages 8 and 11): both boundary pages MUST
        // still be eagerly committed so future neighbors sharing them never fault!
        let solo_start = heap.page(8) + 0x400;
        let solo_len = 3 * PAGE; // ends at page(11) + 0x400 -> interior is pages 9 & 10 only
        assert!(crate::regions::take(solo_start, solo_len));
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(solo_len);
                allocated(a, solo_start, solo_len);
            }
            confirm_pending_taken(solo_start, solo_len);
            finalize_create(true);
        }
        assert_eq!(heap.state_of(heap.page(8)).0, MEM_COMMIT, "standalone partial leading boundary must commit");
        assert_eq!(heap.state_of(heap.page(9)).0, MEM_RESERVE, "standalone interior page 9 must defer");
        assert_eq!(heap.state_of(heap.page(10)).0, MEM_RESERVE, "standalone interior page 10 must defer");
        assert_eq!(heap.state_of(heap.page(11)).0, MEM_COMMIT, "standalone partial trailing boundary must commit");
        crate::regions::untake(solo_start);
        freeing(a, solo_start);
    }

    #[test]
    fn false_candidates_fallback_nested_and_oneshot_all_commit_cleanly() {
        let heap = TestWcHeap::new(32);
        let a = heap.allocator;

        // 1. One-shot guard: 1st alloc defers, 2nd unrelated alloc inside same guard commits eagerly.
        let p0 = heap.page(0);
        let p4 = heap.page(4);
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, p0, 2 * PAGE);
                allocated(a, p4, 2 * PAGE);
            }
            assert_eq!(heap.state_of(p0).0, MEM_RESERVE);
            assert_eq!(heap.state_of(p4).0, MEM_COMMIT, "second alloc in one-shot scope must commit eagerly");
            assert_eq!(heap.state_of(p4 + PAGE).0, MEM_COMMIT);
            // D3D-free creation (registering never called): finalize_create(true) fallback-commits p0!
            finalize_create(true);
        }
        assert_eq!(heap.state_of(p0).0, MEM_COMMIT, "D3D-free creation must fallback-commit");
        assert_eq!(heap.state_of(p0 + PAGE).0, MEM_COMMIT);
        assert!(!overlaps_sparse(p0, 2 * PAGE));
        assert_eq!(LAZY_STATS.fallback_commits.load(Relaxed), 1);

        // 2. Rejected take -> fallback-commits before return.
        let p8 = heap.page(8);
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, p8, 2 * PAGE);
            }
            assert_eq!(heap.state_of(p8).0, MEM_RESERVE);
            reject_pending();
            assert_eq!(heap.state_of(p8).0, MEM_COMMIT, "reject_pending must commit immediately");
            assert!(!overlaps_sparse(p8, 2 * PAGE));
            finalize_create(true);
        }
        assert_eq!(LAZY_STATS.fallback_commits.load(Relaxed), 2);

        // 3. Nested creation scope: outer pending fallback-commits, inner does not defer.
        let p12 = heap.page(12);
        let p16 = heap.page(16);
        {
            let _outer = enter_create_scope();
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, p12, 2 * PAGE);
            }
            assert_eq!(heap.state_of(p12).0, MEM_RESERVE);
            {
                let _inner = enter_create_scope();
                // Entering nested scope must immediately fallback-commit outer pending.
                assert_eq!(heap.state_of(p12).0, MEM_COMMIT, "nested scope must flush outer pending");
                let _ag_inner = arm_alloc_defer(2 * PAGE);
                allocated(a, p16, 2 * PAGE);
                assert_eq!(heap.state_of(p16).0, MEM_COMMIT, "nested creation must never defer");
            }
        }
        assert!(!overlaps_sparse(p12, 2 * PAGE));
        assert!(!overlaps_sparse(p16, 2 * PAGE));

        // 4. Allocation failure (at == 0) + CreateGuard drop without finalize_create.
        let p20 = heap.page(20);
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, 0, 2 * PAGE); // failed alloc
            }
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, p20, 2 * PAGE);
            }
            assert_eq!(heap.state_of(p20).0, MEM_RESERVE);
            // Drop CreateGuard without calling finalize_create!
        }
        assert_eq!(heap.state_of(p20).0, MEM_COMMIT, "CreateGuard drop must fallback-commit");
        assert!(!overlaps_sparse(p20, 2 * PAGE));

        // 5. Creation failure after free: cancels cleanly by generation, 0 leaked sparse bits, no commit.
        let p24 = heap.page(24);
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(2 * PAGE);
                allocated(a, p24, 2 * PAGE);
            }
            assert_eq!(heap.state_of(p24).0, MEM_RESERVE);
            freeing(a, p24);
            finalize_create(false);
        }
        assert_eq!(heap.state_of(p24).0, MEM_RESERVE, "freed failed alloc must stay uncommitted");
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 0);

        // 6. Padded allocation (alloc_len > reg_len): tail pages outside reg_len eagerly committed.
        let p26 = heap.page(26);
        assert!(crate::regions::take(p26, 2 * PAGE));
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(3 * PAGE);
                allocated(a, p26, 3 * PAGE);
            }
            assert_eq!(heap.state_of(p26 + 2 * PAGE).0, MEM_RESERVE);
            confirm_pending_taken(p26, 2 * PAGE);
            assert_eq!(heap.state_of(p26 + 2 * PAGE).0, MEM_COMMIT, "tail page outside reg_len must commit");
            assert_eq!(heap.state_of(p26).0, MEM_RESERVE);
            assert_eq!(heap.state_of(p26 + PAGE).0, MEM_RESERVE);
            finalize_create(true);
        }
        crate::regions::untake(p26);
        freeing(a, p26);
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 0);
    }

    #[test]
    fn ensure_committed_coalesces_is_idempotent_and_stale_generation_safe() {
        let heap = TestWcHeap::new(16);
        let a = heap.allocator;
        let p0 = heap.page(0);

        // Fast-exit when no sparse pages exist.
        assert_eq!(ensure_committed(p0, 4 * PAGE), Ok(0));
        assert_eq!(LAZY_STATS.proactive_commits.load(Relaxed), 0);

        // Create confirmed 4-page sparse allocation.
        assert!(crate::regions::take(p0, 4 * PAGE));
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(4 * PAGE);
                allocated(a, p0, 4 * PAGE);
            }
            confirm_pending_taken(p0, 4 * PAGE);
            finalize_create(true);
        }
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 4);

        // Proactive commit first 2 pages.
        assert_eq!(ensure_committed(p0, 2 * PAGE), Ok(2));
        assert_eq!(LAZY_STATS.proactive_commits.load(Relaxed), 1);
        assert_eq!(LAZY_STATS.proactive_commit_pages.load(Relaxed), 2);
        assert!(!overlaps_sparse(p0, 2 * PAGE));
        assert!(overlaps_sparse(p0 + 2 * PAGE, 2 * PAGE));
        assert_eq!(heap.state_of(p0).0, MEM_COMMIT);
        assert_eq!(heap.state_of(p0 + PAGE).0, MEM_COMMIT);
        assert_eq!(heap.state_of(p0 + 2 * PAGE).0, MEM_RESERVE);

        // Second proactive commit on same span is a no-op (0 commits).
        assert_eq!(ensure_committed(p0, 2 * PAGE), Ok(0));
        assert_eq!(LAZY_STATS.proactive_commits.load(Relaxed), 1);

        // Whole-span proactive commit commits only the remaining 2 pages.
        assert_eq!(ensure_committed(p0, 4 * PAGE), Ok(2));
        assert_eq!(LAZY_STATS.proactive_commits.load(Relaxed), 2);
        assert_eq!(LAZY_STATS.proactive_commit_pages.load(Relaxed), 4);
        assert!(!overlaps_sparse(p0, 4 * PAGE));

        crate::regions::untake(p0);
        freeing(a, p0);

        // Stale generation safety: allocate G1 at p8 (4 pages), free, reallocate G2 at p8.
        let p8 = heap.page(8);
        let stale_token = {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(4 * PAGE);
                allocated(a, p8, 4 * PAGE);
            }
            take_pending().expect("pending token recorded for G1")
        };
        freeing(a, p8);

        assert!(crate::regions::take(p8, 4 * PAGE));
        {
            let _cg = enter_create_scope();
            {
                let _ag = arm_alloc_defer(4 * PAGE);
                allocated(a, p8, 4 * PAGE);
            }
            confirm_pending_taken(p8, 4 * PAGE);
            finalize_create(true);
        }
        let credited_before = live().ranges.get(&p8).unwrap().credited;
        let sparse_before = sparse_map().unwrap().live_sparse_pages.load(Acquire);
        assert_eq!(sparse_before, 4);

        // Stale G1 fallback/commit MUST NOT commit, clear sparse bits, or credit G2!
        assert!(fallback_commit_token(stale_token));
        let stale_span = Span { at: p8, generation: stale_token.generation, lo: p8, hi: p8 + PAGE };
        assert_eq!(materialize(sparse_map().unwrap(), &[stale_span]), 0);
        assert_eq!(host_states(&heap, p8, 4), [MEM_RESERVE; 4]);
        assert_eq!(live().ranges.get(&p8).unwrap().credited, credited_before);
        assert_eq!(sparse_map().unwrap().live_sparse_pages.load(Acquire), 4);
        assert!(overlaps_sparse(p8, 4 * PAGE));

        crate::regions::untake(p8);
        freeing(a, p8);
    }

    #[test]
    fn veh_passes_through_readonly_noaccess_guard_and_execute_faults() {
        let heap = TestWcHeap::new(8);
        let a = heap.allocator;

        // Commit 4 pages via normal allocation inside the WC reservation.
        let p_ro = heap.page(0);
        let p_na = heap.page(1);
        let p_gd = heap.page(2);
        let p_nx = heap.page(3);
        allocated(a, p_ro, 4 * PAGE);
        for p in [p_ro, p_na, p_gd, p_nx] {
            assert_eq!(heap.state_of(p).0, MEM_COMMIT);
        }

        // Write `ret` (0xC3) into p_nx so if execution were wrongly permitted it would return;
        // on NX/DEP it raises an execute AV (what == 8).
        unsafe { (p_nx as *mut u8).write_volatile(0xC3) };

        let mut old = 0u32;
        assert_ne!(unsafe { VirtualProtect(p_ro as *const _, PAGE, PAGE_READONLY, &mut old) }, 0);
        assert_ne!(unsafe { VirtualProtect(p_na as *const _, PAGE, PAGE_NOACCESS, &mut old) }, 0);
        assert_ne!(unsafe { VirtualProtect(p_gd as *const _, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);

        static TARGET_ADDR: AtomicUsize = AtomicUsize::new(0);
        static SEEN_CODE: AtomicI32 = AtomicI32::new(0);
        static SEEN_WHAT: AtomicUsize = AtomicUsize::new(usize::MAX);
        static SEEN_PROTECT: AtomicU32 = AtomicU32::new(0);
        static RECOVERY_RIP: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn last_chance_catcher(info: *mut EXCEPTION_POINTERS) -> i32 {
            let r = unsafe { &*(*info).ExceptionRecord };
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_GUARD_PAGE {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            if r.NumberParameters < 2 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let what = r.ExceptionInformation[0];
            let at = r.ExceptionInformation[1];
            let target = TARGET_ADDR.load(Acquire);
            if target == 0 || (at & !(PAGE - 1)) != target {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            SEEN_CODE.store(code, Release);
            SEEN_WHAT.store(what, Release);
            if let Some((_, prot)) = host_page_state(target) {
                SEEN_PROTECT.store(prot, Release);
            }
            let restore = RECOVERY_RIP.load(Acquire);
            if restore != 0 {
                // For execute fault, redirect RIP to a clean `ret` stub (not making page RWX).
                unsafe { (*(*info).ContextRecord).Rip = restore as u64 };
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Temporarily restore RW so the faulting read/write instruction finishes cleanly.
            let mut prev = 0u32;
            unsafe { VirtualProtect(target as *const _, PAGE, PAGE_READWRITE, &mut prev) };
            EXCEPTION_CONTINUE_EXECUTION
        }

        // Register at the END of the VEH chain (first = 0): only runs if `wcdemand::outside`
        // returned EXCEPTION_CONTINUE_SEARCH!
        let handle = unsafe { AddVectoredExceptionHandler(0, Some(last_chance_catcher)) };
        assert!(!handle.is_null());
        struct VehGuard(*mut core::ffi::c_void);
        impl Drop for VehGuard {
            fn drop(&mut self) {
                TARGET_ADDR.store(0, Release);
                RECOVERY_RIP.store(0, Release);
                unsafe { RemoveVectoredExceptionHandler(self.0) };
            }
        }
        let _vg = VehGuard(handle);

        // 1. PAGE_READONLY write fault -> must pass through with PAGE_READONLY intact.
        TARGET_ADDR.store(p_ro, Release);
        SEEN_CODE.store(0, Release);
        SEEN_PROTECT.store(0, Release);
        RECOVERY_RIP.store(0, Release);
        unsafe { (p_ro as *mut u8).write_volatile(0xAB) };
        assert_eq!(SEEN_CODE.load(Acquire), EXCEPTION_ACCESS_VIOLATION, "wcdemand stole PAGE_READONLY fault");
        assert_eq!(SEEN_WHAT.load(Acquire), 1);
        assert_eq!(SEEN_PROTECT.load(Acquire) & 0xff, PAGE_READONLY, "wcdemand overwrote PAGE_READONLY");

        // 2. PAGE_NOACCESS read fault -> must pass through with PAGE_NOACCESS intact.
        TARGET_ADDR.store(p_na, Release);
        SEEN_CODE.store(0, Release);
        SEEN_PROTECT.store(0, Release);
        let _ = unsafe { (p_na as *const u8).read_volatile() };
        assert_eq!(SEEN_CODE.load(Acquire), EXCEPTION_ACCESS_VIOLATION, "wcdemand stole PAGE_NOACCESS fault");
        assert_eq!(SEEN_PROTECT.load(Acquire) & 0xff, PAGE_NOACCESS, "wcdemand overwrote PAGE_NOACCESS");

        // 3. PAGE_GUARD read fault -> must pass through as EXCEPTION_GUARD_PAGE.
        TARGET_ADDR.store(p_gd, Release);
        SEEN_CODE.store(0, Release);
        SEEN_PROTECT.store(0, Release);
        let _ = unsafe { (p_gd as *const u8).read_volatile() };
        assert_eq!(SEEN_CODE.load(Acquire), EXCEPTION_GUARD_PAGE, "wcdemand stole PAGE_GUARD fault");

        // 4. Execute fault (what == 8) -> must pass through unhandled by wcdemand.
        extern "C" fn ret_stub() {}
        TARGET_ADDR.store(p_nx, Release);
        SEEN_CODE.store(0, Release);
        SEEN_WHAT.store(usize::MAX, Release);
        RECOVERY_RIP.store(ret_stub as *const () as usize, Release);
        let bad_fn: extern "C" fn() = unsafe { std::mem::transmute(p_nx) };
        bad_fn();
        assert_eq!(SEEN_CODE.load(Acquire), EXCEPTION_ACCESS_VIOLATION, "wcdemand stole execute fault");
        assert_eq!(SEEN_WHAT.load(Acquire), 8, "expected execute AV (what == 8)");

        freeing(a, p_ro);
    }

    pub(crate) fn refuse_commits_of(page: usize) -> impl Drop {
        probe::Refusal::of(page)
    }

    pub(crate) fn defer_taken(heap: &TestWcHeap, at: usize, len: usize) {
        assert!(crate::regions::take(at, len));
        let _scope = enter_create_scope();
        let alloc = arm_alloc_defer(len);
        assert!(allocated(heap.allocator, at, len));
        alloc.returned(at);
        assert!(confirm_pending_taken(at, len));
        assert!(finalize_create(true));
    }

    fn defer_unconfirmed(heap: &TestWcHeap, at: usize, len: usize) -> PendingDefer {
        let _scope = enter_create_scope();
        let alloc = arm_alloc_defer(len);
        assert!(allocated(heap.allocator, at, len));
        alloc.returned(at);
        take_pending().expect("the allocation was deferred")
    }

    pub(crate) fn free_taken(heap: &TestWcHeap, at: usize) {
        crate::regions::untake(at);
        freeing(heap.allocator, at);
    }

    fn live_sparse_pages() -> u64 {
        sparse_map().unwrap().live_sparse_pages.load(Acquire)
    }

    fn known_committed(page: usize) -> bool {
        let mut state = live();
        with_kept(FAST.get().copied().unwrap_or(false), &mut state.kept, |kept| kept.is_committed(page))
    }

    fn credited(at: usize) -> u64 {
        live().ranges.get(&at).unwrap().credited
    }

    fn host_states(heap: &TestWcHeap, at: usize, pages: usize) -> Vec<u32> {
        (0..pages).map(|i| heap.state_of(at + i * PAGE).0).collect()
    }

    fn dispatch_fault(at: usize, what: usize) -> i32 {
        dispatch_fault_from(0x1000, at, what)
    }

    fn dispatch_fault_from(rip: usize, at: usize, what: usize) -> i32 {
        let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        record.ExceptionAddress = rip as *mut _;
        record.NumberParameters = 2;
        record.ExceptionInformation[0] = what;
        record.ExceptionInformation[1] = at;
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = rip as u64;
        let mut pointers = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: &mut context };
        unsafe { outside(&mut pointers) }
    }

    fn protect_page(page: usize, protect: u32) {
        let mut old = 0u32;
        assert_ne!(unsafe { VirtualProtect(page as *const _, PAGE, protect, &mut old) }, 0);
    }

    fn assert_blocked<T>(thread: &std::thread::ScopedJoinHandle<'_, T>, why: &str) {
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!thread.is_finished(), "{why}");
    }

    #[test]
    fn a_reader_paused_after_its_query_resolves_once_another_thread_committed_the_page() {
        let heap = TestWcHeap::new(16);
        let writes: fn(usize) = |page| unsafe { (page as *mut u8).write_volatile(0x5A) };
        let ensures: fn(usize) = |page| {
            assert_eq!(ensure_committed(page, PAGE), Ok(1));
            unsafe { (page as *mut u8).write_volatile(0x5A) };
        };
        for (at, commit) in [(heap.page(0), writes), (heap.page(8), ensures)] {
            defer_taken(&heap, at, 2 * PAGE);
            let pause = probe::Pause::at(probe::Point::AfterQuery, at);
            std::thread::scope(|scope| {
                let reader = scope.spawn(move || unsafe { (at as *const u8).read_volatile() });
                pause.wait_until_reached();
                assert_eq!(heap.state_of(at).0, MEM_RESERVE);
                commit(at);
                assert!(!overlaps_sparse(at, PAGE));
                protect_page(at, PAGE_READONLY);
                pause.release();
                assert_eq!(reader.join().unwrap(), 0x5A);
            });
            assert_eq!(heap.state_of(at), (MEM_COMMIT, PAGE_READONLY));
            assert_eq!(heap.state_of(at + PAGE).0, MEM_RESERVE);
            protect_page(at, PAGE_READWRITE);
            free_taken(&heap, at);
        }
    }

    #[test]
    fn a_fault_on_an_accessible_page_nobody_committed_is_not_retried() {
        let heap = TestWcHeap::new(4);
        let page = heap.page(1);
        assert!(host_commit(page, PAGE, PAGE_READWRITE));
        assert_eq!(dispatch_fault(page, 0), EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(dispatch_fault(page, 1), EXCEPTION_CONTINUE_SEARCH);
    }

    #[test]
    fn a_free_waits_for_a_fault_in_flight_and_its_commit_never_reaches_the_reuse() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(2);
        defer_taken(&heap, at, 4 * PAGE);
        let first = live().ranges.get(&at).unwrap().generation;
        let pause = probe::Pause::at(probe::Point::FaultCommitted, at + PAGE);
        std::thread::scope(|scope| {
            let fault = scope.spawn(move || dispatch_fault(at + PAGE, 1));
            pause.wait_until_reached();
            let free = scope.spawn(|| free_taken(&heap, at));
            assert_blocked(&free, "the free retired a page whose commit was in flight");
            assert_eq!(heap.state_of(at + PAGE), (MEM_COMMIT, PAGE_READWRITE));
            pause.release();
            assert_eq!(fault.join().unwrap(), EXCEPTION_CONTINUE_EXECUTION);
            free.join().unwrap();
        });
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
        assert_eq!(live_sparse_pages(), 0);

        defer_taken(&heap, at, 4 * PAGE);
        assert_ne!(live().ranges.get(&at).unwrap().generation, first);
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
        assert_eq!(live_sparse_pages(), 4);
        for i in 0..4 {
            assert!(overlaps_sparse(at + i * PAGE, PAGE));
            unsafe { ((at + i * PAGE) as *mut u8).write_volatile(i as u8 + 1) };
            assert_eq!(heap.state_of(at + i * PAGE), (MEM_COMMIT, PAGE_READWRITE));
        }
        assert_eq!(live_sparse_pages(), 0);
        free_taken(&heap, at);
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
    }

    #[test]
    fn a_commit_overtaken_by_free_and_reuse_leaves_the_new_allocation_uncommitted() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        let fall_back: fn(PendingDefer) = |stale| assert!(fallback_commit_token(stale));
        let ensure: fn(PendingDefer) = |stale| {
            assert_eq!(ensure_committed(stale.at, stale.len), Err(Uncovered { committed: 0 }));
        };
        for commit in [fall_back, ensure] {
            let stale = defer_unconfirmed(&heap, at, 4 * PAGE);
            let pause = probe::Pause::at(probe::Point::BeforeClaim, at);
            std::thread::scope(|scope| {
                let late = scope.spawn(move || commit(stale));
                pause.wait_until_reached();
                freeing(heap.allocator, at);
                defer_taken(&heap, at, 4 * PAGE);
                pause.release();
                late.join().unwrap();
            });
            assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
            assert_eq!(live_sparse_pages(), 4);
            assert_eq!(credited(at), 0);
            free_taken(&heap, at);
        }
    }

    #[test]
    fn a_free_waits_for_a_claimed_commit() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        defer_taken(&heap, at, 4 * PAGE);
        let pause = probe::Pause::at(probe::Point::AfterClaim, at);
        std::thread::scope(|scope| {
            let ensure = scope.spawn(move || ensure_committed(at, 4 * PAGE));
            pause.wait_until_reached();
            let free = scope.spawn(|| free_taken(&heap, at));
            assert_blocked(&free, "the free retired pages claimed for a commit");
            pause.release();
            assert_eq!(ensure.join().unwrap(), Ok(4));
            free.join().unwrap();
        });
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
        defer_taken(&heap, at, 4 * PAGE);
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
        assert_eq!(live_sparse_pages(), 4);
        free_taken(&heap, at);
    }

    #[test]
    fn a_page_touched_before_the_rejection_is_committed_again_after_its_eviction() {
        let heap = TestWcHeap::with(16, true, Some(PAGE));
        let evictor = heap.page(12);
        for (pages, touched) in [(1, 0), (3, 1)] {
            let at = heap.page(4);
            let page = at + touched * PAGE;
            let pending = defer_unconfirmed(&heap, at, pages * PAGE);
            unsafe { (page as *mut u8).write_volatile(0x77) };
            assert!(reject_token(pending));
            assert_eq!(host_states(&heap, at, pages), vec![MEM_COMMIT; pages]);
            for i in 0..pages {
                assert!(known_committed(at + i * PAGE), "page {i} of {pages} left out of the known commits");
            }
            assert_eq!(credited(at), (pages * PAGE) as u64);
            assert_eq!(unsafe { (page as *const u8).read_volatile() }, 0x77);

            freeing(heap.allocator, at);
            assert!(allocated(heap.allocator, evictor, 2 * PAGE));
            freeing(heap.allocator, evictor);
            assert_eq!(host_states(&heap, at, pages), vec![MEM_RESERVE; pages], "evicted");

            assert!(allocated(heap.allocator, at, pages * PAGE));
            assert_eq!(host_states(&heap, at, pages), vec![MEM_COMMIT; pages], "reused");
            freeing(heap.allocator, at);
            assert!(allocated(heap.allocator, evictor, 2 * PAGE));
            freeing(heap.allocator, evictor);

            let again = defer_unconfirmed(&heap, at, pages * PAGE);
            assert_eq!(host_states(&heap, at, pages), vec![MEM_RESERVE; pages]);
            assert!(reject_token(again));
            assert_eq!(host_states(&heap, at, pages), vec![MEM_COMMIT; pages], "reused after a deferral");
            freeing(heap.allocator, at);
            assert!(allocated(heap.allocator, evictor, 2 * PAGE));
            freeing(heap.allocator, evictor);
        }
    }

    #[test]
    fn a_refused_boundary_commit_fails_the_allocation_and_loses_no_page() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(2) + 0x800;
        for (refused, committed) in [(heap.page(2), heap.page(5)), (heap.page(5), heap.page(2))] {
            let refusal = probe::Refusal::of(refused);
            {
                let _scope = enter_create_scope();
                let alloc = arm_alloc_defer(3 * PAGE);
                assert!(!allocated(heap.allocator, at, 3 * PAGE), "a refused boundary reported success");
                alloc.returned(0);
                assert!(take_pending().is_none());
            }
            assert_eq!(heap.state_of(refused).0, MEM_RESERVE);
            assert!(!known_committed(refused));
            assert_eq!(heap.state_of(committed).0, MEM_COMMIT);
            assert!(known_committed(committed));
            assert_eq!(credited(at), PAGE as u64);
            assert_eq!(live_sparse_pages(), 2);
            assert!(overlaps_sparse(heap.page(3), PAGE) && overlaps_sparse(heap.page(4), PAGE));

            freeing(heap.allocator, at);
            assert_eq!(live_sparse_pages(), 0);
            assert_eq!(host_states(&heap, heap.page(2), 4), [MEM_RESERVE; 4]);
            drop(refusal);
            assert!(allocated(heap.allocator, at, 3 * PAGE));
            assert_eq!(host_states(&heap, heap.page(2), 4), [MEM_COMMIT; 4]);
            freeing(heap.allocator, at);
        }
    }

    #[test]
    fn refused_padding_keeps_every_missing_page_owned_until_it_is_committed() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        assert!(crate::regions::take(at, 2 * PAGE));
        {
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(3 * PAGE);
            assert!(allocated(heap.allocator, at, 3 * PAGE));
            alloc.returned(at);
            let refusal = probe::Refusal::of(at + 2 * PAGE);
            assert!(!confirm_pending_taken(at, 2 * PAGE));
            assert_eq!(live().ranges.get(&at).unwrap().sparse_bounds, Some((at, at + 3 * PAGE)));
            assert!(overlaps_sparse(at + 2 * PAGE, PAGE));
            assert_eq!(heap.state_of(at + 2 * PAGE).0, MEM_RESERVE);
            assert!(!creation_committed(), "the creation would hand out uncommitted padding");
            drop(refusal);
            assert!(creation_committed());
            assert_eq!(host_states(&heap, at, 3), [MEM_COMMIT; 3]);
            assert_eq!(live_sparse_pages(), 0);
            assert!(finalize_create(true));
        }
        free_taken(&heap, at);
        assert_eq!(host_states(&heap, at, 3), [MEM_RESERVE; 3]);
    }

    #[test]
    fn a_refused_fallback_keeps_its_token_until_every_page_is_committed() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        {
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(3 * PAGE);
            assert!(allocated(heap.allocator, at, 3 * PAGE));
            alloc.returned(at);
            unsafe { ((at + PAGE) as *mut u8).write_volatile(0x3C) };
            let refusal = probe::Refusal::of(at + 2 * PAGE);
            assert!(!reject_pending());
            assert_eq!(host_states(&heap, at, 3), [MEM_COMMIT, MEM_COMMIT, MEM_RESERVE]);
            assert_eq!(credited(at), 2 * PAGE as u64);
            assert_eq!(live_sparse_pages(), 1);
            assert!(!creation_committed(), "the creation would hand out an uncommitted page");
            drop(refusal);
            assert!(creation_committed());
            assert_eq!(host_states(&heap, at, 3), [MEM_COMMIT; 3]);
            assert_eq!(credited(at), 3 * PAGE as u64);
            assert_eq!(unsafe { ((at + PAGE) as *const u8).read_volatile() }, 0x3C);
        }
        freeing(heap.allocator, at);
    }

    fn word_of(page: usize) -> PageWord {
        let map = sparse_map().unwrap();
        map.load(map.page_index(page).unwrap())
    }

    fn put_word(page: usize, word: PageWord) {
        let map = sparse_map().unwrap();
        map.words[map.page_index(page).unwrap()].store(word.0, Release);
    }

    fn comes_true(done: impl Fn() -> bool) -> bool {
        let started = std::time::Instant::now();
        while !done() {
            if started.elapsed().as_secs() >= 5 {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    const MOVING: PageWord = PageWord((PageState::Moving as u64) << STATE_SHIFT);

    #[test]
    fn nobody_joins_a_page_once_its_retirement_waits_for_the_claims_it_has() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        let page = at + PAGE;
        defer_taken(&heap, at, 4 * PAGE);
        let pause = probe::Pause::at(probe::Point::FaultCommitted, page);
        std::thread::scope(|scope| {
            let first = scope.spawn(move || dispatch_fault(page, 1));
            pause.wait_until_reached();
            assert_eq!(word_of(page).claims(), 1);
            let free = scope.spawn(|| free_taken(&heap, at));
            assert!(comes_true(|| word_of(page).retiring()), "the retirement never closed the page");
            let waiting = probe::WAITING.load(Acquire);
            let late: Vec<_> = (0..4).map(|_| scope.spawn(move || dispatch_fault(page, 1))).collect();
            let all_wait = comes_true(|| probe::WAITING.load(Acquire) == waiting + 4);
            let (claims, retiring) = (word_of(page).claims(), word_of(page).retiring());
            pause.release();
            assert_eq!((claims, retiring, all_wait), (1, true, true), "a late fault joined a page being retired");
            assert_eq!(first.join().unwrap(), EXCEPTION_CONTINUE_EXECUTION);
            free.join().unwrap();
            for fault in late {
                fault.join().unwrap();
            }
        });
        assert_eq!(host_states(&heap, at, 4), [MEM_RESERVE; 4]);
        assert_eq!(word_of(page), PageWord(0));
    }

    #[test]
    fn a_fault_that_meets_a_decommit_neither_pins_nor_commits_the_page_again() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        assert!(allocated(heap.allocator, at, 2 * PAGE));
        let pause = probe::Pause::at(probe::Point::Decommitting, at);
        std::thread::scope(|scope| {
            let free = scope.spawn(|| freeing(heap.allocator, at));
            pause.wait_until_reached();
            assert_eq!(word_of(at), MOVING);
            let waiting = probe::WAITING.load(Acquire);
            let late: Vec<_> = (0..4).map(|i| scope.spawn(move || dispatch_fault(at, i & 1))).collect();
            let all_wait = comes_true(|| probe::WAITING.load(Acquire) == waiting + 4);
            let word = word_of(at);
            pause.release();
            assert_eq!((word, all_wait), (MOVING, true), "a fault pinned a page in the middle of its decommit");
            free.join().unwrap();
            for fault in late {
                assert_eq!(fault.join().unwrap(), EXCEPTION_CONTINUE_SEARCH);
            }
        });
        assert_eq!(host_states(&heap, at, 2), [MEM_RESERVE; 2], "a late fault committed a page just decommitted");
        assert_eq!(word_of(at), PageWord(0));
    }

    #[test]
    fn retirements_end_under_faults_that_never_stop() {
        const ROUNDS: usize = 100;
        const PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let started = std::time::Instant::now();
        let (rounds, pinned_moving) = std::thread::scope(|scope| {
            let faults: Vec<_> = (0..4)
                .map(|worker| {
                    let stop = &stop;
                    scope.spawn(move || {
                        let mut pinned_moving = false;
                        while !stop.load(Acquire) && started.elapsed() < PATIENCE {
                            dispatch_fault(at, worker & 1);
                            let word = word_of(at);
                            pinned_moving |= word.state() == PageState::Moving && word.claims() != 0;
                        }
                        pinned_moving
                    })
                })
                .collect();
            let mut rounds = 0;
            while rounds < ROUNDS && started.elapsed() < PATIENCE {
                assert!(allocated(heap.allocator, at, PAGE));
                freeing(heap.allocator, at);
                rounds += 1;
            }
            stop.store(true, Release);
            (rounds, faults.into_iter().any(|fault| fault.join().unwrap()))
        });
        assert_eq!(rounds, ROUNDS, "a retirement was held up by new claims");
        assert!(!pinned_moving, "a page was claimed while it moved");
        let word = word_of(at);
        assert_eq!((word.claims(), word.retiring()), (0, false));
    }

    #[test]
    fn a_fault_that_waited_answers_for_the_state_the_page_settled_in() {
        let heap = TestWcHeap::new(16);
        let map = sparse_map().unwrap();
        let successor = PageWord(0).entering(PageState::Sparse, 77);
        let committed = PageWord(0).entering(PageState::Committed, 0);
        let cases = [
            (successor, None, 1, EXCEPTION_CONTINUE_EXECUTION, successor.touched()),
            (committed, Some(PAGE_READWRITE), 1, EXCEPTION_CONTINUE_EXECUTION, committed),
            (committed, Some(PAGE_READONLY), 0, EXCEPTION_CONTINUE_EXECUTION, committed),
            (committed, Some(PAGE_READONLY), 1, EXCEPTION_CONTINUE_SEARCH, committed),
            (PageWord(0), Some(PAGE_READWRITE), 1, EXCEPTION_CONTINUE_SEARCH, PageWord(0)),
        ];
        for (i, (settled, protect, what, answer, left)) in cases.into_iter().enumerate() {
            let page = heap.page(i);
            if let Some(protect) = protect {
                assert!(host_commit(page, PAGE, PAGE_READWRITE));
                protect_page(page, protect);
            }
            put_word(page, MOVING);
            let waiting = probe::WAITING.load(Acquire);
            let got = std::thread::scope(|scope| {
                let fault = scope.spawn(move || dispatch_fault(page, what));
                assert!(comes_true(|| probe::WAITING.load(Acquire) > waiting), "the fault never waited");
                map.live_sparse_pages.fetch_add(u64::from(settled.state() == PageState::Sparse), Release);
                put_word(page, settled);
                fault.join().unwrap()
            });
            assert_eq!((got, word_of(page)), (answer, left), "case {i}");
        }
        assert_eq!(heap.state_of(heap.page(0)), (MEM_COMMIT, PAGE_READWRITE));
        assert_eq!(live_sparse_pages(), 0);
    }

    #[test]
    fn a_wait_past_its_budget_pins_nothing() {
        let heap = TestWcHeap::new(4);
        let page = heap.page(1);
        let map = sparse_map().unwrap();
        put_word(page, MOVING);
        assert!(matches!(map.admit_fault(1, 8), Admission::Unsettled));
        assert_eq!(word_of(page), MOVING);
        assert_eq!(heap.state_of(page).0, MEM_RESERVE);
    }

    #[test]
    fn a_fault_that_outwaits_its_budget_is_passed_on() {
        let heap = TestWcHeap::new(4);
        TEST_FAULT_RETRIES.store(8, Release);
        let closing = PageWord(PageWord(0).entering(PageState::Sparse, 77).0 + 1).closed();
        for (i, held) in [MOVING, closing].into_iter().enumerate() {
            let page = heap.page(i);
            put_word(page, held);
            let queries = probe::QUERIES.load(Relaxed);
            for what in [0, 1] {
                assert_eq!((dispatch_fault(page, what), word_of(page)), (EXCEPTION_CONTINUE_SEARCH, held));
            }
            assert_eq!(probe::QUERIES.load(Relaxed), queries);
            assert_eq!(heap.state_of(page).0, MEM_RESERVE);
        }
    }

    #[test]
    fn a_decommit_that_settles_by_the_last_read_is_not_undone() {
        let heap = TestWcHeap::with(16, true, Some(0));
        TEST_FAULT_RETRIES.store(8, Release);
        let at = heap.page(4);
        let map = sparse_map().unwrap();
        for what in [0, 1] {
            assert!(allocated(heap.allocator, at, PAGE));
            map.begin_decommit(at, at + PAGE);
            let pause = probe::Pause::at(probe::Point::BudgetSpent, at);
            let answer = std::thread::scope(|scope| {
                let fault = scope.spawn(move || dispatch_fault(at, what));
                pause.wait_until_reached();
                assert_eq!((word_of(at), heap.state_of(at).0), (MOVING, MEM_COMMIT));
                freeing(heap.allocator, at);
                assert_eq!((word_of(at), heap.state_of(at).0), (PageWord(0), MEM_RESERVE));
                pause.release();
                fault.join().unwrap()
            });
            assert_eq!(answer, EXCEPTION_CONTINUE_SEARCH);
            assert_eq!(heap.state_of(at).0, MEM_RESERVE, "the last read committed a page just decommitted");
            assert_eq!(word_of(at), PageWord(0));
        }
    }

    fn fault_that_loses_every_claim(at: usize, what: usize, settle: impl FnOnce()) -> i32 {
        const BUDGET: u32 = 8;
        TEST_FAULT_RETRIES.store(BUDGET, Release);
        let (word, waiting) = (word_of(at), probe::WAITING.load(Acquire));
        let rival = probe::Rival::of(at, u64::from(BUDGET));
        let pause = probe::Pause::at(probe::Point::BudgetSpent, at);
        std::thread::scope(|scope| {
            let fault = scope.spawn(move || dispatch_fault(at, what));
            pause.wait_until_reached();
            assert_eq!((rival.losses_left(), word_of(at)), (0, word));
            settle();
            pause.release();
            let answer = fault.join().unwrap();
            assert_eq!(probe::WAITING.load(Acquire), waiting, "the fault saw a retirement");
            answer
        })
    }

    #[test]
    fn a_page_retired_after_every_claim_was_lost_is_not_committed_again() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        for what in [0, 1] {
            for deferred in [false, true] {
                if deferred {
                    defer_taken(&heap, at, PAGE);
                } else {
                    assert!(allocated(heap.allocator, at, PAGE));
                }
                let answer = fault_that_loses_every_claim(at, what, || {
                    if deferred {
                        free_taken(&heap, at);
                    } else {
                        freeing(heap.allocator, at);
                    }
                    assert_eq!((word_of(at), heap.state_of(at).0), (PageWord(0), MEM_RESERVE));
                });
                assert_eq!(answer, EXCEPTION_CONTINUE_SEARCH, "what {what} deferred {deferred}");
                assert_eq!(heap.state_of(at).0, MEM_RESERVE, "the last read committed a page just retired");
                assert_eq!(word_of(at), PageWord(0));
            }
        }
    }

    #[test]
    fn a_page_still_deferred_after_every_claim_was_lost_is_resolved_by_the_last_read() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        defer_taken(&heap, at, PAGE);
        let deferred = word_of(at);
        assert_eq!(fault_that_loses_every_claim(at, 1, || {}), EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!((word_of(at), heap.state_of(at)), (deferred.touched(), (MEM_COMMIT, PAGE_READWRITE)));
        free_taken(&heap, at);
    }

    #[test]
    fn a_page_that_settles_live_by_the_last_read_is_resolved() {
        let heap = TestWcHeap::new(4);
        TEST_FAULT_RETRIES.store(8, Release);
        let map = sparse_map().unwrap();
        let successor = PageWord(0).entering(PageState::Sparse, 77);
        let committed = PageWord(0).entering(PageState::Committed, 0);
        assert!(host_commit(heap.page(1), PAGE, PAGE_READWRITE));
        for (i, settled, left) in [(0, successor, successor.touched()), (1, committed, committed)] {
            let page = heap.page(i);
            put_word(page, MOVING);
            let pause = probe::Pause::at(probe::Point::BudgetSpent, page);
            let answer = std::thread::scope(|scope| {
                let fault = scope.spawn(move || dispatch_fault(page, 1));
                pause.wait_until_reached();
                map.live_sparse_pages.fetch_add(u64::from(settled.state() == PageState::Sparse), Release);
                put_word(page, settled);
                pause.release();
                fault.join().unwrap()
            });
            assert_eq!((answer, word_of(page)), (EXCEPTION_CONTINUE_EXECUTION, left), "case {i}");
            assert_eq!(heap.state_of(page), (MEM_COMMIT, PAGE_READWRITE));
        }
        assert_eq!(live_sparse_pages(), 0);
    }

    #[test]
    fn a_first_touch_overtaken_by_a_proactive_commit_runs_again() {
        let heap = TestWcHeap::new(32);
        let reads: fn(usize) = |at| assert_eq!(unsafe { (at as *const u8).read_volatile() }, 0x11);
        let writes: fn(usize) = |at| unsafe { (at as *mut u8).write_volatile(0x5A) };
        let dispatches_read: fn(usize) = |at| assert_eq!(dispatch_fault(at, 0), EXCEPTION_CONTINUE_EXECUTION);
        let dispatches_write: fn(usize) = |at| assert_eq!(dispatch_fault(at, 1), EXCEPTION_CONTINUE_EXECUTION);
        let touches = [(dispatches_read, 0x11), (dispatches_write, 0x11), (reads, 0x11), (writes, 0x5A)];
        for (i, (touch, left)) in touches.into_iter().enumerate() {
            let at = heap.page(4 * i);
            defer_taken(&heap, at, 2 * PAGE);
            let deferred = word_of(at);
            assert_ne!(deferred.generation(), 0);
            let pause = probe::Pause::at(probe::Point::BeforeAdmission, at);
            std::thread::scope(|scope| {
                let first = scope.spawn(move || touch(at));
                pause.wait_until_reached();
                assert_eq!((word_of(at), heap.state_of(at).0), (deferred, MEM_RESERVE));
                assert_eq!(ensure_committed(at, PAGE), Ok(1));
                assert_eq!(word_of(at), deferred.entering(PageState::Committed, deferred.generation()));
                assert_eq!(heap.state_of(at), (MEM_COMMIT, PAGE_READWRITE));
                unsafe { (at as *mut u8).write_volatile(0x11) };
                pause.release();
                first.join().unwrap();
            });
            assert_eq!(unsafe { (at as *const u8).read_volatile() }, left);
            assert_eq!(heap.state_of(at + PAGE).0, MEM_RESERVE);
            free_taken(&heap, at);
        }
    }

    #[test]
    fn a_fault_on_a_once_deferred_page_runs_again_only_once() {
        const ONCE: [i32; 3] = [EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_CONTINUE_SEARCH];
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        let thrice = |rip, at, what| [(); 3].map(|()| dispatch_fault_from(rip, at, what));
        for _ in 0..2 {
            defer_taken(&heap, at, 2 * PAGE);
            assert_eq!(ensure_committed(at, 2 * PAGE), Ok(2));
            for (rip, at, what) in [(1, at, 1), (1, at, 0), (2, at, 0), (2, at + 8, 0), (2, at + PAGE + 8, 0)] {
                assert_eq!(thrice(rip, at, what), ONCE, "rip {rip} at {at:#x} what {what}");
            }
            let last = at + PAGE + 8;
            assert_eq!(std::thread::scope(|scope| scope.spawn(move || thrice(2, last, 0)).join().unwrap()), ONCE);

            let word = word_of(last);
            put_word(last, PageWord(word.0 + 1));
            assert_eq!(dispatch_fault_from(2, last, 0), EXCEPTION_CONTINUE_SEARCH, "another claim made the fault new");
            put_word(last, word);

            assert_eq!(dispatch_fault_from(1, at, 1), EXCEPTION_CONTINUE_EXECUTION);
            free_taken(&heap, at);
        }
        defer_taken(&heap, at, 2 * PAGE);
        assert_eq!(ensure_committed(at, 2 * PAGE), Ok(2));
        assert_eq!(thrice(1, at, 1), ONCE, "a new deferral of the page kept the old retry");
        free_taken(&heap, at);
    }

    #[test]
    fn a_once_deferred_page_is_run_again_only_when_plainly_readable_and_writable() {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "C" {
            static larp_read_in_place_at: u8;
        }
        let heap = TestWcHeap::new(16);
        let (eager, at) = (heap.page(1), heap.page(4));
        assert!(allocated(heap.allocator, eager, PAGE));
        defer_taken(&heap, at, 2 * PAGE);
        assert_eq!(ensure_committed(at, PAGE), Ok(1));
        let word = word_of(at);
        for protect in [PAGE_READWRITE | PAGE_GUARD, PAGE_READONLY, PAGE_NOACCESS] {
            protect_page(at, protect);
            for what in [0, 1] {
                assert_eq!(dispatch_fault(at, what), EXCEPTION_CONTINUE_SEARCH, "protect {protect:#x} what {what}");
            }
            assert_eq!(heap.state_of(at), (MEM_COMMIT, protect));
        }
        protect_page(at, PAGE_READWRITE);
        assert_eq!(dispatch_fault(at, 8), EXCEPTION_CONTINUE_SEARCH);
        #[cfg(target_arch = "x86_64")]
        for what in [0, 1] {
            let copying = std::ptr::addr_of!(larp_read_in_place_at) as usize;
            assert_eq!(dispatch_fault_from(copying, at, what), EXCEPTION_CONTINUE_SEARCH);
        }
        for what in [0, 1] {
            assert_eq!(dispatch_fault(eager, what), EXCEPTION_CONTINUE_SEARCH);
        }
        assert_eq!(word_of(eager), PageWord(0).entering(PageState::Committed, 0));
        assert_eq!(dispatch_fault(at, 0), EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(word_of(at), word);
        freeing(heap.allocator, eager);
        free_taken(&heap, at);
    }

    #[test]
    fn a_page_with_every_claim_taken_refuses_one_more() {
        let heap = TestWcHeap::new(16);
        let at = heap.page(4);
        defer_taken(&heap, at, PAGE);
        let open = word_of(at);
        let full = PageWord(open.0 + CLAIM_MAX);
        put_word(at, full);
        assert_eq!(full.claims(), CLAIM_MAX);
        assert_eq!(full.state(), PageState::Sparse);
        assert_eq!(dispatch_fault(at, 1), EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(word_of(at), full, "a fault's claim carried into the page's state");
        assert_eq!(ensure_committed(at, PAGE), Err(Uncovered { committed: 0 }));
        assert_eq!(word_of(at), full, "a commit's claim carried into the page's state");
        assert_eq!(heap.state_of(at).0, MEM_RESERVE);

        put_word(at, PageWord(full.0 - 1));
        assert_eq!(dispatch_fault(at, 1), EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(word_of(at).claims(), CLAIM_MAX - 1);
        assert_eq!(word_of(at).state(), PageState::Touched);
        put_word(at, PageWord(word_of(at).0 & !CLAIM_MAX));
        free_taken(&heap, at);
    }

    #[test]
    fn an_allocation_past_the_last_generation_is_committed_at_once() {
        let heap = TestWcHeap::with(16, true, Some(0));
        let at = heap.page(4);
        live().next = GEN_MASK - 1;
        defer_taken(&heap, at, 2 * PAGE);
        assert!(word_of(at).deferred_by(GEN_MASK - 1));
        assert_eq!(host_states(&heap, at, 2), [MEM_RESERVE; 2]);
        free_taken(&heap, at);
        for generation in [GEN_MASK, GEN_MASK + 1, u64::MAX, u64::MAX] {
            if generation == u64::MAX {
                live().next = u64::MAX;
            }
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(2 * PAGE);
            assert!(allocated(heap.allocator, at, 2 * PAGE));
            alloc.returned(at);
            assert_eq!(live().ranges.get(&at).unwrap().generation, generation);
            assert_eq!(live_sparse_pages(), 0, "generation {generation:#x} was deferred");
            assert_eq!(host_states(&heap, at, 2), [MEM_COMMIT; 2]);
            assert!(creation_committed());
            freeing(heap.allocator, at);
        }
    }

    #[test]
    fn a_fault_on_a_page_long_committed_is_passed_on() {
        let heap = TestWcHeap::new(16);
        let at = heap.page(4);
        assert!(allocated(heap.allocator, at, PAGE));
        let word = word_of(at);
        assert_eq!(word.state(), PageState::Committed);
        for what in [0, 1] {
            assert_eq!(dispatch_fault(at, what), EXCEPTION_CONTINUE_SEARCH);
        }
        assert_eq!(word_of(at), word);

        let deferred = heap.page(8);
        defer_taken(&heap, deferred, 2 * PAGE);
        let pause = probe::Pause::at(probe::Point::AfterQuery, deferred);
        std::thread::scope(|scope| {
            let fault = scope.spawn(move || dispatch_fault(deferred, 1));
            pause.wait_until_reached();
            assert_eq!(ensure_committed(deferred, PAGE), Ok(1));
            pause.release();
            assert_eq!(fault.join().unwrap(), EXCEPTION_CONTINUE_EXECUTION);
        });
        assert_eq!(word_of(deferred).state(), PageState::Committed);
        assert_eq!(
            [dispatch_fault(deferred, 1), dispatch_fault(deferred, 1)],
            [EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH]
        );
        freeing(heap.allocator, at);
        free_taken(&heap, deferred);
    }

    #[test]
    fn the_harvest_turns_the_deferral_off() {
        crate::uma_harvest::harvesting_here(|| {
            let heap = TestWcHeap::new(16);
            let at = heap.page(4);
            assert!(!lazy_taken_enabled());
            assert!(sparse_map().is_none());
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(4 * PAGE);
            assert!(allocated(heap.allocator, at, 4 * PAGE));
            alloc.returned(at);
            assert_eq!(host_states(&heap, at, 4), [MEM_COMMIT; 4]);
            assert!(!any_sparse() && !overlaps_sparse(at, 4 * PAGE));
            assert!(creation_committed());
            freeing(heap.allocator, at);
        });
        let heap = TestWcHeap::new(16);
        assert!(lazy_taken_enabled());
        assert!(sparse_map().is_some());
        drop(heap);
    }

    #[test]
    fn a_partly_refused_span_reports_what_is_left_uncovered() {
        let heap = TestWcHeap::new(16);
        let at = heap.page(4);
        defer_taken(&heap, at, 4 * PAGE);
        unsafe { ((at + PAGE) as *mut u8).write_volatile(1) };
        let refusal = probe::Refusal::of(at + 3 * PAGE);
        assert_eq!(ensure_committed(at, 4 * PAGE), Err(Uncovered { committed: 1 }));
        assert_eq!(ensure_committed(at, PAGE), Ok(0));
        assert_eq!(ensure_committed(at + PAGE, usize::MAX - at), Err(Uncovered { committed: 0 }));
        drop(refusal);
        assert_eq!(ensure_committed(at, 4 * PAGE), Ok(2));
        assert_eq!(host_states(&heap, at, 4), [MEM_COMMIT; 4]);
        free_taken(&heap, at);
    }

    #[test]
    fn the_disabled_handler_makes_no_query_and_dispatches_as_before() {
        let heap = TestWcHeap::with(8, false, None);
        assert!(sparse_map().is_none());
        let queries = probe::QUERIES.load(Relaxed);
        let commits = COUNTS[2].load(Relaxed);
        for (i, write) in [false, true].into_iter().enumerate() {
            let page = heap.page(i);
            if write {
                unsafe { (page as *mut u8).write_volatile(9) };
            } else {
                assert_eq!(unsafe { (page as *const u8).read_volatile() }, 0);
            }
            assert_eq!(heap.state_of(page), (MEM_COMMIT, PAGE_READWRITE));
        }
        assert_eq!(COUNTS[2].load(Relaxed), commits + 2);

        protect_page(heap.page(1), PAGE_READONLY);
        assert_eq!(dispatch_fault(heap.page(1), 1), EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(heap.state_of(heap.page(1)), (MEM_COMMIT, PAGE_READWRITE));
        assert_eq!(COUNTS[2].load(Relaxed), commits + 3);

        assert_eq!(dispatch_fault(heap.page(2), 8), EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(dispatch_fault(heap.page(8), 0), EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(dispatch_fault(heap.base - 1, 0), EXCEPTION_CONTINUE_SEARCH);
        let refusal = probe::Refusal::of(heap.page(2));
        assert_eq!(dispatch_fault(heap.page(2), 0), EXCEPTION_CONTINUE_SEARCH);
        drop(refusal);
        assert_eq!(heap.state_of(heap.page(2)).0, MEM_RESERVE);
        assert_eq!(COUNTS[2].load(Relaxed), commits + 3);
        assert_eq!(probe::QUERIES.load(Relaxed), queries, "the disabled handler queried the host");
    }

    #[test]
    fn the_sparse_count_covers_every_page_while_it_is_published_and_cleared() {
        let heap = TestWcHeap::new(8);
        let at = heap.page(2);
        let map = sparse_map().unwrap();
        let publishing = probe::Pause::at(probe::Point::BeforeSparsePublished, at);
        std::thread::scope(|scope| {
            let alloc = scope.spawn(|| defer_taken(&heap, at, PAGE));
            publishing.wait_until_reached();
            assert!(!map.is_sparse_addr(at));
            assert_eq!(live_sparse_pages(), 1, "a page would be sparse before it is counted");
            publishing.release();
            alloc.join().unwrap();
        });
        drop(publishing);
        assert!(overlaps_sparse(at, 1));

        let clearing = probe::Pause::at(probe::Point::SparseCleared, at);
        std::thread::scope(|scope| {
            let ensure = scope.spawn(move || ensure_committed(at, PAGE));
            clearing.wait_until_reached();
            assert!(!map.is_sparse_addr(at));
            assert_eq!(heap.state_of(at).0, MEM_COMMIT);
            assert_eq!(live_sparse_pages(), 1, "the count dropped before the page was cleared");
            clearing.release();
            assert_eq!(ensure.join().unwrap(), Ok(1));
        });
        assert_eq!(live_sparse_pages(), 0);
        free_taken(&heap, at);
    }

    #[test]
    fn an_unrelated_allocation_inside_the_call_never_keeps_the_deferral() {
        let heap = TestWcHeap::new(32);
        let (other, at) = (heap.page(0), heap.page(16));
        for other_len in [8 * PAGE, 4 * PAGE + 1, 2 * PAGE] {
            let _scope = enter_create_scope();
            let alloc = arm_alloc_defer(4 * PAGE);
            assert!(allocated(heap.allocator, other, other_len));
            assert!(!overlaps_sparse(other, other_len), "an allocation of {other_len} bytes took the deferral");
            assert!(allocated(heap.allocator, at, 4 * PAGE));
            alloc.returned(at);
            assert!(overlaps_sparse(at, 4 * PAGE));
            assert!(reject_pending());
            freeing(heap.allocator, at);
            freeing(heap.allocator, other);
            let mut state = live();
            with_kept(FAST.get().copied().unwrap_or(false), &mut state.kept, |kept| {
                while let Some((lo, hi)) = kept.oldest() {
                    kept.mark(lo, hi, false);
                    decommit_range(lo, hi);
                }
            });
        }

        let _scope = enter_create_scope();
        let alloc = arm_alloc_defer(4 * PAGE);
        assert!(allocated(heap.allocator, other, 4 * PAGE));
        assert!(overlaps_sparse(other, 4 * PAGE));
        assert!(allocated(heap.allocator, at, 4 * PAGE));
        alloc.returned(at);
        assert!(take_pending().is_none());
        assert_eq!(host_states(&heap, other, 4), [MEM_COMMIT; 4]);
        assert_eq!(host_states(&heap, at, 4), [MEM_COMMIT; 4]);
        freeing(heap.allocator, other);
        freeing(heap.allocator, at);
    }
}
