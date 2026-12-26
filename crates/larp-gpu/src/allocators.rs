//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and native compute
/// queue lists (`LARP_REAL_COMPUTE_QUEUE=1`).
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
pub(crate) const KIND_COUNT: usize = 3;
const KINDS: [D3D12_COMMAND_LIST_TYPE; KIND_COUNT] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

#[allow(dead_code)]
pub(crate) const fn type_of(kind: usize) -> D3D12_COMMAND_LIST_TYPE {
    KINDS[kind]
}

/// One thread's reset-and-free allocators, by kind (LIFO for hot reuse, #5573).
struct Home<T> {
    by_kind: Mutex<[Vec<T>; KIND_COUNT]>,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self { by_kind: Mutex::new([Vec::new(), Vec::new(), Vec::new()]) }
    }

    fn push(&self, kind: usize, item: T, free_counts: &[AtomicUsize; KIND_COUNT]) {
        self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].push(item);
        free_counts[kind].fetch_add(1, Relaxed);
    }

    fn pop(&self, kind: usize, free_counts: &[AtomicUsize; KIND_COUNT]) -> Option<T> {
        let item = self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
        if item.is_some() {
            free_counts[kind].fetch_sub(1, Relaxed);
        }
        item
    }

    fn drain_all(&self, free_counts: &[AtomicUsize; KIND_COUNT]) -> Vec<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = Vec::with_capacity(by_kind[DIRECT].len() + by_kind[COPY].len() + by_kind[COMPUTE].len());
        for (kind, q) in by_kind.iter_mut().enumerate() {
            free_counts[kind].fetch_sub(q.len(), Relaxed);
            drained.append(q);
        }
        drained
    }
}

/// Reset allocators currently held across all threads' [`Home`] pools, by kind.
static HOME_FREE_COUNT: [AtomicUsize; KIND_COUNT] = [const { AtomicUsize::new(0) }; KIND_COUNT];

/// `LARP_ALLOCATOR_AFFINE=0` reverts to the global shared `FREE` stack instead
/// of per-thread affine [`Home`] pools (default ON).
fn allocator_affine_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_ALLOCATOR_AFFINE").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    home: Weak<Home<Arc<Pooled>>>,
    recycle_at: u32,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// Lists recorded on this allocator since its last reset (`M4` spike check).
    lists_since_reset: u32,
    /// One of those lists is recording.
    recording: bool,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
    resets: u32,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Allocators reset, with no list recorded from them, by kind.
static FREE: Mutex<[Vec<Arc<Pooled>>; KIND_COUNT]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);

/// `LARP_ALLOCATOR_TRIM=0` disables 1-by-1 release of peak-spiked / excess
/// command allocators (default ON: frees permanently inflated NVIDIA UMD
/// commit after heavy loading frames).
fn allocator_trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_ALLOCATOR_TRIM").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// `LARP_V2_ALLOC_RECYCLE`, read once ([`allocator_recycle_on`]).
static RECYCLE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn allocator_recycle_on() -> bool {
    *RECYCLE_ON.get_or_init(|| {
        let enabled = !matches!(
            std::env::var("LARP_V2_ALLOC_RECYCLE").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!(enabled, "allocators: v2 command allocator recycle after 256 resets (LARP_V2_ALLOC_RECYCLE)");
        enabled
    })
}

const MAX_RESETS: u32 = 256;
const RECYCLE_SPREAD: u32 = 32;
static RECYCLE_SEQ: AtomicU32 = AtomicU32::new(0);

fn recycle_threshold(seq: u32) -> u32 {
    MAX_RESETS + seq % RECYCLE_SPREAD
}

fn recycle_due(resets: u32, recycle_at: u32) -> bool {
    resets >= recycle_at
}

const SPIKE_LISTS: u32 = 64;
const FREE_CAP: usize = 24;
const SPIKE_LISTS_OPT: u32 = 512;
const FREE_CAP_OPT: usize = 96;

/// `LARP_ALLOCATOR_POOL_OPT=0` reverts to the legacy `SPIKE_LISTS=64 / FREE_CAP=24`
/// trim thresholds (default ON: prevents 8-worker per-frame command-allocator
/// destroy/recreate churn and NVIDIA `WaitForSynchronizationObjectFromCpu` stalls).
fn allocator_pool_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_ALLOCATOR_POOL_OPT").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Resets an allocator no lease and no thread holds and keeps it for reuse
/// (returned to its owning thread's [`Home`] pool when `LARP_ALLOCATOR_AFFINE`
/// is ON, else to the global `FREE` stack), or drops it 1-by-1 when it spiked
/// past the spike threshold or the free pool is full.
fn free(pooled: Arc<Pooled>) {
    let opt = allocator_pool_opt_on();
    let spike_limit = if opt { SPIKE_LISTS_OPT } else { SPIKE_LISTS };
    let free_cap = if opt { FREE_CAP_OPT } else { FREE_CAP };
    let (spiked, resets) = {
        let mut s = lock(&pooled);
        let n = s.lists_since_reset;
        s.lists_since_reset = 0;
        (n > spike_limit, s.resets)
    };
    if allocator_trim_on() && spiked {
        // Drop the spiked allocator 1-by-1 so NVIDIA's D3D12 UMD releases
        // its permanently retained peak commit instead of hoarding it forever.
        drop(pooled);
        return;
    }
    if allocator_recycle_on() && recycle_due(resets, pooled.recycle_at) {
        COUNTS[RECYCLED].fetch_add(1, Relaxed);
        drop(pooled);
        return;
    }
    let affine = allocator_affine_on();
    let home = if affine {
        match pooled.home.upgrade() {
            Some(h) => Some(h),
            None => return,
        }
    } else {
        None
    };
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    {
        let mut s = lock(&pooled);
        s.resets = s.resets.saturating_add(1);
    }
    let kind = pooled.kind;
    if let Some(home) = home {
        if allocator_trim_on() && HOME_FREE_COUNT[kind].load(Relaxed) >= free_cap {
            drop(pooled);
            return;
        }
        home.push(kind, pooled, &HOME_FREE_COUNT);
        return;
    }
    let mut free_list = FREE.lock().unwrap_or_else(|e| e.into_inner());
    if allocator_trim_on() && free_list[kind].len() >= free_cap {
        drop(free_list);
        drop(pooled);
        return;
    }
    free_list[kind].push(pooled);
}

/// A thread's allocators for the frame, by kind, and its affine free pool.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; KIND_COUNT],
    home: Option<Arc<Home<Arc<Pooled>>>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind_vec in &mut self.by_kind {
            drain_preserving_capacity(kind_vec, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
        if let Some(home) = self.home.take() {
            drop(home.drain_all(&HOME_FREE_COUNT));
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()], home: None })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = allocator_affine_on()
                        .then(|| taken.home.get_or_insert_with(|| Arc::new(Home::new())).clone());
                    let p = take(kind, true, home.as_ref())?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false, None)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    state.lists_since_reset = state.lists_since_reset.saturating_add(1);
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in this thread's [`Home`] pool (or global
/// `FREE` when affine pooling is off) or made, taken by a thread (`taken`) or
/// by one list alone.
fn take(
    kind: usize,
    taken: bool,
    home: Option<&Arc<Home<Arc<Pooled>>>>,
) -> windows::core::Result<Arc<Pooled>> {
    // Read, and logged, before any allocator is freed: the first may be freed as its thread ends
    // ([`Taken`]'s drop), when a log line can find the thread's log buffer gone and abort.
    allocator_recycle_on();
    let kept = if let Some(h) = home {
        h.pop(kind, &HOME_FREE_COUNT)
    } else if !allocator_affine_on() {
        FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop()
    } else {
        None
    };
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            let label = match kind {
                COPY => "copy command allocator",
                COMPUTE => "compute command allocator",
                _ => "command allocator",
            };
            crate::made::at(label, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                recycle_at: recycle_threshold(RECYCLE_SEQ.fetch_add(1, Relaxed)),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const RECYCLED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped, recycled] = [USED, RESET, LISTS, SKIPPED, RECYCLED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = if allocator_affine_on() {
        HOME_FREE_COUNT[DIRECT].load(Relaxed) + HOME_FREE_COUNT[COPY].load(Relaxed) + HOME_FREE_COUNT[COMPUTE].load(Relaxed)
    } else {
        FREE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(Vec::len).sum::<usize>()
    };
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {:.2} recycled after their reset limit; \
         {} alive, {free} of them reset and free; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        recycled as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        skipped as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::{
        COMPUTE, COPY, DIRECT, Home, KIND_COUNT, MAX_RESETS, RECYCLE_SPREAD, drain_preserving_capacity, recycle_due, recycle_threshold, type_of,
    };

    #[test]
    fn recycle_threshold_never_drops_before_the_reset_limit_and_spreads_a_cohort() {
        let thresholds: Vec<u32> = (0..RECYCLE_SPREAD * 3).map(recycle_threshold).collect();
        assert!(thresholds.iter().all(|&t| (MAX_RESETS..MAX_RESETS + RECYCLE_SPREAD).contains(&t)));
        let distinct: std::collections::BTreeSet<u32> = thresholds[..RECYCLE_SPREAD as usize].iter().copied().collect();
        assert_eq!(distinct.len(), RECYCLE_SPREAD as usize);
        assert_eq!(recycle_threshold(u32::MAX), MAX_RESETS + u32::MAX % RECYCLE_SPREAD);
    }

    #[test]
    fn recycle_is_due_only_once_the_allocator_reached_its_threshold() {
        let at = recycle_threshold(0);
        assert_eq!(at, MAX_RESETS);
        assert!(!recycle_due(0, at));
        assert!(!recycle_due(MAX_RESETS - 1, at));
        assert!(recycle_due(MAX_RESETS, at));
        assert!(recycle_due(u32::MAX, at));
        let late = recycle_threshold(RECYCLE_SPREAD - 1);
        assert!(!recycle_due(MAX_RESETS, late));
        assert!(recycle_due(late, late));
    }

    /// Runs `test` again alone in a new process, with `child` set there: for what a process
    /// reads once. Whether this is that run.
    fn in_own_process(test: &str, child: &str) -> bool {
        if std::env::var_os(child).is_some() {
            return true;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env(child, "1")
            .env_remove("LARP_LOG")
            .env_remove("RUST_LOG")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        false
    }

    #[test]
    fn the_first_take_reads_the_recycle_switch_with_or_without_an_adapter() {
        // What frees an allocator may run as its thread ends, when logging can abort: the
        // switch, which logs when it is read, must have been read by then. Needs no adapter:
        // without one the take fails, but after the read.
        if !in_own_process(
            "allocators::tests::the_first_take_reads_the_recycle_switch_with_or_without_an_adapter",
            "LARP_TEST_ALLOCATOR_FIRST_TAKE_CHILD",
        ) {
            return;
        }
        assert!(super::RECYCLE_ON.get().is_none());
        drop(super::take(DIRECT, false, None));
        assert!(super::RECYCLE_ON.get().is_some());
    }

    #[test]
    fn a_thread_that_frees_the_first_allocator_as_it_ends_does_not_abort() {
        // The switch is read once a process, and the failure is an abort.
        if !in_own_process(
            "allocators::tests::a_thread_that_frees_the_first_allocator_as_it_ends_does_not_abort",
            "LARP_TEST_ALLOCATOR_THREAD_END_CHILD",
        ) {
            return;
        }
        larp_core::logging::init();
        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        std::thread::spawn(|| {
            let (lease, list) = super::create(DIRECT, &host.device).expect("a list");
            // The log's buffer is made after the thread's allocators, so it goes first.
            tracing::info!("a line of the thread's own");
            // SAFETY: an open list.
            unsafe { list.Close() }.expect("the list closes");
            lease.closed();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1u32, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut seen = Vec::new();
        drain_preserving_capacity(&mut allocators, |item| seen.push(item));
        assert_eq!(seen, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn home_keeps_allocators_affine_per_thread_and_tracks_free_count() {
        let free_counts = [const { AtomicUsize::new(0) }; KIND_COUNT];
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        heavy.push(DIRECT, "heavy-1", &free_counts);
        heavy.push(DIRECT, "heavy-2", &free_counts);
        light.push(DIRECT, "light-1", &free_counts);
        light.push(COPY, "light-copy", &free_counts);
        assert_eq!(free_counts[DIRECT].load(Relaxed), 3);
        assert_eq!(free_counts[COPY].load(Relaxed), 1);

        assert_eq!(light.pop(DIRECT, &free_counts), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free_counts), None);
        assert_eq!(heavy.pop(DIRECT, &free_counts), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free_counts), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free_counts), Some("light-copy"));
        assert_eq!(free_counts[DIRECT].load(Relaxed), 0);
        assert_eq!(free_counts[COPY].load(Relaxed), 0);
    }

    #[test]
    fn home_separates_direct_copy_and_compute_allocators_without_cross_reuse() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
        };
        assert_eq!(type_of(DIRECT), D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(type_of(COPY), D3D12_COMMAND_LIST_TYPE_COPY);
        assert_eq!(type_of(COMPUTE), D3D12_COMMAND_LIST_TYPE_COMPUTE);
        let free_counts = [const { AtomicUsize::new(0) }; KIND_COUNT];
        let home = Arc::new(Home::new());
        home.push(DIRECT, "d", &free_counts);
        home.push(COPY, "cp", &free_counts);
        assert_eq!(home.pop(COMPUTE, &free_counts), None);
        home.push(COMPUTE, "cs", &free_counts);
        assert_eq!(free_counts[DIRECT].load(Relaxed), 1);
        assert_eq!(free_counts[COPY].load(Relaxed), 1);
        assert_eq!(free_counts[COMPUTE].load(Relaxed), 1);
        assert_eq!(home.pop(COMPUTE, &free_counts), Some("cs"));
        assert_eq!(home.pop(COMPUTE, &free_counts), None);
        assert_eq!(home.pop(COPY, &free_counts), Some("cp"));
        assert_eq!(home.pop(DIRECT, &free_counts), Some("d"));
        assert_eq!(free_counts[DIRECT].load(Relaxed), 0);
        assert_eq!(free_counts[COPY].load(Relaxed), 0);
        assert_eq!(free_counts[COMPUTE].load(Relaxed), 0);
    }

    #[test]
    fn dropping_home_drains_buffered_items_and_invalidates_weak_return() {
        let free_counts = [const { AtomicUsize::new(0) }; KIND_COUNT];
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        home.push(DIRECT, 10u32, &free_counts);
        home.push(COPY, 20u32, &free_counts);
        assert_eq!(free_counts[DIRECT].load(Relaxed), 1);
        assert_eq!(free_counts[COPY].load(Relaxed), 1);

        let drained = home.drain_all(&free_counts);
        assert_eq!(drained, [10, 20]);
        assert_eq!(free_counts[DIRECT].load(Relaxed), 0);
        assert_eq!(free_counts[COPY].load(Relaxed), 0);

        drop(home);
        assert!(weak.upgrade().is_none());
    }
}
