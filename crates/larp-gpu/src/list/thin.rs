//! Deferred command-list recording and thread-capped, lock-free chunk-pooled
//! translation (`LARP_DEFER_LISTS=1|auto`, default OFF).
//!
//! Why: title render workers spend most of their CPU time translating D3D12.X
//! list calls into host D3D12 state/descriptors. When `LARP_DEFER_LISTS=1`,
//! each title list call appends its packed arguments into a fixed-size chunk
//! stream; a bounded pool of translator threads (`LARP_DEFER_THREADS`, default
//! `min(4, max(2, logical_cores / 4))` — 4 threads on 16T CPUs to avoid
//! oversubscribing game workers) replays those chunks onto host-backed lists.
//!
//! Unlike upstream naive pooling (which hoarded buffers in translator TLS and
//! fell back to a contended global mutex + cross-thread `mimalloc` frees),
//! chunks recycle through a lock-free bounded MPMC ring (`ChunkPool`) directly
//! from translator threads back to recording threads with zero mutex contention
//! and zero cross-thread drops in steady state.

mod adapt;
mod trace;

use super::*;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which an open chunk is handed to the translator pool.
const CHUNK: usize = 384;
/// Initial capacity of a freshly allocated chunk buffer (`5 KiB`).
const CHUNK_INIT_CAP: usize = CHUNK + 256;
/// Maximum word capacity eligible for lock-free pool reuse (`48 KiB`).
const CHUNK_MAX_CAP: usize = 16 * CHUNK;
/// Bounded MPMC chunk-pool capacity (must be a power of two; `1024 * 5 KiB ~= 5 MiB`).
const CHUNK_POOL_CAP: usize = 1024;
/// Maximum translator threads with dedicated persistent-table read lock shards.
const MOST_THREADS: usize = 32;
/// Maximum cached back-list shells (`<= 96` so idle lists never hoard VRAM).
const BACKS_MOST: usize = 96;
/// Preempt non-required background recordings at every chunk boundary when a
/// submission is actively waiting.
const WORKER_QUANTUM: usize = 1;

#[inline]
fn chunk() -> usize {
    CHUNK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeferMode {
    Off,
    On,
    Auto,
}

impl DeferMode {
    fn parse(asked: Option<&str>) -> Self {
        match asked.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true" | "yes") => Self::On,
            Some("auto") => Self::Auto,
            _ => Self::Off,
        }
    }
}

/// Whether list calls are deferred (`LARP_DEFER_LISTS=1|auto`, default OFF).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_DEFER_LISTS").ok();
        let mode = DeferMode::parse(asked.as_deref());
        if mode == DeferMode::Off {
            return false;
        }
        if crate::host::host().is_none() {
            tracing::warn!(
                asked = asked.as_deref(),
                "LARP_DEFER_LISTS requested before host device was created: staying off"
            );
            return false;
        }
        let _ = AUTO.set(mode == DeferMode::Auto);
        start();
        true
    })
}

static AUTO: OnceLock<bool> = OnceLock::new();
static DEFERRING: AtomicBool = AtomicBool::new(true);
static ADAPT: Mutex<Option<adapt::Adapt>> = Mutex::new(None);

#[inline]
fn deferring() -> bool {
    DEFERRING.load(Relaxed)
}

/// Per-frame hook for `LARP_DEFER_LISTS=auto`.
pub(crate) fn frame(now: std::time::Instant) {
    if !AUTO.get().copied().unwrap_or(false) {
        return;
    }
    let mut adapt = held(&ADAPT);
    let adapt = adapt.get_or_insert_with(|| {
        tracing::info!("deferred lists (auto): trying translator threads and title threads in turn");
        adapt::Adapt::new(now)
    });
    let verdict = adapt.frame(now, crate::draw::drawn());
    DEFERRING.store(adapt.defer(), Relaxed);
    if let Some(v) = verdict {
        tracing::info!(
            ours = v.defer,
            pairs = v.pairs,
            ours_better_in = v.wins,
            score_ours_over_titles = format_args!("{:.3}", v.ratio),
            "deferred lists (auto): {} translate for the next {} s",
            if v.defer { "translator threads" } else { "title threads" },
            adapt::HOLD.as_secs(),
        );
    }
}

#[inline]
fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Lock-free bounded MPMC chunk pool (Vyukov ring, cache-line padded).

#[repr(align(64))]
struct CachePadded<T>(T);

#[repr(align(64))]
struct ChunkSlot {
    seq: AtomicUsize,
    val: UnsafeCell<Option<Vec<u64>>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChunkPoolStats {
    pub(crate) hits: u64,
    pub(crate) allocs: u64,
    pub(crate) returns: u64,
    pub(crate) drops: u64,
}

/// Lock-free bounded MPMC ring of recycled `Vec<u64>` chunk buffers.
///
/// Translator threads push finished chunks directly here (never hoarding them
/// in translator-local TLS or dropping them cross-thread into `mimalloc`), and
/// recording threads pop warm chunks via a single uncontended atomic CAS.
struct ChunkPool {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    slots: Box<[ChunkSlot]>,
    mask: usize,
    cap: usize,
    hits: AtomicU64,
    allocs: AtomicU64,
    returns: AtomicU64,
    drops: AtomicU64,
}

// SAFETY: `ChunkSlot::val` is exclusively written by a producer after winning
// `tail` CAS when `seq == pos` (and published via Release store `pos + 1`),
// and exclusively read/taken by a consumer after winning `head` CAS when
// `seq == pos + 1` (and released via Release store `pos + cap`).
unsafe impl Send for ChunkPool {}
unsafe impl Sync for ChunkPool {}

impl ChunkPool {
    fn with_capacity(cap: usize) -> Self {
        assert!(cap >= 2 && cap.is_power_of_two(), "ChunkPool capacity must be power-of-two >= 2");
        let slots: Vec<ChunkSlot> = (0..cap)
            .map(|i| ChunkSlot {
                seq: AtomicUsize::new(i),
                val: UnsafeCell::new(None),
            })
            .collect();
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            slots: slots.into_boxed_slice(),
            mask: cap - 1,
            cap,
            hits: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
            returns: AtomicU64::new(0),
            drops: AtomicU64::new(0),
        }
    }

    #[inline]
    fn push(&self, mut buf: Vec<u64>) -> bool {
        let cap = buf.capacity();
        if cap == 0 || cap > CHUNK_MAX_CAP {
            if cap != 0 {
                self.drops.fetch_add(1, Relaxed);
            }
            return false;
        }
        buf.clear();
        let mut pos = self.tail.0.load(Relaxed);
        loop {
            // SAFETY: `pos & self.mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked(pos & self.mask) };
            let seq = slot.seq.load(Acquire);
            let diff = seq.wrapping_sub(pos) as isize;
            if diff == 0 {
                match self.tail.0.compare_exchange_weak(pos, pos.wrapping_add(1), Relaxed, Relaxed) {
                    Ok(_) => {
                        // SAFETY: exclusive ownership of this slot for turn `pos`.
                        unsafe { *slot.val.get() = Some(buf) };
                        slot.seq.store(pos.wrapping_add(1), Release);
                        self.returns.fetch_add(1, Relaxed);
                        return true;
                    }
                    Err(next) => pos = next,
                }
            } else if diff < 0 {
                self.drops.fetch_add(1, Relaxed);
                return false;
            } else {
                std::hint::spin_loop();
                pos = self.tail.0.load(Relaxed);
            }
        }
    }

    #[inline]
    fn pop(&self) -> Option<Vec<u64>> {
        let mut pos = self.head.0.load(Relaxed);
        loop {
            // SAFETY: `pos & self.mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked(pos & self.mask) };
            let seq = slot.seq.load(Acquire);
            let diff = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
            if diff == 0 {
                match self.head.0.compare_exchange_weak(pos, pos.wrapping_add(1), Relaxed, Relaxed) {
                    Ok(_) => {
                        // SAFETY: producer published `Some(buf)` with Release before `seq = pos + 1`.
                        let buf = unsafe { (*slot.val.get()).take() };
                        slot.seq.store(pos.wrapping_add(self.cap), Release);
                        self.hits.fetch_add(1, Relaxed);
                        return buf;
                    }
                    Err(next) => pos = next,
                }
            } else if diff < 0 {
                return None;
            } else {
                std::hint::spin_loop();
                pos = self.head.0.load(Relaxed);
            }
        }
    }

    #[inline]
    fn take_or_alloc(&self) -> Vec<u64> {
        if let Some(buf) = self.pop() {
            return buf;
        }
        self.allocs.fetch_add(1, Relaxed);
        Vec::with_capacity(CHUNK_INIT_CAP)
    }

    #[allow(dead_code)]
    fn stats(&self) -> ChunkPoolStats {
        ChunkPoolStats {
            hits: self.hits.load(Relaxed),
            allocs: self.allocs.load(Relaxed),
            returns: self.returns.load(Relaxed),
            drops: self.drops.load(Relaxed),
        }
    }
}

impl Drop for ChunkPool {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            let _ = slot.val.get_mut().take();
        }
    }
}

fn chunk_pool() -> &'static ChunkPool {
    static POOL: OnceLock<ChunkPool> = OnceLock::new();
    POOL.get_or_init(|| ChunkPool::with_capacity(CHUNK_POOL_CAP))
}

#[inline]
fn take_word_buf() -> Vec<u64> {
    chunk_pool().take_or_alloc()
}

#[inline]
fn recycle_word_buf(buf: Vec<u64>) {
    let _ = chunk_pool().push(buf);
}

#[inline]
fn give_back(streams: impl IntoIterator<Item = Vec<u64>>) {
    let pool = chunk_pool();
    for s in streams {
        let _ = pool.push(s);
    }
}

// ---------------------------------------------------------------------------
// COM lifetime pinning (W3-5 warm dedup per recording).

/// Calls COM `IUnknown::AddRef` (vtable slot 1) on a non-null object pointer.
///
/// # Safety
/// `ptr` must be null or point to a live COM `Object` whose vtable slot 1 is `AddRef`.
#[inline]
unsafe fn com_add_ref(ptr: This) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: every console/host COM object starts with a vtable pointer whose
    // slot 1 is `extern "system" fn(This) -> u32` (`AddRef`).
    let vtable = unsafe { (*ptr).table() };
    let add_ref: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(1)) };
    add_ref(ptr);
}

/// Calls COM `IUnknown::Release` (vtable slot 2) on a non-null object pointer.
///
/// # Safety
/// `ptr` must match a prior [`com_add_ref`] call on a live COM `Object`.
#[inline]
unsafe fn com_release(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(2)) };
    release(ptr);
}

fn release_refs(refs: impl IntoIterator<Item = usize>) {
    for ptr in refs {
        // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
        unsafe { com_release(ptr as This) };
    }
}

static EMPTY_LISTS_ELIDED: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn empty_lists_elided() -> u64 {
    EMPTY_LISTS_ELIDED.load(Relaxed)
}

const RETAIN_SLOTS: usize = 32;

/// Non-owning membership index for per-recording COM pin deduplication (`W3-5`).
/// Pins move into `Recording`'s `Inner::refs` at handover and are never released
/// while the front is open. Never evicts a key so a second pin is never taken.
#[derive(Default)]
struct Retained {
    slots: [usize; RETAIN_SLOTS],
    overflow: Option<Box<crate::host::FastSet<usize>>>,
    overflow_active: bool,
}

impl Retained {
    #[inline]
    fn insert(&mut self, addr: usize) -> bool {
        debug_assert_ne!(addr, 0);
        if self.overflow_active {
            return self.overflow.as_mut().expect("active overflow set").insert(addr);
        }
        let start = addr >> 5;
        for i in 0..RETAIN_SLOTS {
            let slot = &mut self.slots[(start + i) & (RETAIN_SLOTS - 1)];
            if *slot == addr {
                return false;
            }
            if *slot == 0 {
                *slot = addr;
                return true;
            }
        }
        let set = self.overflow.get_or_insert_with(|| Box::new(crate::host::FastSet::default()));
        set.clear();
        set.extend(self.slots);
        set.insert(addr);
        self.overflow_active = true;
        true
    }

    #[inline]
    fn clear(&mut self) {
        self.slots = [0; RETAIN_SLOTS];
        self.overflow_active = false;
        if let Some(set) = &mut self.overflow {
            set.clear();
            if set.capacity() > 512 {
                self.overflow = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Recording front (per title list).

#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    deferred_rr: bool,
    tail_views: Vec<usize>,
    words: Vec<u64>,
    refs: Vec<usize>,
    retained: Retained,
    /// Any command whose translation has side effects observable outside this list.
    has_work: bool,
    /// Set once any chunk has been handed off (or externally flushed).
    handed_any: bool,
    closed: bool,
    submitted: bool,
    /// Upload blocks handed out while closed / unrecorded.
    unrecorded: Vec<Vec<u8>>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    #[inline]
    fn retain(&mut self, ptr: This) {
        if self.closed || self.recording.is_none() || ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        if !self.retained.insert(addr) {
            return;
        }
        // SAFETY: title is actively passing this COM pointer into a list call.
        unsafe { com_add_ref(ptr) };
        self.refs.push(addr);
    }

    fn clear_refs(&mut self) {
        self.retained.clear();
        release_refs(self.refs.drain(..));
        if self.refs.capacity() > 512 {
            self.refs = Vec::new();
        }
    }

    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        drop_chunk_payloads(&self.words);
        let buf = std::mem::take(&mut self.words);
        recycle_word_buf(buf);
        self.clear_refs();
    }

    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        if self.words.capacity() == 0 {
            self.words = take_word_buf();
        }
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.unrecorded.clear();
        self.has_work = false;
        self.deferred_rr = false;
        self.tail_views.clear();
        self.handed_any = false;
        self.closed = false;
        self.submitted = false;
        self.retain(pipeline);
        self.put([RESET, pipeline as u64, u64::from(crate::rr_sun::recording_seed())]);
    }

    #[inline]
    fn put<const N: usize>(&mut self, mut command: [u64; N]) {
        const { assert!(N > 0) }
        if self.closed || self.recording.is_none() {
            return;
        }
        let op = command[0];
        self.has_work |= !is_pure_state_op(op);
        command[0] |= (N as u64 - 1) << 16;
        self.words.extend_from_slice(&command);
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.has_work |= !is_pure_state_op(op);
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: freshly grown `u64` backing holds `blob.len()` plain bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len());
            }
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() || self.deferred_rr {
            return;
        }
        let words = if self.closed {
            std::mem::take(&mut self.words)
        } else {
            self.handed_any = true;
            std::mem::replace(&mut self.words, take_word_buf())
        };
        let word_count = words.len() as u64;
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            inner.advance_by(&recording.handed_words, word_count);
            inner.advance(&recording.handed);
            inner.refs.append(&mut self.refs);
            let newly_scheduled = !std::mem::replace(&mut inner.scheduled, true);
            if newly_scheduled && let Some(t) = inner.trace_mut() {
                t.queued = Some(std::time::Instant::now());
            }
            newly_scheduled
        };
        if !schedule {
            return;
        }
        if !deferring() && !rewriting() {
            recording.clone().run_guarded();
            return;
        }
        let wake = {
            let mut ready = held(&READY);
            if recording.required.load(Acquire) {
                ready.queue.push_front(recording.clone());
            } else {
                ready.queue.push_back(recording.clone());
            }
            ready.idle != 0
        };
        if wake {
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let Some(recording) = &self.recording else { return };
        // B5: short-circuit empty/state-only recordings without allocating a back list
        // or waking a translator thread.
        if !self.has_work && !self.handed_any && !larp_tracy::ON && !crate::cardzones::times() {
            recording.mark_empty_done();
            recycle_word_buf(std::mem::take(&mut self.words));
            self.clear_refs();
            EMPTY_LISTS_ELIDED.fetch_add(1, Relaxed);
            return;
        }
        self.words.push(CLOSE);
        self.hand_over();
        if !self.deferred_rr {
            self.clear_refs();
        }
    }
}

// ---------------------------------------------------------------------------
// Ready queue, scheduling, and demand-priority workers.

struct ReadyQueue {
    queue: VecDeque<Arc<Recording>>,
    idle: usize,
}

impl ReadyQueue {
    const fn new() -> Self {
        Self { queue: VecDeque::new(), idle: 0 }
    }
}

static READY: Mutex<ReadyQueue> = Mutex::new(ReadyQueue::new());
static WORK: Condvar = Condvar::new();
static SUBMITTING: AtomicUsize = AtomicUsize::new(0);

fn default_on_flag(asked: Option<&str>) -> bool {
    !asked.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

fn early_priority() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_EARLY_PRIORITY").ok().as_deref()))
}

fn largest_first() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_LARGEST_FIRST").ok().as_deref()))
}

fn trace_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("LARP_THIN_TRACE_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1_000)
    })
}

fn fast_cores_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LARP_THIN_CORES").ok().as_deref().map(str::trim),
            Some("1" | "fast" | "pcores" | "FAST" | "PCORES")
        )
    })
}

struct Submission;

impl Submission {
    fn begin() -> Self {
        SUBMITTING.fetch_add(1, AcqRel);
        Self
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        SUBMITTING.fetch_sub(1, Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorityMode {
    Normal,
    NormalUnthrottled,
    Demand,
    AboveNormal,
}

impl PriorityMode {
    fn parse(asked: Option<&str>) -> Self {
        match asked.map(str::trim) {
            Some("0" | "normal" | "off" | "NORMAL" | "OFF") => Self::Normal,
            Some(
                "1" | "on" | "true" | "above" | "above_normal" | "always" | "ON" | "TRUE" | "ABOVE"
                | "ABOVE_NORMAL" | "ALWAYS",
            ) => Self::AboveNormal,
            Some(s) if s.eq_ignore_ascii_case("normal-unthrottled") => Self::NormalUnthrottled,
            _ => Self::Demand,
        }
    }

    fn disable_throttling(self) -> bool {
        self != Self::Normal
    }

    fn peak_priority(self) -> i32 {
        match self {
            Self::Normal | Self::NormalUnthrottled => 0,
            Self::Demand | Self::AboveNormal => 1,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::NormalUnthrottled => "normal-unthrottled",
            Self::Demand => "demand_above_normal",
            Self::AboveNormal => "above_normal",
        }
    }
}

fn priority_mode() -> PriorityMode {
    static MODE: OnceLock<PriorityMode> = OnceLock::new();
    *MODE.get_or_init(|| PriorityMode::parse(std::env::var("LARP_THIN_PRIORITY").ok().as_deref()))
}

#[inline]
fn pack_owner(slot: usize, epoch: u64) -> u64 {
    if slot >= 255 {
        return 0;
    }
    ((slot as u64) + 1) | (epoch << 8)
}

#[inline]
fn unpack_owner(packed: u64) -> Option<(usize, u64)> {
    let tag = (packed & 0xff) as usize;
    if tag == 0 {
        return None;
    }
    Some((tag - 1, packed >> 8))
}

#[cfg(windows)]
fn duplicate_current_thread_handle() -> usize {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, THREAD_SET_INFORMATION};
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: pseudo-handles refer to the current process/thread.
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(proc, GetCurrentThread(), proc, &raw mut handle, THREAD_SET_INFORMATION, 0, 0)
    };
    if ok != 0 {
        return handle as usize;
    }
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(proc, GetCurrentThread(), proc, &raw mut handle, 0, 0, DUPLICATE_SAME_ACCESS)
    };
    if ok != 0 { handle as usize } else { 0 }
}

#[cfg(not(windows))]
fn duplicate_current_thread_handle() -> usize {
    0
}

#[cfg(windows)]
fn set_thread_priority_os(handle: usize, is_self: bool, above_normal: bool) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let target: HANDLE = if handle != 0 {
        handle as HANDLE
    } else if is_self {
        // SAFETY: synchronous pseudo-handle on the current thread.
        unsafe { GetCurrentThread() }
    } else {
        return false;
    };
    let level = if above_normal { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
    // SAFETY: `target` is either this thread's pseudo-handle or a live worker handle.
    unsafe { SetThreadPriority(target, level) != 0 }
}

#[cfg(not(windows))]
fn set_thread_priority_os(_handle: usize, _is_self: bool, _above_normal: bool) -> bool {
    true
}

#[cfg(windows)]
fn close_thread_handle(handle: usize) {
    if handle != 0 {
        // SAFETY: owned duplicate from `duplicate_current_thread_handle`.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(handle as windows_sys::Win32::Foundation::HANDLE);
        }
    }
}

#[cfg(not(windows))]
fn close_thread_handle(_handle: usize) {}

struct WorkerCtrl {
    handle: usize,
    epoch: u64,
    active: bool,
    boosted: bool,
}

impl WorkerCtrl {
    const fn new() -> Self {
        Self { handle: 0, epoch: 0, active: false, boosted: false }
    }
}

#[repr(align(64))]
struct WorkerSlot {
    ctrl: Mutex<WorkerCtrl>,
    boosted: AtomicBool,
}

struct WorkerRegistration {
    slot: &'static WorkerSlot,
}

impl Drop for WorkerRegistration {
    fn drop(&mut self) {
        let handle = {
            let mut ctrl = held(&self.slot.ctrl);
            if ctrl.boosted {
                let _ = set_thread_priority_os(ctrl.handle, true, false);
                ctrl.boosted = false;
                self.slot.boosted.store(false, Release);
            }
            ctrl.active = false;
            std::mem::take(&mut ctrl.handle)
        };
        close_thread_handle(handle);
    }
}

impl WorkerSlot {
    const fn new() -> Self {
        Self { ctrl: Mutex::new(WorkerCtrl::new()), boosted: AtomicBool::new(false) }
    }

    fn register_current_thread(&'static self) -> WorkerRegistration {
        let handle = duplicate_current_thread_handle();
        let mut ctrl = held(&self.ctrl);
        ctrl.handle = handle;
        ctrl.boosted = false;
        self.boosted.store(false, Release);
        WorkerRegistration { slot: self }
    }

    fn begin_recording(&self) -> u64 {
        let mut ctrl = held(&self.ctrl);
        ctrl.epoch = ctrl.epoch.wrapping_add(1).max(1);
        ctrl.active = true;
        ctrl.epoch
    }

    fn end_recording(&self) {
        let mut ctrl = held(&self.ctrl);
        ctrl.active = false;
    }

    #[inline]
    fn is_boosted(&self) -> bool {
        self.boosted.load(Acquire)
    }

    fn boost_if_epoch(&self, epoch: u64, is_self: bool) {
        if self.boosted.load(Acquire) {
            return;
        }
        let mut ctrl = held(&self.ctrl);
        if !ctrl.active || ctrl.epoch != epoch || ctrl.boosted {
            return;
        }
        if !is_self && ctrl.handle == 0 {
            return;
        }
        if set_thread_priority_os(ctrl.handle, is_self, true) {
            ctrl.boosted = true;
            self.boosted.store(true, Release);
        }
    }

    fn ensure_normal(&self) {
        if !self.boosted.load(Acquire) {
            return;
        }
        let mut ctrl = held(&self.ctrl);
        if !ctrl.boosted {
            self.boosted.store(false, Release);
            return;
        }
        if set_thread_priority_os(ctrl.handle, true, false) {
            ctrl.boosted = false;
            self.boosted.store(false, Release);
        }
    }
}

static WORKER_SLOTS: [WorkerSlot; MOST_THREADS] = [const { WorkerSlot::new() }; MOST_THREADS];

struct OwnerGuard<'a> {
    owner: &'a AtomicU64,
    worker: &'a WorkerSlot,
    token: u64,
}

impl Drop for OwnerGuard<'_> {
    fn drop(&mut self) {
        let _ = self.owner.compare_exchange(self.token, 0, Release, Relaxed);
        self.worker.end_recording();
    }
}

fn boost_owner(rec: &Recording) {
    if priority_mode().peak_priority() == 0 {
        return;
    }
    let packed = rec.owner.load(Acquire);
    if let Some((slot, ep)) = unpack_owner(packed) {
        WORKER_SLOTS[slot].boost_if_epoch(ep, false);
    }
}

fn wake_workers(wake_count: usize) {
    if wake_count > 1 {
        WORK.notify_all();
    } else if wake_count == 1 {
        WORK.notify_one();
    }
}

#[inline]
fn work_key(rec: &Recording, by_size: bool) -> (u8, u64) {
    // Non-direct lists (e.g., async compute `kind == 2`) get top priority;
    // within the same class, largest pending word count first reduces tail waits.
    let class = u8::from(rec.kind != 0);
    let words = if by_size {
        rec.handed_words.load(Relaxed).saturating_sub(rec.translated_words.load(Relaxed))
    } else {
        0
    };
    (class, words)
}

fn take_required(ready: &mut VecDeque<Arc<Recording>>, by_size: bool) -> Option<Arc<Recording>> {
    let mut best: Option<(usize, (u8, u64))> = None;
    for (i, rec) in ready.iter().enumerate() {
        if !rec.required.load(Acquire) {
            continue;
        }
        let key = work_key(rec, by_size);
        if best.is_none_or(|(_, b)| key > b) {
            best = Some((i, key));
            if !by_size && key.0 != 0 {
                break;
            }
        }
    }
    best.and_then(|(i, _)| ready.remove(i))
}

fn take_ready(ready: &mut VecDeque<Arc<Recording>>, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
    if submitting && let Some(req) = take_required(ready, by_size) {
        return Some(req);
    }
    if let Some(req) = take_required(ready, by_size) {
        return Some(req);
    }
    ready.pop_front()
}

fn handoff(
    ready: &mut VecDeque<Arc<Recording>>,
    current: &Arc<Recording>,
    by_size: bool,
) -> Option<Arc<Recording>> {
    if current.required.load(Acquire) || current.waiters.load(Acquire) != 0 {
        return None;
    }
    let next = take_required(ready, by_size)?;
    ready.push_back(current.clone());
    Some(next)
}

// ---------------------------------------------------------------------------
// Recording state & back-list pool.

/// Back-list shells no recording uses (`<= BACKS_MOST`).
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

struct Inner {
    /// Translated host-backed `List` pointer (`0` until first chunk runs).
    back: usize,
    chunks: VecDeque<Vec<u64>>,
    refs: Vec<usize>,
    scheduled: bool,
    closed: bool,
    progress_waiters: u32,
    trace: Option<Arc<trace::RecordingTrace>>,
}

impl Inner {
    fn new() -> Self {
        Self {
            back: 0,
            chunks: VecDeque::new(),
            refs: Vec::new(),
            scheduled: false,
            closed: false,
            progress_waiters: 0,
            trace: (trace_us() != 0).then(|| Arc::new(trace::RecordingTrace::default())),
        }
    }

    #[inline]
    fn has_pending(&self) -> bool {
        !self.chunks.is_empty()
    }

    #[inline]
    fn next_chunk(&mut self) -> Option<Vec<u64>> {
        self.chunks.pop_front()
    }

    #[inline]
    fn advance(&mut self, counter: &AtomicU64) {
        counter.fetch_add(1, Release);
    }

    #[inline]
    fn advance_by(&mut self, counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Release);
    }

    #[inline]
    fn needs_wake(&self, closed: bool, waiters: &std::sync::atomic::AtomicU32) -> bool {
        if closed {
            waiters.load(Acquire) != 0
        } else {
            self.progress_waiters != 0
        }
    }

    fn trace_mut(&mut self) -> Option<&mut trace::RecordingTrace> {
        self.trace.as_mut().map(Arc::make_mut)
    }
}

type PlaneLayouts = Vec<(usize, Option<u32>)>;

thread_local! {
    static TAIL_LAYOUTS: std::cell::RefCell<Option<Arc<PlaneLayouts>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn tail_layout0(copy: &Arc<crate::resource::HostTexture>) -> Option<u32> {
    TAIL_LAYOUTS.with_borrow(|layouts| {
        let at = Arc::as_ptr(copy) as usize;
        layouts.as_ref()?.iter().find(|(view, _)| *view == at)?.1
    })
}

fn with_tail_layouts<T>(layouts: Arc<PlaneLayouts>, run: impl FnOnce() -> T) -> T {
    let before = TAIL_LAYOUTS.replace(Some(layouts));
    let result = run();
    TAIL_LAYOUTS.replace(before);
    result
}

fn tail_view_layouts(views: &[usize]) -> PlaneLayouts {
    let live = crate::resource::lock_texture_table();
    views
        .iter()
        .filter_map(|&view| {
            if !live.contains(&view) {
                return None;
            }
            let backing = crate::resource::alias_of(view as This).map_or(view, |alias| alias as usize);
            if !live.contains(&backing) {
                return None;
            }
            let copy = crate::resource::host_copy_made(backing as This)?;
            let layout = copy.layout_of(0).filter(|&layout| layout != crate::barriers::LAYOUT_UNDEFINED);
            (!copy.pooled()).then(|| (Arc::as_ptr(&copy) as usize, layout))
        })
        .collect()
}

type RrEvaluate = Box<dyn FnOnce(This) + Send>;

pub(crate) struct Recording {
    kind: u32,
    tail_layouts: std::sync::OnceLock<Arc<PlaneLayouts>>,
    inner: Mutex<Inner>,
    done: AtomicBool,
    required: AtomicBool,
    waiters: std::sync::atomic::AtomicU32,
    back_ptr: AtomicUsize,
    moved: Condvar,
    abandoned: AtomicBool,
    handed: AtomicU64,
    translated: AtomicU64,
    handed_words: AtomicU64,
    translated_words: AtomicU64,
    owner: AtomicU64,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Self {
            kind,
            tail_layouts: std::sync::OnceLock::new(),
            inner: Mutex::new(Inner::new()),
            done: AtomicBool::new(false),
            required: AtomicBool::new(false),
            waiters: std::sync::atomic::AtomicU32::new(0),
            back_ptr: AtomicUsize::new(0),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            handed_words: AtomicU64::new(0),
            translated_words: AtomicU64::new(0),
            owner: AtomicU64::new(0),
        }
    }

    #[inline]
    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    #[inline]
    fn back(&self) -> This {
        self.back_ptr.load(Acquire) as This
    }

    fn mark_empty_done(&self) {
        let mut inner = held(&self.inner);
        inner.closed = true;
        self.done.store(true, Release);
        let wake = self.waiters.load(Acquire) != 0;
        drop(inner);
        if wake {
            self.moved.notify_all();
        }
    }

    fn wait_for_change(
        &self,
        mut inner: MutexGuard<'_, Inner>,
        whole: bool,
        timeout: std::time::Duration,
    ) -> bool {
        self.waiters.fetch_add(1, AcqRel);
        if !whole {
            inner.progress_waiters += 1;
        }
        let (mut inner, result) = self.moved.wait_timeout(inner, timeout).unwrap_or_else(|e| e.into_inner());
        if !whole {
            inner.progress_waiters -= 1;
        }
        self.waiters.fetch_sub(1, Release);
        drop(inner);
        !result.timed_out()
    }

    /// Waits until all chunks handed over so far (or until `CLOSE` if `whole`)
    /// have been translated onto `self.back()`, AND no translator thread still
    /// holds `inner.scheduled` ownership of `back`.
    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        loop {
            if whole && self.done() {
                return;
            }
            // Never steal inline while this thread holds global-table write locks
            // (`rewriting()`), which would self-deadlock on `reading(i)`.
            if !rewriting() {
                let claimed = {
                    let mut ready = held(&READY);
                    ready.queue.iter().position(|r| Arc::ptr_eq(r, self)).and_then(|pos| ready.queue.remove(pos))
                };
                if let Some(rec) = claimed {
                    rec.run_guarded();
                    continue;
                }
            }
            boost_owner(self);
            let inner = held(&self.inner);
            let satisfied = if whole {
                self.done()
            } else {
                !inner.scheduled && (self.done() || self.translated.load(Acquire) >= target)
            };
            if satisfied {
                return;
            }
            let _ = self.wait_for_change(inner, whole, std::time::Duration::from_millis(5));
        }
    }

    fn run_guarded(self: &Arc<Self>) {
        let _ = self.run_slice(None);
    }

    #[cfg(test)]
    fn run(self: &Arc<Self>, worker: bool) -> Option<Arc<Self>> {
        self.run_inner(worker.then_some(0))
    }

    fn run_slice(self: &Arc<Self>, worker_slot: Option<usize>) -> Option<Arc<Self>> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_inner(worker_slot)))
            .unwrap_or_else(|_| crate::host::fail(format_args!("a deferred list translator panicked")))
    }

    fn run_inner(self: &Arc<Self>, worker_slot: Option<usize>) -> Option<Arc<Self>> {
        let worker = worker_slot.is_some();
        let mode = priority_mode();
        let demand_prio = worker && mode == PriorityMode::Demand;
        let active_epoch = worker_slot.map(|s| (s, WORKER_SLOTS[s].begin_recording()));
        let _owner_guard = active_epoch.map(|(s, ep)| {
            let token = pack_owner(s, ep);
            self.owner.store(token, Release);
            OwnerGuard { owner: &self.owner, worker: &WORKER_SLOTS[s], token }
        });
        if demand_prio
            && let Some((s, ep)) = active_epoch
            && self.required.load(Acquire)
            && SUBMITTING.load(Acquire) != 0
        {
            WORKER_SLOTS[s].boost_if_epoch(ep, true);
        }

        let by_size = largest_first();
        let mut completed = 0usize;
        let mut prev: Option<(Vec<u64>, bool)> = None;
        let mut tracing = false;
        let mut timing = None;
        let mut back: This = std::ptr::null();

        loop {
            let mut recycle_now: Option<Vec<u64>> = None;
            let mut wake_waiters = false;
            let mut release_now: Vec<usize> = Vec::new();
            let mut handed_next: Option<Arc<Recording>> = None;
            let mut next_chunk: Option<Vec<u64>> = None;
            let mut need_back = false;

            {
                let mut inner = held(&self.inner);
                if let Some((done_chunk, closed)) = prev.take() {
                    if let Some(t) = inner.trace_mut() && let Some(sample) = timing.take() {
                        t.chunk(sample);
                    }
                    let done_words = done_chunk.len() as u64;
                    recycle_now = Some(done_chunk);
                    wake_waiters = inner.needs_wake(closed, &self.waiters);
                    if closed {
                        inner.closed = true;
                        next_chunk = inner.next_chunk();
                        if next_chunk.is_none() {
                            super::clear_back_owner(back);
                            inner.scheduled = false;
                            release_now = std::mem::take(&mut inner.refs);
                        }
                        inner.advance_by(&self.translated_words, done_words);
                        inner.advance(&self.translated);
                        self.done.store(true, Release);
                    } else {
                        completed += 1;
                        let preempt = worker
                            && completed >= WORKER_QUANTUM
                            && inner.has_pending()
                            && SUBMITTING.load(Acquire) != 0
                            && !self.required.load(Acquire)
                            && self.waiters.load(Acquire) == 0;
                        if preempt && let Ok(mut ready) = READY.try_lock() {
                            if let Some(next) = handoff(&mut ready.queue, self, by_size) {
                                super::clear_back_owner(back);
                                if let Some(t) = inner.trace_mut() {
                                    t.handoffs += 1;
                                    t.queued = Some(std::time::Instant::now());
                                }
                                handed_next = Some(next);
                            }
                        }
                        if handed_next.is_none() {
                            next_chunk = inner.next_chunk();
                            if next_chunk.is_none() {
                                super::clear_back_owner(back);
                                inner.scheduled = false;
                            }
                        }
                        // Advance counters strictly AFTER clearing back owner and
                        // updating `inner.scheduled` so `wait(false)` never races.
                        inner.advance_by(&self.translated_words, done_words);
                        inner.advance(&self.translated);
                    }
                } else {
                    if let Some(t) = inner.trace_mut() {
                        t.resume(std::time::Instant::now());
                    }
                    tracing = inner.trace.is_some();
                    next_chunk = inner.next_chunk();
                    if next_chunk.is_none() {
                        inner.scheduled = false;
                    }
                }

                if next_chunk.is_some() {
                    if inner.back == 0 {
                        need_back = true;
                    } else {
                        back = inner.back as This;
                    }
                }
            }

            // Publish wakeups and recycle chunks / COM refs strictly off-lock!
            if wake_waiters {
                self.moved.notify_all();
            }
            if let Some(done_chunk) = recycle_now {
                recycle_word_buf(done_chunk);
            }
            if !release_now.is_empty() {
                release_refs(release_now);
            }
            if let Some(next) = handed_next {
                return Some(next);
            }
            let Some(chunk) = next_chunk else {
                return None;
            };

            if need_back {
                let b = back_list(self.kind) as usize;
                self.back_ptr.store(b, Release);
                held(&self.inner).back = b;
                back = b as This;
            } else if completed == 0 {
                // Clear any prior recorder thread tag (e.g. after `for_external`
                // on the title thread) before taking ownership on this slice.
                super::clear_back_owner(back);
            }

            if mode.peak_priority() > 0 && let Some((s, ep)) = active_epoch {
                let slot = &WORKER_SLOTS[s];
                let required = self.required.load(Acquire);
                let waiting = self.waiters.load(Acquire) != 0;
                if slot.is_boosted() {
                    if demand_prio && !required && !waiting {
                        slot.ensure_normal();
                    }
                } else if mode == PriorityMode::AboveNormal
                    || waiting
                    || (required && SUBMITTING.load(Acquire) != 0)
                {
                    slot.boost_if_epoch(ep, true);
                }
            }

            let start = tracing.then(trace::Start::now);
            let run = || translate(back, &chunk, &self.abandoned);
            let (calls, closed) = match self.tail_layouts.get() {
                Some(layouts) => with_tail_layouts(layouts.clone(), run),
                None => run(),
            };
            if let Some(start) = start {
                timing = Some(start.finish(calls, closed, worker));
            }
            prev = Some((chunk, closed));
        }
    }
}

fn drop_chunk_payloads(words: &[u64]) {
    for (op, args) in commands(words) {
        // SAFETY: an untranslated command owns the payload that its front allocated.
        unsafe {
            match op {
                UPLOAD => drop(Box::from_raw(args[0] as *mut Upload)),
                FOREIGN_PASS => finish_foreign(args, None),
                RR_EVALUATE => drop(Box::from_raw(args[0] as *mut RrEvaluate)),
                _ => {}
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.retire_back(&BACKS);
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        for chunk in &inner.chunks {
            drop_chunk_payloads(chunk);
        }
        give_back(inner.chunks.drain(..));
        release_refs(inner.refs.drain(..));
    }
}

impl Recording {
    fn retire_back(&mut self, pool: &Mutex<Vec<usize>>) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if inner.back != 0 {
            if *self.abandoned.get_mut() {
                crate::dlssfg::discard_recording(inner.back as This);
            }
            if !inner.closed {
                super::close(inner.back as This);
            }
            super::release_back(inner.back as This);
            let keep = {
                let mut backs = held(pool);
                (backs.len() < BACKS_MOST).then(|| backs.push(inner.back)).is_some()
            };
            if !keep {
                // SAFETY: `back_list` created it via `Box::into_raw`; we are the sole owner.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
            inner.back = 0;
        }
    }
}

fn back_list(kind: u32) -> This {
    let kept = held(&BACKS).pop();
    if let Some(back) = kept {
        // SAFETY: sole owner of an idle back `List` shell.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::back_list_boxed(kind)).cast_const().cast()
}

// ---------------------------------------------------------------------------
// Thread sizing (default-capped at min(4, max(2, logical / 4))) and workers.

/// Computes the translator thread count.
///
/// Default cap: `min(4, max(2, logical / 4))` (`4` threads on 9800X3D 16T
/// instead of 8, keeping total active logical threads at ~11-12/16T so game
/// render workers are never starved). Overridable via `LARP_DEFER_THREADS`
/// (or legacy alias `LARP_THIN_THREADS`) for zero-compile A/B sweeps.
fn threads_for(logical: usize, explicit: Option<usize>) -> usize {
    if let Some(n) = explicit.filter(|&n| n != 0) {
        n.min(MOST_THREADS)
    } else {
        (logical / 4).clamp(2, 4)
    }
}

fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let explicit = std::env::var("LARP_DEFER_THREADS")
            .ok()
            .or_else(|| std::env::var("LARP_THIN_THREADS").ok())
            .and_then(|s| s.trim().parse::<usize>().ok());
        threads_for(crate::host::effective_frame_threads(), explicit)
    })
}

fn start() {
    let n = threads();
    let prio_mode = priority_mode();
    let fast_cores = fast_cores_enabled();
    let by_size = largest_first();
    for i in 0..n {
        let worker = move || {
            let slot = i.min(MOST_THREADS - 1);
            SHARD.set(slot);
            if fast_cores {
                crate::host::frame_thread();
            }
            if prio_mode.disable_throttling() {
                crate::host::disable_thread_power_throttling();
            }
            let _registration = (prio_mode.peak_priority() > 0)
                .then(|| WORKER_SLOTS[slot].register_current_thread());
            loop {
                let mut recording = {
                    let mut ready = held(&READY);
                    let mut tried_restore = false;
                    loop {
                        let submitting = SUBMITTING.load(Acquire) != 0;
                        if let Some(r) = take_ready(&mut ready.queue, submitting, by_size) {
                            break r;
                        }
                        if !tried_restore && prio_mode.peak_priority() > 0 && WORKER_SLOTS[slot].is_boosted() {
                            drop(ready);
                            WORKER_SLOTS[slot].ensure_normal();
                            tried_restore = true;
                            ready = held(&READY);
                            continue;
                        }
                        ready.idle += 1;
                        ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                        ready.idle -= 1;
                    }
                };
                loop {
                    if prio_mode == PriorityMode::Demand
                        && WORKER_SLOTS[slot].is_boosted()
                        && (!recording.required.load(Acquire) || SUBMITTING.load(Acquire) == 0)
                    {
                        WORKER_SLOTS[slot].ensure_normal();
                    }
                    match recording.run_slice(Some(slot)) {
                        Some(next) => recording = next,
                        None => break,
                    }
                }
            }
        };
        let thread = crate::pipeline::worker_builder().name(format!("larp-list-{i}"));
        if let Err(e) = thread.spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: failed to spawn translator thread");
        }
    }
    tracing::info!(
        threads = n,
        chunk_pool_cap = CHUNK_POOL_CAP,
        early_priority = early_priority(),
        largest_first = by_size,
        priority = prio_mode.label(),
        disable_throttling = prio_mode.disable_throttling(),
        cores = if fast_cores { "fast" } else { "all" },
        "deferred lists enabled (LARP_DEFER_LISTS, thread-capped lock-free chunk pool)"
    );
}

// ---------------------------------------------------------------------------
// Front accessors & submission drain.

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: only open-list recording methods call this; title holds exclusive
    // recording access until close. Submission/external paths use `locked_front`.
    unsafe { (*this.cast_mut().cast::<List>()).thin.get_mut() }.unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn locked_front<'a>(this: This) -> MutexGuard<'a, Front> {
    // SAFETY: live front list.
    held(unsafe { &(*this.cast::<List>()).thin })
}

// Monotonic: auto mode can stop deferring while old front lists still exist.
static THIN_ACTIVE: AtomicBool = AtomicBool::new(false);

pub(super) fn activate_fronts() {
    THIN_ACTIVE.store(true, Release);
}

/// Whether `this` is a title list whose calls are deferred through `thin`.
#[inline(always)]
pub(crate) fn is_front(this: This) -> bool {
    is_front_when_active(this, THIN_ACTIVE.load(Acquire))
}

#[inline(always)]
fn is_front_when_active(this: This, active: bool) -> bool {
    if !active || this.is_null() {
        return false;
    }
    // SAFETY: every COM object begins with its vtable pointer.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast()
        || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

// One sized allocation for an inline callback. The drop path uses the
// very same monomorphized function with no back list on abandonment.
type FinishForeign = unsafe fn(usize, Option<This>);

unsafe fn finish_foreign(args: &[u64], back: Option<This>) {
    // SAFETY: defer_foreign_pass wrote this pair together to a private chunk.
    let finish: FinishForeign = unsafe { std::mem::transmute(args[0] as usize) };
    unsafe { finish(args[1] as usize, back) };
}

impl crate::host::HostList {
    /// # Safety
    /// A non-null pointer must be a live title list. Its kind is immutable.
    pub(crate) unsafe fn direct_title_list(this: This) -> bool {
        !this.is_null() && super::list_type(this) == 0
    }

    pub(crate) unsafe fn title_pass_refused(this: This, reason: usize) -> bool {
        if unsafe { Self::direct_title_list(this) } {
            return false;
        }
        if !this.is_null() {
            crate::queues::record_compute_fallback_direct(reason);
        }
        true
    }

    pub(crate) unsafe fn foreign_recording(this: This) -> Option<std::sync::Weak<Recording>> {
        if !is_front(this) || !unsafe { Self::direct_title_list(this) } {
            return None;
        }
        let front = locked_front(this);
        if front.closed {
            return None;
        }
        front.recording.as_ref().map(Arc::downgrade)
    }

    /// Record in program order on a DIRECT back list. This does not split the
    /// stream, arm the RR tail, or wait for a translator. Non-thin callers
    /// already own their list and run the same command synchronously.
    pub(crate) unsafe fn defer_foreign_pass<F>(this: This, resources: &[This], run: F) -> bool
    where
        F: FnOnce(This) + Send + 'static,
    {
        unsafe fn finish<F: FnOnce(This)>(ptr: usize, back: Option<This>) {
            // SAFETY: the matching F is transferred exactly once by Front::put.
            let owned = unsafe { Box::from_raw(ptr as *mut F) };
            if let Some(back) = back { owned(back); }
        }
        // SAFETY: caller owns an open title List. kind is immutable.
        if unsafe { Self::title_pass_refused(this, crate::queues::FALLBACK_RR_PASS) } {
            return false;
        }
        if !is_front(this) {
            if unsafe { (*this.cast::<List>()).host.is_none() } { return false; }
            run(this);
            return true;
        }
        let mut front = locked_front(this);
        if front.closed || front.recording.is_none() {
            return false;
        }
        for &resource in resources { front.retain(resource); }
        let finish: FinishForeign = finish::<F>;
        front.put([FOREIGN_PASS, finish as usize as u64, Box::into_raw(Box::new(run)) as u64]);
        true
    }
}

/// Store the foreign call and all later commands in a tail that cannot be
/// translated until the submitter has closed the preceding producer lists.
pub(crate) fn defer_rr_evaluate(this: This, resources: &[This], run: impl FnOnce(This) + Send + 'static) -> bool {
    if !is_front(this) {
        return false;
    }
    defer_rr_on_front(&mut locked_front(this), resources, Box::new(run))
}

fn defer_rr_on_front(front: &mut Front, resources: &[This], run: RrEvaluate) -> bool {
    if front.closed || front.recording.is_none() {
        return false;
    }
    front.hand_over();
    front.deferred_rr = true;
    for &resource in resources {
        front.retain(resource);
        front.tail_views.push(resource as usize);
    }
    front.put([RR_EVALUATE, Box::into_raw(Box::new(run)) as u64]);
    true
}

fn release_rr_tail(front: &mut Front) {
    front.deferred_rr = false;
    front.hand_over();
    front.clear_refs();
}

fn finish_rr_prefix(slots: &[Option<Arc<Recording>>]) {
    for producer in slots.iter().flatten() {
        producer.wait(true);
    }
}

pub(crate) fn retain_until_translated(this: This, resources: &[This]) {
    if is_front(this) {
        let mut front = locked_front(this);
        for &resource in resources {
            front.retain(resource);
        }
    }
}

fn overlay_tail_layouts(back: This, layouts: &mut PlaneLayouts) {
    for host in super::host_lists_of(back) {
        host.overlay_layouts0(layouts);
    }
}

/// Flushes pending chunks of a thin front and returns its host-backed `List`
/// (or returns `this` unchanged when `this` is not a thin front).
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let recording = {
        let mut front = locked_front(this);
        front.hand_over();
        front.recording.clone()
    };
    let Some(recording) = recording else { return std::ptr::null() };
    recording.wait(false);
    recording.back()
}

/// Returns the host-backed list pointer that `submitted()` will yield for `this`
/// without waiting (`null` if `this` is a thin front whose back has not been
/// created yet), or `this` if not a thin front.
pub(crate) fn submitted_as(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    match &locked_front(this).recording {
        Some(recording) => recording.back(),
        None => std::ptr::null(),
    }
}

/// Returns the submission key (`back` pointer) for `this`, materializing the
/// back list via `for_external` if no chunk has translated yet.
pub(crate) fn for_external_key(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let existing = submitted_as(this);
    if !existing.is_null() {
        return existing;
    }
    for_external(this)
}

fn promote_pending(
    pending: &mut [Arc<Recording>],
    queue: &Mutex<ReadyQueue>,
    by_size: bool,
) -> (Option<Arc<Recording>>, usize) {
    if pending.len() > 1 && (by_size || pending.iter().any(|r| r.kind != 0)) {
        pending.sort_by_cached_key(|r| std::cmp::Reverse(work_key(r, by_size)));
    }
    if pending.len() >= 16 {
        let mut ranks = crate::host::FastMap::default();
        ranks.reserve(pending.len());
        for (rank, rec) in pending.iter().enumerate() {
            ranks.entry(Arc::as_ptr(rec) as usize).or_insert(rank);
        }
        let mut slots = vec![None; pending.len()];
        let mut ready = held(queue);
        for _ in 0..ready.queue.len() {
            let rec = ready.queue.pop_front().unwrap();
            if let Some(&rank) = ranks.get(&(Arc::as_ptr(&rec) as usize))
                && !rec.done()
                && slots[rank].is_none()
            {
                slots[rank] = Some(rec);
            } else {
                ready.queue.push_back(rec);
            }
        }
        let mut ordered = slots.iter_mut().filter_map(Option::take);
        let first = ordered.next();
        let mut remaining = 0;
        for rec in ordered.rev() {
            ready.queue.push_front(rec);
            remaining += 1;
        }
        return (first, remaining.min(ready.idle));
    }
    let mut promoted: [Option<Arc<Recording>>; 16] = [const { None }; 16];
    let mut count = 0usize;
    let mut ready = held(queue);
    if ready.queue.is_empty() {
        return (None, 0);
    }
    for rec in pending {
        if !rec.done()
            && let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, rec))
            && let Some(r) = ready.queue.remove(pos)
        {
            promoted[count] = Some(r);
            count += 1;
        }
    }
    if count == 0 {
        return (None, 0);
    }
    let first = promoted[0].take();
    let remaining = count - 1;
    for slot in promoted[1..count].iter_mut().rev() {
        if let Some(r) = slot.take() {
            ready.queue.push_front(r);
        }
    }
    let wake = remaining.min(ready.idle);
    (first, wake)
}

/// Closes any open thin fronts in `lists`, drains all pending translations
/// (with largest-first promotion, demand boost, and submitter work-stealing),
/// and returns the host-backed lists in submission order.
pub(crate) fn submitted(lists: &[This], graphics: bool) -> Vec<This> {
    let thin_t0 = std::time::Instant::now();
    let threshold = trace_us();
    let prioritize = early_priority();
    let by_size = largest_first();
    let demand_boost = priority_mode() == PriorityMode::Demand;
    let mut priority = None;
    let mut inline_us = 0u64;
    let mut sleep_us = 0u64;
    let mut inline_lists = 0usize;
    let mut waits = 0usize;
    let mut out = Vec::with_capacity(lists.len());
    let mut slots: Vec<Option<Arc<Recording>>> = Vec::with_capacity(lists.len());
    let mut pending: Vec<Arc<Recording>> = Vec::new();
    let mut rr_tails = Vec::new();

    if prioritize && lists.len() > 1 {
        for &l in lists {
            if is_front(l)
                && let Some(r) = &locked_front(l).recording
                && !r.done()
            {
                priority.get_or_insert_with(Submission::begin);
                r.required.store(true, Release);
            }
        }
    }

    for &l in lists {
        if !is_front(l) {
            out.push(l);
            slots.push(None);
            continue;
        }
        let mut front = locked_front(l);
        if prioritize && let Some(r) = &front.recording && !r.done() {
            priority.get_or_insert_with(Submission::begin);
            r.required.store(true, Release);
        }
        front.close();
        front.submitted = true;
        if front.deferred_rr {
            rr_tails.push((slots.len(), l));
        }
        if let Some(recording) = front.recording.clone() {
            if !recording.done() {
                pending.push(recording.clone());
            }
            out.push(std::ptr::null());
            slots.push(Some(recording));
        }
    }

    let mut finished = 0;
    for (index, title_list) in rr_tails {
        if graphics && let Some(recording) = &slots[index] {
            finish_rr_prefix(&slots[finished..index]);
            recording.wait(false);
            let views = std::mem::take(&mut locked_front(title_list).tail_views);
            let mut layouts = tail_view_layouts(&views);
            if !layouts.is_empty() {
                for (slot, &list) in slots[..=index].iter().zip(&out) {
                    let back = slot.as_ref().map_or(list, |recording| recording.back());
                    overlay_tail_layouts(back, &mut layouts);
                }
            }
            let _ = recording.tail_layouts.set(Arc::new(layouts));
            finished = index;
        }
        release_rr_tail(&mut locked_front(title_list));
    }

    let closed_us = if threshold != 0 { thin_t0.elapsed().as_micros() as u64 } else { 0 };
    let incomplete = pending.len();

    if !pending.is_empty() {
        if demand_boost {
            for rec in &pending {
                boost_owner(rec);
            }
        }
        let mut run_inline = |rec: Arc<Recording>| {
            let start = (threshold != 0).then(std::time::Instant::now);
            rec.run_guarded();
            if let Some(start) = start {
                inline_us += start.elapsed().as_micros() as u64;
                inline_lists += 1;
            }
        };
        let can_inline = !rewriting();
        let (first, wake) = promote_pending(&mut pending, &READY, by_size);
        if let Some(rec) = first {
            if can_inline {
                wake_workers(wake);
                run_inline(rec);
            } else {
                let wake_all = {
                    let mut ready = held(&READY);
                    ready.queue.push_front(rec);
                    (wake + 1).min(ready.idle)
                };
                wake_workers(wake_all);
            }
        } else {
            wake_workers(wake);
        }
        let mut check_ready = can_inline;
        loop {
            pending.retain(|r| !r.done());
            if pending.is_empty() {
                break;
            }
            if check_ready && can_inline {
                let claimed = {
                    let mut ready = held(&READY);
                    let mut found = None;
                    for rec in &pending {
                        if let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, rec)) {
                            found = ready.queue.remove(pos);
                            break;
                        }
                    }
                    found
                };
                if let Some(rec) = claimed {
                    run_inline(rec);
                    continue;
                }
                check_ready = false;
            }
            if demand_boost {
                for rec in &pending {
                    boost_owner(rec);
                }
            }
            let target = &pending[0];
            let inner = held(&target.inner);
            if !target.done() {
                let start = (threshold != 0).then(std::time::Instant::now);
                let notified = target.wait_for_change(inner, true, std::time::Duration::from_millis(5));
                if !notified {
                    check_ready = true;
                }
                if let Some(start) = start {
                    sleep_us += start.elapsed().as_micros() as u64;
                    waits += 1;
                }
            }
        }
    }
    drop(priority);

    let last_done = if threshold != 0 && thin_t0.elapsed().as_micros() >= u128::from(threshold) {
        trace::last_done(&slots, thin_t0)
    } else {
        None
    };

    let mut written = 0;
    for (i, slot) in slots.into_iter().enumerate() {
        let list = match slot {
            None => out[i],
            Some(recording) => {
                let back = recording.back();
                if back.is_null() {
                    continue;
                }
                back
            }
        };
        out[written] = list;
        written += 1;
    }
    out.truncate(written);

    let total_us = thin_t0.elapsed().as_micros() as u64;
    if threshold != 0 && total_us >= threshold {
        tracing::info!(
            total_us,
            closed_us,
            inline_us,
            sleep_us,
            inline_lists,
            waits,
            incomplete,
            lists = lists.len(),
            other_us = total_us.saturating_sub(closed_us + inline_us + sleep_us),
            "deferred lists: submission wait on calling thread"
        );
        if let Some(t) = last_done {
            t.report(thin_t0);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Per-table sharded reader/writer locks for global persistent-table rewrites.

const TABLES: usize = 128;

#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] =
    [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    /// Nesting depth of active `Rewriting` guards on this thread (`> 0` = rewriting).
    static REWRITING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    #[cfg(windows)]
    static REWRITE_PREV_PRIO: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) struct Rewriting(std::marker::PhantomData<*const ()>);

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(REWRITING.get().saturating_add(1));
        Rewriting(std::marker::PhantomData)
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        let next = REWRITING.get().saturating_sub(1);
        REWRITING.set(next);
        if next == 0 {
            LOCKED.set(0);
            HELD.with_borrow_mut(Vec::clear);
            #[cfg(windows)]
            if let Some(previous) = REWRITE_PREV_PRIO.take() {
                set_rewrite_priority(previous);
            }
        }
    }
}

#[cfg(windows)]
fn set_rewrite_priority(level: i32) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: non-Send guard runs on this same thread.
    unsafe { SetThreadPriority(GetCurrentThread(), level) != 0 }
}

#[cfg(windows)]
fn elevate_writer() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    // SAFETY: synchronous query on this thread.
    let before = unsafe { GetThreadPriority(GetCurrentThread()) };
    if before < THREAD_PRIORITY_ABOVE_NORMAL && set_rewrite_priority(THREAD_PRIORITY_ABOVE_NORMAL) {
        REWRITE_PREV_PRIO.set(Some(before));
    }
}

pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

#[inline]
pub(crate) fn rewriting() -> bool {
    REWRITING.get() != 0
}

pub(crate) fn table_writing(i: u32) {
    if i as usize >= TABLES {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(table = i, locks = TABLES, "deferred lists: table past lock count shares lock")
        });
    }
    let table = i as usize % TABLES;
    if REWRITING.get() == 0 || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    #[cfg(windows)]
    if LOCKED.get() == 0 && priority_mode().peak_priority() > 0 {
        elevate_writer();
    }
    HELD.with_borrow_mut(|held| {
        let shards = &LOCKS[table][..lanes()];
        held.reserve(shards.len());
        held.extend(shards.iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
    LOCKED.set(LOCKED.get() | 1 << table);
}

#[inline]
pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// Command stream encoding and replay.

trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
    #[inline]
    fn retain(self, _front: &mut Front) {}
}

macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64);

impl Word for This {
    #[inline]
    fn word(self) -> u64 {
        self as u64
    }
    #[inline]
    fn unword(w: u64) -> Self {
        w as This
    }
    #[inline]
    fn retain(self, front: &mut Front) {
        front.retain(self);
    }
}

impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let f = front(this);
            $(Word::retain($a, f);)*
            f.put([Plain::$op as u64, $(Word::word($a)),*]);
        })*
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
const RR_EVALUATE: u64 = after(19);
const FOREIGN_PASS: u64 = after(20);

const fn is_pure_state_op(op: u64) -> bool {
    matches!(
        op,
        RESET | CLOSE | VIEWPORTS | SCISSORS | BLEND_FACTOR | HEAPS | COMPUTE_CONSTANTS
            | GRAPHICS_CONSTANTS | INDEX_BUFFER | VERTEX_BUFFERS | ROOT_VIEW
    ) || op == Plain::COMPUTE_CONSTANT as u64
        || op == Plain::GRAPHICS_CONSTANT as u64
        || (!cfg!(feature = "diagnostics")
            && (op == Plain::STENCIL_REF as u64
                || op == Plain::DEPTH_BOUNDS as u64
                || op == Plain::QUAD_MASK as u64
                || op == Plain::COMPUTE_VIEW as u64
                || op == Plain::GRAPHICS_VIEW as u64))
}

fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() {
        std::ptr::null()
    } else {
        w[from..].as_ptr().cast()
    }
}

fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);

fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: title view slot is 128 bytes (>= `size_of::<RtvRecord>()`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            );
        }
    }
    words
}

extern "system" fn list_close(this: This) -> HRESULT {
    locked_front(this).close();
    S_OK
}

extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    crate::dlssfg::discard_recording(this);
    // SAFETY: `this` is one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    locked_front(this).begin(kind, pipeline);
    S_OK
}

extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

struct Upload {
    block: Vec<u8>,
    place: u64,
    size: u64,
    #[cfg(test)]
    _drop_guard: Option<Arc<()>>,
}

extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut f = locked_front(this);
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: `align_offset(align) <= align`, so `size` bytes fit after `place`.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        f.unrecorded.push(block);
        return place;
    }
    let upload = Box::new(Upload {
        block,
        place: place as u64,
        size,
        #[cfg(test)]
        _drop_guard: None,
    });
    f.put([UPLOAD, Box::into_raw(upload) as u64]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: title passes `count` barriers.
        let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in slice {
            f.retain(b.first);
            if b.kind == 1 {
                f.retain(b.second as This);
            }
        }
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);

fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}

const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        gs.iter().all(|g| {
            group_record_size(g.kind).is_some()
                && (g.count == 0 || (!g.records.is_null() && g.count <= MOST_RECORDS))
        })
    };
    if !carried {
        front(this).put([BARRIER_GROUPS, u64::from(count), 0]);
        return;
    }
    // SAFETY: validated above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let f = front(this);
    let retain_group = |f: &mut Front, g: &Group, bytes: &[u8]| {
        let size = group_record_size(g.kind).unwrap_or(0);
        let res_off = match g.kind {
            1 => Some(24usize),
            2 => Some(16usize),
            _ => None,
        };
        if let Some(off) = res_off
            && size >= off + size_of::<usize>()
        {
            for rec in bytes.chunks_exact(size) {
                let raw = usize::from_ne_bytes(rec[off..off + size_of::<usize>()].try_into().unwrap());
                f.retain(raw as This);
            }
        }
    };
    if gs.len() <= 8 {
        let mut args = [0u64; 10];
        let mut blobs: [&[u8]; 8] = [&[]; 8];
        args[0] = u64::from(count);
        args[1] = 1;
        for (i, g) in gs.iter().enumerate() {
            args[2 + i] = u64::from(g.kind) | u64::from(g.count) << 32;
            let size = group_record_size(g.kind).unwrap_or(0);
            let bytes = bytes_of(g.records, size * g.count as usize);
            retain_group(f, g, bytes);
            blobs[i] = bytes;
        }
        f.put_with(BARRIER_GROUPS, &args[..2 + gs.len()], &blobs[..gs.len()]);
    } else {
        let mut args = Vec::with_capacity(2 + gs.len());
        let mut blobs = Vec::with_capacity(gs.len());
        args.push(u64::from(count));
        args.push(1);
        for g in gs {
            args.push(u64::from(g.kind) | u64::from(g.count) << 32);
            let size = group_record_size(g.kind).unwrap_or(0);
            let bytes = bytes_of(g.records, size * g.count as usize);
            retain_group(f, g, bytes);
            blobs.push(bytes);
        }
        f.put_with(BARRIER_GROUPS, &args, &blobs);
    }
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}

extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if count != 0 {
        // SAFETY: title passes `count` descriptor heap pointers.
        for &h in unsafe { std::slice::from_raw_parts(items, count as usize) } {
            f.retain(h);
        }
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        COMPUTE_CONSTANTS,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        GRAPHICS_CONSTANTS,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}

fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    front(this).put([
        TABLE,
        u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32,
        handle,
        noted.unwrap_or(0),
    ]);
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    front(this).put([ROOT_VIEW, u64::from(compute) | u64::from(slot) << 32, address, size]);
}

extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}

extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}

extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}

extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: title passes `count` handles, or the first of a 128-byte range.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}

extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let f = front(this);
    // SAFETY: checked non-null; title passes copy locations.
    unsafe {
        f.retain((*dst).resource);
        f.retain((*src).resource);
    }
    let boxed = !source_box.is_null();
    f.put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}

#[allow(clippy::too_many_arguments)]
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// Stream decoding and replay onto back `List`.

#[inline]
fn commands(mut stream: &[u64]) -> impl Iterator<Item = (u64, &[u64])> {
    std::iter::from_fn(move || {
        let (&header, rest) = stream.split_first()?;
        let (args, next) = rest.split_at(((header >> 16) as usize).min(rest.len()));
        stream = next;
        Some((header & 0xffff, args))
    })
}

#[inline(always)]
fn word(w: &[u64], i: usize) -> u64 {
    w.get(i).copied().unwrap_or(0)
}

#[inline]
fn at_slice<T>(w: &[u64], from: usize, count: usize) -> &[T] {
    debug_assert!(align_of::<T>() <= align_of::<u64>());
    if count == 0 || from >= w.len() {
        return &[];
    }
    let avail_bytes = (w.len() - from) * size_of::<u64>();
    let Some(need_bytes) = count.checked_mul(size_of::<T>()) else {
        return &[];
    };
    if need_bytes > avail_bytes {
        return &[];
    }
    // SAFETY: `w[from..]` is 8-byte aligned and holds at least `need_bytes` bytes.
    unsafe { std::slice::from_raw_parts(w[from..].as_ptr().cast::<T>(), count) }
}

#[derive(Default)]
struct ChunkCounts {
    draws: u64,
    dispatches: u64,
}

impl Drop for ChunkCounts {
    fn drop(&mut self) {
        if self.draws != 0 || self.dispatches != 0 {
            super::add_counts(self.draws, self.dispatches);
        }
    }
}

fn translate(list: This, stream: &[u64], abandoned: &AtomicBool) -> (u64, bool) {
    let (mut calls, mut closed) = (0u64, false);
    let mut counts = ChunkCounts::default();
    let mut skip = abandoned.load(Acquire);

    for (op, w) in commands(stream) {
        calls += 1;
        if calls.is_multiple_of(64) {
            skip = abandoned.load(Acquire);
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let Upload { block, place, size, .. } = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            if !skip {
                super::push_back_upload(list, block, place, size);
            }
            continue;
        }
        if op == FOREIGN_PASS {
            // SAFETY: each command is translated once or dropped with the chunk.
            unsafe { finish_foreign(w, (!skip).then_some(list)) };
            continue;
        }
        if op == RR_EVALUATE {
            // SAFETY: the front allocates one owned callback for this command.
            let evaluate = unsafe { Box::from_raw(w[0] as *mut RrEvaluate) };
            if !skip {
                evaluate(list);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            op if op == Plain::SET_PIPELINE as u64 => {
                let _zone = larp_tracy::zone_fine!("list: set pipeline");
                let pipeline = word(w, 0) as This;
                crate::pipeline::bound(pipeline);
                super::with_back_state(list, |_, s| s.set_pipeline(pipeline));
            }
            TABLE => {
                let _zone = larp_tracy::zone_fine!("list: table");
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                super::with_back_state(list, |_, s| s.set_table_noted(compute, slot, handle, layout));
            }
            ROOT_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                super::with_back_state(list, |_, s| s.set_view(compute, slot, address, size));
            }
            op if op == Plain::GRAPHICS_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(false, slot, address, false);
                super::with_back_state(list, |_, s| s.set_view(false, slot, address, 0));
            }
            op if op == Plain::COMPUTE_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(true, slot, address, false);
                super::with_back_state(list, |_, s| s.set_view(true, slot, address, 0));
            }
            op if op == Plain::GRAPHICS_CONSTANT as u64 => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(list, |_, s| s.set_constants(false, slot, &[value], offset));
            }
            op if op == Plain::COMPUTE_CONSTANT as u64 => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(list, |_, s| s.set_constants(true, slot, &[value], offset));
            }
            GRAPHICS_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(list, |_, s| s.set_constants(false, slot, values, offset));
            }
            COMPUTE_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(list, |_, s| s.set_constants(true, slot, values, offset));
            }
            op if op == Plain::DRAW_INDEXED as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (indices, instances, first, base, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as i32,
                    word(w, 4) as u32,
                );
                super::with_back_state(list, |host, s| {
                    s.draw_indexed(host, indices, instances, first, base, first_instance)
                });
            }
            op if op == Plain::DRAW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (vertices, instances, first, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                super::with_back_state(list, |host, s| s.draw(host, vertices, instances, first, first_instance));
            }
            op if op == Plain::DISPATCH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                super::note_rect_wave_hazard(list);
                counts.dispatches += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(list, |host, s| s.dispatch(host, x, y, z, false));
            }
            op if op == Plain::DISPATCH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                super::note_rect_wave_hazard(list);
                counts.dispatches += 1;
                let (x, y, z, flags) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                #[cfg(feature = "diagnostics")]
                super::note_dispatch_x_flags(flags);
                let threads = flags & super::USE_THREAD_DIMENSIONS != 0;
                super::with_back_state(list, |host, s| s.dispatch(host, x, y, z, threads));
            }
            op if op == Plain::DISPATCH_MESH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(list, |host, s| s.dispatch_mesh(host, [x, y, z]));
            }
            op if op == Plain::DISPATCH_MESH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, indirect) = (word(w, 0) as u32, word(w, 2));
                if indirect != 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
                } else {
                    super::with_back_state(list, |host, s| s.dispatch_mesh(host, [x, 1, 1]));
                }
            }
            VERTEX_BUFFERS => {
                let _zone = larp_tracy::zone_fine!("list: vertex buffers");
                let (start, count) = (w[0] as u32, (w[0] >> 32) as u32);
                if w[1] == 0 {
                    super::with_back_state(list, |_, s| s.clear_vertex_buffers(start, count));
                } else {
                    let views = at_slice::<VertexView>(w, 2, count as usize);
                    super::with_back_state(list, |_, s| s.set_vertex_buffers(start, views));
                }
            }
            INDEX_BUFFER => {
                let _zone = larp_tracy::zone_fine!("list: index buffer");
                let view = at_slice::<IndexView>(w, 1, n).first();
                super::with_back_state(list, |_, s| s.set_index_buffer(view));
            }
            op if op == Plain::TOPOLOGY as u64 => {
                let topology = word(w, 0) as u32;
                super::with_back_state(list, |host, s| s.set_topology(host, topology));
            }
            VIEWPORTS => {
                let items = at_slice::<D3D12_VIEWPORT>(w, 1, n);
                super::with_back_state(list, |host, s| s.set_viewports(host, items));
            }
            SCISSORS => {
                let items = at_slice::<RECT>(w, 1, n);
                super::with_back_state(list, |host, s| s.set_scissors(host, items));
            }
            op if op == Plain::STENCIL_REF as u64 => {
                let reference = word(w, 0) as u32;
                super::with_back_state(list, |host, s| s.set_stencil_ref(host, reference));
            }
            BLEND_FACTOR => {
                let factor = at_slice::<[f32; 4]>(w, 1, n).first();
                super::with_back_state(list, |host, s| s.set_blend_factor(host, factor));
            }
            op if op == Plain::DEPTH_BOUNDS as u64 => {
                let (min, max) = (f32::unword(word(w, 0)), f32::unword(word(w, 1)));
                super::with_back_state(list, |host, s| s.set_depth_bounds(host, min, max));
            }
            op if op == Plain::QUAD_MASK as u64 => {
                let mask = word(w, 0);
                super::with_back_state(list, |_, s| s.set_quad_mask(mask));
            }
            HEAPS => {
                let items = at_slice::<This>(w, 1, n);
                super::with_back_state(list, |_, s| s.set_heaps(items));
            }
            TARGETS => {
                let _zone = larp_tracy::zone_fine!("list: targets");
                let count = n.min(8);
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(count) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(count) } else { 0 };
                super::with_back_state(list, |host, s| s.set_targets(host, &handles[..count], depth));
            }
            RESET => {
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
                super::with_back_state(list, |_, s| s.set_sun_seed(w[1] as u32));
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let carried = w.get(1) == Some(&1);
                if !carried {
                    super::barrier_groups(list, n as u32, std::ptr::null());
                    continue;
                }
                let mut from = 2 + n;
                if n <= 8 {
                    let mut groups = [Group { kind: 0, count: 0, records: std::ptr::null() }; 8];
                    for (k, slot) in groups.iter_mut().enumerate().take(n) {
                        let head = w[2 + k];
                        let (kind, count) = (head as u32, (head >> 32) as u32);
                        let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                        *slot = Group { kind, count, records: at(w, from, bytes) };
                        from += bytes.div_ceil(8);
                    }
                    super::barrier_groups(list, n as u32, groups.as_ptr().cast());
                } else {
                    let mut groups = Vec::with_capacity(n);
                    for k in 0..n {
                        let head = w[2 + k];
                        let (kind, count) = (head as u32, (head >> 32) as u32);
                        let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                        groups.push(Group { kind, count, records: at(w, from, bytes) });
                        from += bytes.div_ceil(8);
                    }
                    super::barrier_groups(list, n as u32, groups.as_ptr().cast());
                }
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let boxed = usize::from((w[1] >> 32) != 0);
                let step = size_of::<CopyLocation>().div_ceil(8);
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {
                let _ = run_plain(op, list, w);
            }
        }
    }
    (calls, closed)
}

pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn thin_front_gate_handles_off_and_front_creation() {
        let back = boxed(0, std::ptr::null(), Made::Back);
        let front = boxed(0, std::ptr::null(), Made::Front);
        let this = std::ptr::from_ref(&front.object);
        // Exercise OFF without resetting a global another test may rely on.
        assert!(!is_front_when_active(this, false));
        assert!(is_front(this));
        assert!(!is_front(std::ptr::from_ref(&back.object)));
        assert!(!is_front(std::ptr::null()));
    }

    #[test]
    fn defer_lists_defaults_off_and_parses_overrides() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
            assert_eq!(DeferMode::parse(off), DeferMode::Off, "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "TRUE", "yes", " yes "] {
            assert_eq!(DeferMode::parse(Some(on)), DeferMode::On, "{on}");
        }
        for auto in ["auto", "AUTO", " auto "] {
            assert_eq!(DeferMode::parse(Some(auto)), DeferMode::Auto, "{auto}");
        }
    }

    #[test]
    fn threads_for_caps_default_at_four_and_honours_override() {
        for (logical, expected) in [(2, 2), (4, 2), (6, 2), (8, 2), (12, 3), (16, 4), (24, 4), (32, 4), (64, 4)] {
            assert_eq!(threads_for(logical, None), expected, "logical={logical}");
        }
        assert_eq!(threads_for(16, Some(0)), 4);
        assert_eq!(threads_for(16, Some(2)), 2);
        assert_eq!(threads_for(16, Some(4)), 4);
        assert_eq!(threads_for(16, Some(6)), 6);
        assert_eq!(threads_for(16, Some(8)), 8);
        assert_eq!(threads_for(16, Some(99)), MOST_THREADS);
    }

    #[test]
    fn chunk_pool_recycles_buffers_lock_free_without_cross_thread_drops() {
        let pool = Arc::new(ChunkPool::with_capacity(64));
        let mut ptrs = Vec::new();
        for _ in 0..16 {
            let mut v = Vec::with_capacity(CHUNK_INIT_CAP);
            v.push(0xdead_beef);
            ptrs.push(v.as_ptr() as usize);
            assert!(pool.push(v));
        }
        let mut seen = Vec::new();
        for _ in 0..16 {
            let v = pool.pop().expect("seeded chunk");
            assert!(v.is_empty());
            assert_eq!(v.capacity(), CHUNK_INIT_CAP);
            seen.push(v.as_ptr() as usize);
            assert!(pool.push(v));
        }
        assert_eq!(seen, ptrs, "FIFO lock-free pool must recycle the exact same heap allocations");

        let huge = Vec::with_capacity(CHUNK_MAX_CAP + 1);
        assert!(!pool.push(huge));
        assert_eq!(pool.stats().drops, 1);

        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u64>>(32);
        let rx = Arc::new(Mutex::new(rx));
        let produced = Arc::new(AtomicUsize::new(0));
        let consumed = Arc::new(AtomicUsize::new(0));
        let total = 2000usize;
        std::thread::scope(|s| {
            for t in 0..4 {
                let pool = Arc::clone(&pool);
                let tx = tx.clone();
                let produced = Arc::clone(&produced);
                s.spawn(move || {
                    for i in 0..(total / 4) {
                        let mut buf = pool.take_or_alloc();
                        buf.push(((t as u64) << 32) | i as u64);
                        produced.fetch_add(1, Relaxed);
                        tx.send(buf).unwrap();
                    }
                });
            }
            drop(tx);
            for _ in 0..4 {
                let pool = Arc::clone(&pool);
                let rx = Arc::clone(&rx);
                let consumed = Arc::clone(&consumed);
                s.spawn(move || loop {
                    let next = rx.lock().unwrap().recv();
                    let Ok(buf) = next else { break };
                    assert_eq!(buf.len(), 1);
                    consumed.fetch_add(1, Relaxed);
                    let _ = pool.push(buf);
                });
            }
        });
        assert_eq!(produced.load(Relaxed), total);
        assert_eq!(consumed.load(Relaxed), total);
        let stats = pool.stats();
        assert!(stats.hits > (total as u64 / 2), "expected strong lock-free reuse, got {stats:?}");
        assert_eq!(stats.drops, 1, "steady-state pool should drop zero normal chunks: {stats:?}");
    }

    #[test]
    fn thin_encode_decode_roundtrip_all_command_shapes() {
        let mut f = Front::default();
        f.words = Vec::with_capacity(CHUNK_INIT_CAP);
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put([Plain::TOPOLOGY as u64, 4]);
        f.put([Plain::STENCIL_REF as u64, 0x2a]);
        f.put([Plain::DEPTH_BOUNDS as u64, Word::word(0.1f32), Word::word(0.9f32)]);
        f.put([TABLE, 1 | (1 << 1) | (3u64 << 32), 0x1000_2000, 0xabcd]);
        f.put([ROOT_VIEW, 1 | (5u64 << 32), 0x4000_0000, 256]);
        let consts = [11u32, 22, 33];
        f.put_with(
            COMPUTE_CONSTANTS,
            &[2u64 | (1u64 << 32), consts.len() as u64],
            &[bytes_of(consts.as_ptr(), consts.len())],
        );
        let vp = [D3D12_VIEWPORT {
            TopLeftX: 1.0,
            TopLeftY: 2.0,
            Width: 640.0,
            Height: 360.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(vp.as_ptr(), 1)]);
        f.put([Plain::DISPATCH as u64, 8, 4, 2]);
        f.put([Plain::DRAW_INDEXED as u64, 36, 1, 0, (-2i32) as u64, 0]);
        assert!(f.has_work);

        let decoded: Vec<(u64, Vec<u64>)> = commands(&f.words).map(|(op, a)| (op, a.to_vec())).collect();
        assert_eq!(decoded.len(), 9);
        assert_eq!(decoded[0], (Plain::TOPOLOGY as u64, vec![4]));
        assert_eq!(decoded[1], (Plain::STENCIL_REF as u64, vec![0x2a]));
        assert_eq!(f32::unword(decoded[2].1[0]), 0.1f32);
        assert_eq!(f32::unword(decoded[2].1[1]), 0.9f32);
        assert_eq!(decoded[3], (TABLE, vec![1 | (1 << 1) | (3u64 << 32), 0x1000_2000, 0xabcd]));
        assert_eq!(decoded[4], (ROOT_VIEW, vec![1 | (5u64 << 32), 0x4000_0000, 256]));
        assert_eq!(decoded[5].0, COMPUTE_CONSTANTS);
        assert_eq!(at_slice::<u32>(&decoded[5].1, 2, 3), &consts);
        assert_eq!(decoded[6].0, VIEWPORTS);
        let vp_out = at_slice::<D3D12_VIEWPORT>(&decoded[6].1, 1, 1);
        assert_eq!((vp_out[0].Width, vp_out[0].Height), (640.0, 360.0));
        assert_eq!(decoded[7], (Plain::DISPATCH as u64, vec![8, 4, 2]));
        assert_eq!(decoded[8].0, Plain::DRAW_INDEXED as u64);
        assert_eq!(decoded[8].1[3] as i32, -2);
    }

    #[test]
    fn b5_empty_state_only_list_elides_translation_and_recycles_chunk() {
        let before_elided = empty_lists_elided();
        let before_returns = chunk_pool().stats().returns;
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        f.put([Plain::GRAPHICS_CONSTANT as u64, 0, 7, 0]);
        f.put([Plain::COMPUTE_CONSTANT as u64, 1, 9, 0]);
        assert!(!f.has_work);
        assert!(!f.handed_any);
        f.close();
        let rec = f.recording.as_ref().expect("recording present");
        assert!(rec.done(), "B5 empty list must mark done immediately");
        assert!(rec.back().is_null(), "B5 empty list must never allocate a back list");
        assert_eq!(empty_lists_elided(), before_elided + 1);
        assert!(chunk_pool().stats().returns > before_returns, "elided chunk must recycle into ChunkPool");
    }

    #[test]
    fn w3_5_retained_dedups_com_addref_and_releases_once() {
        #[repr(C)]
        struct FakeCom {
            object: Object,
            adds: AtomicU32,
            rels: AtomicU32,
        }
        extern "system" fn fake_add(this: This) -> u32 {
            // SAFETY: `this` is a `FakeCom`.
            unsafe { (*this.cast::<FakeCom>()).adds.fetch_add(1, Relaxed) + 1 }
        }
        extern "system" fn fake_rel(this: This) -> u32 {
            // SAFETY: `this` is a `FakeCom`.
            unsafe { (*this.cast::<FakeCom>()).rels.fetch_add(1, Relaxed) + 1 }
        }
        static VT: Table<3> = Table([std::ptr::null(), fake_add as *const (), fake_rel as *const ()]);

        let objs: Vec<Box<FakeCom>> = (0..40)
            .map(|_| Box::new(FakeCom {
                object: Object::new(&VT),
                adds: AtomicU32::new(0),
                rels: AtomicU32::new(0),
            }))
            .collect();

        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        for _ in 0..3 {
            for obj in &objs {
                let ptr: This = (&raw const **obj).cast();
                f.retain(ptr);
            }
        }
        for obj in &objs {
            assert_eq!(obj.adds.load(Relaxed), 1, "each COM object must be AddRef'd strictly once");
            assert_eq!(obj.rels.load(Relaxed), 0);
        }
        f.clear_refs();
        for obj in &objs {
            assert_eq!(obj.rels.load(Relaxed), 1, "each COM object must be Released strictly once");
        }
    }

    #[test]
    fn rewriting_depth_and_per_table_rwlock_block_readers_during_nested_drain() {
        let outer = Rewriting::begin();
        assert!(rewriting());
        table_writing(5);
        {
            let inner = Rewriting::begin();
            assert!(rewriting());
            table_writing(7);
            drop(inner);
            assert!(rewriting());
            assert!(LOCKS[5][0].0.try_read().is_err(), "table 5 lock must remain held across inner drop");
            assert!(LOCKS[7][0].0.try_read().is_err(), "table 7 lock must remain held across inner drop");
        }
        drop(outer);
        assert!(!rewriting());
        assert!(LOCKS[5][0].0.try_read().is_ok());
        assert!(LOCKS[7][0].0.try_read().is_ok());
    }

    #[test]
    fn legacy_rr_tail_accepts_a_compute_front_while_native_passes_require_direct() {
        let mut compute = boxed(2, std::ptr::null(), Made::Front);
        compute.thin.get_mut().unwrap().begin(2, std::ptr::null());
        let this = std::ptr::from_ref(&compute.object);
        assert!(!unsafe { crate::host::HostList::direct_title_list(this) });
        for reason in [crate::queues::FALLBACK_PT_PASS, crate::queues::FALLBACK_RR_PASS] {
            let before = crate::queues::compute_fallback_direct_counts()[reason];
            assert!(unsafe { crate::host::HostList::title_pass_refused(this, reason) });
            assert!(crate::queues::compute_fallback_direct_counts()[reason] > before);
        }
        assert!(!unsafe { crate::host::HostList::defer_foreign_pass(this, &[], |_| panic!("ran on a compute list")) });
        assert!(defer_rr_evaluate(this, &[], |_| {}));
        assert!(compute.thin.get_mut().unwrap().deferred_rr);
    }

    #[test]
    fn foreign_pass_is_inline_before_later_work_and_is_dropped_on_abandon() {
        use crate::host::HostList;
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let front: This = (&raw const *list).cast();
        let order = Arc::new(AtomicUsize::new(0));
        for step in 0..3 {
            let seen = order.clone();
            assert!(unsafe { HostList::defer_foreign_pass(front, &[], move |back| {
                assert!(!is_front(back));
                assert_eq!(seen.fetch_add(1, std::sync::atomic::Ordering::AcqRel), step);
            }) });
            let f = list.thin.get_mut().unwrap();
            assert!(!f.deferred_rr);
            if step == 1 { f.hand_over(); }
        }
        list_close(front);
        let _ = submitted(&[front], true);
        assert_eq!(order.load(Acquire), 3);
        let mut abandoned = boxed(0, std::ptr::null(), Made::Front);
        abandoned.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let id: This = (&raw const *abandoned).cast();
        let count = order.clone();
        assert!(unsafe { HostList::defer_foreign_pass(id, &[], move |_| { count.store(99, Release); }) });
        drop(abandoned);
        assert_eq!(Arc::strong_count(&order), 1);
        assert_eq!(order.load(Acquire), 3);
    }

    #[test]
    fn a_deferred_pane_prepass_pairs_from_a_later_recording_once_its_hashed_dispatch_ran() {
        use crate::host::HostList;
        use crate::rrhit::{PanePrepass, PanePrepassError};
        use larp_shader_abi::emit::{
            rr::{RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT},
            sites::sun_shadows_abi::{RR_ON, USER_SUN_RR},
        };
        for slot in [RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT] {
            for hashed in [false, true] {
                let mut list = boxed(0, std::ptr::null(), Made::Front);
                list.thin.get_mut().unwrap().begin(0, std::ptr::null());
                let front: This = (&raw const *list).cast();
                let prepass = unsafe { PanePrepass::record(front as usize, 0, slot) }.unwrap();
                let flush = |list: &mut List| {
                    let chunk = list.thin.get_mut().unwrap();
                    chunk.hand_over();
                    chunk.recording.as_ref().unwrap().wait(false);
                };
                flush(&mut list);
                let observed = Arc::new(AtomicU32::new(u32::MAX));
                let word = observed.clone();
                assert!(unsafe { HostList::defer_foreign_pass(front, &[], move |back| {
                    crate::list::with_state(back, |_, state| {
                        if hashed {
                            let value = crate::rr_sun::word(USER_SUN_RR, slot, state.pane_noise(), 0).unwrap();
                            word.store(value, Release);
                        }
                        state.pane_noise().unwrap().note_dispatch();
                    });
                }) });
                unsafe { prepass.end(front as usize) }.unwrap();
                assert!(prepass.hashed_noise().is_ok(), "still to be translated");
                flush(&mut list);
                let expected = if hashed { None } else { Some(PanePrepassError::StockNoise) };
                assert_eq!(observed.load(Acquire), if hashed { RR_ON } else { u32::MAX });
                assert_eq!(prepass.hashed_noise().err(), expected);
                assert!(unsafe { prepass.same_recording(front as usize) });
                list_close(front);
                let _ = submitted(&[front], true);
                list.thin.get_mut().unwrap().begin(0, std::ptr::null());
                assert!(!unsafe { prepass.same_recording(front as usize) });
                assert_eq!(prepass.hashed_noise().err(), expected);
            }
        }
    }

    #[test]
    fn a_list_keeps_the_seed_of_the_frame_it_was_recorded_in() {
        use crate::host::HostList;
        let test = "list::thin::tests::a_list_keeps_the_seed_of_the_frame_it_was_recorded_in";
        if crate::descriptor::host::rig::in_child(test).is_some() {
            return;
        }
        crate::rr_sun::upscaled(true);
        crate::rr_sun::frame_posted(0);
        let seed = crate::rr_sun::recording_seed();
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        let front: This = (&raw const *list).cast();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sees = || {
            let seen = seen.clone();
            assert!(unsafe { HostList::defer_foreign_pass(front, &[], move |back| {
                crate::list::with_state(back, |_, state| seen.lock().unwrap().push(state.seed_word()));
            }) });
        };
        list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        sees();
        crate::rr_sun::upscaled(true);
        sees();
        crate::rr_sun::frame_posted(0);
        sees();
        list_close(front);
        let _ = submitted(&[front], true);
        assert_eq!(*seen.lock().unwrap(), [seed; 3]);
        list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        sees();
        list_close(front);
        let _ = submitted(&[front], true);
        assert_eq!(seen.lock().unwrap()[3], seed + 1);

        let title = boxed(0, std::ptr::null(), Made::Title);
        let this: This = (&raw const *title).cast();
        let word = || {
            let mut word = None;
            crate::list::with_state(this, |_, state| word = Some(state.seed_word()));
            word.unwrap()
        };
        assert_eq!(word(), seed + 1);
        crate::rr_sun::upscaled(true);
        assert_eq!(word(), seed + 1, "an upscale between two uses of one frame");
        crate::rr_sun::frame_posted(0);
        assert_eq!(word(), seed + 1, "the frame posted next");
        title.host.as_ref().unwrap().close();
    }

    #[test]
    fn a_closed_pane_prepass_pairs_with_a_resolve_on_the_next_list_only_with_hashed_rays() {
        use crate::rrhit::{PanePrepass, PanePrepassError};
        use larp_shader_abi::emit::{
            rr::{RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT},
            sites::sun_shadows_abi::{RR_ON, USER_SUN_RR},
        };
        for slot in [RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT] {
            for (worded, dispatched, expected) in [
                (true, true, None),
                (false, true, Some(PanePrepassError::StockNoise)),
                (true, false, Some(PanePrepassError::Unavailable)),
            ] {
                let first = boxed(0, std::ptr::null(), Made::Title);
                let this: This = (&raw const *first).cast();
                let prepass = unsafe { PanePrepass::record(this as usize, 0, slot) }.unwrap();
                assert_eq!(prepass.hashed_noise().err(), Some(PanePrepassError::Unavailable));
                crate::list::with_state(this, |_, state| {
                    if worded {
                        assert_eq!(crate::rr_sun::word(USER_SUN_RR, slot, state.pane_noise(), 0), Some(RR_ON));
                    }
                    if dispatched {
                        state.pane_noise().unwrap().note_dispatch();
                    }
                });
                unsafe { prepass.end(this as usize) }.unwrap();
                assert!(unsafe { prepass.same_recording(this as usize) });
                assert_eq!(prepass.hashed_noise().err(), expected);
                first.host.as_ref().unwrap().close();

                let next = boxed(0, std::ptr::null(), Made::Title);
                let resolve = (&raw const *next) as usize;
                assert!(!unsafe { prepass.same_recording(resolve) });
                assert_ne!(unsafe { crate::rrhit::pane_list_id(resolve) }, Some(prepass.list_id()));
                assert_eq!(prepass.hashed_noise().err(), expected);
                crate::list::with_state(resolve as This, |_, state| {
                    assert_eq!(crate::rr_sun::word(USER_SUN_RR, slot, state.pane_noise(), 0), Some(0));
                });
                next.host.as_ref().unwrap().close();
            }
        }
    }

    #[test]
    fn a_pane_prepass_whose_list_changed_under_its_dispatch_is_refused() {
        use crate::rrhit::{PanePrepass, PanePrepassError};
        use larp_shader_abi::emit::{rr::RR_GLASS_GATE_SLOT, sites::sun_shadows_abi::USER_SUN_RR};
        let lists = [(); 2].map(|_| boxed(0, std::ptr::null(), Made::Title));
        let [first, next] = lists.each_ref().map(|list| (&raw const **list) as usize);
        let prepass = unsafe { PanePrepass::record(first, 0, RR_GLASS_GATE_SLOT) }.unwrap();
        assert_eq!(unsafe { prepass.end(next) }, Err(PanePrepassError::DifferentList));
        crate::list::with_state(first as This, |_, state| {
            assert_eq!(crate::rr_sun::word(USER_SUN_RR, RR_GLASS_GATE_SLOT, state.pane_noise(), 0), Some(0));
        });
        assert!(prepass.hashed_noise().is_err());
        for list in &lists {
            list.host.as_ref().unwrap().close();
        }
    }

    #[test]
    fn an_evaluation_recorded_first_runs_after_the_producer_submitted_before_it() {
        let begin = |list: &mut List| list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let produced = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(AtomicBool::new(false));
        let mut evaluation = boxed(0, std::ptr::null(), Made::Front);
        begin(&mut evaluation);
        let evaluation_ptr: This = (&raw const *evaluation).cast();
        let (seen, evaluated) = (produced.clone(), ran.clone());
        assert!(defer_rr_evaluate(evaluation_ptr, &[], move |_| {
            assert!(seen.load(Acquire), "the evaluation must see the submitted producer");
            evaluated.store(true, Release);
        }));
        list_close(evaluation_ptr);
        assert!(!ran.load(Acquire), "recording must not run or wait for the evaluation");

        let mut producer = boxed(0, std::ptr::null(), Made::Front);
        begin(&mut producer);
        let writes = produced.clone();
        let produce: RrEvaluate = Box::new(move |_| writes.store(true, Release));
        producer.thin.get_mut().unwrap().put([RR_EVALUATE, Box::into_raw(Box::new(produce)) as u64]);
        let producer_ptr: This = (&raw const *producer).cast();
        let back = submitted(&[producer_ptr, evaluation_ptr], true);
        assert_eq!(back, vec![submitted_as(producer_ptr), submitted_as(evaluation_ptr)]);
        assert!(ran.load(Acquire));
    }

    #[test]
    fn a_tail_starts_from_the_layouts_of_every_earlier_host_part_in_recording_order() {
        use crate::barriers::{ACCESS_SHADER_RESOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
        let shader_resource = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
        let host = crate::host::host().unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2,
            Height: 2,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let texture = crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COMMON).unwrap();
        let copy = Arc::new(crate::resource::HostTexture::new_for_test(texture, LAYOUT_COMMON));
        let record = |before, after| {
            let list = host.new_list().unwrap();
            let [mut barrier, _] = crate::barriers::around(&copy.texture, [0; 6], before, ACCESS_SHADER_RESOURCE);
            barrier.layout[1] = after;
            list.stated_all(std::slice::from_ref(&copy), &[barrier], &[(0, false)], false);
            list.close();
            Box::new(list)
        };
        let mut predecessor = boxed(0, std::ptr::null(), Made::Back);
        predecessor.earlier.push(Part { waits: vec![], host: record(LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS) });
        predecessor.earlier.push(Part { waits: vec![], host: record(LAYOUT_UNORDERED_ACCESS, shader_resource) });
        let tail = host.new_list().unwrap();
        tail.close();
        predecessor.host = Some(Box::new(tail));
        let references = crate::host::references(&copy.texture);
        let mut layouts = vec![(Arc::as_ptr(&copy) as usize, None)];
        overlay_tail_layouts(std::ptr::from_ref(&*predecessor).cast(), &mut layouts);
        assert_eq!(layouts[0].1, Some(shader_resource));
        assert_eq!(tail_layout0(&copy), None, "no tail is being translated here");
        assert_eq!(with_tail_layouts(Arc::new(layouts), || tail_layout0(&copy)), Some(shader_resource));
        assert_eq!(tail_layout0(&copy), None);
        assert_eq!(crate::host::references(&copy.texture), references);
    }

    #[test]
    fn a_deferred_rr_tail_starts_from_depth_plane_0_and_a_retired_guide_s_kept_layout() {
        use crate::barriers::{ACCESS_NO_ACCESS, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, SYNC_NONE, title_texture};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;
        const DEPTH_WRITTEN: u32 = 4;
        crate::host::host().unwrap();
        let (depth, depth_copy) = title_texture(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let (guide, guide_copy) = title_texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        assert_eq!(depth_copy.shape(), [1, 1, 2]);

        let mut evaluation = boxed(0, std::ptr::null(), Made::Front);
        evaluation.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let evaluation_ptr: This = (&raw const *evaluation).cast();
        let seen = Arc::new(Mutex::new(None));
        let (sink, of) = (seen.clone(), [depth_copy.clone(), guide_copy.clone()]);
        assert!(defer_rr_on_front(
            &mut locked_front(evaluation_ptr),
            &[depth.as_raw().cast_const().cast(), guide.as_raw().cast_const().cast()],
            Box::new(move |_| *sink.lock().unwrap() = Some(of.each_ref().map(tail_layout0))),
        ));
        list_close(evaluation_ptr);

        let mut producer = boxed(0, std::ptr::null(), Made::Front);
        producer.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let producer_ptr: This = (&raw const *producer).cast();
        assert!(unsafe {
            crate::host::HostList::defer_foreign_pass(producer_ptr, &[], move |back| {
                super::super::with_state(back, |list, _| {
                    let state = |copy: &Arc<crate::resource::HostTexture>, plane, layout, access, sync| {
                        let [mut entry, _] = crate::barriers::around(
                            &copy.texture,
                            [0, 1, 0, 1, plane, 1],
                            LAYOUT_RENDER_TARGET,
                            crate::barriers::ACCESS_SHADER_RESOURCE,
                        );
                        (entry.layout, entry.access[1], entry.sync[1]) = (layout, access, sync);
                        list.stated_all(std::slice::from_ref(copy), &[entry], &[(0, false)], false);
                    };
                    let sampled = crate::barriers::ACCESS_SHADER_RESOURCE;
                    state(&depth_copy, 0, [DEPTH_WRITTEN, LAYOUT_SHADER_RESOURCE], sampled, 1);
                    state(&depth_copy, 1, [LAYOUT_SHADER_RESOURCE, DEPTH_WRITTEN], sampled, 1);
                    state(&guide_copy, 0, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], sampled, 1);
                    state(&guide_copy, 0, [LAYOUT_SHADER_RESOURCE; 2], ACCESS_NO_ACCESS, SYNC_NONE);
                });
            })
        });
        list_close(producer_ptr);
        let _ = submitted(&[producer_ptr, evaluation_ptr], true);
        assert_eq!(*seen.lock().unwrap(), Some([Some(LAYOUT_SHADER_RESOURCE); 2]));
    }

    #[test]
    fn submitted_as_returns_null_until_back_exists_and_for_external_key_materializes_back() {
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let front_ptr: This = (&raw const *list).cast();
        // Before any chunk translates, `submitted_as` must return null (never the front pointer).
        assert!(submitted_as(front_ptr).is_null());
        // `for_external_key` flushes the initial RESET chunk so the back list exists and matches `submitted()`.
        let key = for_external_key(front_ptr);
        assert!(!key.is_null());
        assert_ne!(key, front_ptr);
        assert_eq!(submitted_as(front_ptr), key);
        assert_eq!(submitted(&[front_ptr], true), vec![key]);
    }

    #[test]
    fn recording_drop_frees_untranslated_upload_boxes_without_leak() {
        let sentinel = Arc::new(());
        let weak = Arc::downgrade(&sentinel);
        {
            let rec = Recording::new(0);
            let upload = Box::new(Upload {
                block: vec![1u8; 32],
                place: 0x1000,
                size: 32,
                _drop_guard: Some(sentinel),
            });
            let mut words = Vec::with_capacity(CHUNK_INIT_CAP);
            words.push(UPLOAD | (1u64 << 16));
            words.push(Box::into_raw(upload) as u64);
            rec.inner.lock().unwrap().chunks.push_back(words);
            // Drop `rec` without ever translating `chunks`.
        }
        assert!(weak.upgrade().is_none(), "untranslated Upload box must be freed on Recording::drop");
    }

    #[test]
    fn wait_does_not_return_while_scheduled_and_clears_owner_before_advancing_translated() {
        let rec = Arc::new(Recording::new(0));
        let mut words = Vec::with_capacity(CHUNK_INIT_CAP);
        words.push(Plain::GRAPHICS_CONSTANT as u64 | (3u64 << 16));
        words.extend_from_slice(&[0, 1, 0]);
        {
            let mut inner = held(&rec.inner);
            inner.chunks.push_back(words);
            inner.advance(&rec.handed);
            inner.scheduled = true;
        }
        let rec_worker = Arc::clone(&rec);
        let worker = std::thread::spawn(move || {
            assert!(rec_worker.run(true).is_none());
        });
        rec.wait(false);
        // Once `wait(false)` returns, `scheduled` MUST be false and `translated >= handed`.
        {
            let inner = held(&rec.inner);
            assert!(!inner.scheduled, "wait(false) returned while worker still owned recording");
            assert!(rec.translated.load(Acquire) >= rec.handed.load(Acquire));
        }
        worker.join().unwrap();
    }

    #[test]
    fn every_list_table_method_is_accounted_for_in_thin_table() {
        let base = super::list_table(false);
        let thin = table(false);
        for slot in 9..140 {
            if base[slot] != crate::object::missing_table::<LIST, 160>()[slot] {
                let intercepted = MINE.iter().any(|&(s, _)| s == slot);
                let allowed_passthrough = base[slot] == super::driver_hint as *const ();
                assert!(
                    intercepted || allowed_passthrough,
                    "slot {slot} implemented in list_table but missing from thin::MINE"
                );
                if intercepted {
                    let expected = MINE.iter().find(|&&(s, _)| s == slot).unwrap().1;
                    assert_eq!(thin[slot], expected, "slot {slot} mismatch in thin::table");
                }
            }
        }
    }

    #[test]
    fn thin_front_preserves_topo19_rect_draws_indirect_and_compute_dispatches_without_b5_elision() {
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        f.put([Plain::TOPOLOGY as u64, 19]); // TOPO(19) RECTANGLES
        f.put([Plain::DRAW as u64, 30, 2, 0, 0]);
        f.put([Plain::DRAW_INDEXED as u64, 12, 1, 0, 0, 0]);
        f.put([Plain::EXECUTE_INDIRECT as u64, 0x1111, 1, 0x2222, 64, 0, 0]);
        f.put([Plain::DISPATCH as u64, 4, 2, 1]);
        assert!(f.has_work, "TOPO(19) draws/indirect/dispatch must mark has_work");
        let decoded: Vec<(u64, Vec<u64>)> = commands(&f.words).map(|(op, a)| (op, a.to_vec())).collect();
        // [0] is RESET from begin()
        assert_eq!(decoded[1], (Plain::TOPOLOGY as u64, vec![19]));
        assert_eq!(decoded[2], (Plain::DRAW as u64, vec![30, 2, 0, 0]));
        assert_eq!(decoded[3], (Plain::DRAW_INDEXED as u64, vec![12, 1, 0, 0, 0]));
        assert_eq!(decoded[4], (Plain::EXECUTE_INDIRECT as u64, vec![0x1111, 1, 0x2222, 64, 0, 0]));
        assert_eq!(decoded[5], (Plain::DISPATCH as u64, vec![4, 2, 1]));
    }
}
