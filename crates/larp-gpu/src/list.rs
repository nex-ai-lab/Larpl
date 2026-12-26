//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod indirect_drops;
pub(crate) mod v2_bind;

use std::mem::offset_of;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOLVE_MODE_AVERAGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), whose fused `RecorderGate` also
    /// guards the draw state the title set.
    uploads: std::sync::Mutex<Vec<UploadSource>>,
    host: Option<Box<crate::host::HostList>>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    gate: Vec<ValueWait>,
    /// A submission took the host side since the title last reset the
    /// list; then whether what it took did work besides the title's
    /// pipeline syncs (`crate::host::HostList::untouched`).
    taken: std::sync::atomic::AtomicBool,
    worked: std::sync::atomic::AtomicBool,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    syncs: std::sync::atomic::AtomicU32,
    /// Queued zero-GS `TOPO(19)` indirect `DRAW` expansions for the currently
    /// open contiguous wave on `host`; sealed into a batched pre-pass `HostList`
    /// inserted in `earlier` strictly before `host` on hazard/close.
    rect_wave: crate::indirect::RectExpandWave,
    /// Whether a potential indirect-buffer producer or barrier/copy (including
    /// deferred CPU-side copies that do not mark GPU work) ran on `host` since
    /// the last reset or wave cut.
    rect_wave_dirty: bool,
    /// Deferred call stream front when `LARP_DEFER_LISTS` is active ([`thin`]).
    thin: std::sync::Mutex<thin::Front>,
}

impl Drop for List {
    fn drop(&mut self) {
        crate::dlssfg::discard_recording(std::ptr::from_ref(self).cast());
    }
}

/// A recorded upload keeps both its backing bytes and its exact readable
/// payload alive when the list moves to Detached or returns to the pool.
struct UploadSource {
    _block: Vec<u8>,
    base: usize,
}

impl UploadSource {
    fn new(block: Vec<u8>, base: usize, len: usize) -> Self {
        // SAFETY: both allocate_upload paths align inside this live Vec and
        // hand out exactly len bytes. The Vec is kept until after retirement.
        unsafe { crate::regions::note_live_read_source(base, len) };
        Self { _block: block, base }
    }
}

impl Drop for UploadSource {
    fn drop(&mut self) {
        crate::regions::forget_live_read_source(self.base);
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
struct Part {
    waits: Vec<ValueWait>,
    host: Box<crate::host::HostList>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

const OWNER_MODE_DEFAULT: u8 = 0;
const OWNER_MODE_LOG_HANDOFF: u8 = 1;
const OWNER_MODE_STRICT: u8 = 2;

/// Cached `LARP_LIST_OWNER_CELL` mode (`0` = uninit, `1` = default fast,
/// `2` = log-once handoff (`=1`), `3` = strict panic (`=strict`)).
static OWNER_MODE_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
fn recorder_owner_mode() -> u8 {
    let cached = OWNER_MODE_CACHE.load(std::sync::atomic::Ordering::Relaxed);
    if cached != 0 {
        return cached - 1;
    }
    init_recorder_owner_mode()
}

#[cold]
#[inline(never)]
fn init_recorder_owner_mode() -> u8 {
    let mode = match std::env::var("LARP_LIST_OWNER_CELL").as_deref() {
        Ok("strict") => OWNER_MODE_STRICT,
        Ok("1") => OWNER_MODE_LOG_HANDOFF,
        _ => OWNER_MODE_DEFAULT,
    };
    OWNER_MODE_CACHE.store(mode + 1, std::sync::atomic::Ordering::Relaxed);
    mode
}

/// Strictly monotonic non-zero 64-bit thread tag (never `0`, never reused,
/// safe even during thread teardown because `const { Cell::new(0) }` needs no
/// TLS destructor).
#[cfg(test)]
#[inline(always)]
pub(crate) fn current_thread_tag() -> u64 {
    current_thread_slot().tid
}

const RECORDER_REVOKING_BIT: usize = 1;

#[repr(align(64))]
pub(crate) struct RecorderThreadSlot {
    tid: u64,
    active_gate: std::sync::atomic::AtomicUsize,
}

const _: () = assert!(std::mem::align_of::<RecorderThreadSlot>() > RECORDER_REVOKING_BIT);

impl RecorderThreadSlot {
    #[inline(always)]
    fn addr(&self) -> usize {
        self as *const Self as usize
    }

    #[inline(always)]
    unsafe fn from_addr(addr: usize) -> &'static Self {
        unsafe { &*(addr as *const Self) }
    }

    #[inline(always)]
    fn leave(&self, gate_addr: usize) {
        debug_assert_eq!(self.active_gate.load(Ordering::Relaxed), gate_addr);
        self.active_gate.store(0, Ordering::Release);
    }
}

#[inline(always)]
fn current_thread_slot() -> &'static RecorderThreadSlot {
    thread_local! {
        static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let addr = SLOT.get();
    if addr != 0 {
        unsafe { RecorderThreadSlot::from_addr(addr) }
    } else {
        init_thread_slot(&SLOT)
    }
}

#[cold]
#[inline(never)]
fn init_thread_slot(
    cache: &'static std::thread::LocalKey<std::cell::Cell<usize>>,
) -> &'static RecorderThreadSlot {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let slot: &'static RecorderThreadSlot = Box::leak(Box::new(RecorderThreadSlot {
        tid: NEXT.fetch_add(1, Ordering::Relaxed),
        active_gate: std::sync::atomic::AtomicUsize::new(0),
    }));
    cache.set(slot.addr());
    slot
}

#[cfg(test)]
thread_local! {
    static PRE_BUSY_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn run_test_pre_busy_hook() {
    let hook = PRE_BUSY_HOOK.try_with(|hook| hook.borrow_mut().take()).ok().flatten();
    if let Some(hook) = hook {
        hook();
    }
}

const RECORDER_STATS_FLUSH_STRIDE: u32 = 4096;

static RECORDER_LEASE_OUTER_ACQUIRES: AtomicU64 = AtomicU64::new(0);
static RECORDER_LEASE_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static RECORDER_LEASE_SELF_UNBIASES: AtomicU64 = AtomicU64::new(0);
static RECORDER_LEASE_REVOKES: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
unsafe fn linux_sys_membarrier(cmd: i32) -> i64 {
    let ret: i64;
    // SAFETY: `SYS_membarrier` (324) with flags=0 is a process-wide memory barrier syscall.
    unsafe {
        std::arch::asm!(
            "syscall",
            in("rax") 324_i64,
            in("rdi") cmd as i64,
            in("rsi") 0_i64,
            lateout("rax") ret,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

/// Whether the host OS provides an asymmetric process-wide memory barrier
/// (`FlushProcessWriteBuffers` on Windows, `MEMBARRIER_CMD_PRIVATE_EXPEDITED` on Linux x86-64).
pub(crate) fn recorder_lease_fast_supported() -> bool {
    #[cfg(windows)]
    {
        true
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        static REGISTERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *REGISTERED.get_or_init(|| {
            const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: i32 = 16;
            unsafe { linux_sys_membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) == 0 }
        })
    }
    #[cfg(not(any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
    {
        false
    }
}

#[cold]
#[inline(never)]
fn asymmetric_process_barrier() {
    #[cfg(windows)]
    // SAFETY: Win32 `FlushProcessWriteBuffers` takes no parameters and issues a
    // process-wide memory barrier across all logical processors running threads of this process.
    unsafe {
        windows_sys::Win32::System::Threading::FlushProcessWriteBuffers();
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        const MEMBARRIER_CMD_PRIVATE_EXPEDITED: i32 = 8;
        const NEG_EINTR: i64 = -4;
        loop {
            match unsafe { linux_sys_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) } {
                0 => break,
                NEG_EINTR => {}
                _ => std::process::abort(),
            }
        }
    }
    #[cfg(not(any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
    {
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// Logs final telemetry for opt-in `LARP_RECORDER_LEASE_FAST=1`.
pub(crate) fn log_recorder_lease_stats() {
    let outer = RECORDER_LEASE_OUTER_ACQUIRES.load(Ordering::Relaxed);
    let hits = RECORDER_LEASE_FAST_HITS.load(Ordering::Relaxed);
    let self_unbiases = RECORDER_LEASE_SELF_UNBIASES.load(Ordering::Relaxed);
    let revokes = RECORDER_LEASE_REVOKES.load(Ordering::Relaxed);
    tracing::info!(
        "recorder_lease_fast: enabled={} outer_acquires={} fast_hits={} coalesced_calls={} self_unbiases={} revokes={}",
        crate::perf_flags::recorder_lease_fast(),
        outer,
        hits,
        hits,
        self_unbiases,
        revokes,
    );
}

/// Single-recorder synchronization and borrow gate for a command list's
/// fused host recording state and attached `draw::State`.
///
/// Protocol:
/// - Default (`fast_enabled == false`):
///   - `active_tid == 0`: unlocked; no thread holds any reference to the guarded
///     state or mutates any `Cell` field.
///   - `active_tid == T` (non-zero `current_thread_tag()`): thread `T` owns
///     exclusive access acquired with `Ordering::Acquire` until outermost exit
///     restores `active_tid` to `0` with `Ordering::Release`.
///   - Re-entrant calls on thread `T` observe `active_tid.load(Relaxed) == T`
///     by single-writer program order and skip all atomic RMWs and barriers.
pub(crate) struct RecorderGate {
    active_tid: std::sync::atomic::AtomicU64,
    biased_slot: std::sync::atomic::AtomicUsize,
    last_recorder: std::cell::Cell<u64>,
    outer_depth: std::cell::Cell<u32>,
    /// `0` = unborrowed, `> 0` = active shared borrows, `-1` = active mutable borrow.
    rec_borrow: std::cell::Cell<i32>,
    /// `true` while an exclusive `&mut draw::State` borrow is live.
    state_borrowed: std::cell::Cell<bool>,
    /// Set by `clear_owner_locked()` so the outermost lease drops bias on exit.
    unbias_pending: std::cell::Cell<bool>,
    /// Batched per-gate telemetry counters (flushed on unbias/drop/stride with zero hot atomics).
    local_outer_acquires: std::cell::Cell<u32>,
    local_fast_hits: std::cell::Cell<u32>,
    owner_mode: u8,
    fast_enabled: bool,
}

unsafe impl Sync for RecorderGate {}

impl Drop for RecorderGate {
    fn drop(&mut self) {
        if self.fast_enabled {
            self.flush_local_stats_locked();
        }
    }
}

impl RecorderGate {
    #[cfg(test)]
    #[inline]
    pub(crate) fn new() -> Self {
        Self::with_mode_and_fast(recorder_owner_mode(), crate::perf_flags::recorder_lease_fast())
    }

    #[cfg(test)]
    pub(crate) const fn with_mode(owner_mode: u8) -> Self {
        Self::with_mode_and_fast(owner_mode, false)
    }

    pub(crate) const fn with_mode_and_fast(owner_mode: u8, fast_enabled: bool) -> Self {
        Self {
            active_tid: std::sync::atomic::AtomicU64::new(0),
            biased_slot: std::sync::atomic::AtomicUsize::new(0),
            last_recorder: std::cell::Cell::new(0),
            outer_depth: std::cell::Cell::new(0),
            rec_borrow: std::cell::Cell::new(0),
            state_borrowed: std::cell::Cell::new(false),
            unbias_pending: std::cell::Cell::new(false),
            local_outer_acquires: std::cell::Cell::new(0),
            local_fast_hits: std::cell::Cell::new(0),
            owner_mode,
            fast_enabled,
        }
    }

    #[inline(always)]
    fn addr(&self) -> usize {
        self as *const Self as usize
    }

    #[inline(always)]
    fn claim_bias(&self, slot: &'static RecorderThreadSlot) -> bool {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        if self.biased_slot.load(Relaxed) != slot.addr() {
            return false;
        }
        #[cfg(test)]
        run_test_pre_busy_hook();
        slot.active_gate.store(self.addr(), Release);
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        if self.biased_slot.load(Relaxed) == slot.addr() {
            self.outer_depth.set(1);
            true
        } else {
            slot.leave(self.addr());
            false
        }
    }

    #[inline(always)]
    fn record_outer_acquire(&self, fast_hit: bool) {
        let o = self.local_outer_acquires.get().wrapping_add(1);
        self.local_outer_acquires.set(o);
        if fast_hit {
            let h = self.local_fast_hits.get().wrapping_add(1);
            self.local_fast_hits.set(h);
        }
        if o >= RECORDER_STATS_FLUSH_STRIDE {
            self.flush_local_stats_cold();
        }
    }

    #[inline(always)]
    fn flush_local_stats_locked(&self) {
        let o = self.local_outer_acquires.replace(0);
        let h = self.local_fast_hits.replace(0);
        if o != 0 {
            RECORDER_LEASE_OUTER_ACQUIRES.fetch_add(o as u64, Ordering::Relaxed);
        }
        if h != 0 {
            RECORDER_LEASE_FAST_HITS.fetch_add(h as u64, Ordering::Relaxed);
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_local_stats_cold(&self) {
        self.flush_local_stats_locked();
    }

    /// Outer COM-entry / batch acquisition: when `LARP_RECORDER_LEASE_FAST=1`,
    /// reuses the calling thread's asymmetric bias with zero atomic RMWs;
    /// otherwise tries an uncontended `0 -> tid` CAS directly on the hot path.
    #[inline(always)]
    pub(crate) fn enter_outer(&self, recording: bool) -> GateLease<'_> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let slot = current_thread_slot();
        let tid = slot.tid;
        let fast = if self.fast_enabled {
            let cur_gate = slot.active_gate.load(Relaxed);
            if cur_gate == self.addr() {
                self.outer_depth.set(self.outer_depth.get() + 1);
                self.record_outer_acquire(true);
                true
            } else if cur_gate == 0 && self.claim_bias(slot) {
                self.record_outer_acquire(true);
                true
            } else {
                self.enter_outer_slow_fast(slot)
            }
        } else {
            if self.active_tid.compare_exchange(0, tid, Acquire, Relaxed).is_ok() {
                self.outer_depth.set(1);
            } else {
                self.enter_outer_slow(tid);
            }
            false
        };
        let lease = GateLease {
            gate: self,
            slot,
            fast,
            recording,
            _not_send_sync: std::marker::PhantomData,
        };
        if recording && self.owner_mode != OWNER_MODE_DEFAULT && self.last_recorder.get() != tid {
            self.check_recorder_cold(tid);
        }
        lease
    }

    /// Inner helper acquisition: checks current-thread ownership first so calls
    /// nested inside an active outer scope perform zero atomic RMWs.
    #[inline(always)]
    pub(crate) fn enter_inner(&self, recording: bool) -> GateLease<'_> {
        use std::sync::atomic::Ordering::Relaxed;
        let slot = current_thread_slot();
        let tid = slot.tid;
        let fast = if self.fast_enabled {
            let cur_gate = slot.active_gate.load(Relaxed);
            if cur_gate == self.addr() {
                // Nested inside an active biased CS (even if a foreign thread set REVOKING_BIT).
                self.outer_depth.set(self.outer_depth.get() + 1);
                true
            } else if cur_gate == 0 && self.claim_bias(slot) {
                true
            } else if self.active_tid.load(Relaxed) == tid {
                self.outer_depth.set(self.outer_depth.get() + 1);
                false
            } else {
                self.enter_inner_slow_fast(slot)
            }
        } else {
            if self.active_tid.load(Relaxed) == tid {
                let depth = self.outer_depth.get();
                self.outer_depth.set(depth + 1);
            } else {
                self.enter_inner_slow(tid);
            }
            false
        };
        let lease = GateLease {
            gate: self,
            slot,
            fast,
            recording,
            _not_send_sync: std::marker::PhantomData,
        };
        if recording && self.owner_mode != OWNER_MODE_DEFAULT && self.last_recorder.get() != tid {
            self.check_recorder_cold(tid);
        }
        lease
    }

    fn try_enter_inner(&self, tries: usize) -> Option<GateLease<'_>> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let slot = current_thread_slot();
        let make_lease = |fast: bool| GateLease {
            gate: self,
            slot,
            fast,
            recording: false,
            _not_send_sync: std::marker::PhantomData,
        };
        if self.fast_enabled && slot.active_gate.load(Relaxed) == self.addr() {
            self.outer_depth.set(self.outer_depth.get() + 1);
            return Some(make_lease(true));
        }
        if self.active_tid.load(Relaxed) == slot.tid {
            self.outer_depth.set(self.outer_depth.get() + 1);
            return Some(make_lease(false));
        }
        for _ in 0..tries {
            if self.active_tid.compare_exchange(0, slot.tid, Acquire, Relaxed).is_ok() {
                if self.fast_enabled {
                    if let Some(owner_slot) = self.begin_revoke(slot) {
                        let mut revoked = false;
                        for _ in 0..tries {
                            if owner_slot.active_gate.load(Acquire) != self.addr() {
                                revoked = true;
                                break;
                            }
                            std::thread::yield_now();
                        }
                        if !revoked {
                            // Leave REVOKING_BIT set so the biased owner will fall back on next
                            // entry; release active_tid and report busy.
                            self.active_tid.store(0, Release);
                            return None;
                        }
                        self.finish_revoke();
                    }
                }
                self.outer_depth.set(1);
                return Some(make_lease(false));
            }
            std::thread::yield_now();
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn enter_outer_slow(&self, tid: u64) {
        if self.active_tid.load(std::sync::atomic::Ordering::Relaxed) == tid {
            let depth = self.outer_depth.get();
            self.outer_depth.set(depth + 1);
            return;
        }
        self.acquire_contended_cold(tid);
        self.outer_depth.set(1);
    }

    #[cold]
    #[inline(never)]
    fn enter_outer_slow_fast(&self, slot: &'static RecorderThreadSlot) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let tid = slot.tid;
        if slot.active_gate.load(Relaxed) == self.addr() {
            // Re-entry on biased owner while a foreign thread is revoking.
            self.outer_depth.set(self.outer_depth.get() + 1);
            self.record_outer_acquire(true);
            return true;
        }
        if self.active_tid.load(Relaxed) == tid {
            self.outer_depth.set(self.outer_depth.get() + 1);
            self.record_outer_acquire(false);
            return false;
        }
        if self.active_tid.compare_exchange(0, tid, Acquire, Relaxed).is_err() {
            self.acquire_contended_cold(tid);
        }
        self.revoke_if_biased(slot);
        self.outer_depth.set(1);
        self.record_outer_acquire(false);
        false
    }

    #[cold]
    #[inline(never)]
    fn enter_inner_slow(&self, tid: u64) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if self.active_tid.compare_exchange(0, tid, Acquire, Relaxed).is_err() {
            self.acquire_contended_cold(tid);
        }
        self.outer_depth.set(1);
    }

    #[cold]
    #[inline(never)]
    fn enter_inner_slow_fast(&self, slot: &'static RecorderThreadSlot) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let tid = slot.tid;
        if slot.active_gate.load(Relaxed) == self.addr() {
            self.outer_depth.set(self.outer_depth.get() + 1);
            return true;
        }
        if self.active_tid.load(Relaxed) == tid {
            self.outer_depth.set(self.outer_depth.get() + 1);
            return false;
        }
        if self.active_tid.compare_exchange(0, tid, Acquire, Relaxed).is_err() {
            self.acquire_contended_cold(tid);
        }
        self.revoke_if_biased(slot);
        self.outer_depth.set(1);
        false
    }

    #[inline(always)]
    fn revoke_if_biased(&self, slot: &'static RecorderThreadSlot) {
        if self.biased_slot.load(Ordering::Acquire) != 0 {
            self.revoke_biased_cold(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn revoke_biased_cold(&self, slot: &'static RecorderThreadSlot) {
        let Some(owner_slot) = self.begin_revoke(slot) else { return };
        let mut spins = 0u32;
        while owner_slot.active_gate.load(Ordering::Acquire) == self.addr() {
            if spins < 16 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        self.finish_revoke();
    }

    #[inline]
    fn begin_revoke(
        &self,
        slot: &'static RecorderThreadSlot,
    ) -> Option<&'static RecorderThreadSlot> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
        let owner_addr = self.biased_slot.load(Acquire) & !RECORDER_REVOKING_BIT;
        if owner_addr == 0 {
            return None;
        }
        if owner_addr == slot.addr() {
            debug_assert_ne!(slot.active_gate.load(Relaxed), self.addr());
            self.biased_slot.store(0, Release);
            return None;
        }
        self.biased_slot.store(owner_addr | RECORDER_REVOKING_BIT, SeqCst);
        asymmetric_process_barrier();
        Some(unsafe { RecorderThreadSlot::from_addr(owner_addr) })
    }

    #[inline]
    fn finish_revoke(&self) {
        self.biased_slot.store(0, Ordering::Release);
        RECORDER_LEASE_REVOKES.fetch_add(1, Ordering::Relaxed);
    }

    #[cold]
    #[inline(never)]
    fn self_unbias_cold(&self, slot: &'static RecorderThreadSlot) {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed};
        self.unbias_pending.set(false);
        self.flush_local_stats_locked();
        slot.leave(self.addr());
        if self.biased_slot.compare_exchange(slot.addr(), 0, AcqRel, Relaxed).is_ok() {
            RECORDER_LEASE_SELF_UNBIASES.fetch_add(1, Relaxed);
        }
    }

    #[cfg(test)]
    fn bias_for_test(&self) -> (u64, bool) {
        let biased = self.biased_slot.load(Ordering::Acquire);
        let owner_addr = biased & !RECORDER_REVOKING_BIT;
        if owner_addr == 0 {
            return (0, false);
        }
        let owner = unsafe { RecorderThreadSlot::from_addr(owner_addr) };
        (owner.tid, biased & RECORDER_REVOKING_BIT != 0)
    }

    #[cfg(test)]
    fn owner_busy_for_test(&self) -> bool {
        let owner_addr = self.biased_slot.load(Ordering::Acquire) & !RECORDER_REVOKING_BIT;
        current_thread_slot().active_gate.load(Ordering::Relaxed) == self.addr()
            || (owner_addr != 0
                && unsafe { RecorderThreadSlot::from_addr(owner_addr) }
                    .active_gate
                    .load(Ordering::Acquire)
                    == self.addr())
    }

    #[cold]
    #[inline(never)]
    fn acquire_contended_cold(&self, tid: u64) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let mut spins = 0u32;
        while self.active_tid.compare_exchange_weak(0, tid, Acquire, Relaxed).is_err() {
            if spins < 16 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn check_recorder_cold(&self, tid: u64) {
        let owner = self.last_recorder.get();
        if owner != 0 && owner != tid {
            assert!(
                self.owner_mode != OWNER_MODE_STRICT,
                "command list moved from recorder {owner} to {tid}"
            );
            static FIRST_HANDOFF: std::sync::Once = std::sync::Once::new();
            FIRST_HANDOFF.call_once(|| {
                tracing::info!(from = owner, to = tid, "command list recorder handoff");
            });
        }
        self.last_recorder.set(tid);
    }

    #[inline(always)]
    fn clear_owner_locked(&self) {
        self.last_recorder.set(0);
        if self.fast_enabled {
            self.unbias_pending.set(true);
        }
    }

    #[inline(always)]
    fn acquire_rec_mut(&self) {
        if self.rec_borrow.get() != 0 {
            panic_rec_double_borrow();
        }
        self.rec_borrow.set(-1);
    }

    #[inline(always)]
    fn release_rec_mut(&self) {
        self.rec_borrow.set(0);
    }

    #[inline(always)]
    fn acquire_rec_ref(&self) {
        let cur = self.rec_borrow.get();
        if cur < 0 || cur == i32::MAX {
            panic_rec_double_borrow();
        }
        self.rec_borrow.set(cur + 1);
    }

    #[inline(always)]
    fn release_rec_ref(&self) {
        self.rec_borrow.set(self.rec_borrow.get() - 1);
    }

    #[inline(always)]
    fn acquire_state_borrow(&self) {
        if self.state_borrowed.get() {
            panic_state_double_borrow();
        }
        self.state_borrowed.set(true);
    }

    #[inline(always)]
    fn release_state_borrow(&self) {
        self.state_borrowed.set(false);
    }
}

#[cold]
#[inline(never)]
fn panic_rec_double_borrow() -> ! {
    panic!("HostList fused recording state is already borrowed")
}

#[cold]
#[inline(never)]
fn panic_state_double_borrow() -> ! {
    panic!("HostList draw::State is already mutably borrowed")
}

/// Outer or nested exclusive lease on a [`RecorderGate`]. Publishes all
/// recorder-local mutations with a single `Release` store when `outer_depth`
/// drops back to `0`.
pub(crate) struct GateLease<'a> {
    gate: &'a RecorderGate,
    slot: &'static RecorderThreadSlot,
    fast: bool,
    recording: bool,
    /// Keeps leases and all guards built on them strictly `!Send + !Sync` so a
    /// lease can never be dropped on another thread and race on `RecorderGate`
    /// `Cell` fields or release another thread's `active_tid`.
    _not_send_sync: std::marker::PhantomData<*const ()>,
}

impl Drop for GateLease<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let next = self.gate.outer_depth.get() - 1;
        self.gate.outer_depth.set(next);
        if next == 0 {
            if self.fast {
                if !self.recording || self.gate.unbias_pending.get() {
                    self.gate.self_unbias_cold(self.slot);
                } else {
                    self.slot.leave(self.gate.addr());
                }
            } else {
                if self.gate.fast_enabled {
                    let unbias = self.gate.unbias_pending.replace(false);
                    if self.recording
                        && !unbias
                        && self.gate.biased_slot.load(std::sync::atomic::Ordering::Relaxed) == 0
                    {
                        self.gate
                            .biased_slot
                            .store(self.slot.addr(), std::sync::atomic::Ordering::Release);
                    }
                }
                self.gate.active_tid.store(0, std::sync::atomic::Ordering::Release);
            }
        }
    }
}

struct StateBorrowReset<'a>(&'a RecorderGate, std::marker::PhantomData<*const ()>);

impl Drop for StateBorrowReset<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.release_state_borrow();
    }
}

#[cold]
#[inline(never)]
fn init_missing_state<S>(slot: &mut Option<Box<S>>, default_state: fn() -> Box<S>) -> &mut S {
    slot.insert(default_state())
}

/// Fused per-list container holding recorder-mutated host state `R` and the
/// list's attached draw state `Option<Box<S>>` behind a single [`RecorderGate`].
///
/// Disjoint runtime borrow tracking (`rec_borrow` vs `state_borrowed`) allows
/// `&mut S` (held across a COM recording call) and short-lived `&R` / `&mut R`
/// borrows on `HostList` to coexist with zero inner atomics and zero aliasing UB.
pub(crate) struct FusedRecorder<R, S> {
    gate: RecorderGate,
    recording: std::cell::UnsafeCell<R>,
    main: std::cell::Cell<Option<crate::allocators::Lease>>,
    state: std::cell::UnsafeCell<Option<Box<S>>>,
}

// SAFETY: Every access to `recording` and `state` is serialized by `gate`
// (`Acquire`/`Release` on `active_tid`) with disjoint borrow flags.
unsafe impl<R: Send, S: Send> Send for FusedRecorder<R, S> {}
unsafe impl<R: Send, S: Send> Sync for FusedRecorder<R, S> {}

impl<R, S> FusedRecorder<R, S> {
    pub(crate) fn new(recording: R) -> Self {
        Self::with_mode_and_fast(
            recording,
            recorder_owner_mode(),
            crate::perf_flags::recorder_lease_fast(),
        )
    }

    #[cfg(test)]
    pub(crate) const fn with_mode(recording: R, owner_mode: u8) -> Self {
        Self::with_mode_and_fast(recording, owner_mode, false)
    }

    pub(crate) const fn with_mode_and_fast(
        recording: R,
        owner_mode: u8,
        fast_enabled: bool,
    ) -> Self {
        Self {
            gate: RecorderGate::with_mode_and_fast(owner_mode, fast_enabled),
            recording: std::cell::UnsafeCell::new(recording),
            main: std::cell::Cell::new(None),
            state: std::cell::UnsafeCell::new(None),
        }
    }

    #[inline(always)]
    pub(crate) fn recording_scope(&self) -> GateLease<'_> {
        self.gate.enter_outer(true)
    }

    #[inline(always)]
    pub(crate) fn lifecycle_scope(&self) -> GateLease<'_> {
        self.gate.enter_outer(false)
    }

    pub(crate) fn replace_main(&self, lease: Option<crate::allocators::Lease>) -> Option<crate::allocators::Lease> {
        let _scope = self.gate.enter_inner(false);
        self.main.replace(lease)
    }

    #[inline(always)]
    pub(crate) fn clear_owner(&self) {
        let _lease = self.gate.enter_inner(false);
        self.gate.clear_owner_locked();
    }

    #[inline(always)]
    pub(crate) fn rec_mut(&self, recording: bool) -> FusedRecMut<'_, R, S> {
        let lease = self.gate.enter_inner(recording);
        self.gate.acquire_rec_mut();
        FusedRecMut { fused: self, _lease: lease }
    }

    #[inline(always)]
    pub(crate) fn rec_ref(&self, recording: bool) -> FusedRecRef<'_, R, S> {
        let lease = self.gate.enter_inner(recording);
        self.gate.acquire_rec_ref();
        FusedRecRef { fused: self, _lease: lease }
    }

    pub(crate) fn try_rec_ref(&self, tries: usize) -> Option<FusedRecRef<'_, R, S>> {
        let lease = self.gate.try_enter_inner(tries)?;
        let borrowed = self.gate.rec_borrow.get();
        if borrowed < 0 || borrowed == i32::MAX {
            return None;
        }
        self.gate.acquire_rec_ref();
        Some(FusedRecRef { fused: self, _lease: lease })
    }

    #[inline(always)]
    pub(crate) fn with_state_recording<T>(
        &self,
        default_state: fn() -> Box<S>,
        f: impl FnOnce(&mut S) -> T,
    ) -> T {
        let _lease = self.gate.enter_outer(true);
        self.gate.acquire_state_borrow();
        let _release = StateBorrowReset(&self.gate, std::marker::PhantomData);
        // SAFETY: `_lease` holds exclusive gate ownership on this thread and
        // `acquire_state_borrow` guarantees no other reference to `self.state` exists.
        let slot = unsafe { &mut *self.state.get() };
        let state = match slot.as_deref_mut() {
            Some(state) => state,
            None => init_missing_state(slot, default_state),
        };
        f(state)
    }

    #[inline(always)]
    pub(crate) fn with_state_lifecycle<T>(&self, f: impl FnOnce(&mut Option<Box<S>>) -> T) -> T {
        let _lease = self.gate.enter_inner(false);
        self.gate.acquire_state_borrow();
        let _release = StateBorrowReset(&self.gate, std::marker::PhantomData);
        // SAFETY: `_lease` holds exclusive gate ownership on this thread and
        // `acquire_state_borrow` guarantees no other reference to `self.state` exists.
        let slot = unsafe { &mut *self.state.get() };
        f(slot)
    }

    #[cfg(test)]
    pub(crate) fn outer_depth_for_test(&self) -> u32 {
        self.gate.outer_depth.get()
    }

    #[cfg(test)]
    pub(crate) fn active_tid_for_test(&self) -> u64 {
        self.gate.active_tid.load(std::sync::atomic::Ordering::Relaxed)
    }
}

pub(crate) struct FusedRecMut<'a, R, S> {
    fused: &'a FusedRecorder<R, S>,
    _lease: GateLease<'a>,
}

impl<R, S> FusedRecMut<'_, R, S> {
    #[inline(always)]
    pub(crate) fn clear_owner(&mut self) {
        self.fused.gate.clear_owner_locked();
    }
}

impl<R, S> std::ops::Deref for FusedRecMut<'_, R, S> {
    type Target = R;

    #[inline(always)]
    fn deref(&self) -> &R {
        // SAFETY: exclusive gate lease + exclusive `rec_borrow == -1`.
        unsafe { &*self.fused.recording.get() }
    }
}

impl<R, S> std::ops::DerefMut for FusedRecMut<'_, R, S> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut R {
        // SAFETY: exclusive gate lease + exclusive `rec_borrow == -1`.
        unsafe { &mut *self.fused.recording.get() }
    }
}

impl<R, S> Drop for FusedRecMut<'_, R, S> {
    #[inline(always)]
    fn drop(&mut self) {
        self.fused.gate.release_rec_mut();
    }
}

pub(crate) struct FusedRecRef<'a, R, S> {
    fused: &'a FusedRecorder<R, S>,
    _lease: GateLease<'a>,
}

impl<R, S> std::ops::Deref for FusedRecRef<'_, R, S> {
    type Target = R;

    #[inline(always)]
    fn deref(&self) -> &R {
        // SAFETY: exclusive gate lease + shared `rec_borrow > 0`.
        unsafe { &*self.fused.recording.get() }
    }
}

impl<R, S> Drop for FusedRecRef<'_, R, S> {
    #[inline(always)]
    fn drop(&mut self) {
        self.fused.gate.release_rec_ref();
    }
}

/// Draw recording has one owner per Reset. Submit and detach can inspect
/// closed lists on other threads and must use the same exclusive guard.
#[cfg(test)]
pub(crate) struct RecorderCell<T> {
    gate: RecorderGate,
    value: std::cell::UnsafeCell<T>,
}

// SAFETY: only the holder of `gate` with `rec_borrow == -1` may access `value`.
#[cfg(test)]
unsafe impl<T: Send> Send for RecorderCell<T> {}
#[cfg(test)]
unsafe impl<T: Send> Sync for RecorderCell<T> {}

#[cfg(test)]
impl<T: Default> Default for RecorderCell<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

#[cfg(test)]
impl<T> RecorderCell<T> {
    pub(crate) fn new(value: T) -> Self {
        Self {
            gate: RecorderGate::new(),
            value: std::cell::UnsafeCell::new(value),
        }
    }

    #[cfg(test)]
    fn owned(value: T, strict: bool) -> Self {
        Self {
            gate: RecorderGate::with_mode(if strict {
                OWNER_MODE_STRICT
            } else {
                OWNER_MODE_LOG_HANDOFF
            }),
            value: std::cell::UnsafeCell::new(value),
        }
    }

    #[inline(always)]
    pub(crate) fn recording(&self) -> RecorderGuard<'_, T> {
        let lease = self.gate.enter_outer(true);
        self.gate.acquire_rec_mut();
        RecorderGuard { cell: self, _lease: lease }
    }

    #[inline(always)]
    pub(crate) fn lifecycle(&self) -> RecorderGuard<'_, T> {
        let lease = self.gate.enter_outer(false);
        self.gate.acquire_rec_mut();
        RecorderGuard { cell: self, _lease: lease }
    }
}

#[cfg(test)]
pub(crate) struct RecorderGuard<'a, T> {
    cell: &'a RecorderCell<T>,
    _lease: GateLease<'a>,
}

#[cfg(test)]
impl<T> RecorderGuard<'_, T> {
    #[inline(always)]
    pub(crate) fn clear_owner(&mut self) {
        self.cell.gate.clear_owner_locked();
    }
}

#[cfg(test)]
impl<T> std::ops::Deref for RecorderGuard<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: this guard owns the exclusive gate lease and `rec_borrow == -1`.
        unsafe { &*self.cell.value.get() }
    }
}

#[cfg(test)]
impl<T> std::ops::DerefMut for RecorderGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: this guard owns the exclusive gate lease and `rec_borrow == -1`.
        unsafe { &mut *self.cell.value.get() }
    }
}

#[cfg(test)]
impl<T> Drop for RecorderGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.cell.gate.release_rec_mut();
    }
}

#[cfg(test)]
#[test]
fn recorder_cell_checks_recorders_and_allows_explicit_handoff() {
    let cell = RecorderCell::owned(0u32, true);
    *cell.recording() = 7;
    std::thread::scope(|scope| {
        scope.spawn(|| assert_eq!(*cell.lifecycle(), 7)).join().unwrap();
        assert!(scope.spawn(|| drop(cell.recording())).join().is_err());
        cell.lifecycle().clear_owner();
        scope.spawn(|| *cell.recording() += 2).join().unwrap();
    });
    assert_eq!(*cell.lifecycle(), 9);
    let permissive = RecorderCell::owned(0u32, false);
    *permissive.recording() = 4;
    std::thread::scope(|scope| {
        scope.spawn(|| *permissive.recording() += 3).join().unwrap();
    });
    assert_eq!(*permissive.lifecycle(), 7);
}

#[cfg(test)]
#[test]
fn fused_recorder_allows_disjoint_state_and_recording_under_one_outer_guard() {
    let fused: FusedRecorder<Vec<u32>, u32> = FusedRecorder::with_mode(Vec::new(), OWNER_MODE_STRICT);
    fused.with_state_lifecycle(|slot| *slot = Some(Box::new(10)));
    assert_eq!(fused.active_tid_for_test(), 0);
    let my_tid = current_thread_tag();
    fused.with_state_recording(|| Box::new(0), |state| {
        assert_eq!(fused.active_tid_for_test(), my_tid);
        assert_eq!(fused.outer_depth_for_test(), 1);
        *state += 5;
        {
            let mut rec = fused.rec_mut(true);
            assert_eq!(fused.active_tid_for_test(), my_tid);
            assert_eq!(fused.outer_depth_for_test(), 2);
            rec.push(*state);
        }
        assert_eq!(fused.outer_depth_for_test(), 1);
        {
            let r1 = fused.rec_ref(false);
            let r2 = fused.rec_ref(false);
            assert_eq!(fused.outer_depth_for_test(), 3);
            assert_eq!(&*r1, &[15]);
            assert_eq!(&*r2, &[15]);
        }
        assert_eq!(fused.outer_depth_for_test(), 1);
    });
    assert_eq!(fused.active_tid_for_test(), 0);
    assert_eq!(fused.outer_depth_for_test(), 0);
}

#[cfg(test)]
#[test]
fn fused_recorder_detects_double_borrow_without_deadlock_and_unwinds_cleanly() {
    let fused: FusedRecorder<u32, u32> = FusedRecorder::with_mode(1, OWNER_MODE_DEFAULT);
    fused.with_state_lifecycle(|slot| *slot = Some(Box::new(2)));

    // Nested mutable borrow of recording state panics instead of deadlocking/aliasing.
    let double_rec = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _a = fused.rec_mut(true);
        let _b = fused.rec_mut(true);
    }));
    assert!(double_rec.is_err());
    assert_eq!(fused.active_tid_for_test(), 0);
    assert_eq!(fused.outer_depth_for_test(), 0);

    // Shared + mutable borrow conflict on recording state panics and unwinds.
    let ref_then_mut = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _r = fused.rec_ref(false);
        let _m = fused.rec_mut(false);
    }));
    assert!(ref_then_mut.is_err());
    assert_eq!(fused.active_tid_for_test(), 0);

    // Nested borrow of draw::State panics and unwinds cleanly.
    let double_state = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fused.with_state_recording(|| Box::new(0), |_s| {
            fused.with_state_recording(|| Box::new(0), |_| {});
        });
    }));
    assert!(double_state.is_err());
    assert_eq!(fused.active_tid_for_test(), 0);
    assert_eq!(fused.outer_depth_for_test(), 0);

    // Gate remains completely usable after all three panics.
    *fused.rec_mut(false) += 41;
    assert_eq!(*fused.rec_ref(false), 42);
}

#[cfg(test)]
#[test]
fn fused_recorder_guards_are_not_send_or_sync() {
    trait NotSend<A> {
        fn check() {}
    }
    impl<T: ?Sized> NotSend<()> for T {}
    impl<T: ?Sized + Send> NotSend<u8> for T {}

    trait NotSync<A> {
        fn check() {}
    }
    impl<T: ?Sized> NotSync<()> for T {}
    impl<T: ?Sized + Sync> NotSync<u8> for T {}

    // Any type below implementing Send or Sync becomes ambiguous and fails to compile.
    <GateLease<'static> as NotSend<_>>::check();
    <GateLease<'static> as NotSync<_>>::check();
    <StateBorrowReset<'static> as NotSend<_>>::check();
    <StateBorrowReset<'static> as NotSync<_>>::check();
    <FusedRecMut<'static, u32, u32> as NotSend<_>>::check();
    <FusedRecMut<'static, u32, u32> as NotSync<_>>::check();
    <FusedRecRef<'static, u32, u32> as NotSend<_>>::check();
    <FusedRecRef<'static, u32, u32> as NotSync<_>>::check();
    <RecorderGuard<'static, u32> as NotSend<_>>::check();
    <RecorderGuard<'static, u32> as NotSync<_>>::check();
}

#[cfg(test)]
#[test]
fn fused_recorder_close_submit_reset_handoff_and_multithread_exclusion() {
    let fused: FusedRecorder<u64, u64> = FusedRecorder::with_mode(0, OWNER_MODE_STRICT);
    fused.with_state_lifecycle(|slot| *slot = Some(Box::new(0)));

    // Recorder thread records under one outer guard, then publishes on lifecycle close.
    fused.with_state_recording(|| Box::new(0), |s| {
        *s = 100;
        *fused.rec_mut(true) += 7;
    });
    {
        let _close = fused.lifecycle_scope();
        assert_eq!(*fused.rec_ref(false), 7);
    }

    // Foreign submit thread reads published state via lifecycle, rejects recording without reset,
    // then reset clears owner and hands off cleanly to a new recording thread.
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(*fused.rec_ref(false), 7);
                fused.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(100)));
            })
            .join()
            .unwrap();
        assert!(
            scope
                .spawn(|| {
                    fused.with_state_recording(|| Box::new(0), |_| {});
                })
                .join()
                .is_err()
        );
        {
            let mut rec = fused.rec_mut(false);
            *rec = 0;
            rec.clear_owner();
        }
        scope
            .spawn(|| {
                fused.with_state_recording(|| Box::new(0), |s| {
                    *s = 200;
                    *fused.rec_mut(true) = 99;
                });
            })
            .join()
            .unwrap();
    });
    assert_eq!(*fused.rec_ref(false), 99);

    // Multi-threaded mutual exclusion stress test.
    let shared: FusedRecorder<u64, u64> = FusedRecorder::with_mode(0, OWNER_MODE_DEFAULT);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..2_000 {
                    let _outer = shared.recording_scope();
                    *shared.rec_mut(true) += 1;
                }
            });
        }
    });
    assert_eq!(*shared.rec_ref(false), 8_000);
    assert_eq!(shared.active_tid_for_test(), 0);
}

#[cfg(test)]
fn lease_fast_test_serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_single_thread_and_voluntary_handoff_zero_revokes() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    let revokes_before = RECORDER_LEASE_REVOKES.load(Ordering::Relaxed);
    let hits_before = RECORDER_LEASE_FAST_HITS.load(Ordering::Relaxed);
    let unbiases_before = RECORDER_LEASE_SELF_UNBIASES.load(Ordering::Relaxed);

    let fused: FusedRecorder<u64, u64> =
        FusedRecorder::with_mode_and_fast(0, OWNER_MODE_STRICT, true);
    let tid1 = current_thread_tag();
    for i in 0..512u64 {
        fused.with_state_recording(|| Box::new(0), |s| {
            *s += 1;
            *fused.rec_mut(true) += 1;
            if i == 0 {
                assert_eq!(fused.active_tid_for_test(), tid1);
            } else {
                // Subsequent recording calls run on the biased fast path with zero CAS.
                assert_eq!(fused.active_tid_for_test(), 0);
                assert_eq!(fused.gate.bias_for_test(), (tid1, false));
                assert!(fused.gate.owner_busy_for_test());
            }
            assert_eq!(fused.outer_depth_for_test(), 1);
        });
    }
    assert!(!fused.gate.owner_busy_for_test());
    assert_eq!(fused.gate.bias_for_test(), (tid1, false));

    // Simulated close(): outermost lifecycle scope on the recording thread voluntarily self-unbiases.
    {
        let _close = fused.lifecycle_scope();
        fused.with_state_recording(|| Box::new(0), |s| assert_eq!(*s, 512));
        assert_eq!(*fused.rec_ref(false), 512);
    }
    assert_eq!(fused.gate.bias_for_test(), (0, false));
    assert!(!fused.gate.owner_busy_for_test());
    assert!(RECORDER_LEASE_SELF_UNBIASES.load(Ordering::Relaxed) > unbiases_before);
    assert!(RECORDER_LEASE_FAST_HITS.load(Ordering::Relaxed) >= hits_before + 511);

    // Foreign submit thread reads published state via lifecycle with zero forced revokes.
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert_eq!(*fused.rec_ref(false), 512);
                fused.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(512)));
            })
            .join()
            .unwrap();
    });
    assert_eq!(
        RECORDER_LEASE_REVOKES.load(Ordering::Relaxed),
        revokes_before,
        "voluntary close() self-unbias must avoid cross-thread revocations"
    );

    // Reset + clear_owner hands off cleanly to a new recording thread, which claims bias.
    fused.clear_owner();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let tid2 = current_thread_tag();
                for _ in 0..64 {
                    fused.with_state_recording(|| Box::new(0), |s| *s += 2);
                }
                assert_eq!(fused.gate.bias_for_test(), (tid2, false));
                let _close = fused.lifecycle_scope();
            })
            .join()
            .unwrap();
    });
    assert_eq!(fused.gate.bias_for_test(), (0, false));
    fused.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(640)));
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_concurrent_contention_and_close_reset_race_free() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    let shared: FusedRecorder<(u64, u64), u64> =
        FusedRecorder::with_mode_and_fast((0, 0), OWNER_MODE_DEFAULT, true);
    shared.with_state_lifecycle(|slot| *slot = Some(Box::new(0)));

    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        // 3 recording threads hammering with_state_recording + nested rec_mut/rec_ref.
        for _ in 0..3 {
            scope.spawn(|| {
                for i in 0..1_500u64 {
                    shared.with_state_recording(|| Box::new(0), |s| {
                        let before = *s;
                        let mut rec = shared.rec_mut(true);
                        assert_eq!(rec.0, before);
                        assert_eq!(rec.1, before);
                        let next = before + 1;
                        rec.0 = next;
                        if i % 7 == 0 {
                            std::thread::yield_now();
                        }
                        rec.1 = next;
                        *s = next;
                    });
                    if i % 31 == 0 {
                        let _close = shared.lifecycle_scope();
                        shared.clear_owner();
                    }
                }
            });
        }
        // 1 lifecycle thread racing close/reset/lifecycle checks concurrently.
        scope.spawn(|| {
            for _ in 0..600 {
                {
                    let _lc = shared.lifecycle_scope();
                    let rec = shared.rec_ref(false);
                    assert_eq!(rec.0, rec.1, "torn write observed under lifecycle_scope");
                    let v = rec.0;
                    drop(rec);
                    shared.with_state_lifecycle(|slot| {
                        assert_eq!(slot.as_deref().copied(), Some(v));
                    });
                }
                std::thread::yield_now();
            }
            done.store(true, Ordering::Release);
        });
        // 1 watchdog thread polling try_rec_ref concurrently.
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                if let Some(rec) = shared.try_rec_ref(8) {
                    assert_eq!(rec.0, rec.1, "torn write observed under try_rec_ref");
                }
                std::thread::yield_now();
            }
        });
    });

    assert_eq!(shared.active_tid_for_test(), 0);
    assert!(!shared.gate.owner_busy_for_test());
    assert_eq!(*shared.rec_ref(false), (4_500, 4_500));
    shared.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(4_500)));
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_reentrant_during_revocation_no_deadlock() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    let fused: FusedRecorder<u64, u64> =
        FusedRecorder::with_mode_and_fast(0, OWNER_MODE_DEFAULT, true);
    // Warm bias on this thread.
    fused.with_state_recording(|| Box::new(0), |s| *s = 1);
    let my_tid = current_thread_tag();
    assert_eq!(fused.gate.bias_for_test(), (my_tid, false));

    let entered = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let revoker = scope.spawn(|| {
            entered.wait();
            // Force revocation while the biased thread is actively inside its CS.
            let _lc = fused.lifecycle_scope();
            assert_eq!(*fused.rec_ref(false), 42);
            fused.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(42)));
        });

        fused.with_state_recording(|| Box::new(0), |s| {
            entered.wait();
            // Wait until the foreign revoker has set RECORDER_REVOKING_BIT.
            while !fused.gate.bias_for_test().1 {
                std::thread::yield_now();
            }
            // Re-enter via BOTH outer (`recording_scope`) and inner (`rec_mut`/`rec_ref`) while
            // REVOKING_BIT is set — must not deadlock on `active_tid` held by `revoker`.
            let _nested_outer = fused.recording_scope();
            assert_eq!(fused.outer_depth_for_test(), 2);
            *fused.rec_mut(true) = 42;
            assert_eq!(*fused.rec_ref(true), 42);
            *s = 42;
        });

        revoker.join().unwrap();
    });

    assert_eq!(fused.active_tid_for_test(), 0);
    assert!(!fused.gate.owner_busy_for_test());
    assert_eq!(fused.gate.bias_for_test(), (0, false));
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_panic_unwind_leaves_gate_clean() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    let fused: FusedRecorder<u64, u64> =
        FusedRecorder::with_mode_and_fast(1, OWNER_MODE_DEFAULT, true);
    fused.with_state_recording(|| Box::new(0), |s| *s = 10);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fused.with_state_recording(|| Box::new(0), |s| {
            *s = 11;
            panic!("simulated recording panic");
        });
    }));
    assert!(res.is_err());
    assert!(!fused.gate.owner_busy_for_test());
    assert_eq!(fused.outer_depth_for_test(), 0);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                fused.with_state_lifecycle(|slot| assert_eq!(slot.as_deref().copied(), Some(11)));
            })
            .join()
            .unwrap();
    });
}

#[cfg(test)]
#[derive(Default)]
struct CriticalSectionProbe {
    inside: std::sync::atomic::AtomicUsize,
    max_inside: std::sync::atomic::AtomicUsize,
    entries: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl CriticalSectionProbe {
    fn enter(&self) {
        let inside = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inside.fetch_max(inside, Ordering::SeqCst);
        self.entries.fetch_add(1, Ordering::SeqCst);
    }

    fn leave(&self) {
        self.inside.fetch_sub(1, Ordering::SeqCst);
    }

    fn entries(&self) -> usize {
        self.entries.load(Ordering::SeqCst)
    }

    fn max_inside(&self) -> usize {
        self.max_inside.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
const LEASE_TEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

#[cfg(test)]
fn wait_until_revoking(gate: &RecorderGate, owner_tid: u64) {
    let deadline = std::time::Instant::now() + LEASE_TEST_TIMEOUT;
    while gate.bias_for_test() != (owner_tid, true) {
        assert!(std::time::Instant::now() < deadline, "no revocation of the live fast lease");
        std::thread::yield_now();
    }
}

#[cfg(test)]
type EnterGate = for<'a> fn(&'a RecorderGate, bool) -> GateLease<'a>;

#[cfg(test)]
fn assert_preempted_entry_waits_for_new_owner(enter: EnterGate) {
    let gate = RecorderGate::with_mode_and_fast(OWNER_MODE_DEFAULT, true);
    let probe = CriticalSectionProbe::default();
    let (paused_tx, paused_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let (gate, probe) = (&gate, &probe);
        let preempted = scope.spawn(move || {
            drop(gate.enter_outer(true));
            assert_eq!(gate.bias_for_test(), (current_thread_tag(), false));
            PRE_BUSY_HOOK.set(Some(Box::new(move || {
                paused_tx.send(()).unwrap();
                resume_rx.recv_timeout(LEASE_TEST_TIMEOUT).unwrap();
            })));
            let lease = enter(gate, true);
            probe.enter();
            assert!(!lease.fast);
            probe.leave();
        });

        paused_rx.recv_timeout(LEASE_TEST_TIMEOUT).unwrap();
        let owner_tid = current_thread_tag();
        drop(gate.enter_outer(true));
        assert_eq!(gate.bias_for_test(), (owner_tid, false));
        let lease = enter(gate, true);
        assert!(lease.fast);
        probe.enter();
        resume_tx.send(()).unwrap();

        wait_until_revoking(gate, owner_tid);
        assert!(gate.owner_busy_for_test(), "rolled-back entry cleared the live owner's busy state");
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(probe.entries(), 1);
        assert_eq!(gate.bias_for_test(), (owner_tid, true));
        probe.leave();
        drop(lease);
        preempted.join().unwrap();
    });
    assert_eq!(probe.entries(), 2);
    assert_eq!(probe.max_inside(), 1);
    assert_eq!(gate.active_tid.load(Ordering::Relaxed), 0);
    assert_eq!(gate.outer_depth.get(), 0);
    assert!(!gate.owner_busy_for_test());
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_preempted_tentative_entry_cannot_clear_new_owner_busy() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    assert_preempted_entry_waits_for_new_owner(RecorderGate::enter_outer);
    assert_preempted_entry_waits_for_new_owner(RecorderGate::enter_inner);
}

#[cfg(test)]
#[test]
fn recorder_lease_fast_nested_two_gates_on_same_thread() {
    let _serial = lease_fast_test_serial();
    if !recorder_lease_fast_supported() {
        return;
    }
    let gate1 = RecorderGate::with_mode_and_fast(OWNER_MODE_DEFAULT, true);
    let gate2 = RecorderGate::with_mode_and_fast(OWNER_MODE_DEFAULT, true);
    let probe = CriticalSectionProbe::default();
    let tid = current_thread_tag();
    drop(gate1.enter_outer(true));
    drop(gate2.enter_outer(true));
    assert_eq!(gate1.bias_for_test(), (tid, false));
    assert_eq!(gate2.bias_for_test(), (tid, false));

    std::thread::scope(|scope| {
        let (gate1, gate2, probe) = (&gate1, &gate2, &probe);
        let outer1 = gate1.enter_outer(true);
        assert!(outer1.fast);
        probe.enter();
        let contender = scope.spawn(move || {
            let lease = gate1.enter_outer(true);
            probe.enter();
            assert!(!lease.fast);
            probe.leave();
        });
        wait_until_revoking(gate1, tid);

        {
            let outer2 = gate2.enter_outer(true);
            assert!(!outer2.fast);
            assert_eq!(gate2.active_tid.load(Ordering::Relaxed), tid);
            let inner2 = gate2.enter_inner(true);
            assert!(!inner2.fast);
            assert_eq!(gate2.outer_depth.get(), 2);
            assert!(scope.spawn(move || gate2.try_enter_inner(8).is_none()).join().unwrap());
            let inner1 = gate1.enter_inner(true);
            assert!(inner1.fast);
            assert_eq!(gate1.outer_depth.get(), 2);
        }
        assert_eq!(gate2.active_tid.load(Ordering::Relaxed), 0);
        assert_eq!(gate2.outer_depth.get(), 0);
        assert_eq!(gate2.bias_for_test(), (tid, false));

        assert_eq!(current_thread_slot().active_gate.load(Ordering::Relaxed), gate1.addr());
        assert_eq!(gate1.outer_depth.get(), 1);
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(probe.entries(), 1);
        assert_eq!(gate1.bias_for_test(), (tid, true));
        probe.leave();
        drop(outer1);
        contender.join().unwrap();
    });
    assert_eq!(probe.entries(), 2);
    assert_eq!(probe.max_inside(), 1);
    assert_eq!(gate1.active_tid.load(Ordering::Relaxed), 0);
    assert_eq!(gate1.outer_depth.get(), 0);
    assert!(!gate1.owner_busy_for_test());

    let fast2 = gate2.enter_outer(true);
    assert!(fast2.fast);
    assert_eq!(gate2.active_tid.load(Ordering::Relaxed), 0);
    assert_eq!(current_thread_slot().active_gate.load(Ordering::Relaxed), gate2.addr());
}

/// Direct fast path for `thin` translator replay on a known non-thin back `List`.
#[inline]
fn with_back_state(back: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    // SAFETY: `back` is a translator-owned back `List`, never a thin front.
    let Some(list) = (unsafe { (*back.cast::<List>()).host.as_deref() }) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    list.with_draw_state_recording(|state| f(list, state));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Releases `HostList` recorder-thread ownership on explicit handoff between
/// deferred list translator slices.
#[inline]
fn clear_back_owner(back: This) {
    if back.is_null() {
        return;
    }
    // SAFETY: `back` is a translator-owned back `List`.
    let list = unsafe { &*back.cast::<List>() };
    if let Some(host) = list.host.as_deref() {
        host.clear_recorder_owner();
    }
    list.rect_wave.clear_prepass_owner();
}

/// Moves an upload block allocated on a thin front into the back list and
/// registers its address range on the back list's draw state.
#[inline]
fn push_back_upload(back: This, block: Vec<u8>, place: u64, size: u64) {
    // SAFETY: `back` is a translator-owned back `List`.
    let list = unsafe { &*back.cast::<List>() };
    let source = UploadSource::new(block, place as usize, size as usize);
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(source);
    with_back_state(back, |_, s| s.upload_block(place, size));
}

/// Returns an abandoned or completed thin back list's host resources before
/// pooling the shell in `BACKS`.
fn release_back(this: This) {
    // SAFETY: last owner of a closed thin recording's back list.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.rect_wave.clear();
    list.rect_wave_dirty = false;
    let earlier = std::mem::take(&mut list.earlier);
    let gate = std::mem::take(&mut list.gate);
    let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
    let taken = list.taken.swap(false, std::sync::atomic::Ordering::Relaxed);
    list.worked.store(false, std::sync::atomic::Ordering::Relaxed);
    list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
    let host = list.host.take();
    if !taken && let Some(ref h) = host {
        h.draw_state_tables_done();
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(h.as_ref()) as usize);
    }
    drop((gate, uploads, earlier, host));
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, under one outer `RecorderGate` guard.
#[inline]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let was_front = thin::is_front(this);
    let resolved = if was_front { thin::for_external(this) } else { this };
    if resolved.is_null() {
        return;
    }
    // SAFETY: `resolved` is a non-thin `List` (either original or back list).
    let Some(list) = (unsafe { (*resolved.cast::<List>()).host.as_deref() }) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    list.with_draw_state_recording(|state| f(list, state));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
    if was_front {
        list.clear_recorder_owner();
    }
}

// Same root setters as the list methods, with one recorder lease for a
// complete flush. No callback into the title is permitted inside with_state.
pub(crate) unsafe fn direct(
    this: This,
    compute: bool,
    tables: &[(u32, u64, Option<u64>)],
    runs: &[(u32, usize, usize); 3],
) {
    with_state(this, |_, state| {
        for &(slot, handle, layout) in tables {
            state.set_table_noted(compute, slot, handle, layout);
        }
        // SAFETY: apply_roots supplies a live context through this call.
        unsafe { state.set_root_runs(compute, runs) };
    });
}

pub(crate) fn root_view_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
    state::root_size(compute, uav, slot, address)
}

pub(crate) unsafe fn native_flush(this: This, words: &[usize; crate::draw::NATIVE_FLUSH_WORDS]) -> u8 {
    let mut answer = 0;
    with_state(this, |_, state| answer = unsafe { state.native_flush(words) });
    answer
}

#[inline]
fn with_state_and_rect_wave(
    this: This,
    use_wave: bool,
    f: impl FnOnce(
        &crate::host::HostList,
        &mut crate::draw::State,
        Option<&mut crate::indirect::RectExpandWave>,
    ),
) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists while recording on its owner thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(host) = list.host.as_deref() else {
        return;
    };
    let wave = use_wave.then_some(&mut list.rect_wave);
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    host.with_draw_state_recording(|state| f(host, state, wave));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Seals any open contiguous zero-GS `TOPO(19)` indirect rect wave on `this`
/// into its pre-acquired pre-pass `HostList` (one batched compute dispatch +
/// one UAV->INDIRECT barrier) inserted into `list.earlier` strictly before
/// `list.host`. Also discards any armed-but-unused pre-pass list if a draw
/// dropped before enqueueing. No-op (two cheap checks) when idle.
#[inline]
fn seal_rect_wave(this: This) -> Option<crate::indirect::RectBatchStats> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists while recording on its owner thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if list.rect_wave.is_empty() {
        if list.rect_wave.has_prepass() {
            list.rect_wave.discard_prepass();
        }
        return None;
    }
    seal_rect_wave_slow(list)
}

#[cold]
#[inline(never)]
fn seal_rect_wave_slow(list: &mut List) -> Option<crate::indirect::RectBatchStats> {
    let (prepass, jobs) = list.rect_wave.take_sealed();
    if jobs.is_empty() {
        if let Some(unused) = prepass {
            unused.close();
            unused.release();
        }
        return None;
    }
    // Production waves pre-acquire `prepass` in `prepare_rect_wave_if_needed`
    // before opening; `or_else(fresh_list)` covers direct unit-test harnesses.
    let Some(prepass) = prepass.or_else(fresh_list) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                jobs = jobs.len(),
                "zero-gs rect batch: could not acquire prepass host list (said once)"
            );
        });
        return None;
    };
    crate::cardzones::own(&prepass, crate::cardzones::START);
    for job in &jobs {
        job.refresh_on(&prepass);
    }
    let stats = crate::indirect::record_rect_expand_batch(&prepass, &jobs);
    if stats.is_none() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                jobs = jobs.len(),
                "zero-gs rect batch: prepass recording failed (said once)"
            );
        });
    }
    prepass.close();
    let waits = std::mem::take(&mut list.gate);
    list.earlier.push(Part { waits, host: prepass });
    list.rect_wave.recycle_jobs(jobs);
    stats
}

/// Marks a potential producer, copy, or synchronization hazard on `this`:
/// seals any active zero-GS rect wave (so its pre-pass stays strictly before
/// the current host list) and marks `host` dirty so any later zero-GS rect wave
/// cuts `host` first and reads post-hazard indirect arguments.
///
/// Graphics draws (`draw`, `draw_indexed`, `dispatch_mesh`, non-rect indirect
/// draws) are intentionally not hooked: in D3D12.X any shader UAV write to an
/// indirect buffer must be ordered by a title barrier or sync before an
/// indirect fetch reads it, and every barrier/sync entry is hooked here.
#[inline]
fn note_rect_wave_hazard(this: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists while recording on its owner thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.rect_wave.is_empty() {
        seal_rect_wave_slow(list);
    } else if list.rect_wave.has_prepass() {
        list.rect_wave.discard_prepass();
    }
    list.rect_wave_dirty = true;
}

/// Cuts the current host list into `list.earlier` with all pending barriers
/// flushed and draw-state heap passes settled so a subsequent batched zero-GS
/// rect pre-pass runs strictly after all earlier producers/barriers and before
/// the new consumer host list.
#[cold]
#[inline(never)]
fn cut_for_rect_wave(list: &mut List) -> bool {
    let Some(current) = list.host.as_deref() else {
        return false;
    };
    let Some(fresh) = fresh_list() else {
        return false;
    };
    crate::barriers::flush(current);
    crate::descriptor::host::clear_list_memo(std::ptr::from_ref(current) as usize);
    let open = crate::query::hand_over(current);
    current.with_draw_state_recording(|s| s.settle_before_close(current));
    current.close();
    if let Some(done) = list.host.replace(fresh) {
        if let Some(carried) = done.take_draw_state()
            && let Some(host) = list.host.as_deref()
        {
            host.attach_draw_state(carried);
        }
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    if let Some(host) = list.host.as_deref() {
        host.with_draw_state_recording(|state| {
            state.replay(host);
            crate::query::take_over(host, open);
        });
    }
    list.rect_wave_dirty = false;
    true
}

/// Fail-closed gate for opening or continuing a batched zero-GS rect wave:
/// requires the batch PSO to be compiled (`pso_available`) and pre-acquires
/// the wave's pre-pass `HostList` (`acquire_prepass`) BEFORE any draw records
/// an `ExecuteIndirect` against deferred scratch. If either is unavailable,
/// returns `false` so the caller falls back cleanly to inline `expand_rect_mesh`/`expand_rect_draw`.
fn prepare_rect_wave_with_probes(
    list: &mut List,
    pso_available: impl FnOnce() -> bool,
    acquire_prepass: impl FnOnce() -> Option<Box<crate::host::HostList>>,
) -> bool {
    let Some(current) = list.host.as_deref() else {
        return false;
    };
    let has_barriers = current.has_pending_barriers.load(std::sync::atomic::Ordering::Relaxed)
        || current.has_deferred_gfx.load(std::sync::atomic::Ordering::Relaxed);
    if list.rect_wave.is_empty() {
        if !pso_available() {
            list.rect_wave.discard_prepass();
            return false;
        }
        if !list.rect_wave.has_prepass() {
            let Some(prepass) = acquire_prepass() else {
                return false;
            };
            list.rect_wave.arm_prepass(prepass);
        }
        let needs_cut = list.rect_wave_dirty || !current.untouched() || has_barriers;
        if needs_cut && !cut_for_rect_wave(list) {
            list.rect_wave.discard_prepass();
            return false;
        }
        true
    } else if has_barriers {
        // Seal Wave 1 with its already-acquired pre-pass, then fail-closed
        // check PSO + pre-pass availability before opening Wave 2.
        seal_rect_wave_slow(list);
        if !pso_available() {
            return false;
        }
        let Some(prepass) = acquire_prepass() else {
            return false;
        };
        list.rect_wave.arm_prepass(prepass);
        if !cut_for_rect_wave(list) {
            list.rect_wave.discard_prepass();
            return false;
        }
        true
    } else {
        true
    }
}

/// Ensures `this` is positioned at the start of a clean consumer host list
/// with a pre-acquired pre-pass whenever an incoming indirect `DRAW` will use
/// zero-GS `TOPO(19)` rect expansion (`MeshShader` or `ExpandTriangles`).
/// Returns `true` if `execute_indirect` should enqueue into `list.rect_wave`,
/// or `false` for `LARP_ZERO_GS_RECT=off` / non-rect draws / fail-closed fallback.
fn prepare_rect_wave_if_needed(this: This, kind: u32) -> bool {
    if this.is_null()
        || kind != 0
        || crate::pipeline::host::zero_gs_rect_policy() == crate::pipeline::host::ZeroGsRectPolicy::Off
    {
        return false;
    }
    // SAFETY: the title passes one of our lists while recording on its owner thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if list.kind != 0 {
        return false;
    }
    let Some(current) = list.host.as_deref() else {
        return false;
    };
    let will_expand = current.with_draw_state_recording(|state| state.will_indirect_rect_expand(kind));
    if !will_expand || crate::host::host().is_none() {
        return false;
    }
    prepare_rect_wave_with_probes(list, crate::indirect::rect_batch_available, fresh_list)
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if !waits_in(list)
            && let Some(host) = list.host.as_deref()
        {
            host.draw_state_tables_done();
        }
    }
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    use windows::core::Interface;
    let this = thin::for_external(this);
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    (list.earlier.iter().map(|p| p.host.as_ref()).chain(list.host.as_deref()))
        .map(|h| h.raw_list().as_raw() as usize)
        .collect()
}

/// The host list behind a title list, if there is a host GPU.
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let this = thin::for_external(this);
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_deref() }
}

/// All the host lists a closed title list was recorded into, in order: its
/// earlier parts (cut at its value writes and waits), then its current
/// one. For a submission that runs them at once, which takes only lists
/// without waits.
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a crate::host::HostList> {
    let this = thin::for_external(this);
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    list.earlier.iter().map(|p| p.host.as_ref()).chain(list.host.as_deref()).collect()
}

/// Runs `f` on the host list and draw state of the title's list `this`, if it is one of
/// ours (its function table is ours) and has a host list: for work of the layer's that a
/// hooked call of the title records in the middle of the list (`crate::rt`).
pub(crate) fn with_recording<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    let was_front = thin::is_front(this);
    let this = if was_front { thin::for_external(this) } else { this };
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast() {
        return None;
    }
    // SAFETY: one of our lists, by its table.
    let list = unsafe { &*this.cast::<List>() };
    let host = list.host.as_deref()?;
    let result = host.with_draw_state_recording(|state| f(host, state));
    if was_front {
        host.clear_recorder_owner();
    }
    Some(result)
}

/// Identifies the build producer before allocating a continuation.
pub(crate) fn t4_eligible(this: This) -> bool {
    t4_eligible_for(this, true)
}

/// Identifies a DIRECT RTAS build producer before allocating a continuation.
/// When `require_p78` is `false` (`LARP_ASYNC_BLAS=1` pure dynamic BLAS offload),
/// the P78 shader whitelist is bypassed while keeping every structural list safety check.
pub(crate) fn t4_eligible_for(this: This, require_p78: bool) -> bool {
    use crate::t4::{Reject, rejected};
    let this = thin::for_external(this);
    let Some((p78, split)) = with_recording(this, |host, _| {
        (host.t4_p78(), host.queries().open() || host.t4_has_split_barrier())
    }) else {
        return false;
    };
    if require_p78 && !p78 {
        rejected(Reject::Unidentified);
        return false;
    }
    // SAFETY: with_recording checked the function table and this list is recording.
    let list = unsafe { &*this.cast::<List>() };
    if list.kind != 0 {
        rejected(Reject::NotDirect);
        return false;
    }
    if !list.gate.is_empty() {
        rejected(Reject::GateWait);
        return false;
    }
    if split {
        rejected(Reject::QueryOrSplit);
        return false;
    }
    true
}

pub(crate) fn t4_tail() -> Option<Box<crate::host::HostList>> {
    fresh_list().or_else(|| {
        crate::t4::rejected(crate::t4::Reject::Allocation);
        None
    })
}

/// Keeps independently recorded work before the first conservative barrier
/// in its own DIRECT part so the scheduler can prove what may run beside T4.
fn t4_split_before_barrier(this: This) {
    if !crate::t4::enabled() || !host_list(this).is_some_and(|host| host.t4_split_candidate()) {
        return;
    }
    if let Some(next) = t4_tail() {
        replace_t4_part(this, next);
    }
}

/// Closes the DIRECT producer with its packet, then replays the title
/// state on the DIRECT continuation. No guest query spans the split.
pub(crate) fn finish_t4_build(this: This, continuation: Box<crate::host::HostList>) {
    let was_front = thin::is_front(this);
    let this = if was_front { thin::for_external(this) } else { this };
    if this.is_null() {
        return;
    }
    continuation.t4_continuation();
    replace_t4_part(this, continuation);
    if was_front {
        clear_back_owner(this);
    }
}

fn replace_t4_part(this: This, continuation: Box<crate::host::HostList>) {
    seal_rect_wave(this);
    // SAFETY: this list is still recording on its owner thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.rect_wave_dirty = false;
    if let Some(producer) = list.host.as_deref() {
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(producer) as usize);
    }
    let producer = list.host.replace(continuation).expect("T4 DIRECT producer");
    producer.with_draw_state_recording(|s| s.settle_before_close(&producer));
    producer.close();
    if let Some(carried) = producer.take_draw_state()
        && let Some(host) = list.host.as_deref()
    {
        host.attach_draw_state(carried);
    }
    let waits = std::mem::take(&mut list.gate);
    list.earlier.push(Part { waits, host: producer });
    if let Some(host) = list.host.as_deref() {
        host.with_draw_state_recording(|state| state.replay(host));
    }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
pub(crate) struct Detached {
    host: Box<crate::host::HostList>,
    _uploads: Vec<UploadSource>,
    /// The recording's draw state; none with an earlier part of a list cut
    /// at waits (the state goes with the list's last part).
    _state: Option<Box<crate::draw::State>>,
}

impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Wraps a layer-owned closed host list (e.g. `crate::heapahead`) as a `Detached`.
    pub(crate) fn own(host: Box<crate::host::HostList>) -> Detached {
        Detached {
            host,
            _uploads: Vec::new(),
            _state: None,
        }
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
struct Idle(Box<crate::host::HostList>, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
unsafe impl Send for Idle {}

/// Host lists that have run, given back (`crate::host::HostList::release`:
/// closed, holding no allocator): the host side of a list a queue held, or
/// of a part of a list cut at a wait, is taken from the title's list at its
/// submission, and the title's list needs another. Each was made new and
/// thrown away after its run: a hundred a frame in gameplay, each two
/// command allocators and two lists, and for four in ten a budget and an
/// argument buffer (one run: "104 host lists made 21.2 ms" a frame, and the
/// graphics kernel's time to free them).
struct IdlePool {
    lists: Vec<Idle>,
    bytes: u64,
}

impl IdlePool {
    const fn new() -> Self {
        Self { lists: Vec::new(), bytes: 0 }
    }

    fn push(&mut self, item: Idle) {
        self.bytes += item.1;
        self.lists.push(item);
    }

    fn pop(&mut self) -> Option<Idle> {
        let item = self.lists.pop()?;
        self.bytes -= item.1;
        Some(item)
    }
}

fn idle_slot(alloc_kind: usize) -> usize {
    if alloc_kind == crate::allocators::COMPUTE { 1 } else { 0 }
}

static IDLE: std::sync::Mutex<[IdlePool; 2]> = std::sync::Mutex::new([IdlePool::new(), IdlePool::new()]);

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps no scratch chunks over a reset). The count is
/// above what a frame's flights hold at once, not a budget: a list dropped
/// here is made again at the next need, with its prelude's list and its
/// budget and argument buffers, and on Microsoft's runtime each
/// of those is an allocation of the graphics kernel's own, mapped into the
/// card's address space and unmapped again (one run, native Windows, at
/// 128: 45 host lists made a frame, 250 allocations a second, the card
/// running packets 8% of the time; under vkd3d-proton they are pieces of
/// larger allocations and 7 lists a frame were made).
const IDLE_MOST: (usize, u64) = (1024, 256 << 20);

/// Draw states of lists that have run, cleared (`State::clear`), for the
/// title's lists whose state goes with their submission ([`detach`]): a
/// state taken new there grew its vectors and maps again in every
/// recording. At most [`IDLE_MOST`]'s count of them.
// `Box<State>` (~2.8 KB) is the unit moved across `List`, `Detached`, and `SPARE_STATES` without copying.
#[allow(clippy::vec_box)]
static SPARE_STATES: std::sync::Mutex<Vec<Box<crate::draw::State>>> = std::sync::Mutex::new(Vec::new());

/// A cleared draw state ([`SPARE_STATES`]), or a new one.
fn spare_state() -> Box<crate::draw::State> {
    SPARE_STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

/// A host list of `alloc_kind` that has run and was given back ([`IDLE`]).
fn idle_list_for(alloc_kind: usize) -> Option<Box<crate::host::HostList>> {
    let mut pools = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let Idle(list, _bytes) = pools[idle_slot(alloc_kind)].pop()?;
    debug_assert_eq!(list.alloc_kind(), alloc_kind);
    Some(list)
}

fn return_idle(host: Box<crate::host::HostList>, bytes: u64) {
    let slot = idle_slot(host.alloc_kind());
    let mut pools = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let total_len = pools[0].lists.len() + pools[1].lists.len();
    let total_bytes = pools[0].bytes + pools[1].bytes;
    if total_len < IDLE_MOST.0 && total_bytes + bytes <= IDLE_MOST.1 {
        pools[slot].push(Idle(host, bytes));
    } else {
        drop(pools);
        drop(host);
    }
}

/// A host list of `alloc_kind` open for recording on one of this thread's allocators.
fn fresh_list_for(alloc_kind: usize) -> Option<Box<crate::host::HostList>> {
    match idle_list_for(alloc_kind) {
        Some(list) => {
            list.open();
            Some(list)
        }
        None => crate::host::host().and_then(|h| h.new_list_for(alloc_kind).ok().map(Box::new)),
    }
}

fn continuation_list_for(alloc_kind: usize) -> Option<Box<crate::host::HostList>> {
    let list = spare_list_for(alloc_kind)?;
    list.begin_title();
    Some(list)
}

/// A DIRECT host list open for recording on one of this thread's allocators.
fn fresh_list() -> Option<Box<crate::host::HostList>> {
    fresh_list_for(crate::allocators::DIRECT)
}

/// A closed host list of `alloc_kind` on no allocator.
pub(crate) fn spare_list_for(alloc_kind: usize) -> Option<Box<crate::host::HostList>> {
    idle_list_for(alloc_kind)
        .or_else(|| crate::host::host().and_then(|h| h.new_closed_list_for(alloc_kind).ok().map(Box::new)))
}

/// A closed DIRECT host list on no allocator.
#[allow(dead_code)]
pub(crate) fn spare_list() -> Option<Box<crate::host::HostList>> {
    spare_list_for(crate::allocators::DIRECT)
}

thread_local! {
    static RECYCLE_SCRATCH: std::cell::Cell<(
        Vec<Box<crate::draw::State>>,
        Vec<(Box<crate::host::HostList>, u64)>,
    )> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are given back
/// (their allocators with them) and kept for [`fresh_list`] and
/// [`spare_list`].
#[inline(never)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if crate::perf_flags::opt_list_reuse() {
        let (mut states, mut to_idle) = RECYCLE_SCRATCH.try_with(|s| s.take()).unwrap_or_default();
        states.clear();
        to_idle.clear();
        let idle_len = { let p = IDLE.lock().unwrap_or_else(|e| e.into_inner()); p[0].lists.len() + p[1].lists.len() };
        let mut projected = idle_len;
        for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
            if let Some(mut state) = _state {
                state.clear();
                states.push(state);
            }
            drop(_uploads);
            if !ran.contains(&i) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
                continue;
            }
            if projected >= IDLE_MOST.0 {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                continue;
            }
            host.release();
            let bytes = host.scratch_kept();
            to_idle.push((host, bytes));
            projected += 1;
        }
        if !states.is_empty() {
            let mut drain = states.drain(..);
            {
                let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
                while spare.len() < IDLE_MOST.0 {
                    let Some(state) = drain.next() else {
                        break;
                    };
                    spare.push(state);
                }
            }
            drop(drain);
        }
        if !to_idle.is_empty() {
            #[allow(clippy::vec_box)]
            let mut overflow: Vec<Box<crate::host::HostList>> = Vec::new();
            {
                let mut pools = IDLE.lock().unwrap_or_else(|e| e.into_inner());
                for (host, bytes) in to_idle.drain(..) {
                    let total_len = pools[0].lists.len() + pools[1].lists.len();
                    let total_bytes = pools[0].bytes + pools[1].bytes;
                    if total_len < IDLE_MOST.0 && total_bytes + bytes <= IDLE_MOST.1 {
                        let slot = idle_slot(host.alloc_kind());
                        pools[slot].push(Idle(host, bytes));
                    } else {
                        overflow.push(host);
                        #[cfg(feature = "diagnostics")]
                        crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                    }
                }
            }
            drop(overflow);
        }
        crate::host::Reuse::reuse(&mut states);
        crate::host::Reuse::reuse(&mut to_idle);
        if states.capacity() > 0 || to_idle.capacity() > 0 {
            let _ = RECYCLE_SCRATCH.try_with(|s| s.set((states, to_idle)));
        }
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named
        // (the state cleared as dropping it did, and kept for another).
        if let Some(mut state) = _state {
            state.clear();
            let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
            if spare.len() < IDLE_MOST.0 {
                spare.push(state);
            }
        }
        drop(_uploads);
        if !ran.contains(&i) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
            continue;
        }
        if { let p = IDLE.lock().unwrap_or_else(|e| e.into_inner()); p[0].lists.len() + p[1].lists.len() } >= IDLE_MOST.0 {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes; and its allocators' leases.
        host.release();
        let bytes = host.scratch_kept();
        let mut pools = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let total_len = pools[0].lists.len() + pools[1].lists.len();
        let total_bytes = pools[0].bytes + pools[1].bytes;
        if total_len < IDLE_MOST.0 && total_bytes + bytes <= IDLE_MOST.1 {
            let slot = idle_slot(host.alloc_kind());
            pools[slot].push(Idle(host, bytes));
        } else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
        }
    }
}

/// A wait for a memory value recorded into list `this`: the list is cut
/// there (`crate::queue`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
///
/// The host list after a wait begins with no barrier: what another queue
/// wrote before the value, ordered on the console by the signal and the
/// wait alone, ran in an earlier `ExecuteCommandLists` call, whose
/// completion orders it (`crate::barriers`, the module header).
///
/// A bottom-of-pipe value write that a queue may wait for ends its host
/// list too ([`end_at_write`]), so that a waiter goes behind what was
/// recorded before the write and nothing after it.
fn cut(this: This, wait: ValueWait) {
    waited_at(&wait);
    if this.is_null() {
        return;
    }
    seal_rect_wave(this);
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_deref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = continuation_list_for(current.alloc_kind()) else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("command lists: no host list for the part after a wait; the wait moves to the part's start (said once)"));
        list.gate.push(wait);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.with_draw_state_recording(|s| s.settle_before_close(current));
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(parts = list.earlier.len() + 2, "command lists: a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        if let Some(carried) = done.take_draw_state()
            && let Some(host) = list.host.as_deref()
        {
            host.attach_draw_state(carried);
        }
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
        list.rect_wave_dirty = false;
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_deref() {
        host.with_draw_state_recording(|state| {
            state.replay(host);
            crate::query::take_over(host, open);
        });
    }
}

/// The memory value waits have named, as the 8-byte words they read: a
/// bottom-of-pipe value write into one of them ends its host list
/// ([`end_at_write`]). The title waits for values in slots it keeps for
/// the purpose and writes them every frame (its cross-queue fences), so a
/// slot is named by the first frame's waits; a write into a slot no wait
/// has named yet counts when its flight has run, later than its place,
/// never earlier.
static HAS_WAITED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WAITED: std::sync::RwLock<Option<crate::host::FastSet<u64>>> = std::sync::RwLock::new(None);

/// Notes the memory `wait` reads ([`WAITED`]).
fn waited_at(wait: &ValueWait) {
    let (address, bytes) = wait.place();
    if address == 0 {
        return;
    }
    let mut waited = WAITED.write().unwrap_or_else(|e| e.into_inner());
    let words = waited.get_or_insert_with(Default::default);
    for word in (address as u64 & !7..address as u64 + bytes as u64).step_by(8) {
        words.insert(word);
    }
    HAS_WAITED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether a value wait has named any of the `bytes` at `address`
/// ([`WAITED`]).
fn waited(address: u64, bytes: usize) -> bool {
    if !HAS_WAITED.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let waited = WAITED.read().unwrap_or_else(|e| e.into_inner());
    let Some(words) = waited.as_ref() else {
        return false;
    };
    (address & !7..address + bytes as u64).step_by(8).any(|word| words.contains(&word))
}

/// A bottom-of-pipe value write into memory a value wait has named
/// ([`WAITED`]), recorded into list `this`: on the console it is made when
/// the work recorded before it in the queue has run, and a queue waiting
/// for it goes on from there, while the work recorded after it runs on.
/// So the host list so far takes the write as its last thing, is closed
/// and kept as a part of its own ([`Part`], with no wait before the part
/// after it), and the title's calls record into a new host list from here
/// on, which takes what the title set so far, as at a wait ([`cut`]). The
/// submission sends the lists in groups, a fence signal behind each list
/// that ends at such a write (`crate::host::Host::submit`), and a queue
/// waiting for the value goes behind that signal.
///
/// With nothing recorded since a part that ended at a write, and no wait
/// between, the write joins that part: nothing lies between the two
/// places. Without a new host list the write stays in the host list it was
/// recorded in and counts when that one has run (said once, counted).
fn end_at_write(this: This, address: u64, what: Written, bytes: usize) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write};
    seal_rect_wave(this);
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_deref() else {
        return;
    };
    if list.gate.is_empty()
        && current.untouched()
        && let Some(last) = list.earlier.last()
        && last.host.ends_at_write()
    {
        defer_write_on(&last.host, address, what, bytes);
        write(WRITE_JOINED);
        return;
    }
    defer_write_on(current, address, what, bytes);
    let Some(fresh) = continuation_list_for(current.alloc_kind()) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list has run \
                 (said once)"
            )
        });
        write(WRITE_NO_LIST);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.with_draw_state_recording(|s| s.settle_before_close(current));
    current.end_at_write();
    current.close();
    static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            address = format_args!("{address:#x}"),
            "command lists: a host list ends at a bottom-of-pipe write a queue may wait for"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        if let Some(carried) = done.take_draw_state()
            && let Some(host) = list.host.as_deref()
        {
            host.attach_draw_state(carried);
        }
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
        list.rect_wave_dirty = false;
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_deref() {
        host.with_draw_state_recording(|state| {
            state.replay(host);
            crate::query::take_over(host, open);
        });
    }
    write(WRITE_ENDED);
}

/// Whether title list `list` recorded a wait for a memory value: then a
/// submission gives it to its queue part by part ([`detach_parts`]).
fn waits_in(list: &List) -> bool {
    !list.gate.is_empty() || list.earlier.iter().any(|p| !p.waits.is_empty())
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    waits_in(unsafe { &*this.cast::<List>() })
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// leaving each list hostless until reset or repeat, as [`detach`] does.
/// What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has no wait and its host lists are in the entry being filled;
/// otherwise the second naming is dropped (logged once).
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its host lists are (entry, places), or none
    // for a list with a wait.
    let mut seen: Vec<(This, Option<(usize, Vec<usize>)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some((_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, places)) if entry + 1 == parts.len() => parts[*entry].2.extend_from_slice(places),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            "command lists: a list named twice by a submission that waits for memory values runs once \
                             (said once)"
                        )
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = take_host(list) else {
            continue;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        host.detached();
        for part in &earlier {
            part.host.detached();
        }
        let state = host.take_draw_state();
        let single = gate.is_empty() && earlier.iter().all(|part| part.waits.is_empty());
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: None,
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut places = Vec::new();
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            places.push(place);
        }
        seen.push((this, single.then(|| (parts.len() - 1, places))));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

fn take_host(list: &mut List) -> Option<Box<crate::host::HostList>> {
    if list.taken.load(std::sync::atomic::Ordering::Relaxed) {
        spare_list_for(crate::queues::allocator_kind_for_title(list.kind))
    } else {
        list.host.take()
    }
}

/// A submission takes `host`, the first host list of title list `list`:
/// it is told what the title's list holds that the host lists do not show
/// ([`crate::host::Repeat`]). A list submitted again with no reset since
/// (the title's setup lists, recorded once) has a host side given back by
/// then, holding nothing (it is not run): what its first submission ran is
/// not run again, but its pipeline syncs are ([`crate::host::Host`]'s
/// submission).
fn taking(list: &List, host: &crate::host::HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let again = list.taken.swap(true, Relaxed);
    if !again {
        list.worked.store(!host.untouched(), Relaxed);
    }
    host.mark(crate::host::Repeat {
        syncs: list.syncs.load(Relaxed) > 0,
        again,
        worked: again && list.worked.load(Relaxed),
    });
}

/// Takes the host sides of submitted lists without waits for memory values
/// (each once, however often the submission names it): what was taken,
/// and which of them run in what order. A list cut at its bottom-of-pipe
/// writes ([`end_at_write`]) gives its parts in order, its upload memory and
/// draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<Detached> = Vec::with_capacity(lists.len());
    // Distinct lists taken so far, with their contiguous `start..end` slice in `taken`.
    let mut seen_inline: [(This, usize, usize); 16] = [(std::ptr::null(), 0, 0); 16];
    let mut seen_len = 0usize;
    let mut seen_spilled: Vec<(This, usize, usize)> = Vec::new();
    let mut order = Vec::with_capacity(lists.len());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        let seen_slice = if !seen_spilled.is_empty() {
            seen_spilled.as_slice()
        } else {
            &seen_inline[..seen_len]
        };
        if let Some(&(_, start, end)) = seen_slice.iter().find(|(t, _, _)| *t == this) {
            order.extend(start..end);
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = take_host(list) else {
            continue;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        host.detached();
        for part in &earlier {
            part.host.detached();
        }
        let state = host.take_draw_state();
        let first_place = taken.len();
        for part in earlier {
            taken.push(Detached {
                host: part.host,
                _uploads: Vec::new(),
                _state: None,
            });
        }
        taken.push(Detached {
            host,
            _uploads: uploads,
            _state: state,
        });
        let end_place = taken.len();
        order.extend(first_place..end_place);
        if !seen_spilled.is_empty() {
            seen_spilled.push((this, first_place, end_place));
        } else if seen_len < seen_inline.len() {
            seen_inline[seen_len] = (this, first_place, end_place);
            seen_len += 1;
        } else {
            seen_spilled.reserve(lists.len());
            seen_spilled.extend_from_slice(&seen_inline);
            seen_spilled.push((this, first_place, end_place));
        }
    }
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Made {
    Title,
    Front,
    Back,
}

fn back_list_boxed(kind: u32) -> Box<List> {
    boxed(kind, std::ptr::null(), Made::Back)
}

fn boxed(kind: u32, pipeline: This, made: Made) -> Box<List> {
    let host = match made {
        Made::Title => crate::host::host().and_then(|h| match h.new_closed_list_for(crate::queues::allocator_kind_for_title(kind)) {
            Ok(list) => {
                list.begin_title();
                let mut state = Box::new(crate::draw::State::default());
                state.set_pipeline(pipeline);
                state.set_sun_seed(crate::rr_sun::recording_seed());
                list.attach_draw_state(state);
                Some(Box::new(list))
            }
            Err(e) => {
                tracing::warn!(error = %e, "command lists: no host command list");
                None
            }
        }),
        Made::Front | Made::Back => None,
    };
    if made == Made::Front {
        thin::activate_fronts();
    }
    Box::new(List {
        object: match (crate::device::newer(), made == Made::Front) {
            (false, false) => Object::new(&LIST_FUNCTIONS),
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, true) => Object::new(&THIN_FUNCTIONS),
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host,
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        rect_wave: crate::indirect::RectExpandWave::default(),
        rect_wave_dirty: false,
        thin: Default::default(),
    })
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    if thin::on() {
        let mut list = boxed(kind, pipeline, Made::Front);
        list.thin.get_mut().unwrap_or_else(|e| e.into_inner()).begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, Made::Title), iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _zone = larp_tracy::zone!("list: close");
    seal_rect_wave(this);
    if let Some(host) = host_list(this) {
        let _scope = host.lifecycle_scope();
        host.with_draw_state_recording(|s| s.settle_before_close(host));
        host.flush_draw_state_counts();
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    larp_tracy::title_thread_name("title: records lists");
    let _zone = larp_tracy::zone!("list: reset");
    crate::dlssfg::discard_recording(this);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    // SAFETY: the title passes one of our lists, and neither records
    // into it nor submits it during its reset.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.earlier.clear();
    list.gate.clear();
    list.rect_wave.clear();
    list.rect_wave_dirty = false;
    list.taken.store(false, std::sync::atomic::Ordering::Relaxed);
    list.worked.store(false, std::sync::atomic::Ordering::Relaxed);
    list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
    let want_kind = crate::queues::allocator_kind_for_title(list.kind);
    if list.host.as_deref().is_some_and(|h| h.alloc_kind() != want_kind) {
        if let Some(old) = list.host.take() {
            if !old.released() {
                old.close();
                old.release();
            }
            let bytes = old.scratch_kept();
            return_idle(old, bytes);
        }
    }
    if list.host.is_none() {
        list.host = spare_list_for(want_kind);
    }
    if let Some(host) = list.host.as_deref() {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        host.begin_title();
        host.reset_draw_state(pipeline, spare_state);
        #[cfg(feature = "diagnostics")]
        crate::copystat::recorded(started);
    }
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::Interface;
    // A title texture's host texture is named by enhanced barriers alone
    // (`crate::barriers`): a legacy barrier that names one names no
    // resource on the host, which is every resource. A texture of the
    // layer's own (an object at a loaded handle) is named as it is, and
    // retained on `list` so the COM object stays alive until the command
    // list completes on the GPU.
    let host = |r: This| -> Option<Option<ID3D12Resource>> {
        let (copy, _) = crate::resource::host_side(r)?;
        Some(copy.rest().is_some().then(|| copy.texture.clone()))
    };
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            if crate::resource::host_side(b.first).is_some() {
                let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
                crate::barriers::title_transition(list, b.first as usize, subresource, before, b.last as u32);
            }
            None
        }
        1 => {
            list.note_open_picks();
            let first = if b.first.is_null() { None } else { host(b.first)? };
            let second = if b.second == 0 { None } else { host(b.second as This)? };
            let first_ptr = first.as_ref().map_or(std::ptr::null(), |h| h.as_raw().cast_const().cast());
            let second_ptr = second.as_ref().map_or(0, |h| h.as_raw() as u64);
            if let Some(ref h) = first {
                list.keep(h);
            }
            if let Some(ref h) = second {
                list.keep(h);
            }
            Some(Barrier {
                first: first_ptr,
                second: second_ptr,
                ..*b
            })
        }
        2 => {
            let kept = if b.first.is_null() {
                None
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write, one of the layer's own.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => Some(twin.clone()),
                    None => host(b.first)?,
                }
            };
            let first_ptr = kept.as_ref().map_or(std::ptr::null(), |h| h.as_raw().cast_const().cast());
            if let Some(ref h) = kept {
                list.keep(h);
            }
            Some(Barrier {
                first: first_ptr,
                ..*b
            })
        }
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = larp_tracy::zone_fine!("list: barrier");
    if count > 0 && !barriers.is_null() {
        note_rect_wave_hazard(this);
        t4_split_before_barrier(this);
    }
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        let _scope = list.recording_scope();
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut inline = [UAV_BARRIER; 8];
        let mut inline_len = 0usize;
        let mut spilled: Vec<Barrier> = Vec::new();
        let mut push_host = |b: Barrier| {
            if !spilled.is_empty() {
                spilled.push(b);
            } else if inline_len < inline.len() {
                inline[inline_len] = b;
                inline_len += 1;
            } else {
                spilled.reserve(barriers.len().saturating_add(1));
                spilled.extend_from_slice(&inline);
                spilled.push(b);
            }
        };
        for b in barriers {
            if let Some(hb) = host_barrier(list, b) {
                push_host(hb);
            }
        }
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            push_host(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        let host_slice: &[Barrier] = if !spilled.is_empty() {
            spilled.as_slice()
        } else {
            &inline[..inline_len]
        };
        if !host_slice.is_empty() {
            if crate::t4::enabled() {
                list.t4_join_before_barrier();
            }
            crate::barriers::flush(list);
            #[cfg(feature = "diagnostics")]
            crate::barriers::other_barrier(list);
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host_slice.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host_slice.len(),
                )
            };
            list.mark_work();
            list.bump_indirect_epoch();
            // SAFETY: an open list and live resources.
            unsafe { list.list().ResourceBarrier(host) };
        }
    }
    0
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.uses(resource, &copy, state);
    }
}

pub(crate) fn uses_depth(list: &crate::host::HostList, resource: This, state: u32, writes_stencil: bool) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.uses_depth(resource, &copy, state, writes_stencil);
    }
}

pub(crate) fn bump_content_epoch(list: &crate::host::HostList, resource: This) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.bump_content_epoch(&copy);
    }
}

const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A GPU copy of the title's, `len` bytes from title address `src` to
/// `dst`, of which a side is memory the GPU owns
/// (`crate::regions::owned`), or whose source lies in a buffer object of
/// `crate::bufobj`'s class: recorded where the list stands, on the card,
/// from the source's host copy into the destination's. A side the GPU does
/// not own is handled as a shader's read or write of its copy: the source
/// brought up to date from title memory before the lists, the destination
/// declared written and put back into title memory after the submission. A
/// buffer object's copy holds the object's bytes as they were at the
/// recording (its first use uploads them; `tex_cmd_copy`'s staging buffer
/// is released right after the copy is recorded). False otherwise: the copy
/// is done in title memory at submission, as before.
fn on_card(at: u64, len: u64) -> bool {
    crate::regions::owned(at as usize, len as usize)
}

fn card_only(at: u64, len: u64) -> bool {
    crate::regions::owned(at as usize, len as usize)
}

pub(crate) fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only.
    let only_on_card = card_only(dst, len)
        || card_only(src, len)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len);
    let owned_side = only_on_card || on_card(dst, len) || on_card(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    let (Some(from), Some(to), Some(host)) =
        (crate::shadow::find(src, len), crate::shadow::find(dst, len), crate::host::host())
    else {
        // Only a buffer object's source: done in title memory, which holds
        // its bytes.
        if !only_on_card {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    };
    if from.left(src) < len || to.left(dst) < len {
        if !only_on_card {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    }
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer object's copy"));
    }
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
    list.mark_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; the ranges lie in the live buffers (checked
    // above), which the list keeps.
    unsafe {
        if std::sync::Arc::ptr_eq(&from, &to) {
            // One buffer: through one of the list's own.
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, len) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            list.list().CopyBufferRegion(&through, 0, &from.buffer, at, len);
            // The temporary becomes the source and the original buffer
            // becomes the destination within this ExecuteCommandLists scope.
            list.list().ResourceBarrier(&[
                crate::host::transition(&through, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&from.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            list.list().CopyBufferRegion(&to.buffer, into, &through, 0, len);
            list.keep(&through);
        } else {
            list.list().CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
    }
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
    true
}

/// Buffer to buffer: both are host memory, copied at submission (on the
/// card where a side is memory the GPU owns, [`copy_owned`]).
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: copy buffer region");
    note_rect_wave_hazard(this);
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        let _scope = list.recording_scope();
        if !crate::rt::size_copied(list, dst, to as usize, from as usize, len)
            && !copy_owned(list, to as u64, from as u64, len)
        {
            list.defer_copy(to, from, len as usize, crate::host::StepFrom::CopyRegion);
        }
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copies: a copy between a stand-in target and title-format texels skipped (said once)")
        });
    }
    unlike
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _zone = larp_tracy::zone_fine!("list: copy resource");
    note_rect_wave_hazard(this);
    let Some(list) = host_list(this) else {
        return;
    };
    let _scope = list.recording_scope();
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        use windows::core::Interface;
        if to.as_raw() == from.as_raw() || unlike(dst, src) {
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        list.hudless().written(dst as usize);
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        crate::barriers::flush(list);
        list.mark_work();
        list.bump_indirect_epoch();
        // SAFETY: an open list and live textures.
        unsafe { list.list().CopyResource(to, from) };
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) && !copy_owned(list, to as u64, from as u64, a.min(b))
    {
        list.defer_copy(to, from, a.min(b) as usize, crate::host::StepFrom::CopyResource);
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    note_rect_wave_hazard(this);
    use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    // SAFETY: the title passes both locations (null is tolerated).
    let (Some(list), Some(&dst), Some(&src)) = (host_list(this), unsafe { dst.as_ref() }, unsafe {
        src.as_ref()
    }) else {
        return;
    };
    let _scope = list.recording_scope();
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        // Texture to buffer: a read back. The list copies the texels
        // into a host buffer of ours; once it has run they go to the
        // title's buffer (`HostList::defer_read_back`).
        // The title reads two tiny float targets back every frame (5x1
        // and 1x1 RGBA32F, 80 and 16 bytes: one run), and read a buffer
        // nobody wrote.
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let made = read_back(list, dst, x, y, z, src, source_box);
        if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                return;
            }
            let source = crate::resource::host_resource(src.resource).map(|r| {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
            });
            tracing::debug!(
                copies = n,
                made = ?made,
                source = ?source,
                source_kind = src.kind,
                destination_kind = dst.kind,
                destination_offset = dst.footprint.offset,
                destination_bytes = ?dst.footprint.bytes(),
                "copies: a texture to buffer copy (a read back)"
            );
        }
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let mut from = src;
    let _upload; // keeps the source alive while this call records it
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == FOOTPRINT {
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // Memory the GPU owns: from its host copy, on the card.
        let placed = if on_card(data as u64, bytes) { owned_footprint_source(list, host, data as u64, bytes) } else { None };
        let (buffer, offset) = if let Some(placed) = placed {
            placed
        } else if card_only(data as u64, bytes) {
            return;
        } else {
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            (buffer, 0)
        };
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint.offset = offset;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + offset, bytes));
        }
        _upload = buffer;
    } else {
        let Some(texture) = crate::resource::host_resource(src.resource) else {
            return;
        };
        if dst.kind == 0
            && src.kind == 0
            && to.as_raw() == texture.as_raw()
            && dst.footprint.offset as u32 == src.footprint.offset as u32
        {
            return;
        }
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        from.resource = texture.as_raw().cast_const().cast();
    }
    list.hudless().written(dst.resource as usize);
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let mut to_location = dst;
    to_location.resource = to.as_raw().cast_const().cast();
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                dst.resource,
                d.Width,
                d.Height,
                d.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == FOOTPRINT).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => list.note_read(text, range),
            None => list.note_op(text),
        }
    }
    const _: () = assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
    crate::barriers::flush(list);
    list.mark_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; both locations in the host's layout, naming
    // live resources; the box is the title's (same layout).
    unsafe {
        list.list().CopyTextureRegion(
            (&raw const to_location).cast(),
            x,
            y,
            z,
            (&raw const from).cast(),
            host_box,
        )
    };
}

/// The buffer and offset a buffer-to-texture copy reads `bytes` of title
/// memory at `data` from, memory the GPU owns: its host copy, where the
/// offset suits a placed footprint (512 bytes); else a buffer of the list's
/// own the bytes are first copied into on the card. `None` (said once) if
/// there is no host copy.
fn owned_footprint_source(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: u64,
    bytes: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };
    let Some(shadow) = crate::shadow::find(data, bytes).filter(|s| s.left(data) >= bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    shadow.refresh(list, data, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, data as usize, bytes as usize);
    let at = shadow.offset(data);
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
    if at.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((shadow.buffer.clone(), at));
    }
    let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    list.mark_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; the range lies in the live copy (checked
    // above); `through` is fresh, so in the common state until this copy.
    unsafe {
        list.list().CopyBufferRegion(&through, 0, &shadow.buffer, at, bytes);
        list.list().ResourceBarrier(&[crate::host::transition(
            &through,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    list.keep(&through);
    Some((through, 0))
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves it: the texels
    // go to title memory.
    crate::bufobj::destination(data as usize, bytes as usize);
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // Memory the GPU owns: straight into its host copy, on the card, where
    // the title's rows are pitched as the host's and the offset suits a
    // placed footprint; else not made (said once).
    use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    let mut title = dst.footprint;
    title.offset = 0;
    let copy = on_card(data as u64, bytes)
        .then(|| crate::shadow::find(data as u64, bytes))
        .flatten()
        .filter(|s| s.left(data as u64) >= bytes)
        .filter(|c| title == footprint && c.offset(data as u64).is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)));
    if copy.is_none() && card_only(data as u64, bytes) {
        crate::regions::refused(crate::regions::Refused::ReadBack, data as usize, bytes as usize);
        return Err("into memory the GPU owns, with rows or an offset the host cannot copy to");
    }
    let owned = if let Some(copy) = copy {
        copy.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, bytes as u64));
        copy.gpu_writes(list, data as u64, bytes);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(data as usize, 0, bytes as usize);
        title.offset = copy.offset(data as u64);
        Some((copy.buffer.clone(), title))
    } else {
        None
    };
    if let Some((buffer, placed)) = owned {
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = buffer.as_raw().cast_const().cast();
        to.footprint = placed;
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
        list.mark_work();
        list.bump_indirect_epoch();
        // SAFETY: an open list; both locations in the host's layout, naming
        // a live texture and the live host copy, which the list keeps; the
        // footprint lies in the copy (checked above); the box is the
        // title's.
        unsafe {
            list.list()
                .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
        };
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
        return Ok(());
    }
    let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size).ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(src.resource);
    }
    uses(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    crate::barriers::flush(list);
    list.mark_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list()
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

/// The title's copy of a readback item's level, where it states it
/// (`gctx_copy_from_texture_memory_q`, `crate::copyback::buffers`
/// `item_copy`): subresource `subresource` of title texture `resource` into
/// the item's block `buffer` at `footprint`, recorded in title list `this`
/// where it stands, as a read back of [`copy_texture_region`]'s.
/// False if there is no list or host copy.
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(list), Some(copy)) = (host_list(this), crate::resource::host_copy(resource)) else {
        return false;
    };
    let _scope = list.recording_scope();
    let texture = &copy.texture;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(resource);
    }
    uses(list, resource, COPY_SOURCE);
    // Title-managed textures (`rest().is_none()`) may be in a non-COPY_SOURCE
    // layout (e.g. RENDER_TARGET or UNORDERED_ACCESS) when `copy_into_block`
    // fires inside a title list. Bracket the subresource around the copy, or
    // emit CopyBefore/CopyAfter waits when the layout already holds COPY_SOURCE.
    let bracket = if copy.rest().is_none() {
        list.layout_of_now(&copy, subresource)
            .filter(|&l| !crate::barriers::holds_on_queue(l, crate::barriers::ACCESS_COPY_SOURCE, list.is_compute()))
            .map(|l| {
                crate::barriers::around_on_queue(
                    texture,
                    [subresource, 0, 0, 0, 0, 0],
                    l,
                    crate::barriers::ACCESS_COPY_SOURCE,
                    list.is_compute(),
                    crate::barriers::SYNC_ALL,
                )
            })
    } else {
        None
    };
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    list.mark_work();
    list.bump_indirect_epoch();
    if let Some([to_barrier, _]) = bracket {
        crate::barriers::flush(list);
        crate::barriers::record_textures_q(list.list(), &[to_barrier], list.is_compute());
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    } else {
        crate::barriers::flush(list);
    }
    // SAFETY: an open list; a live texture and our buffer, which the list
    // keeps until it is reset; the footprint lies in the buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    if let Some([_, from_barrier]) = bracket {
        crate::barriers::record_textures_q(list.list(), &[from_barrier], list.is_compute());
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    }
    list.keep(buffer);
    true
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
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

#[derive(Clone, Copy)]
struct ResolveSide {
    desc: D3D12_RESOURCE_DESC,
    shape: [u32; 3],
    sub: u32,
}

impl ResolveSide {
    fn mip_extent(self) -> Option<(u64, u32)> {
        let [mips, slices, planes] = self.shape;
        if self.sub >= mips.checked_mul(slices)?.checked_mul(planes)? {
            return None;
        }
        let mip = self.sub % mips;
        Some((
            self.desc.Width.checked_shr(mip)?.max(1),
            self.desc.Height.checked_shr(mip)?.max(1),
        ))
    }
}

#[derive(Debug, PartialEq)]
enum ResolveOp {
    Full,
    Region(i32, i32),
}

fn plan_resolve(dst: ResolveSide, src: ResolveSide, strict: bool) -> Result<ResolveOp, &'static str> {
    let (a, b) = (dst.desc, src.desc);
    let same_base = (a.Width, a.Height) == (b.Width, b.Height);
    if !strict {
        return Ok(if same_base {
            ResolveOp::Full
        } else {
            ResolveOp::Region(a.Width.min(b.Width) as i32, a.Height.min(b.Height) as i32)
        });
    }
    if a.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || b.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err("both resources must be 2D textures");
    }
    if a.SampleDesc.Count != 1 || b.SampleDesc.Count <= 1 {
        return Err("the source must be multisampled and the destination single-sampled");
    }
    let dst_extent = dst.mip_extent().ok_or("invalid destination subresource")?;
    let src_extent = src.mip_extent().ok_or("invalid source subresource")?;
    if same_base && a.DepthOrArraySize == b.DepthOrArraySize && dst_extent == src_extent {
        return Ok(ResolveOp::Full);
    }
    // The console clips a larger source to the destination.
    let right = i32::try_from(dst_extent.0.min(src_extent.0)).map_err(|_| "resolve width exceeds RECT")?;
    let bottom = i32::try_from(dst_extent.1.min(src_extent.1)).map_err(|_| "resolve height exceeds RECT")?;
    Ok(ResolveOp::Region(right, bottom))
}

const STRICT_MSAA_RESOLVE_ENV: &str = "LARP_STRICT_MSAA_RESOLVE";

fn strict_msaa_resolve() -> bool {
    static STRICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STRICT.get_or_init(|| std::env::var_os(STRICT_MSAA_RESOLVE_ENV).as_deref() != Some(std::ffi::OsStr::new("0")))
}

fn resolve_op(dst: ResolveSide, src: ResolveSide, strict: bool, skipped: &AtomicU64) -> Option<ResolveOp> {
    match plan_resolve(dst, src, strict) {
        Ok(op) => Some(op),
        Err(reason) => {
            if skipped.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(reason, dst_sub = dst.sub, src_sub = src.sub, "invalid MSAA resolve skipped (said once; counted)");
            }
            None
        }
    }
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve");
    note_rect_wave_hazard(this);
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_copy(dst),
            crate::resource::host_copy(src),
        )
    {
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // SAFETY: both resources belong to the live host copies above.
        let (a, b) = unsafe { (to.texture.GetDesc(), from.texture.GetDesc()) };
        static SKIPPED: AtomicU64 = AtomicU64::new(0);
        if list.refuse_graphics_on_compute(crate::queues::FALLBACK_RESOLVE) {
            return;
        }
        let Some(op) = resolve_op(
            ResolveSide { desc: a, shape: to.shape(), sub: dst_sub },
            ResolveSide { desc: b, shape: from.shape(), sub: src_sub },
            strict_msaa_resolve(),
            &SKIPPED,
        ) else {
            return;
        };
        let _scope = list.recording_scope();
        list.hudless().written(dst as usize);
        list.uses(dst, &to, RESOLVE_DEST);
        list.uses(src, &from, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        crate::barriers::flush(list);
        list.mark_work();
        list.bump_indirect_epoch();
        // SAFETY: an open list retaining both textures through its recorded
        // uses. Strict mode validates the subresources and region.
        unsafe {
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            match op {
                ResolveOp::Full => list.list().ResolveSubresource(&to.texture, dst_sub, &from.texture, src_sub, format),
                ResolveOp::Region(right, bottom) => {
                    let rect = RECT { left: 0, top: 0, right, bottom };
                    list.list7().ResolveSubresourceRegion(
                        &to.texture,
                        dst_sub,
                        0,
                        0,
                        &from.texture,
                        src_sub,
                        Some(&rect),
                        format,
                        D3D12_RESOLVE_MODE_AVERAGE,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod recorder_report_tests {
    use super::FusedRecorder;

    #[test]
    fn try_rec_ref_gives_up_while_another_thread_holds_the_recorder() {
        let recorder = FusedRecorder::<u32, ()>::new(5);
        let (held, held_rx) = std::sync::mpsc::channel();
        let (done, done_rx) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let recorder = &recorder;
            scope.spawn(move || {
                let _recording = recorder.rec_mut(false);
                held.send(()).unwrap();
                done_rx.recv().unwrap();
            });
            held_rx.recv().unwrap();
            assert!(recorder.try_rec_ref(64).is_none());
            done.send(()).unwrap();
        });
        assert_eq!(recorder.try_rec_ref(64).as_deref(), Some(&5));
    }

    #[test]
    fn try_rec_ref_declines_a_recorder_this_thread_is_changing() {
        let recorder = FusedRecorder::<u32, ()>::new(9);
        let recording = recorder.rec_mut(false);
        assert!(recorder.try_rec_ref(64).is_none());
        drop(recording);
        let first = recorder.try_rec_ref(64);
        assert_eq!(first.as_deref(), Some(&9));
        assert_eq!(recorder.try_rec_ref(64).as_deref(), Some(&9));
    }
}

#[cfg(test)]
mod msaa_resolve_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    fn side(width: u64, height: u32, samples: u32, shape: [u32; 3], sub: u32) -> ResolveSide {
        ResolveSide {
            desc: D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: width,
                Height: height,
                DepthOrArraySize: shape[1] as u16,
                MipLevels: shape[0] as u16,
                SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
                ..Default::default()
            },
            shape,
            sub,
        }
    }

    #[test]
    fn equal_selected_extents_and_array_sizes_allow_a_full_resolve() {
        let dst = side(1024, 512, 1, [3, 2, 1], 3);
        let src = side(1024, 512, 4, [1, 2, 1], 1);
        let skipped = AtomicU64::new(0);
        assert_eq!(resolve_op(dst, src, true, &skipped), Some(ResolveOp::Full));
        let smaller_array = side(1024, 512, 4, [1, 1, 1], 0);
        assert_eq!(resolve_op(dst, smaller_array, true, &skipped), Some(ResolveOp::Region(1024, 512)));
        assert_eq!(skipped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_region_is_clamped_to_both_selected_mips() {
        let dst = side(1024, 512, 1, [3, 2, 2], 10);
        let src = side(500, 600, 4, [1, 2, 2], 3);
        assert_eq!(plan_resolve(dst, src, true), Ok(ResolveOp::Region(500, 256)));
        let small_mip = side(4, 1, 1, [3, 1, 1], 2);
        assert_eq!(plan_resolve(small_mip, src, true), Ok(ResolveOp::Region(1, 1)));
        let equal_base = side(1024, 512, 4, [1, 2, 2], 3);
        assert_eq!(plan_resolve(dst, equal_base, true), Ok(ResolveOp::Region(512, 256)));
    }

    #[test]
    fn invalid_resolves_are_skipped_and_counted() {
        let dst = side(1024, 512, 1, [2, 2, 2], 7);
        let src = side(1024, 512, 4, [1, 2, 2], 3);
        let mut non_2d = src;
        non_2d.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let invalid = [
            (dst, non_2d),
            (dst, side(1024, 512, 1, [1, 2, 2], 3)),
            (side(1024, 512, 4, [1, 2, 2], 3), src),
            (ResolveSide { sub: 8, ..dst }, src),
            (dst, ResolveSide { sub: 4, ..src }),
            (ResolveSide { shape: [0, 2, 2], ..dst }, src),
        ];
        let skipped = AtomicU64::new(0);
        for (i, (dst, src)) in invalid.into_iter().enumerate() {
            assert_eq!(resolve_op(dst, src, true, &skipped), None);
            assert_eq!(skipped.load(Ordering::Relaxed), i as u64 + 1);
        }
    }

    #[test]
    fn strict_msaa_resolve_env_switch_restores_legacy_planning() {
        const CHILD: &str = "LARP_TEST_STRICT_MSAA_RESOLVE";
        if let Some(expected) = std::env::var_os(CHILD) {
            let strict = strict_msaa_resolve();
            assert_eq!(strict, expected == "1");
            let dst = side(1024, 512, 1, [1, 1, 1], 1);
            let src = side(1024, 512, 4, [1, 1, 1], 0);
            let skipped = AtomicU64::new(0);
            let op = resolve_op(dst, src, strict, &skipped);
            assert_eq!(op, (!strict).then_some(ResolveOp::Full));
            assert_eq!(skipped.load(Ordering::Relaxed), u64::from(strict));
            return;
        }

        let exe = std::env::current_exe().unwrap();
        for expected in ["1", "0"] {
            let mut child = std::process::Command::new(&exe);
            child.args(["--exact", "list::msaa_resolve_tests::strict_msaa_resolve_env_switch_restores_legacy_planning"])
                .env(CHILD, expected);
            if expected == "1" {
                child.env_remove(STRICT_MSAA_RESOLVE_ENV);
            } else {
                child.env(STRICT_MSAA_RESOLVE_ENV, "0");
            }
            assert!(child.status().unwrap().success());
        }
    }
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    let Some(list) = host_list(this) else {
        return;
    };
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_CLEAR_RTV) {
        return;
    }
    let Some(record) = crate::descriptor::rtv_record(handle) else {
        return;
    };
    let (Some((texture, bounds)), Some(host)) = (
        crate::resource::host_resource_with_bounds(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear colour of {:#x} {}x{} f{} to {color:?}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || format!("colour to {color:?}, {count} rectangles"));
    const RENDER_TARGET: u32 = 0x4;
    let rtv = host.rtv_with_bounds(0, Some(texture), Some(bounds), record.desc().as_ref());
    let _scope = list.recording_scope();
    crate::barriers::flush(list);
    list.mark_work();
    list.bump_indirect_epoch();
    list.hudless().written(record.resource as usize);
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        uses(list, record.resource, RENDER_TARGET);
        list.list().ClearRenderTargetView(rtv, color, rects);
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
    });
    clear_depth_texture(
        list,
        &host,
        record.resource,
        texture,
        record.depth_desc().as_ref(),
        flags,
        depth,
        stencil,
        rects,
    );
}

pub(crate) fn clear_depth_texture(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    resource: This,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: Option<&windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC>,
    flags: u32,
    depth: f32,
    stencil: u8,
    rects: Option<&[windows::Win32::Foundation::RECT]>,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    const DEPTH_WRITE: u32 = 0x10;
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_CLEAR_DSV) {
        return;
    }
    let _scope = list.recording_scope();
    let clear_flags = flags as i32 & 3;
    let private = list.local_shadow.clear(
        list, &host.device, resource as usize, texture, desc,
        flags == 1 && depth == 1.0 && stencil == 0 && rects.is_none(),
    );
    if private.is_none() {
        uses(list, resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if clear_flags == 0 {
        return;
    }
    if private.is_none()
        && crate::pt::tracks_stencil_write(resource as usize)
    {
        bump_content_epoch(list, resource);
    }
    let Some(dsv) = private.or_else(|| host.dsv(texture, desc)) else {
        return;
    };
    if private.is_none()
        && clear_flags & windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAG_DEPTH.0 != 0
        && crate::dlssfg::wants_synced_camera()
        && let Some(depth) = crate::resource::host_copy(resource)
    {
        list.start_depth_render(depth);
    }
    crate::barriers::flush(list);
    list.mark_work();
    list.bump_indirect_epoch();
    unsafe {
        list.list()
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags), depth, stencil, rects)
    };
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: copy memory");
    note_rect_wave_hazard(this);
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let _scope = list.recording_scope();
        if !copy_owned(list, dst, src, len) {
            let len = len as usize;
            if crate::uber_guard::enabled() {
                list.defer_copy_memory(dst, src, len);
                return;
            }
            list.defer(move || {
                if crate::texture::committed(src as *const u8, len)
                    && crate::texture::committed(dst as *const u8, len)
                {
                    // SAFETY: both ranges are committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                }
            });
        }
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX` calls since the last report line, by the value of their
/// flags.
#[cfg(feature = "diagnostics")]
static DISPATCH_X: std::sync::Mutex<std::collections::BTreeMap<u32, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`USE_THREAD_DIMENSIONS`] that reached the
/// host since the last report line: the threads they asked for and the
/// groups dispatched for them.
#[cfg(feature = "diagnostics")]
static DISPATCH_X_RUN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    DISPATCH_X_RUN[0].fetch_add(threads, std::sync::atomic::Ordering::Relaxed);
    DISPATCH_X_RUN[1].fetch_add(groups, std::sync::atomic::Ordering::Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    let by = std::mem::take(&mut *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()));
    let by: Vec<String> = by.iter().map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames)).collect();
    let [threads, groups] =
        [0, 1].map(|k| DISPATCH_X_RUN[k].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` in `DispatchX`'s
/// flags: x, y and z count threads, not thread groups; such a dispatch
/// runs the groups that hold the threads it counts.
const USE_THREAD_DIMENSIONS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`: a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags` (the ray-tracing builder
/// dispatches this way). Of them [`USE_THREAD_DIMENSIONS`] is followed;
/// bit 15, waves of 32 lanes, is the program's own.
#[cfg(feature = "diagnostics")]
fn note_dispatch_x_flags(flags: u32) {
    *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()).entry(flags).or_default() += 1;
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: dispatch");
    #[cfg(feature = "diagnostics")]
    note_dispatch_x_flags(flags);
    state::dispatch_x(this, x, y, z, flags & USE_THREAD_DIMENSIONS != 0);
}

/// `BeginQuery(heap, type, index)`: an occlusion query runs on the host
/// (`crate::query`).
extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    if let Some(host) = host_list(this) {
        crate::query::begin(host, heap, kind, index);
    }
}

/// `EndQuery(heap, type, index)`, likewise.
extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    if let Some(host) = host_list(this) {
        crate::query::end(host, heap, kind, index);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Occlusion
/// counts (0) of an occlusion heap are the answers the host counted
/// (`crate::query`), each as it is when this list has run: the lists that
/// counted them ran before it. Otherwise timestamps (type 2) are the GPU
/// clock then; occlusion counts of a heap the layer does not answer say a
/// million samples passed and binary occlusion (1) visible, so nothing is
/// culled by a query.
/// shortcut: timestamps, binary occlusion and pipeline statistics are not
/// run on the host GPU; their results are plausible values, not measured
/// ones (time spans come out as the submission's length). The title
/// resolves none of them.
fn resolve_range_fits(offset: u64, count: u64, stride: u64, size: u64) -> bool {
    count
        .checked_mul(stride)
        .and_then(|bytes| offset.checked_add(bytes))
        .is_some_and(|end| end <= size)
}

extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve queries");
    note_rect_wave_hazard(this);
    use crate::query::{BINARY_OCCLUSION as BINARY, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let _scope = host_list(this).map(crate::host::HostList::recording_scope);
    if let Some((answers, at)) = crate::query::resolved(heap, kind, first, count) {
        if !resolve_range_fits(offset, at.len() as u64, 8, size) {
            return;
        }
        if let Some(list) = host_list(this) {
            list.queries().hold(answers);
        }
        for (i, &from) in at.iter().enumerate() {
            // SAFETY: inside the buffer, checked above.
            let to = unsafe { data.add((offset + i as u64 * 8) as usize) };
            defer_write(this, to as u64, Written::Answer(from), 8);
        }
        return;
    }
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if !resolve_range_fits(offset, u64::from(count), bytes, size) {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _zone = larp_tracy::zone_fine!("list: set pipeline");
    crate::pipeline::bound(pipeline);
    with_state(this, |_, state| state.set_pipeline(pipeline));
}

/// Pipeline syncs `(flags, control, address, size)`: the cache
/// write-back or invalidate (vt+0x418 on newer lists) and the wait for
/// earlier work (vt+0x420) of the title's setup lists, and one cache action
/// a list after a texture is created.
/// The title orders no shader write before a read with a sync (it
/// uses barriers). The cache action records nothing (the host's barriers
/// make memory visible).
extern "system" fn sync_cache(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    note_rect_wave_hazard(this);
    #[cfg(feature = "diagnostics")]
    if let Some(list) = host_list(this) {
        crate::barriers::sync_seen(list, true, flags, control, "nothing recorded");
    }
    let _ = (this, flags, control);
}

/// The wait for earlier work of the pipeline syncs ([`sync_cache`]): a
/// global barrier ALL / COMMON to ALL / COMMON (`crate::barriers::sync_wait`).
extern "system" fn sync_wait(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { &*this.cast::<List>() }.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    note_rect_wave_hazard(this);
    t4_split_before_barrier(this);
    if let Some(list) = host_list(this) {
        let _scope = list.recording_scope();
        if crate::t4::enabled() {
            list.t4_join_before_barrier();
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::sync_seen(list, false, flags, control, "a global barrier ALL>ALL access COMMON>COMMON");
        crate::barriers::sync_wait(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(list);
    }
    let _ = (this, flags, control);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions and its per-geometry records there and binds
/// them as root views (and wrote through our old `E_NOTIMPL` as a
/// pointer). The block is ours, from our heap: the list's state is told
/// its range, and a root view bound inside it takes the block's bytes
/// (`crate::draw::State::upload_block`).
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _zone = larp_tracy::zone_fine!("list: allocate upload");
    // (both 32 bits wide: the upper halves of their registers are not the title's)
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    let source = UploadSource::new(block, at as usize, size as usize);
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(source);
    with_state(this, |_, s| s.upload_block(at as u64, size));
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
mod state {
    use super::{This, indirect_drops, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn quad_mask(this: This, mask: u64) {
        with_state(this, |_, s| s.set_quad_mask(mask));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(true, slot, address, false);
        with_state(this, |_, s| s.set_view(true, slot, address, 0));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(false, slot, address, false);
        with_state(this, |_, s| s.set_view(false, slot, address, 0));
    }
    /// The size the engine's setter stored for a root view bound now on
    /// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
    /// build without the hooks): it goes with the view to the draws that
    /// use it. Diagnostics: the bind is counted, and with
    /// `LARP_WRITERS=1` its binder noted, apart if the hooks are in and
    /// gave no size.
    pub(super) fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
        let size = crate::rootsize::bound(compute, uav, slot, address);
        #[cfg(feature = "diagnostics")]
        {
            let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
            crate::writers::view(compute, slot, address, sizeless);
        }
        size.unwrap_or(0)
    }
    /// Root shader resource and unordered access views have entries of
    /// their own: bound as the views above, with the size the engine has
    /// for a shader resource view (`crate::rootsize`).
    pub(super) extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, false, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, false, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, true, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, true, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        let _zone = larp_tracy::zone_fine!("list: index buffer");
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        let _zone = larp_tracy::zone_fine!("list: vertex buffers");
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: targets");
        // A copy of the handles, on the stack up to the eight targets a
        // list sets at most.
        let mut fixed = [0u64; 8];
        let more: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            match fixed.get_mut(..count as usize) {
                Some(fixed) => {
                    for (i, h) in fixed.iter_mut().enumerate() {
                        *h = first + 128 * i as u64;
                    }
                    fixed
                }
                None => {
                    more = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                    &more
                }
            }
        } else {
            let given = items(handles, count);
            match fixed.get_mut(..given.len()) {
                Some(fixed) => {
                    fixed.copy_from_slice(given);
                    fixed
                }
                None => {
                    more = given.to_vec();
                    &more
                }
            }
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| {
            if list.refuse_graphics_on_compute(crate::queues::FALLBACK_SET_TARGETS) {
                return;
            }
            s.set_targets(list, &handles, depth)
        });
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        with_state(this, |list, s| {
            if list.refuse_graphics_on_compute(crate::queues::FALLBACK_DRAW) {
                return;
            }
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: dispatch");
        super::note_rect_wave_hazard(this);
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, false));
    }
    /// `DispatchX`; `threads`: x, y and z count threads.
    pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
        super::note_rect_wave_hazard(this);
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, threads));
    }
    /// Preserve the full List6 dispatch grid.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        with_state(this, |list, s| {
            if list.refuse_graphics_on_compute(crate::queues::FALLBACK_DRAW) {
                return;
            }
            s.dispatch_mesh(list, [x, y, z])
        });
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        if indirect != 0 {
            super::note_indirect_drop(this, Some(10), indirect_drops::Reason::MeshIndirectUnsupported);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, [x, 1, 1]));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        with_state(this, |list, s| {
            if list.refuse_graphics_on_compute(crate::queues::FALLBACK_DRAW) {
                return;
            }
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

fn count_draw() {
    // Only the debug report of attempted commands reads these counters.
    // Leave the native-frame and optional card timing measurements alone.
    if cfg!(feature = "diagnostics") { DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    crate::framewaits::happened(crate::framewaits::Then::Draw);
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirect");
    count_draw();
    use indirect_drops::Reason;
    let Some((stride, args)) = crate::signature::layout(signature) else {
        note_indirect_drop(this, None, Reason::InvalidSignature);
        return;
    };
    let argument_buffer = crate::resource::buffer_bytes(arguments);
    let count_buffer = crate::resource::buffer_bytes(count);
    let address = argument_buffer
        .filter(|&(_, width)| {
            !crate::indirect::rejects_ranges()
                || crate::indirect::ranges_fit(
                    (args.first().map_or(0, |arg| arg[0]), stride, max),
                    (width, offset),
                    count_buffer.map(|(_, width)| (width, count_offset)),
                )
        })
        .map(|(p, _)| (p as u64, p as u64 + offset));
    let counter = count_buffer.map(|(p, _)| p as u64 + count_offset);
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DRAW: u32 = 0;
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        let use_wave = if kind == DISPATCH {
            note_rect_wave_hazard(this);
            false
        } else if kind == DRAW && max > 0 {
            prepare_rect_wave_if_needed(this, kind)
        } else {
            false
        };
        let mut ran = false;
        with_state_and_rect_wave(this, use_wave, |list, s, wave| {
            ran = s.execute_indirect_with_rect_wave(list, (kind, stride, max), address, counter, wave);
            if kind != DISPATCH {
                s.queried(list, ran);
            }
        });
        if ran {
            return;
        }
        // State records its own drops. A command without a host list never reached it.
        if host_list(this).is_none() {
            indirect_drops::note(Some(kind), Reason::NoHostList, || (None, None));
        }
    } else {
        let (kind, reason) = match args {
            [[kind, ..]] => (Some(*kind), Reason::InvalidBuffer),
            [] => (None, Reason::InvalidSignature),
            [.., last] => (Some(last[0]), Reason::UnsupportedSignature),
        };
        note_indirect_drop(this, kind, reason);
        crate::mini_pix::request_anomaly_dump("indirect_drop");
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max,
            offset,
            width = ?argument_buffer.map(|(_, width)| width),
            address = ?address.map(|(_, a)| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Attribute a drop before it reaches the host list's executor.
#[cold]
fn note_indirect_drop(this: This, kind: Option<u32>, reason: indirect_drops::Reason) {
    indirect_drops::note(kind, reason, || {
        if this.is_null() {
            return (None, None);
        }
        // SAFETY: the title passes one of our lists. Lifecycle access reads
        // the bound pipeline without claiming command recorder ownership.
        let list = unsafe { &*this.cast::<List>() };
        list.host
            .as_deref()
            .map_or((None, None), crate::host::HostList::indirect_drop_identity)
    });
}

/// The legacy meter's ExecuteIndirect drops since the last call. It counts
/// known signatures, independently of the detailed debug summary.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    if cfg!(feature = "diagnostics") { DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}

fn add_counts(draws: u64, dispatches: u64) {
    if draws != 0 {
        if cfg!(feature = "diagnostics") {
            DRAWS.fetch_add(draws, std::sync::atomic::Ordering::Relaxed);
        }
        crate::framewaits::happened(crate::framewaits::Then::Draw);
    }
    if dispatches != 0 && cfg!(feature = "diagnostics") {
        DISPATCHES.fetch_add(dispatches, std::sync::atomic::Ordering::Relaxed);
    }
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    mask: Option<u32>,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        let mut raw = [0u8; 8];
        (address != 0 && crate::host::read_into(address as *const u8, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, mask: Option<u32>) {
    let _zone = larp_tracy::zone_fine!("list: wait for a memory value");
    if let Some(list) = host_list(this) {
        crate::barriers::flush(list);
    }
    let wait = ValueWait {
        address,
        comparison,
        reference,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    cut(this, wait);
}
extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    wait_for(this, address, comparison, u64::from(reference), Some(mask));
}
extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    wait_for(this, address, comparison, reference, None);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _zone = larp_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 {
        note_rect_wave_hazard(this);
        t4_split_before_barrier(this);
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        let _scope = list.recording_scope();
        let _orders = crate::barriers::title_groups(list, count, groups);
        #[cfg(feature = "diagnostics")]
        if _orders {
            crate::barriers::title_ordered_indirect(list);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    note_rect_wave_hazard(this);
    if let Some(list) = host_list(this) {
        crate::barriers::flush(list);
    }
    crate::queues::write(crate::queues::WRITE_VALUE32);
    value_written(this, address, u64::from(value));
    write_value(this, address, Written::Value(u64::from(value)), 4);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    note_rect_wave_hazard(this);
    if let Some(list) = host_list(this) {
        crate::barriers::flush(list);
    }
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        value_written(this, address, value);
        write_value(this, address, what, 8);
    } else {
        defer_write(this, address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
fn write_value(this: This, address: u64, what: Written, bytes: usize) {
    if address != 0 && crate::host::late() && host_list(this).is_some() && waited(address, bytes) {
        crate::queues::write(crate::queues::WRITE_WAITED);
        end_at_write(this, address, what, bytes);
        return;
    }
    defer_write(this, address, what, bytes);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
fn value_written(this: This, address: u64, value: u64) {
    let _zone = larp_tracy::zone_fine!("list: write a value");
    if address == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {address:#x} value {value:#x}")
        });
    }
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if let Some(list) = host_list(this) {
        defer_write_on(list, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_srv as *const ()),        // 0x158 SRV
    (44, state::graphics_srv as *const ()),       // 0x160 SRV
    (45, state::compute_uav as *const ()),        // 0x168 UAV
    (46, state::graphics_uav as *const ()),       // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs, 0x408 and 0x410 (0x418 and 0x420 on newer lists):
    // a cache action, a wait for earlier work.
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, reset_x as *const ()), // 0x448
];

#[test]
fn list_offsets_keep_the_driver_hint_and_mesh_dispatch_distinct() {
    assert_eq!(list_table(false)[99], driver_hint as *const ());
    assert_eq!(list_table(true)[0x328 / 8], driver_hint as *const ());
    assert_eq!(list_table(true)[0x408 / 8], state::dispatch_mesh as *const ());
}

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`:
/// the quad sample mask, sixteen bits of sample enables for each pixel of a
/// 2 x 2 quad, in place of the pipeline's sample mask until the next
/// pipeline set; the title sends it from its state flush before a draw, and
/// fades entities and cross-fades levels of detail with it.
/// Kept by the draw state
/// (`crate::draw::State::set_quad_mask`), which draws with a pipeline's
/// variant that kills the pixels it leaves out.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, state::quad_mask as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Function tables for title lists whose calls are written down ([`thin`]).
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

mod thin;
pub(crate) use thin::{Recording as ThinRecording, defer_rr_evaluate, is_front as is_deferred_front, retain_until_translated, tail_layout0};

/// Whether list calls are deferred through `thin` (`LARP_DEFER_LISTS=1|auto`).
pub fn thin_on() -> bool {
    thin::on()
}

/// Per-frame update for `LARP_DEFER_LISTS=auto`.
pub(crate) fn thin_frame(now: std::time::Instant) {
    thin::frame(now);
}

/// Translates any deferred title lists in a submission and returns the host-backed lists.
pub(crate) fn thin_submitted(lists: &[This], graphics: bool) -> Vec<This> {
    thin::submitted(lists, graphics)
}

/// Guards a global table rewrite against concurrent deferred-list reads of the tables it writes.
pub fn thin_drain() -> Option<impl Sized> {
    thin::drain()
}

/// Held around a draw's snapshot of persistent table `i` under `LARP_DEFER_LISTS`.
pub(crate) fn table_reading(i: u32) -> Option<impl Sized> {
    thin::reading(i)
}

/// Whether this thread is currently inside a global table rewrite (`thin_drain`).
pub(crate) fn tables_rewriting() -> bool {
    thin::rewriting()
}

/// Notes that persistent table `i` is about to be written during a global table rewrite.
pub(crate) fn table_writing(i: u32) {
    thin::table_writing(i);
}

/// Returns the list a submission will name in place of `this` (`back` when thin, else `this`).
#[allow(dead_code)]
pub(crate) fn submitted_as(this: This) -> This {
    if thin::on() { thin::submitted_as(this) } else { this }
}

/// Returns the submission key for `this`, materializing a thin front's back list
/// if no chunk has translated yet (used by `crate::dlssfg::pending_input`).
pub(crate) fn submitted_key(this: This) -> This {
    if thin::on() { thin::for_external_key(this) } else { this }
}

#[cfg(test)]
mod wait_tests;

#[cfg(test)]
mod zero_frame_alloc_detached_tests {
    use super::*;

    #[test]
    fn safecopy_upload_registration_covers_only_its_owned_payload() {
        let block = vec![0u8; 96];
        let base = block.as_ptr() as usize + 16;
        let upload = UploadSource::new(block, base, 64);
        assert!(crate::regions::in_live_read_source(base + 16, 48));
        assert!(!crate::regions::in_live_read_source(base - 1, 64));
        assert!(!crate::regions::in_live_read_source(base, 65));
        drop(upload);
        assert!(!crate::regions::in_live_read_source(base, 64));
    }

    #[test]
    fn detached_boxes_draw_state_so_detached_stays_compact() {
        assert!(
            std::mem::size_of::<Detached>() <= 64,
            "Detached grew to {} B (expected <= 64 B with Box<State>)",
            std::mem::size_of::<Detached>()
        );
    }
}

#[cfg(test)]
mod lazy_spare_tests {
    use super::*;
    use std::ptr::null;
    use std::sync::atomic::Ordering::Relaxed;

    fn address(host: &crate::host::HostList) -> usize {
        std::ptr::from_ref(host) as usize
    }

    #[test]
    fn a_setup_list_submitted_again_without_a_reset_gets_a_closed_stub_and_its_reset_takes_a_spare() {
        let mut allocator = null();
        assert_eq!(create_allocator(null(), 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut this = null();
        assert_eq!(new_list(0, allocator, null(), &LIST_IIDS[0], &mut this), S_OK);
        let recorded = host_list(this).map(address).expect("a host list");
        let list = || unsafe { &*this.cast::<List>() };
        assert_eq!(close(this), S_OK);

        let (first, order) = detach(&[this]);
        assert_eq!((first.len(), order), (1, vec![0]));
        assert_eq!(address(first[0].host()), recorded);
        assert!(list().host.is_none() && list().taken.load(Relaxed));

        let (again, order) = detach(&[this, this]);
        assert_eq!((again.len(), order), (1, vec![0, 0]));
        assert_ne!(address(again[0].host()), recorded);
        assert!(again[0].host().untouched());
        assert!(list().host.is_none() && list().taken.load(Relaxed));

        assert_eq!(reset(this, allocator, null()), S_OK);
        assert!(host_list(this).is_some() && !list().taken.load(Relaxed));
        assert_eq!(close(this), S_OK);
        drop((first, again));
        list_release(this);
        allocator_release(allocator);
    }
}


#[cfg(test)]
pub(crate) struct TestDirectList(Box<List>);

#[cfg(test)]
impl TestDirectList {
    pub(crate) fn as_this(&self) -> This {
        (&raw const *self.0).cast()
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        self.0.host.as_deref().expect("test direct list host")
    }
}

#[cfg(test)]
pub(crate) fn test_direct_list() -> TestDirectList {
    TestDirectList(boxed(0, std::ptr::null(), Made::Title))
}

#[cfg(test)]
mod zero_gs_rect_wave_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;

    fn make_test_list(_host: &crate::host::Host) -> Box<List> {
        boxed(0, std::ptr::null(), Made::Title)
    }

    fn upload_u32s(host: &crate::host::Host, words: &[u32]) -> ID3D12Resource {
        let bytes = (words.len() * 4).max(256) as u64;
        let (buf, ptr) = host
            .upload_buffer(crate::hostmem::Pool::Copies, bytes)
            .expect("upload buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, words.len() * 4);
        }
        buf
    }

    fn readback_u32s(
        host: &crate::host::Host,
        src: &ID3D12Resource,
        src_offset: u64,
        word_count: usize,
    ) -> Vec<u32> {
        let bytes = (word_count * 4) as u64;
        let rb = host
            .read_back_buffer(crate::hostmem::Pool::ReadBack, bytes.max(256))
            .expect("readback buffer");
        let copy = host.new_list().expect("copy list");
        copy.keep(src);
        copy.keep(&rb);
        copy.mark_work();
        unsafe {
            copy.list().CopyBufferRegion(&rb, 0, src, src_offset, bytes);
        }
        copy.close();
        host.execute(&[&copy]);
        let mut out = vec![0u32; word_count];
        unsafe {
            let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: bytes as usize };
            rb.Map(0, Some(&range), Some(&mut ptr)).expect("map readback");
            std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), out.as_mut_ptr(), word_count);
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            rb.Unmap(0, Some(&empty));
        }
        copy.release();
        out
    }

    #[test]
    fn zero_gs_rect_wave_90_mesh_and_64_expand_layouts_with_single_prepass_and_barrier() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let src_buf = upload_u32s(host, &[30u32, 1, 0, 0].repeat(90));

        // Case A (sub=492 MeshShader pattern): 180 contiguous draws across 90 arg slots -> 1 prepass, 1 dispatch, 1 barrier.
        let mut list_a = make_test_list(host);
        let this_a: This = std::ptr::from_mut(list_a.as_mut()).cast();
        assert!(prepare_rect_wave_with_probes(
            &mut list_a,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));
        for i in 0..180u64 {
            let current = list_a.host.as_deref().unwrap();
            let (_, _, dst_stride) = list_a
                .rect_wave
                .enqueue_raw(current, (&src_buf, (i / 2) * 16), None, true, 16, 1)
                .unwrap();
            assert_eq!(dst_stride, crate::indirect::RECT_MESH_RECORD_BYTES);
        }
        let stats_a = seal_rect_wave(this_a).expect("wave A sealed");
        assert_eq!(stats_a.unique_jobs, 90);
        assert_eq!(stats_a.dispatches, 1);
        assert_eq!(stats_a.barriers, 1);
        assert!(!stats_a.used_direct_fallback);
        assert_eq!(list_a.earlier.len(), 1);
        list_a.host.as_deref().unwrap().close();
        for p in &list_a.earlier {
            p.host.release();
        }
        list_a.host.as_deref().unwrap().release();

        // Case B (sub=232 ExpandTriangles pattern): prior dispatch/work on host_0 -> cut host_0, then 64 draws on host_1.
        let mut list_b = make_test_list(host);
        let this_b: This = std::ptr::from_mut(list_b.as_mut()).cast();
        note_rect_wave_hazard(this_b);
        list_b.host.as_deref().unwrap().mark_work();
        assert!(list_b.rect_wave_dirty);
        assert!(prepare_rect_wave_with_probes(
            &mut list_b,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));
        assert!(!list_b.rect_wave_dirty);
        assert_eq!(list_b.earlier.len(), 1, "host_0 producer sealed before wave");
        for i in 0..64u64 {
            let current = list_b.host.as_deref().unwrap();
            let (_, _, dst_stride) = list_b
                .rect_wave
                .enqueue_raw(current, (&src_buf, i * 16), None, false, 16, 1)
                .unwrap();
            assert_eq!(dst_stride, 16);
        }
        let stats_b = seal_rect_wave(this_b).expect("wave B sealed");
        assert_eq!(stats_b.unique_jobs, 64);
        assert_eq!(stats_b.dispatches, 1);
        assert_eq!(stats_b.barriers, 1);
        assert_eq!(
            list_b.earlier.len(),
            2,
            "preceded list must order [host_0 (producer), prepass] before host_1"
        );
        list_b.host.as_deref().unwrap().close();
        for p in &list_b.earlier {
            p.host.release();
        }
        list_b.host.as_deref().unwrap().release();
    }

    #[test]
    fn zero_gs_rect_wave_splits_at_mid_list_producer_hazard_for_mesh_and_expand() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let ind_buf = host.uav_buffer(crate::hostmem::Pool::Copies, 4096).expect("ind_buf");
        let count_buf = host.uav_buffer(crate::hostmem::Pool::Copies, 256).expect("count_buf");

        let mut w1_words = Vec::with_capacity(90 * 4);
        for k in 0..90u32 {
            w1_words.extend_from_slice(&[30, 1, 3 * k, k]);
        }
        let w1_ind_up = upload_u32s(host, &w1_words);
        let w1_cnt_up = upload_u32s(host, &[1u32, 0, 0, 0]);

        let mut w2_words = Vec::with_capacity(90 * 4);
        for k in 0..90u32 {
            w2_words.extend_from_slice(&[63, 2, 6 * k, k + 100]);
        }
        let w2_ind_up = upload_u32s(host, &w2_words);
        let w2_cnt_up = upload_u32s(host, &[1u32, 0, 0, 0]);

        let init = host.new_list().expect("init");
        init.keep(&w1_ind_up);
        init.keep(&w1_cnt_up);
        init.keep(&ind_buf);
        init.keep(&count_buf);
        init.mark_work();
        unsafe {
            init.list().CopyBufferRegion(&ind_buf, 0, &w1_ind_up, 0, (90 * 16) as u64);
            init.list().CopyBufferRegion(&count_buf, 0, &w1_cnt_up, 0, 16);
        }
        init.close();
        host.execute(&[&init]);
        init.release();

        let mut list = make_test_list(host);
        let this: This = std::ptr::from_mut(list.as_mut()).cast();
        assert!(prepare_rect_wave_with_probes(
            &mut list,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));

        let mut w1_slots = Vec::with_capacity(90);
        for k in 0..90u64 {
            let current = list.host.as_deref().unwrap();
            let (dst, at, _) = list
                .rect_wave
                .enqueue_raw(current, (&ind_buf, k * 16), Some((&count_buf, 0)), true, 16, 1)
                .unwrap();
            w1_slots.push((dst, at));
        }

        note_rect_wave_hazard(this);
        assert_eq!(list.earlier.len(), 1);
        assert!(list.rect_wave.is_empty());
        assert!(list.rect_wave_dirty);

        {
            let host_0 = list.host.as_deref().unwrap();
            host_0.keep(&w2_ind_up);
            host_0.keep(&w2_cnt_up);
            host_0.keep(&ind_buf);
            host_0.keep(&count_buf);
            host_0.mark_work();
            unsafe {
                host_0.list().CopyBufferRegion(&ind_buf, 0, &w2_ind_up, 0, (90 * 16) as u64);
                host_0.list().CopyBufferRegion(&count_buf, 0, &w2_cnt_up, 0, 16);
            }
            crate::barriers::sync_wait(host_0);
        }

        assert!(prepare_rect_wave_with_probes(
            &mut list,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));
        assert_eq!(list.earlier.len(), 2);

        let mut w2_slots = Vec::with_capacity(90);
        for k in 0..90u64 {
            let current = list.host.as_deref().unwrap();
            let (dst, at, _) = list
                .rect_wave
                .enqueue_raw(current, (&ind_buf, k * 16), Some((&count_buf, 0)), true, 16, 1)
                .unwrap();
            w2_slots.push((dst, at));
        }
        let stats_w2 = seal_rect_wave(this).expect("Wave 2 sealed");
        assert_eq!(stats_w2.dispatches, 1);
        assert_eq!(stats_w2.barriers, 1);
        assert_eq!(list.earlier.len(), 3);
        list.host.as_deref().unwrap().close();

        let runs: Vec<&crate::host::HostList> = list
            .earlier
            .iter()
            .map(|p| p.host.as_ref())
            .chain(list.host.as_deref())
            .collect();
        host.execute(&runs);

        let out_w1 = readback_u32s(host, &w1_slots[0].0, w1_slots[0].1, 90 * 7);
        let out_w2 = readback_u32s(host, &w2_slots[0].0, w2_slots[0].1, 90 * 7);
        for k in 0..90usize {
            let b = k * 7;
            assert_eq!(&out_w1[b..b + 7], &[10, 0, 0, 1, 1, 1, 1]);
            assert_eq!(&out_w2[b..b + 7], &[21, 0, 0, 2, 3, 2, 1]);
        }

        for p in &list.earlier {
            p.host.release();
        }
        list.host.as_deref().unwrap().release();
    }

    #[test]
    fn zero_gs_rect_wave_fail_closed_and_thin_back_owner_handoff() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let src_buf = upload_u32s(host, &[30u32, 1, 0, 0, 63, 2, 0, 0]);

        // 1. Unavailable PSO -> fail closed without cutting.
        let mut list_no_pso = make_test_list(host);
        list_no_pso.rect_wave_dirty = true;
        assert!(!prepare_rect_wave_with_probes(&mut list_no_pso, || false, fresh_list));
        assert!(!list_no_pso.rect_wave.has_prepass());
        assert!(list_no_pso.earlier.is_empty());
        list_no_pso.host.as_deref().unwrap().close();
        list_no_pso.host.as_deref().unwrap().release();

        // 2. Unavailable prepass list -> fail closed without cutting.
        let mut list_no_pre = make_test_list(host);
        list_no_pre.rect_wave_dirty = true;
        assert!(!prepare_rect_wave_with_probes(&mut list_no_pre, || true, || None));
        assert!(!list_no_pre.rect_wave.has_prepass());
        assert!(list_no_pre.earlier.is_empty());
        list_no_pre.host.as_deref().unwrap().close();
        list_no_pre.host.as_deref().unwrap().release();

        // 3. Armed-but-unused prepass -> discarded cleanly on seal and release_back.
        let mut list_unused = make_test_list(host);
        let this_unused: This = std::ptr::from_mut(list_unused.as_mut()).cast();
        assert!(prepare_rect_wave_with_probes(
            &mut list_unused,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));
        assert!(list_unused.rect_wave.has_prepass());
        // Simulate thin.rs translator thread handoff (`clear_back_owner`) + `release_back`.
        clear_back_owner(this_unused);
        assert!(seal_rect_wave(this_unused).is_none());
        assert!(!list_unused.rect_wave.has_prepass());
        assert!(list_unused.earlier.is_empty());
        release_back(this_unused);
        assert!(list_unused.host.is_none());
        assert!(!list_unused.rect_wave_dirty);

        // 4. Positive path across simulated thin.rs translator slice handoff (`clear_back_owner`).
        let mut list_thin = make_test_list(host);
        let this_thin: This = std::ptr::from_mut(list_thin.as_mut()).cast();
        assert!(prepare_rect_wave_with_probes(
            &mut list_thin,
            crate::indirect::rect_batch_available,
            fresh_list,
        ));
        let (dst0, at0, _) = {
            let cur = list_thin.host.as_deref().unwrap();
            list_thin.rect_wave.enqueue_raw(cur, (&src_buf, 0), None, true, 16, 1).unwrap()
        };
        // Handoff to another translator thread mid-wave.
        clear_back_owner(this_thin);
        let (dst1, at1, _) = {
            let cur = list_thin.host.as_deref().unwrap();
            list_thin.rect_wave.enqueue_raw(cur, (&src_buf, 16), None, false, 16, 1).unwrap()
        };
        let stats = seal_rect_wave(this_thin).expect("sealed after handoff");
        assert_eq!(stats.dispatches, 1);
        assert_eq!(stats.barriers, 1);
        list_thin.host.as_deref().unwrap().close();

        let runs: Vec<&crate::host::HostList> = list_thin
            .earlier
            .iter()
            .map(|p| p.host.as_ref())
            .chain(list_thin.host.as_deref())
            .collect();
        host.execute(&runs);
        assert_eq!(readback_u32s(host, &dst0, at0, 7), [10, 0, 0, 1, 1, 1, 1]);
        assert_eq!(readback_u32s(host, &dst1, at1, 4), [126, 2, 0, 0]);
        for p in &list_thin.earlier {
            p.host.release();
        }
        list_thin.host.as_deref().unwrap().release();
    }
}

#[cfg(test)]
mod real_compute_idle_pool_tests {
    use super::{IdlePool, idle_slot};

    #[test]
    fn idle_slots_strictly_separate_direct_and_compute() {
        assert_eq!(idle_slot(crate::allocators::DIRECT), 0);
        assert_eq!(idle_slot(crate::allocators::COMPUTE), 1);
        assert_ne!(idle_slot(crate::allocators::DIRECT), idle_slot(crate::allocators::COMPUTE));
        let mut pools = [IdlePool::new(), IdlePool::new()];
        assert_eq!(pools[0].lists.len(), 0);
        assert_eq!(pools[1].lists.len(), 0);
        assert!(pools[0].pop().is_none());
        assert!(pools[1].pop().is_none());
    }
}
