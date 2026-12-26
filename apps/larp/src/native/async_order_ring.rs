//! Native 256-slot async pending order ring replacing the title's 64-slot ring.
//!
//! Replaces all three title entry points pre-title as one atomic, rollback-safe unit:
//! - `0x55ACD00` (`init_slots`): initializes/resets 256 DLL-owned 32-byte-aligned slots
//!   bound to the active manager (`0x75E7088`) and advances the software generation.
//! - `0x5378C70` (`acquire_slot`): indexes `order & 255`, loads 16 bytes atomically,
//!   compares full 32-bit `order`, and on alias waits on the manager `+0x830` event slab.
//! - `0x4FDFD70` (`pump_slot`): indexes `order & 255`, runs `cmpxchg16b` pump preserving
//!   linked mark chains (`+0x10`/`+0x18`), recycles slots to `order.wrapping_add(256)`,
//!   wakes encoded waiters via `+0x828 + id*8`, and reuses the title sender primitives
//!   (`0x4FDFFD0`, `0x4FE0070`, `0x4FE0020`).
//!
//! The stock manager header (`+0x08/+0x0C/+0x10/+0x18/+0x20/+0x24`), `+0x830` event
//! slab, per-queue 64-entry physical list/fence rings (`0x10E2C9/0x10E2E7`), mark
//! structures, and allocator/free contract remain completely untouched.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Threading::{GetCurrentThreadId, INFINITE, WaitForSingleObject};

// Verified retail RVAs (relative to image base).
pub(crate) const ASYNC_MGR_RVA: usize = 0x75E_7088;
pub(crate) const INIT_SLOTS_RVA: u32 = 0x55A_CD00;
pub(crate) const ACQUIRE_SLOT_RVA: u32 = 0x537_8C70;
pub(crate) const PUMP_SLOT_RVA: u32 = 0x4FD_FD70;

// Reused retail sender/event primitives.
const PICK_QUEUE_RVA: usize = 0x4FD_FFD0;
const RELEASE_IDLE_RVA: usize = 0x4FE_0020;
const SEND_CHAIN_RVA: usize = 0x4FE_0070;
const EVENT_WAKE_RVA: usize = 0x000_5930;

// Manager header offsets preserved verbatim from the title layout.
const MGR_BASE_Q_OFF: usize = 0x08;
const MGR_NUM_Q_OFF: usize = 0x0C;
const MGR_COUNTS_PTR_OFF: usize = 0x10;
const MGR_EVENTS_OFF: usize = 0x830;
const MGR_EVENTS_WAKE_OFF: usize = 0x828; // waiter id is 1-based -> +0x828 + id*8 == +0x830 + (id-1)*8

// TLS offsets used by retail `0x5378C70` to compute the event slab slot index `0..N-1`.
const TLS_SLOT_BASE_OFF: usize = 0x1294;
const TLS_SLOT_BIAS_OFF: usize = 0x1110;

// Mark structure offsets preserved verbatim from the title layout.
const MARK_QUEUE_OFF: usize = 0x30;
const MARK_NEXT_LAST_OFF: usize = 0x38;
const MARK_NEXT_FIRST_OFF: usize = 0x40;

// Whole-instruction entry prefixes validated before patching (`<= MAX_DISPLACED = 19`).
// `0x55ACD00`: `movabs rax, 0xff0100000000` (10B) + `vxorps xmm0, xmm0, xmm0` (4B) = 14B.
pub(crate) const INIT_SLOTS_OLD: [u8; 14] = [
    0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x01, 0xFF, 0x00, 0x00, 0xC5, 0xF8, 0x57, 0xC0,
];
// `0x5378C70`: 7 pushes (`r15..rbx`, 11B) + `sub rsp, 0x20` (4B) = 15B.
pub(crate) const ACQUIRE_SLOT_OLD: [u8; 15] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20,
];
// `0x4FDFD70`: 8 pushes (`r15..rbx`, 12B) + `sub rsp, 0x48` (4B) = 16B.
pub(crate) const PUMP_SLOT_OLD: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];

// All 8 direct CALL/JMP xrefs in `.text` validated before replacing the 3 entry points.
// Format: (site_rva, is_call, target_rva).
const EXPECTED_XREFS: [(u32, bool, u32); 8] = [
    (0x010_E185, true, ACQUIRE_SLOT_RVA),
    (0x010_E245, false, PUMP_SLOT_RVA),
    (0x010_E317, true, ACQUIRE_SLOT_RVA),
    (0x010_E48A, false, PUMP_SLOT_RVA),
    (0x247_AA61, true, INIT_SLOTS_RVA),
    (0x248_4243, true, INIT_SLOTS_RVA),
    (0x4E3_9EB8, true, ACQUIRE_SLOT_RVA),
    (0x537_8C48, true, ACQUIRE_SLOT_RVA),
];

pub(crate) const RING_SLOTS: usize = 256;
pub(crate) const RING_MASK: usize = RING_SLOTS - 1;

pub(crate) const STATE_PENDING: u8 = 0;
pub(crate) const STATE_TURN: u8 = 1;
pub(crate) const STATE_DONE: u8 = 2;
pub(crate) const STATE_DONE_EMPTY: u8 = 3;
pub(crate) const QUEUE_SENTINEL: u8 = 0xFF;

/// Exact 32-byte title slot ABI, 32-byte aligned so `+0x00..+0x10` is always 16B-aligned
/// for `lock cmpxchg16b`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OrderSlot {
    /// `[0..32)` order_word, `[32..40)` state, `[40..48)` queue, `[48..56)` waiter (1-based), `[56..64)` 0.
    pub(crate) q0: u64,
    /// Head of singly-linked submitted command list chain (linked via `[node + 0x30]`).
    pub(crate) payload: u64,
    /// Head of singly-linked last-mark chain (linked via `[mark + 0x38]`).
    pub(crate) last_marks: u64,
    /// Head of singly-linked first-mark chain (linked via `[mark + 0x40]`).
    pub(crate) first_marks: u64,
}

const _: () = assert!(std::mem::size_of::<OrderSlot>() == 0x20);
const _: () = assert!(std::mem::align_of::<OrderSlot>() == 0x20);

#[inline]
pub(crate) const fn pack_q0(order: u32, state: u8, queue: u8, waiter: u8) -> u64 {
    (order as u64) | ((state as u64) << 32) | ((queue as u64) << 40) | ((waiter as u64) << 48)
}

#[inline]
pub(crate) const fn q0_order(q0: u64) -> u32 {
    q0 as u32
}

#[inline]
pub(crate) const fn q0_state(q0: u64) -> u8 {
    (q0 >> 32) as u8
}

#[inline]
pub(crate) const fn q0_queue(q0: u64) -> u8 {
    (q0 >> 40) as u8
}

#[inline]
pub(crate) const fn q0_waiter(q0: u64) -> u8 {
    (q0 >> 48) as u8
}

/// Atomic 128-bit compare-and-exchange on a 16-byte-aligned `(u64, u64)` pair.
/// Returns `(actual_lo, actual_hi)`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn cmpxchg16b(ptr: *mut u64, exp_lo: u64, exp_hi: u64, new_lo: u64, new_hi: u64) -> (u64, u64) {
    debug_assert_eq!(ptr as usize & 0xF, 0);
    let mut lo = exp_lo;
    let mut hi = exp_hi;
    // LLVM reserves `rbx`, so swap `new_lo` through `rbx` across the instruction just like retail.
    unsafe {
        std::arch::asm!(
            "xchg {tmp}, rbx",
            "lock cmpxchg16b xmmword ptr [{ptr}]",
            "xchg {tmp}, rbx",
            ptr = in(reg) ptr,
            tmp = inout(reg) new_lo => _,
            in("rcx") new_hi,
            inout("rax") lo,
            inout("rdx") hi,
            options(nostack),
        );
    }
    (lo, hi)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
unsafe fn cmpxchg16b(_ptr: *mut u64, _exp_lo: u64, _exp_hi: u64, _new_lo: u64, _new_hi: u64) -> (u64, u64) {
    unreachable!("async_order_ring requires x86_64 cmpxchg16b")
}

#[inline]
unsafe fn load16(ptr: *mut u64) -> (u64, u64) {
    // Retail idiom: cmpxchg16b with expected == desired == 0 reads atomically without storing.
    unsafe { cmpxchg16b(ptr, 0, 0, 0, 0) }
}

/// Backend operations abstracted so unit tests run the exact production state machine
/// without requiring live title memory.
pub(crate) trait RingOps {
    fn pick_queue(&self, mgr: usize) -> u8;
    fn send_chain(&self, mgr: usize, queue: u8, is_done: bool, head: u64, stop_at: u64);
    fn process_last_marks(&self, mgr: usize, queue: u8, last_marks: u64);
    fn count_unpublished_last_marks(&self, last_marks: u64) -> u64;
    fn process_first_marks(&self, mgr: usize, first_marks: u64);
    fn wake_waiter_id(&self, mgr: usize, waiter_id: u8);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmptyResult {
    /// Slot transitioned from `STATE_PENDING` to `STATE_DONE_EMPTY` in place.
    MarkedDoneEmpty,
    /// Slot already held `STATE_TURN` and was pumped immediately through native `pump_slot`.
    PumpedNow,
    /// Slot was already in `STATE_DONE` or `STATE_DONE_EMPTY` (duplicate/late completion).
    AlreadyDone,
    /// Slot's full 32-bit order did not match `order_word` (recycled or wrong wave).
    Stale,
    /// Generation or manager pointer did not match the currently bound ring.
    GenMismatch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RingStats {
    pub(crate) generation: u64,
    pub(crate) oldest_unretired: u32,
    pub(crate) max_window: u32,
    pub(crate) unpublished_marks: u64,
    pub(crate) overflow_waits: u64,
    pub(crate) empty_marked: u64,
    pub(crate) empty_pumped: u64,
    pub(crate) empty_stale: u64,
    pub(crate) gen_mismatch: u64,
    pub(crate) reset_with_pending: u64,
}

/// Owned, 32-byte-aligned backing slab for 256 `OrderSlot` entries.
struct SlotSlab {
    ptr: NonNull<OrderSlot>,
}

unsafe impl Send for SlotSlab {}
unsafe impl Sync for SlotSlab {}

impl SlotSlab {
    fn layout() -> Layout {
        Layout::from_size_align(RING_SLOTS * std::mem::size_of::<OrderSlot>(), 32)
            .expect("256 * 32 layout is valid")
    }

    fn alloc_zeroed() -> Self {
        // SAFETY: non-zero size, power-of-two 32B alignment.
        let raw = unsafe { alloc_zeroed(Self::layout()) as *mut OrderSlot };
        let ptr = NonNull::new(raw).expect("failed to allocate 256-slot async order ring");
        debug_assert_eq!(ptr.as_ptr() as usize & 0x1F, 0);
        Self { ptr }
    }

    #[inline]
    fn as_ptr(&self) -> *mut OrderSlot {
        self.ptr.as_ptr()
    }
}

impl Drop for SlotSlab {
    fn drop(&mut self) {
        // SAFETY: allocated with the exact same `Self::layout()`.
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, Self::layout()) };
    }
}

/// Core 256-slot order ring state machine.
pub(crate) struct OrderRing {
    /// Raw pointer to the active `SlotSlab` (`0` until first `init_or_reset`).
    slots_ptr: AtomicUsize,
    bound_mgr: AtomicUsize,
    generation: AtomicU64,
    oldest_unretired: AtomicU32,
    /// Overflow waiters when >1 thread concurrently aliases the same slot (fast path untouched).
    extra_waiters: [AtomicU64; RING_SLOTS],
    // Counters.
    max_window: AtomicU32,
    unpublished_marks: AtomicU64,
    overflow_waits: AtomicU64,
    empty_marked: AtomicU64,
    empty_pumped: AtomicU64,
    empty_stale: AtomicU64,
    gen_mismatch: AtomicU64,
    reset_with_pending: AtomicU64,
    /// Owns the backing allocation(s) so repeated resets reuse memory without leaks.
    /// Only locked inside `init_or_reset` (once per frame reset / manager generation).
    slab_lock: Mutex<Option<SlotSlab>>,
}

impl OrderRing {
    pub(crate) const fn new() -> Self {
        const ZERO_U64: AtomicU64 = AtomicU64::new(0);
        Self {
            slots_ptr: AtomicUsize::new(0),
            bound_mgr: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            oldest_unretired: AtomicU32::new(0),
            extra_waiters: [ZERO_U64; RING_SLOTS],
            max_window: AtomicU32::new(0),
            unpublished_marks: AtomicU64::new(0),
            overflow_waits: AtomicU64::new(0),
            empty_marked: AtomicU64::new(0),
            empty_pumped: AtomicU64::new(0),
            empty_stale: AtomicU64::new(0),
            gen_mismatch: AtomicU64::new(0),
            reset_with_pending: AtomicU64::new(0),
            slab_lock: Mutex::new(None),
        }
    }

    #[inline]
    pub(crate) fn slot_ptr(&self, idx: usize) -> *mut OrderSlot {
        let base = self.slots_ptr.load(Acquire) as *mut OrderSlot;
        debug_assert!(!base.is_null());
        // SAFETY: `idx < RING_SLOTS` and slab lives as long as `self`.
        unsafe { base.add(idx & RING_MASK) }
    }

    #[inline]
    pub(crate) fn current_generation(&self) -> u64 {
        self.generation.load(Acquire)
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn oldest_unretired(&self) -> u32 {
        self.oldest_unretired.load(Acquire)
    }

    #[inline]
    pub(crate) fn can_admit(&self, order_word: u32) -> bool {
        if self.slots_ptr.load(Acquire) == 0 {
            return false;
        }
        let oldest = self.oldest_unretired.load(Acquire);
        order_word.wrapping_sub(oldest) < (RING_SLOTS as u32)
    }

    #[inline]
    fn record_window(&self, order: u32) {
        let oldest = self.oldest_unretired.load(Acquire);
        let span = order.wrapping_sub(oldest);
        if span < 0x8000_0000 {
            self.max_window.fetch_max(span, Relaxed);
        }
    }

    /// Initializes or resets all 256 slots (replacing `0x55ACD00`).
    /// Allocates the 32B-aligned `256 * 0x20` slab once per manager generation;
    /// subsequent frame resets for the same `mgr` reuse the slab with zero allocations.
    pub(crate) fn init_or_reset(&self, mgr: usize) -> u64 {
        let mut guard = self.slab_lock.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mgr = self.bound_mgr.load(Acquire);
        let need_alloc = guard.is_none() || (prev_mgr != 0 && prev_mgr != mgr);
        if need_alloc {
            let new_slab = SlotSlab::alloc_zeroed();
            let raw = new_slab.as_ptr();
            // Publish new slab pointer before replacing/dropping old one. Note: only runs
            // at quiescent manager construction / generation reset boundary.
            self.slots_ptr.store(raw as usize, Release);
            *guard = Some(new_slab);
        } else if let Some(ref slab) = *guard {
            // Check for any unretired payloads or marks left over from an unexpected non-quiescent reset.
            let mut leftover = 0u64;
            for i in 0..RING_SLOTS {
                // SAFETY: exclusive reset boundary.
                let slot = unsafe { &*slab.as_ptr().add(i) };
                if slot.payload != 0 || slot.last_marks != 0 || slot.first_marks != 0 {
                    leftover += 1;
                }
            }
            if leftover > 0 {
                self.reset_with_pending.fetch_add(leftover, Relaxed);
                tracing::warn!(
                    "async_order_ring: reset mgr={mgr:#x} had {leftover} slots with pending payload/marks"
                );
            }
        }

        let base = self.slots_ptr.load(Acquire) as *mut OrderSlot;
        for i in 0..RING_SLOTS {
            let state = if i == 0 { STATE_TURN } else { STATE_PENDING };
            let q0 = pack_q0(i as u32, state, QUEUE_SENTINEL, 0);
            // SAFETY: exclusive reset boundary on 32B-aligned owned slab.
            unsafe {
                let slot = base.add(i);
                (*slot).q0 = q0;
                (*slot).payload = 0;
                (*slot).last_marks = 0;
                (*slot).first_marks = 0;
            }
            self.extra_waiters[i].store(0, Release);
        }
        self.oldest_unretired.store(0, Release);
        self.bound_mgr.store(mgr, Release);
        self.generation.fetch_add(1, AcqRel) + 1
    }

    /// Resolves `slots[order & 255]` by full 32-bit `order` identity (replacing `0x5378C70`).
    /// On alias collision, lazily resolves `thread_slot_fn()`, publishes waiter byte 6
    /// (`thread_slot_id + 1`), and invokes `wait_fn`. The uncontended fast path never reads TLS.
    pub(crate) fn acquire_slot(
        &self,
        order: u32,
        thread_slot_fn: impl FnOnce() -> usize,
        wait_fn: impl FnMut(usize, u32),
    ) -> *mut OrderSlot {
        let idx = (order as usize) & RING_MASK;
        let slot_ptr = self.slot_ptr(idx);
        let (lo, hi) = unsafe { load16(slot_ptr as *mut u64) };
        if q0_order(lo) == order {
            self.record_window(order);
        } else {
            self.wait_for_alias(order, slot_ptr, (lo, hi), thread_slot_fn, wait_fn);
        }
        slot_ptr
    }

    #[cold]
    #[inline(never)]
    fn wait_for_alias(
        &self,
        order: u32,
        slot_ptr: *mut OrderSlot,
        (mut lo, mut hi): (u64, u64),
        thread_slot_fn: impl FnOnce() -> usize,
        mut wait_fn: impl FnMut(usize, u32),
    ) {
        const WARN_AFTER_MS: u32 = 2000;

        let idx = (order as usize) & RING_MASK;
        self.overflow_waits.fetch_add(1, Relaxed);
        let mut started = Some(Instant::now());
        let mut timeout_ms = WARN_AFTER_MS;
        let thread_slot_id = thread_slot_fn();
        let new_waiter = (thread_slot_id as u8).wrapping_add(1);
        loop {
            let old_waiter = q0_waiter(lo);
            if old_waiter != 0 && old_waiter != new_waiter && old_waiter <= 64 {
                self.extra_waiters[idx].fetch_or(1u64 << (old_waiter - 1), Release);
            }
            // Clear byte 6 cleanly before writing new waiter ID (fixes retail `or` bug).
            let desired_lo = (lo & 0xFF00_FFFF_FFFF_FFFF) | ((new_waiter as u64) << 48);
            let (act_lo, act_hi) = unsafe { cmpxchg16b(slot_ptr as *mut u64, lo, hi, desired_lo, hi) };
            if act_lo == lo && act_hi == hi {
                wait_fn(thread_slot_id, timeout_ms);
                let (re_lo, re_hi) = unsafe { load16(slot_ptr as *mut u64) };
                lo = re_lo;
                hi = re_hi;
            } else {
                lo = act_lo;
                hi = act_hi;
            }
            let resident_order = q0_order(lo);
            if resident_order == order {
                self.record_window(order);
                return;
            }
            if let Some(since) = started {
                let elapsed = since.elapsed();
                let threshold = Duration::from_millis(u64::from(WARN_AFTER_MS));
                if elapsed >= threshold {
                    tracing::warn!(
                        requested_order = order,
                        resident_order,
                        oldest_unretired = self.oldest_unretired(),
                        gen = self.current_generation(),
                        tid = unsafe { GetCurrentThreadId() },
                        "async_order_ring: alias wait exceeded two seconds"
                    );
                    // One report per acquisition. Resume the normal event wait thereafter.
                    started = None;
                    timeout_ms = INFINITE;
                } else {
                    timeout_ms = (threshold - elapsed).as_millis() as u32 + 1;
                }
            }
        }
    }

    /// Pumps `order_start` and any contiguous ready successors (replacing `0x4FDFD70`).
    /// Preserves linked mark chains (`+0x10`/`+0x18`), recycles slots to
    /// `order.wrapping_add(256)`, and wakes encoded waiters via `+0x828 + id*8`.
    pub(crate) fn pump_slot(
        &self,
        mgr: usize,
        order_start: u32,
        queue_override: u8,
        ops: &impl RingOps,
    ) {
        let mut order = order_start;
        let mut queue_arg = queue_override;
        let mut recycled_any = false;

        'outer: loop {
            let idx = (order as usize) & RING_MASK;
            let slot_ptr = self.slot_ptr(idx);
            let mut sent_watermark: u64 = 0;
            let (mut q0, mut payload) = unsafe { load16(slot_ptr as *mut u64) };

            loop {
                // Verify full 32-bit order identity before touching the slot.
                if q0_order(q0) != order {
                    self.gen_mismatch.fetch_add(1, Relaxed);
                    break 'outer;
                }
                let state = q0_state(q0);
                if state == STATE_PENDING {
                    if payload != sent_watermark {
                        let q = if queue_arg == QUEUE_SENTINEL {
                            ops.pick_queue(mgr)
                        } else {
                            queue_arg
                        };
                        // Retail `0x4FDFFA7` passes `is_done = true` when flushing a pending
                        // payload before publishing the turn token.
                        ops.send_chain(mgr, q, true, payload, sent_watermark);
                        sent_watermark = payload;
                        queue_arg = q;
                    }
                    // Publish `state = STATE_TURN (1)` and `queue = queue_arg`, preserving order & waiter.
                    // Clear payload high half to 0 (matching retail `0x4FDFF39: xor ecx, ecx`) so
                    // the final pump never resends an already-submitted chain while `sent_watermark`
                    // protects retries if a successor appends a new payload before CAS succeeds.
                    let new_q0 = (q0 & 0x00FF_0000_FFFF_FFFF)
                        | ((queue_arg as u64) << 40)
                        | ((STATE_TURN as u64) << 32);
                    let (act_q0, act_payload) =
                        unsafe { cmpxchg16b(slot_ptr as *mut u64, q0, payload, new_q0, 0) };
                    if act_q0 == q0 && act_payload == payload {
                        break 'outer;
                    }
                    q0 = act_q0;
                    payload = act_payload;
                    continue;
                }

                // `state != 0` (`TURN = 1`, `DONE = 2`, or `DONE_EMPTY = 3`).
                if state == STATE_DONE_EMPTY {
                    self.empty_pumped.fetch_add(1, Relaxed);
                }
                let mut q = if queue_arg != QUEUE_SENTINEL {
                    queue_arg
                } else {
                    q0_queue(q0)
                };
                if payload != sent_watermark {
                    if q == QUEUE_SENTINEL {
                        q = ops.pick_queue(mgr);
                    }
                    // Retail `0x4FDFE02`: `is_done` is true ONLY for `STATE_DONE (2)`.
                    ops.send_chain(mgr, q, state == STATE_DONE, payload, sent_watermark);
                }

                // Handle last_marks (`+0x10`, linked via `+0x38`).
                let last_marks = unsafe { (*slot_ptr).last_marks };
                if q != QUEUE_SENTINEL {
                    ops.process_last_marks(mgr, q, last_marks);
                } else if last_marks != 0 {
                    let unpub = ops.count_unpublished_last_marks(last_marks);
                    if unpub > 0 {
                        self.unpublished_marks.fetch_add(unpub, Relaxed);
                    }
                }
                unsafe { (*slot_ptr).last_marks = 0 };

                // Handle first_marks (`+0x18`, linked via `+0x40`).
                let first_marks = unsafe { (*slot_ptr).first_marks };
                unsafe { (*slot_ptr).first_marks = 0 };
                if first_marks != 0 {
                    ops.process_first_marks(mgr, first_marks);
                }

                // Recycle slot to `order.wrapping_add(256)`.
                let recycled_q0 = pack_q0(
                    order.wrapping_add(RING_SLOTS as u32),
                    STATE_PENDING,
                    QUEUE_SENTINEL,
                    0,
                );
                let (mut cur_q0, mut cur_payload) = (q0, payload);
                let old_waiter = loop {
                    let (act_q0, act_payload) =
                        unsafe { cmpxchg16b(slot_ptr as *mut u64, cur_q0, cur_payload, recycled_q0, 0) };
                    if act_q0 == cur_q0 && act_payload == cur_payload {
                        break q0_waiter(act_q0);
                    }
                    cur_q0 = act_q0;
                    cur_payload = act_payload;
                };

                self.oldest_unretired.store(order.wrapping_add(1), Release);
                recycled_any = true;

                // Wake primary waiter encoded in byte 6 (`+0x828 + id*8`) plus any overflow waiters.
                if old_waiter != 0 {
                    ops.wake_waiter_id(mgr, old_waiter);
                }
                let extra = self.extra_waiters[idx].swap(0, AcqRel);
                if extra != 0 {
                    let mut bits = extra;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as u8;
                        ops.wake_waiter_id(mgr, b + 1);
                        bits &= bits - 1;
                    }
                }

                order = order.wrapping_add(1);
                queue_arg = QUEUE_SENTINEL;
                continue 'outer;
            }
        }

        if recycled_any {
            crate::async_lend::notify_ring_retired();
        }
    }

    /// Stamped empty completion for an unloaned worker task.
    ///
    /// Transitions `(generation, order_word)` to `STATE_DONE_EMPTY (3)` via atomic `cmpxchg16b`
    /// while preserving any graphics mark chains (`+0x10`/`+0x18`) written by that task.
    /// If the slot already owns the turn (`STATE_TURN`), pumps in-order through `pump_slot`.
    /// Zero 256-slot scans and zero OS waits on the common path.
    pub(crate) fn complete_empty(
        &self,
        mgr: usize,
        generation: u64,
        order_word: u32,
        ops: &impl RingOps,
    ) -> EmptyResult {
        let cur_gen = self.generation.load(Acquire);
        if cur_gen == 0 || generation != cur_gen || mgr != self.bound_mgr.load(Acquire) {
            self.gen_mismatch.fetch_add(1, Relaxed);
            return EmptyResult::GenMismatch;
        }
        let idx = (order_word as usize) & RING_MASK;
        let slot_ptr = self.slot_ptr(idx);
        let (mut q0, mut payload) = unsafe { load16(slot_ptr as *mut u64) };
        loop {
            if q0_order(q0) != order_word {
                self.empty_stale.fetch_add(1, Relaxed);
                return EmptyResult::Stale;
            }
            match q0_state(q0) {
                STATE_PENDING => {
                    let new_q0 = (q0 & 0xFFFF_FF00_FFFF_FFFF) | ((STATE_DONE_EMPTY as u64) << 32);
                    let (act_q0, act_payload) =
                        unsafe { cmpxchg16b(slot_ptr as *mut u64, q0, payload, new_q0, payload) };
                    if act_q0 == q0 && act_payload == payload {
                        self.empty_marked.fetch_add(1, Relaxed);
                        return EmptyResult::MarkedDoneEmpty;
                    }
                    q0 = act_q0;
                    payload = act_payload;
                }
                STATE_TURN => {
                    self.empty_pumped.fetch_add(1, Relaxed);
                    self.pump_slot(mgr, order_word, QUEUE_SENTINEL, ops);
                    return EmptyResult::PumpedNow;
                }
                _ => {
                    self.empty_stale.fetch_add(1, Relaxed);
                    return EmptyResult::AlreadyDone;
                }
            }
        }
    }

    pub(crate) fn stats(&self) -> RingStats {
        RingStats {
            generation: self.generation.load(Acquire),
            oldest_unretired: self.oldest_unretired.load(Acquire),
            max_window: self.max_window.load(Relaxed),
            unpublished_marks: self.unpublished_marks.load(Relaxed),
            overflow_waits: self.overflow_waits.load(Relaxed),
            empty_marked: self.empty_marked.load(Relaxed),
            empty_pumped: self.empty_pumped.load(Relaxed),
            empty_stale: self.empty_stale.load(Relaxed),
            gen_mismatch: self.gen_mismatch.load(Relaxed),
            reset_with_pending: self.reset_with_pending.load(Relaxed),
        }
    }
}

/// Retail sender/event backend delegating directly to the title's own functions.
struct RetailRingOps {
    base: usize,
}

impl RingOps for RetailRingOps {
    #[inline]
    fn pick_queue(&self, mgr: usize) -> u8 {
        // SAFETY: title queue picker `0x4FDFFD0(mgr) -> u8`.
        let f: extern "system" fn(usize) -> u8 = unsafe { std::mem::transmute(self.base + PICK_QUEUE_RVA) };
        f(mgr)
    }

    #[inline]
    fn send_chain(&self, mgr: usize, queue: u8, is_done: bool, head: u64, stop_at: u64) {
        // SAFETY: title chain sender `0x4FE0070(mgr, queue, is_done, head, stop_at)`.
        let f: extern "system" fn(usize, u8, u8, u64, u64) =
            unsafe { std::mem::transmute(self.base + SEND_CHAIN_RVA) };
        f(mgr, queue, is_done as u8, head, stop_at);
    }

    #[inline]
    fn process_last_marks(&self, mgr: usize, queue: u8, last_marks: u64) {
        // SAFETY: matches retail `0x4FDFE22..0x4FDFE49` and `0x4FDFEFA..0x4FDFF14`.
        unsafe {
            let base_q = *((mgr + MGR_BASE_Q_OFF) as *const u8);
            let qi = (queue as usize).wrapping_sub(base_q as usize);
            let counts = *((mgr + MGR_COUNTS_PTR_OFF) as *const *mut u32);
            let mut m = last_marks as usize;
            while m != 0 {
                let q_ptr = (m + MARK_QUEUE_OFF) as *mut u8;
                if *q_ptr == QUEUE_SENTINEL {
                    *q_ptr = queue;
                    *counts.add(qi) = (*counts.add(qi)).wrapping_add(1);
                }
                m = *((m + MARK_NEXT_LAST_OFF) as *const usize);
            }
            if *counts.add(qi) == 0 {
                let release: extern "system" fn(usize, u8) =
                    std::mem::transmute(self.base + RELEASE_IDLE_RVA);
                release(mgr, queue);
            }
        }
    }

    #[inline]
    fn count_unpublished_last_marks(&self, last_marks: u64) -> u64 {
        let mut count = 0u64;
        let mut m = last_marks as usize;
        while m != 0 {
            // SAFETY: valid mark node linked into `+0x10` via `+0x38`.
            unsafe {
                if *((m + MARK_QUEUE_OFF) as *const u8) == QUEUE_SENTINEL {
                    count += 1;
                }
                m = *((m + MARK_NEXT_LAST_OFF) as *const usize);
            }
        }
        count
    }

    #[inline]
    fn process_first_marks(&self, mgr: usize, first_marks: u64) {
        // SAFETY: matches retail `0x4FDFEB9..0x4FDFEFC`.
        unsafe {
            let base_q = *((mgr + MGR_BASE_Q_OFF) as *const u8);
            let num_q = *((mgr + MGR_NUM_Q_OFF) as *const u32);
            let counts = *((mgr + MGR_COUNTS_PTR_OFF) as *const *mut u32);
            let release: extern "system" fn(usize, u8) =
                std::mem::transmute(self.base + RELEASE_IDLE_RVA);
            let mut m = first_marks as usize;
            while m != 0 {
                let mq = *((m + MARK_QUEUE_OFF) as *const u8);
                let mqi = mq.wrapping_sub(base_q) as u32;
                if mqi < num_q {
                    let c = counts.add(mqi as usize);
                    *c = (*c).wrapping_sub(1);
                    if *c == 0 {
                        release(mgr, mq);
                    }
                }
                let next = *((m + MARK_NEXT_FIRST_OFF) as *const usize);
                *((m + MARK_QUEUE_OFF) as *mut u8) = QUEUE_SENTINEL;
                *((m + MARK_NEXT_LAST_OFF) as *mut u64) = 0;
                *((m + MARK_NEXT_FIRST_OFF) as *mut u64) = 0;
                m = next;
            }
        }
    }

    #[inline]
    fn wake_waiter_id(&self, mgr: usize, waiter_id: u8) {
        if waiter_id == 0 {
            return;
        }
        // SAFETY: waiter_id is 1-based; `[mgr + 0x828 + id*8]` matches `[mgr + 0x830 + (id-1)*8]`.
        unsafe {
            let ev = *((mgr + MGR_EVENTS_WAKE_OFF + (waiter_id as usize) * 8) as *const usize);
            let wake: extern "system" fn(usize) = std::mem::transmute(self.base + EVENT_WAKE_RVA);
            wake(ev);
        }
    }
}

static RING: OrderRing = OrderRing::new();
static RING_BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Returns true if the native 256-slot order ring replacements are installed.
#[inline]
pub(crate) fn is_installed() -> bool {
    INSTALLED.load(Acquire)
}

#[inline]
pub(crate) fn current_generation() -> u64 {
    RING.current_generation()
}

#[inline]
pub(crate) fn can_admit(order_word: u32) -> bool {
    if !is_installed() {
        return true;
    }
    RING.can_admit(order_word)
}

#[inline]
pub(crate) fn stats() -> RingStats {
    RING.stats()
}

/// Completes an unloaned worker task's order slot on the live manager.
#[inline]
pub(crate) fn complete_empty_live(base: usize, generation: u64, order_word: Option<u32>) -> EmptyResult {
    if !is_installed() || base == 0 {
        return EmptyResult::GenMismatch;
    }
    let Some(ow) = order_word else {
        return EmptyResult::Stale;
    };
    // SAFETY: reads title global `async_mgr` pointer (`0x75E7088`).
    let mgr = unsafe { *((base + ASYNC_MGR_RVA) as *const usize) };
    if mgr == 0 {
        return EmptyResult::GenMismatch;
    }
    let ops = RetailRingOps { base };
    RING.complete_empty(mgr, generation, ow, &ops)
}

#[inline]
unsafe fn current_wait_slot_id() -> usize {
    // SAFETY: uses `larp_loader::title_tls_block()` so redirected builds never read slot 0.
    // Matches retail `0x5378CBE..0x5378CF1`: `title_tls + {0x1294, 0x1110}`.
    let Some(tls_addr) = larp_loader::title_tls_block() else {
        return 0;
    };
    let tls = tls_addr as *const u8;
    unsafe { (*tls.add(TLS_SLOT_BASE_OFF) as usize) + (*tls.add(TLS_SLOT_BIAS_OFF) as usize) }
}

extern "system" fn hook_init_slots(mgr: usize) {
    if mgr == 0 {
        return;
    }
    let prev_mgr = RING.bound_mgr.load(Acquire);
    if prev_mgr != 0 && prev_mgr != mgr {
        crate::async_lend::on_manager_replaced(prev_mgr, mgr);
    }
    let generation = RING.init_or_reset(mgr);
    if generation == 1 {
        tracing::info!(
            "async_order_ring: initialized 256-slot native order ring for mgr={mgr:#x} (gen={generation})"
        );
    }
}

extern "system" fn hook_acquire_slot(mgr: usize, order: u32) -> *mut OrderSlot {
    RING.acquire_slot(
        order,
        || unsafe { current_wait_slot_id() },
        |id, timeout_ms| {
            // `0x1784D0` forwards the same event to WaitForSingleObject with INFINITE.
            // SAFETY: `[mgr + 0x830 + id*8]` holds the live waiter's event handle.
            unsafe {
                let ev = *((mgr + MGR_EVENTS_OFF + id * 8) as *const usize);
                WaitForSingleObject(ev as _, timeout_ms);
            }
        },
    )
}

extern "system" fn hook_pump_slot(mgr: usize, order: u32, queue_override: u8) {
    let base = RING_BASE.load(Acquire);
    let ops = RetailRingOps { base };
    RING.pump_slot(mgr, order, queue_override, &ops);
}

/// Validates a direct `E8`/`E9` rel32 instruction at `site_rva` targets `target_rva`.
fn verify_direct_xref(
    image: &larp_loader::LoadedImage,
    site_rva: u32,
    is_call: bool,
    target_rva: u32,
) -> bool {
    let Some(bytes) = crate::run::read_baked_code::<5>(image, ".text", site_rva) else {
        return false;
    };
    let expected_op = if is_call { 0xE8 } else { 0xE9 };
    if bytes[0] != expected_op {
        return false;
    }
    let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    let resolved = (site_rva as i64 + 5 + rel as i64) as u32;
    resolved == target_rva
}

/// Saved bytes for atomic rollback if any subsequent patch in the install transaction fails.
pub(crate) struct SavedPatch {
    pub(crate) addr: usize,
    pub(crate) orig: Vec<u8>,
}

impl SavedPatch {
    /// Restores the original code bytes at `addr` and verifies the readback matches.
    ///
    /// # Safety
    /// Called only pre-title on the single installing thread when rolling back a failed transaction.
    pub(crate) unsafe fn restore(&self) -> Result<(), String> {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = self.orig.len();
        if len == 0 {
            return Ok(());
        }
        unsafe {
            let mut old = 0u32;
            if VirtualProtect(self.addr as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Err(format!("VirtualProtect RWX failed at {:#x}", self.addr));
            }
            std::ptr::copy_nonoverlapping(self.orig.as_ptr(), self.addr as *mut u8, len);
            let prot_ok = VirtualProtect(self.addr as *const _, len, old, &mut old) != 0;
            let flush_ok = FlushInstructionCache(GetCurrentProcess(), self.addr as *const _, len) != 0;
            let readback = std::slice::from_raw_parts(self.addr as *const u8, len);
            if readback != self.orig.as_slice() {
                return Err(format!("byte restoration verify mismatch at {:#x}", self.addr));
            }
            if !prot_ok || !flush_ok {
                return Err(format!(
                    "post-restore finalize failed at {:#x} (prot_ok={prot_ok}, flush_ok={flush_ok})",
                    self.addr
                ));
            }
        }
        Ok(())
    }
}

/// Rolls back saved patches in reverse order, verifies byte restoration, and marks the ring uninstalled.
///
/// # Safety
/// Must be called pre-title on the installing thread.
pub(crate) unsafe fn rollback(saved: &mut Vec<SavedPatch>) -> Result<(), String> {
    let mut errors: Vec<String> = Vec::new();
    while let Some(p) = saved.pop() {
        if let Err(err) = unsafe { p.restore() } {
            errors.push(err);
        }
    }
    INSTALLED.store(false, Release);
    RING_BASE.store(0, Release);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

/// Validates all 3 entry-point prefixes, all 8 direct xrefs, and `cmpxchg16b` support,
/// then atomically replaces `0x55ACD00`, `0x5378C70`, and `0x4FDFD70`.
/// On any failure, restores everything in `saved` and returns `Err(reason)`.
///
/// # Safety
/// Must be called pre-title before any title thread executes the order ring.
pub(crate) unsafe fn install(
    image: &larp_loader::LoadedImage,
    saved: &mut Vec<SavedPatch>,
) -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("cmpxchg16b") {
        return Err("CPU lacks cmpxchg16b support".to_string());
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        return Err("native 256-slot order ring requires x86_64".to_string());
    }

    // 1. Validate whole-instruction prefixes before writing anything.
    let prefix_ok =
        crate::run::read_baked_code::<14>(image, ".text", INIT_SLOTS_RVA)
            .is_some_and(|b| b == INIT_SLOTS_OLD)
            && crate::run::read_baked_code::<15>(image, ".text", ACQUIRE_SLOT_RVA)
                .is_some_and(|b| b == ACQUIRE_SLOT_OLD)
            && crate::run::read_baked_code::<16>(image, ".text", PUMP_SLOT_RVA)
                .is_some_and(|b| b == PUMP_SLOT_OLD);
    if !prefix_ok {
        return Err("entry-point prefix byte mismatch at 0x55ACD00/0x5378C70/0x4FDFD70".to_string());
    }

    // 2. Validate all 8 direct CALL/JMP xrefs.
    for (site, is_call, target) in EXPECTED_XREFS {
        if !verify_direct_xref(image, site, is_call, target) {
            return Err(format!("xref mismatch at {site:#x} -> {target:#x}"));
        }
    }

    // 3. Patch all 3 entry points as one atomic transaction with rollback.
    let base = image.base();
    let entries: [(u32, &[u8], usize, &str); 3] = [
        (
            INIT_SLOTS_RVA,
            &INIT_SLOTS_OLD,
            hook_init_slots as *const () as usize,
            "0x55ACD00",
        ),
        (
            ACQUIRE_SLOT_RVA,
            &ACQUIRE_SLOT_OLD,
            hook_acquire_slot as *const () as usize,
            "0x5378C70",
        ),
        (
            PUMP_SLOT_RVA,
            &PUMP_SLOT_OLD,
            hook_pump_slot as *const () as usize,
            "0x4FDFD70",
        ),
    ];
    for (rva, orig, hook, name) in entries {
        let addr = base + rva as usize;
        let res = unsafe { larp_loader::replace(addr, orig, hook) };
        if let Err(err) = res {
            return match unsafe { rollback(saved) } {
                Ok(()) => Err(format!("replace failed at {name}: {err}")),
                Err(rb_err) => Err(format!(
                    "replace failed at {name}: {err}; ROLLBACK_VERIFY_FAILED: {rb_err}"
                )),
            };
        }
        saved.push(SavedPatch { addr, orig: orig.to_vec() });
    }

    RING_BASE.store(base, Release);
    INSTALLED.store(true, Release);
    tracing::info!(
        "async_order_ring: installed native 256-slot order ring (0x55ACD00/0x5378C70/0x4FDFD70, 8 xrefs verified)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct MockOps {
        picked: RefCell<u8>,
        sent: RefCell<Vec<(u8, bool, u64, u64)>>,
        woken: RefCell<Vec<u8>>,
        last_marks_seen: RefCell<Vec<(u8, u64)>>,
        first_marks_seen: RefCell<Vec<u64>>,
        unpub_count: RefCell<u64>,
    }

    impl MockOps {
        fn new(default_q: u8) -> Self {
            Self {
                picked: RefCell::new(default_q),
                ..Default::default()
            }
        }
    }

    impl RingOps for MockOps {
        fn pick_queue(&self, _mgr: usize) -> u8 {
            *self.picked.borrow()
        }
        fn send_chain(&self, _mgr: usize, queue: u8, is_done: bool, head: u64, stop_at: u64) {
            self.sent.borrow_mut().push((queue, is_done, head, stop_at));
        }
        fn process_last_marks(&self, _mgr: usize, queue: u8, last_marks: u64) {
            if last_marks != 0 {
                self.last_marks_seen.borrow_mut().push((queue, last_marks));
            }
        }
        fn count_unpublished_last_marks(&self, last_marks: u64) -> u64 {
            if last_marks != 0 { *self.unpub_count.borrow() } else { 0 }
        }
        fn process_first_marks(&self, _mgr: usize, first_marks: u64) {
            self.first_marks_seen.borrow_mut().push(first_marks);
        }
        fn wake_waiter_id(&self, _mgr: usize, waiter_id: u8) {
            self.woken.borrow_mut().push(waiter_id);
        }
    }

    #[test]
    fn slot_layout_is_32_byte_aligned_and_matches_retail_offsets() {
        assert_eq!(std::mem::size_of::<OrderSlot>(), 0x20);
        assert_eq!(std::mem::align_of::<OrderSlot>(), 0x20);
        let ring = OrderRing::new();
        let generation = ring.init_or_reset(0xDEAD_0000);
        assert_eq!(generation, 1);
        for i in 0..RING_SLOTS {
            let p = ring.slot_ptr(i);
            assert_eq!(p as usize & 0x1F, 0);
            let slot = unsafe { &*p };
            assert_eq!(q0_order(slot.q0), i as u32);
            assert_eq!(q0_state(slot.q0), if i == 0 { STATE_TURN } else { STATE_PENDING });
            assert_eq!(q0_queue(slot.q0), QUEUE_SENTINEL);
            assert_eq!(q0_waiter(slot.q0), 0);
            assert_eq!(slot.payload, 0);
            assert_eq!(slot.last_marks, 0);
            assert_eq!(slot.first_marks, 0);
        }
    }

    #[test]
    fn delayed_head_at_64_and_127_no_alias_deadlock() {
        let ring = OrderRing::new();
        let ops = MockOps::new(8);
        let generation = ring.init_or_reset(0x1000);

        // Hold order 0 open while orders 1..=127 all complete out of order.
        // Under the old 64-slot ring, order 64 aliased slot 0 and deadlocked.
        assert!(ring.can_admit(0));
        assert!(ring.can_admit(64));
        assert!(ring.can_admit(127));
        assert!(ring.can_admit(255));
        assert!(!ring.can_admit(256));

        for ow in 1..=127u32 {
            let s = ring.acquire_slot(ow, || panic!("must not read TLS on fast path"), |_, _| panic!("must never wait inside 256-slot window"));
            assert_eq!(q0_order(unsafe { (*s).q0 }), ow);
            assert_eq!(
                ring.complete_empty(0x1000, generation, ow, &ops),
                EmptyResult::MarkedDoneEmpty
            );
        }
        // Order 0 is still unretired, so max_window reached 127 without a single overflow wait!
        assert_eq!(ring.oldest_unretired(), 0);
        assert_eq!(ring.stats().max_window, 127);
        assert_eq!(ring.stats().overflow_waits, 0);

        // Now complete order 0: it owns the turn and cascades through 1..=127 in one pump!
        assert_eq!(
            ring.complete_empty(0x1000, generation, 0, &ops),
            EmptyResult::PumpedNow
        );
        assert_eq!(ring.oldest_unretired(), 128);
        assert_eq!(ring.stats().empty_pumped, 128);
        // Slots 0..=127 were recycled to +256 (NOT +64!).
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(0)).q0 }), 256);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(64)).q0 }), 320);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(127)).q0 }), 383);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(128)).q0 }), 128);
        assert_eq!(q0_state(unsafe { (*ring.slot_ptr(128)).q0 }), STATE_TURN);
    }

    #[test]
    fn wrap_across_255_and_256_recycles_cleanly_and_wakes_waiter() {
        let ring = OrderRing::new();
        let ops = MockOps::new(9);
        let generation = ring.init_or_reset(0x2000);

        // Complete 1..=255 out of order.
        for ow in 1..=255u32 {
            assert_eq!(
                ring.complete_empty(0x2000, generation, ow, &ops),
                EmptyResult::MarkedDoneEmpty
            );
        }
        assert!(!ring.can_admit(256));

        // Simulate waiter id=3 (thread_slot_id=2) blocking on slot 0 waiting for order 256.
        let mut waited = 0u32;
        let mut tls_reads = 0u32;
        let ptr = ring.acquire_slot(
            256,
            || {
                tls_reads += 1;
                2
            },
            |id, timeout_ms| {
                assert_eq!(id, 2);
                assert!(timeout_ms <= 2000);
                waited += 1;
                // While waiting, order 0 completes and cascades through 255, recycling slot 0 to 256!
                assert_eq!(q0_waiter(unsafe { (*ring.slot_ptr(0)).q0 }), 3);
                assert_eq!(
                    ring.complete_empty(0x2000, generation, 0, &ops),
                    EmptyResult::PumpedNow
                );
            },
        );
        assert_eq!(tls_reads, 1);
        assert_eq!(waited, 1);
        assert_eq!(ptr, ring.slot_ptr(0));
        assert_eq!(q0_order(unsafe { (*ptr).q0 }), 256);
        assert_eq!(q0_state(unsafe { (*ptr).q0 }), STATE_TURN);
        assert_eq!(ring.oldest_unretired(), 256);
        assert!(ring.can_admit(256));
        assert!(ring.can_admit(511));
        assert!(!ring.can_admit(512));
        assert_eq!(*ops.woken.borrow(), vec![3]);
        assert_eq!(ring.stats().overflow_waits, 1);
    }

    fn acquire_late_own_order(ring: &OrderRing, order: u32) -> *mut OrderSlot {
        ring.acquire_slot(
            order,
            || panic!("late mark acquired a recycled order"),
            |_, _| panic!("same-order mark must not wait"),
        )
    }

    #[test]
    fn p0e_1305466_first_mark_runs_before_scoped_empty_finalize() {
        let ring = OrderRing::new();
        let mgr = 0x3000;
        let generation = ring.init_or_reset(mgr);
        let ops = MockOps::new(9);
        let order = 0;
        let mark = 0xBEEF;
        crate::async_lend::model_scoped_worker(0x5C47, 0x0E, order, || {
            // 0x1305466 -> 0x1F6D521 -> 0x4E39D60 links a graphics first mark.
            let slot = acquire_late_own_order(&ring, order);
            unsafe { (*slot).first_marks = mark };
            assert!(ops.first_marks_seen.borrow().is_empty());
        }, || {
            assert_eq!(ring.complete_empty(mgr, generation, order, &ops), EmptyResult::PumpedNow);
        });
        assert_eq!(*ops.first_marks_seen.borrow(), [mark]);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(0)).q0 }), 256);
        assert_eq!(ring.stats().overflow_waits, 0);
    }

    #[test]
    fn p0b_tail_first_and_last_marks_run_before_head_retires() {
        let ring = OrderRing::new();
        let mgr = 0x3000;
        ring.init_or_reset(mgr);
        let ops = MockOps::new(9);
        let order = 0;
        crate::async_lend::model_scoped_worker(0x5847, 0x0B, order, || {
            // After 0x1258C38, the 0x1258C3D and 0x125903F routes can
            // register first and last marks against the still-owned order.
            let slot = acquire_late_own_order(&ring, order);
            unsafe { (*slot).first_marks = 0xA1 };
            let slot = acquire_late_own_order(&ring, order);
            unsafe { (*slot).last_marks = 0xA2 };
            assert!(ops.sent.borrow().is_empty());
        }, || {
            // Model 0x10E250's TURN arm: its payload is submitted directly
            // before it calls the pump with the selected queue.
            ops.send_chain(mgr, 9, true, 0xB1, 0);
            ring.pump_slot(mgr, order, 9, &ops);
        });
        assert_eq!(*ops.sent.borrow(), [(9, true, 0xB1, 0)]);
        assert_eq!(*ops.first_marks_seen.borrow(), [0xA1]);
        assert_eq!(*ops.last_marks_seen.borrow(), [(9, 0xA2)]);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(0)).q0 }), 256);
        assert_eq!(ring.stats().overflow_waits, 0);
    }

    #[test]
    fn p24_tail_last_marks_survive_dirty_finalize_and_turn_handoff() {
        let ring = OrderRing::new();
        let mgr = 0x3000;
        let generation = ring.init_or_reset(mgr);
        let ops = MockOps::new(9);
        let order = 1;
        crate::async_lend::model_scoped_worker(0x5C47, 0x24, order, || {
            // 0xD3ADCA and 0xD3AE21 both follow the old end at 0xD3ADAE.
            // Model their prepend operations with the second mark as the head.
            let slot = acquire_late_own_order(&ring, order);
            unsafe { (*slot).last_marks = 0xA1 };
            let slot = acquire_late_own_order(&ring, order);
            assert_eq!(unsafe { (*slot).last_marks }, 0xA1);
            unsafe { (*slot).last_marks = 0xA2 };
        }, || {
            // Model 0x10E250's off-turn publication of the closed payload.
            let slot = acquire_late_own_order(&ring, order);
            unsafe {
                (*slot).payload = 0xB2;
                (*slot).q0 = pack_q0(order, STATE_DONE, QUEUE_SENTINEL, 0);
            }
        });
        assert!(ops.sent.borrow().is_empty());
        assert!(ops.last_marks_seen.borrow().is_empty());
        assert_eq!(ring.complete_empty(mgr, generation, 0, &ops), EmptyResult::PumpedNow);
        assert_eq!(*ops.sent.borrow(), [(9, true, 0xB2, 0)]);
        assert_eq!(*ops.last_marks_seen.borrow(), [(9, 0xA2)]);
        assert_eq!(q0_order(unsafe { (*ring.slot_ptr(1)).q0 }), 257);
        assert_eq!(ring.stats().overflow_waits, 0);
    }

    #[test]
    fn duplicate_and_late_completion_are_ignored_cleanly() {
        let ring = OrderRing::new();
        let ops = MockOps::new(8);
        let generation = ring.init_or_reset(0x3000);

        // Slot 5 transitions PENDING -> DONE_EMPTY; second completion reports AlreadyDone.
        assert_eq!(
            ring.complete_empty(0x3000, generation, 5, &ops),
            EmptyResult::MarkedDoneEmpty
        );
        assert_eq!(
            ring.complete_empty(0x3000, generation, 5, &ops),
            EmptyResult::AlreadyDone
        );

        // Complete 0..=4; 0 cascades past 5 too.
        for ow in 1..=4u32 {
            assert_eq!(
                ring.complete_empty(0x3000, generation, ow, &ops),
                EmptyResult::MarkedDoneEmpty
            );
        }
        assert_eq!(
            ring.complete_empty(0x3000, generation, 0, &ops),
            EmptyResult::PumpedNow
        );
        assert_eq!(ring.oldest_unretired(), 6);

        // Late completion for recycled order 0 sees slot holds 256 -> Stale.
        assert_eq!(
            ring.complete_empty(0x3000, generation, 0, &ops),
            EmptyResult::Stale
        );
        assert_eq!(ring.stats().empty_stale, 2);
    }

    #[test]
    fn mixed_first_and_last_marks_preserved_on_empty_completion_and_handoff() {
        let ring = OrderRing::new();
        let ops = MockOps::new(10);
        let generation = ring.init_or_reset(0x4000);

        // Order 1 gets both a graphics first_mark and a last_mark AND a payload, then finishes empty.
        let s1 = ring.slot_ptr(1);
        unsafe {
            (*s1).last_marks = 0xCAFE_0001;
            (*s1).first_marks = 0xBEEF_0002;
            (*s1).payload = 0x1111_2222;
        }
        assert_eq!(
            ring.complete_empty(0x4000, generation, 1, &ops),
            EmptyResult::MarkedDoneEmpty
        );
        // Marks and payload MUST remain intact until predecessor hands off the turn!
        unsafe {
            assert_eq!((*s1).last_marks, 0xCAFE_0001);
            assert_eq!((*s1).first_marks, 0xBEEF_0002);
            assert_eq!((*s1).payload, 0x1111_2222);
        }

        // Order 2 finishes empty with no payload but a last_mark (triggers unpublished_marks counter).
        let s2 = ring.slot_ptr(2);
        unsafe {
            (*s2).last_marks = 0xDEAD_0003;
            (*s2).first_marks = 0xBEEF_0004;
        }
        *ops.unpub_count.borrow_mut() = 1;
        assert_eq!(
            ring.complete_empty(0x4000, generation, 2, &ops),
            EmptyResult::MarkedDoneEmpty
        );

        // Now order 0 completes: cascades through 1 (payload sent with is_done=false, both mark chains processed)
        // and 2 (no payload, unpublished last_mark counted, first_mark processed).
        assert_eq!(
            ring.complete_empty(0x4000, generation, 0, &ops),
            EmptyResult::PumpedNow
        );
        assert_eq!(ring.oldest_unretired(), 3);
        assert_eq!(*ops.sent.borrow(), vec![(10, false, 0x1111_2222, 0)]);
        assert_eq!(*ops.last_marks_seen.borrow(), vec![(10, 0xCAFE_0001)]);
        assert_eq!(*ops.first_marks_seen.borrow(), vec![0xBEEF_0002, 0xBEEF_0004]);
        assert_eq!(ring.stats().unpublished_marks, 1);
    }

    #[test]
    fn multi_wave_generation_reset_drops_stale_completions_and_reuses_slab() {
        let ring = OrderRing::new();
        let ops = MockOps::new(8);

        let g1 = ring.init_or_reset(0x5000);
        let ptr1 = ring.slots_ptr.load(Acquire);
        assert_eq!(
            ring.complete_empty(0x5000, g1, 10, &ops),
            EmptyResult::MarkedDoneEmpty
        );

        // Same manager resets for wave 2 -> reuses slab pointer, advances generation.
        let g2 = ring.init_or_reset(0x5000);
        assert_eq!(g2, g1 + 1);
        assert_eq!(ring.slots_ptr.load(Acquire), ptr1);
        assert_eq!(ring.oldest_unretired(), 0);
        assert_eq!(q0_state(unsafe { (*ring.slot_ptr(10)).q0 }), STATE_PENDING);

        // Stale completion from g1 is rejected cleanly with gen_mismatch.
        assert_eq!(
            ring.complete_empty(0x5000, g1, 10, &ops),
            EmptyResult::GenMismatch
        );
        // Wrong manager pointer also rejected cleanly.
        assert_eq!(
            ring.complete_empty(0x9999, g2, 10, &ops),
            EmptyResult::GenMismatch
        );
        assert_eq!(ring.stats().gen_mismatch, 2);

        // New manager generation allocates a fresh slab bound to the new manager.
        let g3 = ring.init_or_reset(0x6000);
        assert_eq!(g3, g2 + 1);
        assert_ne!(ring.slots_ptr.load(Acquire), 0);
        assert_eq!(
            ring.complete_empty(0x6000, g3, 0, &ops),
            EmptyResult::PumpedNow
        );
    }

    #[test]
    fn partial_send_turn_handoff_submits_chain_exactly_once() {
        let ring = OrderRing::new();
        let ops = MockOps::new(8);
        let generation = ring.init_or_reset(0x7000);
        assert_eq!(generation, 1);

        // Slot 1 is PENDING with a partially submitted command chain payload.
        let s1 = ring.slot_ptr(1);
        let chain_head: u64 = 0xABCD_1000;
        unsafe { (*s1).payload = chain_head };

        // Pump slot 1 while still PENDING: flushes `chain_head` with `is_done=true`,
        // then publishes STATE_TURN with payload cleared to 0 (matching retail 0x4FDFF39).
        ring.pump_slot(0x7000, 1, QUEUE_SENTINEL, &ops);
        assert_eq!(*ops.sent.borrow(), vec![(8, true, chain_head, 0)]);
        unsafe {
            let (q0, payload) = load16(s1 as *mut u64);
            assert_eq!(q0_state(q0), STATE_TURN);
            assert_eq!(q0_queue(q0), 8);
            assert_eq!(payload, 0, "TURN publication must clear payload high half to 0");
        }

        // Now slot 1 finishes DONE with no additional payload appended -> final pump MUST NOT resend!
        unsafe {
            let q0 = (*s1).q0;
            (*s1).q0 = (q0 & 0xFFFF_FF00_FFFF_FFFF) | ((STATE_DONE as u64) << 32);
        }
        ring.pump_slot(0x7000, 1, QUEUE_SENTINEL, &ops);
        assert_eq!(
            *ops.sent.borrow(),
            vec![(8, true, chain_head, 0)],
            "already-submitted chain must never be resent on final pump"
        );
        assert_eq!(ring.oldest_unretired(), 2);
        assert_eq!(q0_order(unsafe { (*s1).q0 }), 1 + RING_SLOTS as u32);
    }

    #[test]
    fn partial_send_retry_watermark_sends_only_new_delta_on_race() {
        let ring = OrderRing::new();
        let generation = ring.init_or_reset(0x8000);
        assert_eq!(generation, 1);

        let s1 = ring.slot_ptr(1);
        let first_head: u64 = 0x1000_0001;
        let second_head: u64 = 0x2000_0002;
        unsafe { (*s1).payload = first_head };

        struct RacyOps {
            slot: *mut OrderSlot,
            second: u64,
            sent: RefCell<Vec<(u8, bool, u64, u64)>>,
        }
        impl RingOps for RacyOps {
            fn pick_queue(&self, _mgr: usize) -> u8 { 9 }
            fn send_chain(&self, _mgr: usize, queue: u8, is_done: bool, head: u64, stop_at: u64) {
                self.sent.borrow_mut().push((queue, is_done, head, stop_at));
                // On the first send, simulate a concurrent append before the TURN CAS executes.
                if stop_at == 0 {
                    unsafe { (*self.slot).payload = self.second };
                }
            }
            fn process_last_marks(&self, _mgr: usize, _queue: u8, _last_marks: u64) {}
            fn count_unpublished_last_marks(&self, _last_marks: u64) -> u64 { 0 }
            fn process_first_marks(&self, _mgr: usize, _first_marks: u64) {}
            fn wake_waiter_id(&self, _mgr: usize, _waiter_id: u8) {}
        }

        let ops = RacyOps {
            slot: s1,
            second: second_head,
            sent: RefCell::new(Vec::new()),
        };
        ring.pump_slot(0x8000, 1, QUEUE_SENTINEL, &ops);
        assert_eq!(
            *ops.sent.borrow(),
            vec![
                (9, true, first_head, 0),
                (9, true, second_head, first_head),
            ],
            "retry must stop at sent_watermark and send only the newly appended delta"
        );
        unsafe {
            let (q0, payload) = load16(s1 as *mut u64);
            assert_eq!(q0_state(q0), STATE_TURN);
            assert_eq!(payload, 0);
        }
    }

    #[test]
    fn patch_bytes_and_xref_encodings_match_retail() {
        assert_eq!(INIT_SLOTS_OLD.len(), 14);
        assert_eq!(ACQUIRE_SLOT_OLD.len(), 15);
        assert_eq!(PUMP_SLOT_OLD.len(), 16);
        assert!(INIT_SLOTS_OLD.len() <= larp_loader::MAX_DISPLACED);
        assert!(ACQUIRE_SLOT_OLD.len() <= larp_loader::MAX_DISPLACED);
        assert!(PUMP_SLOT_OLD.len() <= larp_loader::MAX_DISPLACED);
        assert_eq!(EXPECTED_XREFS.len(), 8);
    }
}
