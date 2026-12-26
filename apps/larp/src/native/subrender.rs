//! The logical CPU count sets the default recorder budget. `LARP_SUBRENDER_WORKERS` (or
//! `LARP_RECORDER_WORKERS`) selects an explicit count, and
//! `LARP_SUBRENDER_CAP` limits it. The native launch count supports 1–5.
//!
//! The title records its parallel render phases on five threads, a count
//! compiled into it: its per-thread data are static arrays of five (by the
//! index byte in the thread's TLS block) or six (by index + flag, the
//! render thread first), addressed from some four thousand instructions,
//! and a setter called off those threads changes all six elements with
//! code written out six times. What is done about each, before the title
//! runs (the arrays first, the count last):
//!
//! 1. Every such array is moved to memory near the image with room behind
//!    it, and every instruction that addresses it is aimed there
//!    (`larp_loader::move_data`, which finds them itself and refuses on
//!    a count the build's table does not give). The first elements stay as
//!    they are laid out, so the title's code for its own five is unchanged.
//! 2. An added thread gets an index byte the build never used
//!    (`larp_game::subrender`, `added`), so its elements lie in that
//!    room, and the title's indexed code serves it as written.
//! 3. The setters that change "all six" are detoured to a thunk that runs
//!    each again for every added element (`larp_loader`, `replay`), from
//!    the first start of the recording threads on.
//! 4. What the title counts or encodes by thread: the count itself, the
//!    index byte a thread is given, the waiter's tag in a task's budget
//!    word (the thread's number, so it stays in four bits), the ranks that
//!    have a page reservation, and the mask of slots its contexts take in
//!    the textures' state records (a byte: eight threads at most). A record
//!    has two pointers for each of five such slots; an added thread's are
//!    kept here, by the record's address (`track_cell`).
//! 5. Arrays inside objects (the particle manager's, the async queue's
//!    events, the render-phase objects' viewports): the object is made
//!    longer and the added elements lie behind its end, or the array is
//!    used at its end. Where the title builds or rewrites an array element
//!    by element, with code written out for five, the added elements are
//!    done right after its last (`larp_loader::call_after`): the same
//!    call, or a copy of the last element where the title makes them alike.
//!
//! Async compute is turned off by the title's own switch: each recording
//! thread would have a second context for it, and the title has twelve
//! track slots for all its contexts (the render thread's and five threads'
//! two each are eleven).
//!
//! After the arrays are moved, a step that fails leaves the title's count
//! at five: the moved arrays alone change nothing it does.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use larp_game::subrender::{Act, By, Fill, Subrender, Table};

use a2_first_tally::Decision;
#[path = "subrender/a2_first_tally.rs"]
mod a2_first_tally;
#[path = "subrender/phase_timing.rs"]
pub(crate) mod phase_timing;

/// The build's recording threads, and the elements it has by slot.
pub(crate) const BUILT: usize = 5;

pub(crate) struct Live {
    pub(crate) table: &'static Subrender,
    pub(crate) base: usize,
    /// Where each of the table's arrays is now.
    pub(crate) homes: Vec<usize>,
    /// The index bytes of the threads added.
    pub(crate) added: &'static [u8],
}

pub(crate) static LIVE: OnceLock<Live> = OnceLock::new();

/// Returns the relocated address of a table moved by `larp_loader::move_data`, if any.
pub(crate) fn moved_table_addr(rva: usize) -> Option<usize> {
    let live = LIVE.get()?;
    let idx = live.table.tables.iter().position(|t| t.rva == rva)?;
    live.homes.get(idx).copied()
}

/// The element of an added thread (its number among the added ones, its
/// index byte) in an array addressed by `by`.
fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

/// The elements the build has in an array, and the elements it gets.
fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

/// The bytes a moved array gets: every row where it is, and the last one
/// as long as the highest element needs.
fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

impl Live {
    /// Calls `each` with the address of every added thread's element in
    /// every row of array `i`, and of the build's last element in that row.
    pub(crate) fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
        let t = &self.table.tables[i];
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            let first = self.homes[i] + row;
            for (k, &index) in self.added.iter().enumerate() {
                each(first + element(t.by, k, index) * t.stride, first + (built - 1) * t.stride);
            }
        }
    }
}

/// Fast non-cryptographic hasher for pointer/tuple keys in `TRACK` shards.
#[derive(Default)]
struct FastHash(u64);

impl std::hash::Hasher for FastHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastHash>>;

const TRACK_SHARDS: usize = 64;
const TRACK_TLS_SLOTS: usize = 512;

#[inline]
fn track_hash(entry: usize) -> usize {
    ((entry >> 6).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize
}

/// The pointers a texture's state record would hold for the queue slots
/// behind the build's five (two for each: `first_use_rec`, `worker_xrec`),
/// by the record's address, sharded across 64 locks. A record's cells are
/// never taken away: the title clears a record it allocates, and so are
/// they then (in place), which lets each recording thread cache `(entry, ptr)`
/// lock-free in TLS forever.
static TRACK: [std::sync::RwLock<Option<FastMap<usize, &'static [std::sync::atomic::AtomicU64; 6]>>>;
    TRACK_SHARDS] = [const { std::sync::RwLock::new(None) }; TRACK_SHARDS];

thread_local! {
    static TRACK_TLS: std::cell::UnsafeCell<[(usize, *const [std::sync::atomic::AtomicU64; 6]); TRACK_TLS_SLOTS]> =
        const { std::cell::UnsafeCell::new([(0, std::ptr::null()); TRACK_TLS_SLOTS]) };
    static LOCAL_SHADOW_VIEWS: std::cell::RefCell<FastMap<(usize, usize, usize), usize>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Where record `entry` keeps pointer `kind` (0, 1) of queue slot `slot`
/// (5 to 7).
pub(crate) extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const std::sync::atomic::AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(5);
    let h = track_hash(entry);
    let tls_slot = h & (TRACK_TLS_SLOTS - 1);
    let cached = TRACK_TLS.with(|cell| {
        // SAFETY: thread-local cell, accessed only inside this non-reentrant
        // leaf function without holding any reference across calls.
        let entry_ref = unsafe { &(*cell.get())[tls_slot] };
        if entry_ref.0 == entry && !entry_ref.1.is_null() {
            Some(entry_ref.1)
        } else {
            None
        }
    });
    if let Some(cells) = cached {
        // SAFETY: `cells` came from a leaked `&'static [AtomicU64; 6]`.
        return unsafe { &(*cells)[at] };
    }
    let shard = &TRACK[h & (TRACK_SHARDS - 1)];
    let cells: &'static [std::sync::atomic::AtomicU64; 6] = if let Some(cells) =
        shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry).copied())
    {
        cells
    } else {
        let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
        *map.get_or_insert_with(Default::default)
            .entry(entry)
            .or_insert_with(|| Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; 6])))
    };
    let ptr = cells as *const [std::sync::atomic::AtomicU64; 6];
    TRACK_TLS.with(|cell| {
        // SAFETY: thread-local cell, single mutable write.
        unsafe { (*cell.get())[tls_slot] = (entry, ptr) };
    });
    &cells[at]
}

/// After the title cleared a record it just allocated (`entry`).
pub(crate) fn track_made(entry: usize, _: usize) {
    let shard = &TRACK[track_hash(entry) & (TRACK_SHARDS - 1)];
    if let Some(cells) = shard.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry)) {
        for cell in cells.iter() {
            cell.store(0, Ordering::Relaxed);
        }
    }
}

/// A view as the title keeps it (`title_tex_view`): the texture at +8, the
/// range of its last transition at +0x12, its descriptor at +0x18.
#[repr(C, align(16))]
struct View([u8; 32]);

/// The view of target `index` of the row at `row` for the thread whose
/// index byte is `scaled / 16`. The title's five views of a target differ
/// in nothing but the range each thread writes before it uses its own
/// (they have one descriptor), and a use begins and ends within one call
/// on one thread: an added thread's is a copy of the first thread's, taken
/// again at every use so that it follows the title's making the views anew.
pub(crate) extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
    let key = (row, scaled >> 4, index);
    let view = LOCAL_SHADOW_VIEWS.with(|cell| {
        let mut map = cell.borrow_mut();
        *map.entry(key)
            .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
    });
    unsafe {
        let first = *((*(row as *const usize) + index * 8) as *const usize);
        std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
    }
    view
}

unsafe extern "C" {
}

// One routine for each of the six instructions (`track_slots`), called in
// its place: the instruction itself for a slot below five, else the same
// on the cell `track_cell` gives. `larp_track_cell` takes the record,
// the slot and the kind on the stack, returns the cell in rax and keeps
// every other register and the flags; the two that clear keep the flags
// themselves, the others stand before a `test` or a `cmp`.
std::arch::global_asm!(
    "
    .globl larp_track_cell
larp_track_cell:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {cell}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view
larp_shadow_view:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {view}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view_r12
larp_shadow_view_r12:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r12, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r12, rax
    popfq
    ret

    .globl larp_shadow_view_r15
larp_shadow_view_r15:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r15, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r15, rax
    popfq
    ret

    .globl larp_track_load_first
larp_track_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov r12, [rax]
    pop rax
    ret

    .globl larp_track_store_first
larp_track_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], r12
    pop rax
    ret

    .globl larp_track_clear_second
larp_track_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    push r13
    push rdi
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl larp_track_load_second
larp_track_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov rbx, [rax]
    pop rax
    ret

    .globl larp_track_store_second
larp_track_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], rbx
    pop rax
    ret

    .globl larp_track_clear_first
larp_track_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    push r14
    push r12
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
);

#[derive(Default)]
struct FrameBatches {
    started: bool,
    fifo_remaining: u8,
}

impl FrameBatches {
    fn begin(&mut self) -> bool {
        self.started = true;
        let fifo = self.fifo_remaining != 0;
        self.fifo_remaining = self.fifo_remaining.saturating_sub(1);
        fifo
    }

    fn reset(&mut self) {
        if self.started {
            self.fifo_remaining = 2;
        }
    }
}

static FRAME_BATCHES: Mutex<FrameBatches> = Mutex::new(FrameBatches { started: false, fifo_remaining: 0 });
static BATCH_FIFO: AtomicBool = AtomicBool::new(false);

static RECORDERS: AtomicU32 = AtomicU32::new(0);
const RESETTING: u32 = u32::MAX;
static RESET_IN_BATCH: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameRole {
    Outside,
    Batch,
    Recording,
    Reset,
}

thread_local! {
    static FRAME_ROLE: std::cell::Cell<FrameRole> = const { std::cell::Cell::new(FrameRole::Outside) };
}

impl FrameRole {
    fn enter(self) {
        match self {
            Self::Recording => {
                while RECORDERS.fetch_update(Ordering::Acquire, Ordering::Relaxed, |n| n.checked_add(1)).is_err() {
                    std::thread::yield_now();
                }
            }
            Self::Reset => {
                while RECORDERS.compare_exchange(0, RESETTING, Ordering::Acquire, Ordering::Relaxed).is_err() {
                    std::thread::yield_now();
                }
            }
            _ => {}
        }
        FRAME_ROLE.set(self);
    }

    fn leave(self) {
        match self {
            Self::Recording => {
                RECORDERS.fetch_sub(1, Ordering::Release);
            }
            Self::Reset => RECORDERS.store(0, Ordering::Release),
            _ => {}
        }
    }

    fn scope<T>(self, f: impl FnOnce() -> T) -> T {
        struct Restore(FrameRole);
        impl Drop for Restore {
            fn drop(&mut self) {
                FRAME_ROLE.get().leave();
                self.0.enter();
            }
        }
        let previous = FRAME_ROLE.get();
        if previous == self {
            return f();
        }
        previous.leave();
        self.enter();
        let _restore = Restore(previous);
        f()
    }
}

pub(crate) fn reset_frame<T>(reset: impl FnOnce() -> T) -> T {
    match FRAME_ROLE.get() {
        FrameRole::Reset => reset(),
        FrameRole::Batch | FrameRole::Recording => {
            RESET_IN_BATCH.store(true, Ordering::Release);
            FrameRole::Reset.scope(reset)
        }
        FrameRole::Outside => {
            let mut batches = FRAME_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
            batches.reset();
            FrameRole::Reset.scope(reset)
        }
    }
}

fn with_frame_batch<T>(batch: impl FnOnce() -> T) -> T {
    if FRAME_ROLE.get() != FrameRole::Outside {
        return FrameRole::Batch.scope(batch);
    }

    struct BatchScope;
    impl Drop for BatchScope {
        fn drop(&mut self) {
            BATCH_FIFO.store(false, Ordering::Release);
        }
    }

    let mut batches = FRAME_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if RESET_IN_BATCH.swap(false, Ordering::AcqRel) {
        batches.reset();
    }
    BATCH_FIFO.store(batches.begin(), Ordering::Release);
    let _scope = BatchScope;
    FrameRole::Batch.scope(batch)
}

/// `frame_run_render_phases` as it was.
pub(crate) static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);
pub(crate) static TRACKED_NATIVE_PHASES: AtomicUsize = AtomicUsize::new(0);

pub(crate) extern "system" fn tracked_native_phases<const TIMED: bool>(list: usize, b: usize, c: usize, d: usize) -> u64 {
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(TRACKED_NATIVE_PHASES.load(Ordering::Acquire)) };
    let _rendering = larp_core::phase::RenderThread::enter();
    with_frame_batch(|| {
        larp_core::phase::run_phases_enter();
        let result = phase_timing::run_wave::<TIMED>(|| original(list, b, c, d));
        larp_core::phase::run_phases_exit();
        result
    })
}

/// In place of `frame_run_render_phases(list)`, whose first call makes the
/// recording threads: before that call, the added threads' elements of the
/// arrays marked so become copies of the build's last one (which no thread
/// has had for its own yet), their wait semaphores are made, and the
/// setters start to run for them too.
pub(crate) extern "system" fn run_phases<const TIMED: bool>(list: usize, b: usize, c: usize, d: usize) -> u64 {
    let _rendering = larp_core::phase::RenderThread::enter();
    with_frame_batch(|| run_expanded_phases::<TIMED>(list, b, c, d))
}

fn run_expanded_phases<const TIMED: bool>(list: usize, b: usize, c: usize, d: usize) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let Some(live) = LIVE.get() else { return };
        let s = live.table;
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Copy {
                // SAFETY: elements of an array of ours, `stride` long each;
                // no thread has an added element's index yet.
                live.added_elements(i, |element, last| unsafe {
                    std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                    for &at in t.fix {
                        let pointer = (element + at) as *mut usize;
                        if let Some(inside) = pointer.read().checked_sub(last).filter(|&inside| inside < t.stride) {
                            pointer.write(element + inside);
                        }
                    }
                });
            }
        }
        // SAFETY: the title's own maker of these semaphores, on its render
        // thread; the table of handles is ours, 16 long.
        let create: extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(live.base + s.semaphore_create) };
        live.added_elements(s.wait_semaphores, |element, _| unsafe { (element as *mut usize).write(create(0)) });
        larp_loader::replay_for(live.added);
    });
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
    let base = LPT_BASE.load(Ordering::Acquire);
    let fifo = BATCH_FIFO.load(Ordering::Acquire);
    let (split, split_3way, split_4way) = if base != 0 && !fifo && lighting_split_installed() {
        inject_lighting_split(list, base)
    } else {
        (false, false, false)
    };
    let p11_split = if base != 0 && !fifo && p11_split_installed() {
        inject_p11_split(list, base)
    } else {
        false
    };
    struct RunPhasesSplitGuard;
    impl Drop for RunPhasesSplitGuard {
        fn drop(&mut self) {
            SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
            SPLIT_3WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
            SPLIT_4WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
            P11_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
            light_sync_release_all();
        }
    }
    SPLIT_ACTIVE_THIS_FRAME.store(split, Ordering::Release);
    SPLIT_3WAY_ACTIVE_THIS_FRAME.store(split_3way, Ordering::Release);
    SPLIT_4WAY_ACTIVE_THIS_FRAME.store(split_4way, Ordering::Release);
    P11_SPLIT_ACTIVE_THIS_FRAME.store(p11_split, Ordering::Release);
    let split_guard = RunPhasesSplitGuard;
    if crate::async_lend::needs_arm_fast() && base != 0 {
        crate::async_lend::ensure_armed_at_scheduler(base);
    }
    larp_core::phase::run_phases_enter();
    let result = phase_timing::run_wave::<TIMED>(|| original(list, b, c, d));
    if crate::async_lend::needs_arm_fast() && base != 0 {
        crate::async_lend::ensure_armed_at_scheduler(base);
    }
    drop(split_guard);
    lpt_flush_pending_wakes();
    larp_core::phase::parity_finish_frame();
    larp_core::phase::run_phases_exit();
    result
}

/// Subrender worker-queue scheduling mode (`LARP_SUBRENDER_LPT`):
/// - `Off`: passthrough FIFO (baseline).
/// - `TopN(n)`: hoist the `n` heaviest independent phases to the front of the
///   parallel batch while keeping remaining tasks in original FIFO order.
/// - `Dynamic`: hoist ALL independent phases with live EMA >= 1.2 ms descending
///   by EMA duration, keeping tiny tasks in FIFO order so `T_submit` stays fed.
/// - `All`: full dynamic LPT (sort all independent phases descending by EMA).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LptMode {
    Off,
    TopN(usize),
    Dynamic,
    All,
}

pub(crate) fn lpt_mode() -> LptMode {
    if BATCH_FIFO.load(Ordering::Acquire) {
        return LptMode::Off;
    }
    static MODE: OnceLock<LptMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_SUBRENDER_LPT") {
        Ok(val) => {
            let s = val.trim().to_ascii_lowercase();
            match s.as_str() {
                "0" | "off" | "false" | "no" => LptMode::Off,
                "all" | "full" => LptMode::All,
                "dyn" | "dynamic" | "auto" => LptMode::Dynamic,
                "top6" => LptMode::TopN(6),
                "1" | "on" | "true" | "top4" => LptMode::TopN(4),
                _ => match s.parse::<usize>() {
                    Ok(0) => LptMode::Off,
                    Ok(n) => LptMode::TopN(n.min(32)),
                    Err(_) => LptMode::Dynamic,
                },
            }
        }
        Err(_) => LptMode::Dynamic,
    })
}

pub(crate) static LPT_BASE: AtomicUsize = AtomicUsize::new(0);
static LPT_PENDING_LEN: AtomicUsize = AtomicUsize::new(0);
pub(crate) static UNLOCK_WAKE_READY: AtomicBool = AtomicBool::new(false);
static mut LPT_PENDING_EVENTS: [usize; 16] = [0; 16];

/// Lock-free EMA duration table (microseconds) for dynamic full-wave LPT.
/// Slots `0..499` = mixed `(pid, fn_rva)` (or `pid & 0x7F` when `LARP_LPT_DYNAMIC_POP=0`);
/// `500..506` = split sub-phases.
const EMA_LIGHT_A: usize = 500;
const EMA_LIGHT_A2: usize = 501;
const EMA_LIGHT_B: usize = 502;
const EMA_LIGHT_C: usize = 503;
const EMA_P11_A: usize = 504;
const EMA_P11_B: usize = 505;
static LPT_EMA_US: [std::sync::atomic::AtomicU32; 512] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 512];

static LPT_WAVE_POPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static ACTIVE_DYN_HOISTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static DYN_HOIST_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DYN_UNREADY_SKIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static INITIAL_HOISTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static WAVE_WORKERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(8);
pub(crate) static LPT_THREADS: AtomicU32 = AtomicU32::new(BUILT as u32);
pub(crate) static CREDIT_HOOKS_READY: AtomicBool = AtomicBool::new(false);
#[path = "../subrender_fast_pop.rs"]
mod fast_pop;
use fast_pop::DYN_HEAVY_US;

fn fast_pop_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    CREDIT_HOOKS_READY.load(Ordering::Relaxed)
        && *ENABLED.get_or_init(|| std::env::var("LARP_SUBRENDER_FAST_POP").as_deref() == Ok("1"))
}

pub(crate) fn log_fast_pop_exit_summary() {
    fast_pop::log_exit(fast_pop_enabled());
}

fn a2_first_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on_switch(std::env::var("LARP_SUBRENDER_A2_FIRST").ok().as_deref()))
}

pub(crate) fn log_a2_first_exit_summary() {
    a2_first_tally::log_exit_summary(a2_first_enabled());
}

fn order_lighting_producer(tasks: &mut [usize], a2: usize, b: usize) -> bool {
    let a2_at = tasks.iter().position(|&task| task == a2);
    let b_at = tasks.iter().position(|&task| task == b);
    if let (Some(a2_at), Some(b_at)) = (a2_at, b_at)
        && b_at < a2_at
    {
        tasks.swap(b_at, a2_at);
        return true;
    }
    false
}

fn parse_default_on_switch(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn a1_first_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on_switch(std::env::var("LARP_LIGHTING_4WAY_A1_FIRST").ok().as_deref()))
}

fn c_after_a1_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_default_on_switch(std::env::var("LARP_LIGHTING_4WAY_C_AFTER_A1").ok().as_deref());
        tracing::info!("lighting split: 4-way Part C waits for Part A1 (LARP_LIGHTING_4WAY_C_AFTER_A1) on={on}");
        on
    })
}

fn part_c_waiting_on_a1(phase: usize, part_c: usize, c_after_a1: bool, a1_pending: bool) -> bool {
    phase == part_c && c_after_a1 && a1_pending
}

#[inline]
fn is_part_c_blocked_on_a1(phase: usize) -> bool {
    let part_c = (&raw const PART_C_PHASE) as usize;
    phase == part_c
        && part_c_waiting_on_a1(
            phase,
            part_c,
            c_after_a1_enabled(),
            PART_A1_PENDING.load(Ordering::Acquire),
        )
}

fn order_lighting_first(tasks: &mut [usize], first: usize) {
    if let Some(at) = tasks.iter().position(|&task| task == first) {
        tasks[..=at].rotate_right(1);
    }
}

fn hoist_room(workers: u32, active: u32) -> usize {
    workers.saturating_sub(2).saturating_sub(active) as usize
}

fn wave_workers(pending: usize, threads: u32) -> u32 {
    pending.min(threads as usize).min(8) as u32
}

fn begin_wave_credits(
    active: &AtomicU32,
    initial: &AtomicU32,
    wave_workers: &AtomicU32,
    previous_pops: u32,
    workers: u32,
    credit_tracking: bool,
) -> (usize, usize) {
    wave_workers.store(workers, Ordering::Relaxed);
    if !credit_tracking {
        initial.store(0, Ordering::Relaxed);
        active.store(0, Ordering::Release);
        return (0, 0);
    }
    let carried = initial.load(Ordering::Relaxed).saturating_sub(previous_pops);
    initial.store(carried, Ordering::Relaxed);
    (hoist_room(workers, active.load(Ordering::Acquire)), carried as usize)
}

fn initial_hoist_limit(mode: LptMode, cap_hoist: usize, room: usize) -> usize {
    match mode {
        LptMode::Off => 0,
        LptMode::TopN(n) => n.min(room),
        LptMode::Dynamic | LptMode::All => cap_hoist.min(room),
    }
}

fn grant_initial_credits(active: &AtomicU32, initial: &AtomicU32, hoisted: u32, credit_tracking: bool) {
    if credit_tracking && hoisted > 0 {
        initial.fetch_add(hoisted, Ordering::Relaxed);
        active.fetch_add(hoisted, Ordering::AcqRel);
    }
}

fn release_credit(active: &AtomicU32) {
    let _ = active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some(v.saturating_sub(1)));
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PopCredit {
    InheritInitial,
    Fifo,
    MayHoist,
}

fn pop_credit(pop_idx: u32, initial: u32, workers: u32, active: u32, count: usize) -> PopCredit {
    if pop_idx < initial {
        PopCredit::InheritInitial
    } else if count <= 1 || count > 120 || pop_idx < workers || hoist_room(workers, active) == 0 {
        PopCredit::Fifo
    } else {
        PopCredit::MayHoist
    }
}

#[cfg(test)]
mod hoist_credit_tests {
    use super::*;

    struct Credits {
        active: AtomicU32,
        initial: AtomicU32,
        workers: AtomicU32,
        pops: u32,
    }

    impl Credits {
        fn new() -> Self {
            Self { active: AtomicU32::new(0), initial: AtomicU32::new(0), workers: AtomicU32::new(8), pops: 0 }
        }

        fn start_wave(&mut self, mode: LptMode, cap_hoist: usize, workers: u32, tracking: bool) -> usize {
            let (room, _) = begin_wave_credits(&self.active, &self.initial, &self.workers, self.pops, workers, tracking);
            self.pops = 0;
            let hoisted = initial_hoist_limit(mode, cap_hoist, room);
            grant_initial_credits(&self.active, &self.initial, hoisted as u32, tracking);
            hoisted
        }

        fn pop(&mut self, count: usize) -> PopCredit {
            let credit = pop_credit(
                self.pops,
                self.initial.load(Ordering::Relaxed),
                self.workers.load(Ordering::Relaxed),
                self.active.load(Ordering::Acquire),
                count,
            );
            self.pops += 1;
            if credit == PopCredit::MayHoist {
                self.active.fetch_add(1, Ordering::AcqRel);
            }
            credit
        }

        fn finish_hoisted(&self) {
            release_credit(&self.active);
        }

        fn active(&self) -> u32 {
            self.active.load(Ordering::Acquire)
        }
    }

    #[test]
    fn fifo_workers_cannot_hoist_while_six_initial_hoists_run() {
        let mut c = Credits::new();
        assert_eq!(c.start_wave(LptMode::Dynamic, 6, 8, true), 6);
        for _ in 0..6 {
            assert_eq!(c.pop(40), PopCredit::InheritInitial);
        }
        assert_eq!(c.pop(34), PopCredit::Fifo);
        assert_eq!(c.pop(33), PopCredit::Fifo);
        assert_eq!(c.active(), 6);
        assert_eq!(hoist_room(8, c.active()), 0);
        assert_eq!(c.pop(32), PopCredit::Fifo);
        assert_eq!(c.pop(31), PopCredit::Fifo);
        assert_eq!(c.active(), 6);
    }

    #[test]
    fn one_finished_initial_hoist_frees_exactly_one_dynamic_hoist() {
        let mut c = Credits::new();
        c.start_wave(LptMode::Dynamic, 6, 8, true);
        for _ in 0..8 {
            c.pop(40);
        }
        c.finish_hoisted();
        assert_eq!(c.active(), 5);
        assert_eq!(hoist_room(8, c.active()), 1);
        assert_eq!(c.pop(30), PopCredit::MayHoist);
        assert_eq!(c.active(), 6);
        assert_eq!(c.pop(29), PopCredit::Fifo);
        assert_eq!(c.active(), 6);
    }

    #[test]
    fn a_single_queued_task_still_inherits_its_initial_credit() {
        assert_eq!(pop_credit(0, 1, 8, 1, 1), PopCredit::InheritInitial);
        assert_eq!(pop_credit(1, 2, 8, 2, 1), PopCredit::InheritInitial);
        assert_eq!(pop_credit(2, 6, 8, 6, 121), PopCredit::InheritInitial);
        assert_eq!(pop_credit(1, 1, 8, 1, 1), PopCredit::Fifo);
        assert_eq!(pop_credit(9, 0, 8, 0, 121), PopCredit::Fifo);
    }

    #[test]
    fn unpopped_initial_hoists_keep_their_credits_into_the_next_wave() {
        let mut c = Credits::new();
        c.start_wave(LptMode::Dynamic, 6, 8, true);
        for _ in 0..4 {
            assert_eq!(c.pop(40), PopCredit::InheritInitial);
        }
        c.finish_hoisted();
        c.finish_hoisted();
        assert_eq!(c.active(), 4);
        assert_eq!(c.start_wave(LptMode::Dynamic, 6, 8, true), 2);
        assert_eq!(c.active(), 6);
        assert_eq!(c.initial.load(Ordering::Relaxed), 4);
        for _ in 0..4 {
            assert_eq!(c.pop(40), PopCredit::InheritInitial);
        }
        for _ in 4..10 {
            assert_eq!(c.pop(30), PopCredit::Fifo);
        }
        assert_eq!(c.active(), 6);

        let mut d = Credits::new();
        d.start_wave(LptMode::Dynamic, 6, 8, true);
        assert_eq!(d.pop(40), PopCredit::InheritInitial);
        d.finish_hoisted();
        assert_eq!(d.active(), 5);
        assert_eq!(d.start_wave(LptMode::TopN(4), 6, 8, true), 1);
        assert_eq!(d.active(), 6);
        assert_eq!(d.initial.load(Ordering::Relaxed), 6);
        for _ in 0..6 {
            assert_eq!(d.pop(40), PopCredit::InheritInitial);
        }
        assert_eq!(d.pop(34), PopCredit::Fifo);
    }

    #[test]
    fn displaced_inherit_initial_head_reconciles_active_credits_to_zero() {
        let active = AtomicU32::new(0);
        let initial = AtomicU32::new(0);
        let wave_workers = AtomicU32::new(8);
        let wave_pops = AtomicU32::new(0);

        let (room, _) = begin_wave_credits(&active, &initial, &wave_workers, 0, 8, true);
        assert!(room >= 2);
        grant_initial_credits(&active, &initial, 2, true);
        assert_eq!(active.load(Ordering::Acquire), 2);

        // Pop 0 sees InheritInitial, then head is replaced during fallback/promotion.
        assert_eq!(
            pop_credit(wave_pops.load(Ordering::Relaxed), initial.load(Ordering::Relaxed), 8, active.load(Ordering::Acquire), 8),
            PopCredit::InheritInitial
        );
        assert!(reconcile_displaced_pop_credit(
            PendingHoistCredit::InheritInitial,
            &wave_pops,
            &initial,
            &active,
        ));
        assert_eq!(active.load(Ordering::Acquire), 1);
        assert_eq!(wave_pops.load(Ordering::Relaxed), 1);

        // Pop 1 sees InheritInitial, then two concurrent waiters both return WaitedThenPicked:
        // only the pop consuming slot 1 releases the remaining prepaid credit; no double release.
        assert!(reconcile_displaced_pop_credit(
            PendingHoistCredit::InheritInitial,
            &wave_pops,
            &initial,
            &active,
        ));
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert!(!reconcile_displaced_pop_credit(
            PendingHoistCredit::InheritInitial,
            &wave_pops,
            &initial,
            &active,
        ));
        assert_eq!(active.load(Ordering::Acquire), 0);
    }

    #[test]
    fn wave_boundary_and_release_never_underflow() {
        let d = Credits::new();
        d.initial.store(3, Ordering::Relaxed);
        d.active.store(5, Ordering::Release);
        assert_eq!(begin_wave_credits(&d.active, &d.initial, &d.workers, 9, 8, true), (1, 0));
        assert_eq!(d.active(), 5);
        assert_eq!(d.initial.load(Ordering::Relaxed), 0);

        d.initial.store(4, Ordering::Relaxed);
        assert_eq!(begin_wave_credits(&d.active, &d.initial, &d.workers, 0, 8, false), (0, 0));
        assert_eq!(d.active(), 0);
        assert_eq!(d.initial.load(Ordering::Relaxed), 0);

        d.finish_hoisted();
        assert_eq!(d.active(), 0);
        d.active.store(1, Ordering::Release);
        d.finish_hoisted();
        d.finish_hoisted();
        assert_eq!(d.active(), 0);
    }

    #[test]
    fn running_hoists_from_the_last_wave_shrink_the_next_waves_room() {
        let mut c = Credits::new();
        c.start_wave(LptMode::Dynamic, 6, 8, true);
        for _ in 0..8 {
            c.pop(40);
        }
        assert_eq!(c.start_wave(LptMode::Dynamic, 6, 8, true), 0);
        assert_eq!(c.active(), 6);
        for _ in 0..3 {
            c.finish_hoisted();
        }
        assert_eq!(c.start_wave(LptMode::TopN(4), 6, 8, true), 3);
        assert_eq!(c.active(), 6);
    }

    #[test]
    fn every_mode_and_worker_count_keeps_two_fifo_workers() {
        let modes = [LptMode::TopN(4), LptMode::TopN(6), LptMode::TopN(32), LptMode::Dynamic, LptMode::All];
        for workers in 5..=8u32 {
            for mode in modes {
                for cap_hoist in [5, 6, 7, 128] {
                    for tracking in [true, false] {
                        let mut c = Credits::new();
                        c.active.store(3, Ordering::Release);
                        let hoisted = c.start_wave(mode, cap_hoist, workers, tracking) as u32;
                        if tracking {
                            assert!(3 + hoisted <= workers - 2, "{mode:?} cap={cap_hoist} workers={workers}");
                        } else {
                            assert_eq!(hoisted, 0, "{mode:?} cap={cap_hoist} workers={workers}");
                        }
                        for _ in 0..3 * workers {
                            c.pop(60);
                            assert!(c.active() <= workers - 2, "{mode:?} cap={cap_hoist} workers={workers}");
                        }
                    }
                }
            }
            for active in 0..=workers {
                for pop_idx in 0..2 * workers {
                    if pop_credit(pop_idx, 0, workers, active, 60) == PopCredit::MayHoist {
                        assert!(active < workers - 2);
                    }
                }
            }
        }
        for threads in 5..=8u32 {
            for pending in 0..=16 {
                assert!(wave_workers(pending, threads) <= threads);
            }
            assert_eq!(wave_workers(2 * threads as usize, threads), threads);
        }
        assert_eq!(wave_workers(3, 8), 3);
        assert_eq!(initial_hoist_limit(LptMode::Off, 128, 6), 0);
        assert_eq!(initial_hoist_limit(LptMode::All, 128, 6), 6);
    }
}

#[cfg(test)]
#[test]
fn four_way_lighting_takes_part_a1_first_and_keeps_the_others_in_order() {
    let mut tasks = [13, 22, 17, 12, 93];
    order_lighting_first(&mut tasks, 12);
    assert_eq!(tasks, [12, 13, 22, 17, 93]);
    order_lighting_first(&mut tasks, 12);
    assert_eq!(tasks, [12, 13, 22, 17, 93], "already first");
    order_lighting_first(&mut tasks, 93);
    assert_eq!(tasks, [93, 12, 13, 22, 17], "from the tail");
    order_lighting_first(&mut tasks, 27);
    assert_eq!(tasks, [93, 12, 13, 22, 17]);
    let mut batch = [99, 20 /* B */, 30 /* A2 */, 10 /* A1 */, 40 /* C */];
    order_lighting_producer(&mut batch, 30, 20);
    order_lighting_first(&mut batch, 10);
    assert_eq!(batch, [10, 99, 30, 20, 40]);
}

#[cfg(test)]
#[test]
fn four_way_lighting_runs_the_producer_first_when_both_tasks_are_queued() {
    let mut tasks = [13, 22, 17, 12, 93];
    assert!(order_lighting_producer(&mut tasks, 12, 22));
    assert_eq!(tasks, [13, 12, 17, 22, 93]);
    assert!(!order_lighting_producer(&mut tasks, 12, 22), "already ordered");
    assert!(!order_lighting_producer(&mut tasks, 12, 27), "no consumer queued");
    assert_eq!(tasks, [13, 12, 17, 22, 93]);
    for workers in 5..=8 {
        let room = hoist_room(workers, 0);
        assert_eq!(room, (workers - 2) as usize);
        assert_eq!(hoist_room(workers, room as u32), 0);
        assert_eq!(hoist_room(workers, room as u32 - 1), 1);
    }
}

thread_local! {
    static TLS_DYN_HOISTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TLS_B_BLOCKED_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn lpt_dynamic_pop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_LPT_DYNAMIC_POP").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!("perf: dynamic ready-aware subrender pop + collision-free EMA (LARP_LPT_DYNAMIC_POP) on={on}");
        on
    })
}

#[inline]
fn lpt_ema_update(slot: usize, dt_us: u32) {
    let clamped = dt_us.min(50_000);
    let cell = &LPT_EMA_US[slot & 0x1FF];
    let old = cell.load(Ordering::Relaxed);
    let next = if old == 0 {
        clamped
    } else {
        ((old as u64 * 7 + clamped as u64) >> 3) as u32
    };
    fast_pop::store_weight(cell, next, fast_pop_enabled());
}

#[inline]
fn lpt_ema_slot(phase: usize, base: usize, fn_ptr: usize, pid: u32) -> usize {
    if phase == (&raw const PART_A2_PHASE) as usize {
        EMA_LIGHT_A2
    } else if phase == (&raw const PART_B_PHASE) as usize {
        EMA_LIGHT_B
    } else if phase == (&raw const PART_C_PHASE) as usize {
        EMA_LIGHT_C
    } else if phase == (&raw const P11_B_PHASE) as usize {
        EMA_P11_B
    } else {
        let fn_rva = fn_ptr.wrapping_sub(base);
        if fn_rva == 0x015b_4aa0 && SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_LIGHT_A
        } else if fn_rva == 0x0125_8ad0 && P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_P11_A
        } else if lpt_dynamic_pop_enabled() {
            let h = ((pid as usize).wrapping_mul(0x9E37_79B9) ^ (fn_rva >> 4).wrapping_mul(0x85EB_CA6B)) >> 4;
            h % 499
        } else {
            (pid as usize) & 0x7F
        }
    }
}

/// Empirical open-world CPU weights (units of ~0.1 ms, used as frame-0 seed
/// before live EMA populates) for independent (`dep_sem == 0`) parallel phases.
#[inline]
fn lpt_phase_weight(pid: u32, fn_rva: usize) -> u16 {
    match fn_rva {
        0x015b_4aa0 => 230, // pid=1  lighting
        0x0125_8ad0 => 100, // pid=11 scene/water/SSR (~9.96 ms unsplit)
        0x00f0_8d20 => 95,  // pid=76 (~9.48 ms)
        0x0111_c540 => match pid {
            25 => 92, // pid=25 (~9.17 ms)
            24 => 62, // pid=24 (~6.19 ms)
            _ => 37,  // pid=23 (~3.66 ms)
        },
        0x0093_cd10 => 79,  // pid=78 (~7.90 ms)
        0x00dc_0120 => 59,  // pid=69 (~5.93 ms)
        0x00fd_2d80 => 57,  // pid=67 (~5.73 ms)
        0x0047_df60 => if pid == 84 { 55 } else { 25 },
        0x004a_db60 => 41,  // pid=15 postfx (~4.13 ms)
        0x0135_3d40 => 36,  // pid=65 (~3.62 ms)
        0x00d3_ac60 => 34,  // pid=36 (~3.43 ms)
        0x00c0_2530 => 30,  // pid=58
        0x0130_4dd0 => 28,  // pid=14
        0x011c_e190 => 25,  // pid=74
        0x0107_cbb0 => 24,  // pid=18
        0x0115_44b0 => 22,  // pid=13
        0x0122_d9c0 => 20,  // pid=42
        0x00d0_1b10 => 19,  // pid=81
        0x0065_7280 => 14,  // pid=21 paraboloid shadows
        _ => 0,
    }
}

#[inline]
fn lpt_flush_pending_wakes() {
    let n = LPT_PENDING_LEN.swap(0, Ordering::AcqRel);
    if n == 0 {
        return;
    }
    let base = LPT_BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    // SAFETY: `base + 0x5930` is the title's `SetEvent` wrapper; `LPT_PENDING_EVENTS`
    // is only written/read on the single Render thread inside `run_phases`.
    unsafe {
        let set_event: extern "system" fn(usize) -> usize = std::mem::transmute(base + 0x5930);
        for i in 0..n.min(16) {
            let ev = LPT_PENDING_EVENTS[i];
            if ev != 0 {
                set_event(ev);
            }
        }
    }
}

/// Replaces `0x43c407a: call 0x5930` (`SetEvent(worker[i].start_event)` on the
/// first parallel task of a batch). Defers worker wakeups until all parallel
/// tasks of the batch have been pushed into the ring queue.
pub(crate) extern "system" fn lpt_defer_wake(event: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    if lpt_mode() == LptMode::Off || base == 0 {
        let set_event: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x5930) };
        return set_event(event);
    }
    let idx = LPT_PENDING_LEN.load(Ordering::Relaxed);
    if idx < 16 {
        // SAFETY: only called from the Render thread inside `run_phases`.
        unsafe {
            LPT_PENDING_EVENTS[idx] = event;
        }
        LPT_PENDING_LEN.store(idx + 1, Ordering::Release);
        1
    } else {
        let set_event: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x5930) };
        set_event(event)
    }
}

/// Replaces `0x43c3b41: call 0x4e9b640` (`lock(queue_mutex)` at the start of
/// the NULL-sentinel flush loop). While holding the queue mutex (before any
/// worker has popped a task), reorders the queued parallel batch in-place
/// (without changing the GPU submission array order) and wakes the deferred
/// worker `start_event`s.
pub(crate) extern "system" fn lpt_lock_and_wake(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x4e9b640` is the queue mutex lock function.
    let lock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x4E9_B640) };
    let res = lock_fn(mutex);

    if crate::async_lend::is_armed_fast() && base != 0 {
        // Capture eligible producer entries independently of deferred wakes so strict FIFO
        // (`lpt_mode() == Off`, where `pending == 0`) still populates oldest-in-order reserve tracking.
        // SAFETY: we exclusively hold `queue_mutex` at the start of the flush loop.
        unsafe {
            let ring = (base + 0x9C3_BA30) as *const usize;
            let read_idx = ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize;
            let count = ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize;
            if count > 0 && count <= 128 {
                let bounded = (0..count).take_while(|&j| ring.add((read_idx + 1 + j) & 127).read() != 0).count();
                crate::async_lend::record_wave_order(base, read_idx, bounded);
            }
        }
    }

    let pending = LPT_PENDING_LEN.load(Ordering::Acquire);
    if pending == 0 || base == 0 {
        return res;
    }
    let previous_pops = LPT_WAVE_POPS.swap(0, Ordering::AcqRel);
    let credit_tracking = CREDIT_HOOKS_READY.load(Ordering::Relaxed);
    let fast = fast_pop_enabled() && lpt_dynamic_pop_enabled();
    let workers = wave_workers(pending, LPT_THREADS.load(Ordering::Relaxed));
    let (room, carried) = begin_wave_credits(
        &ACTIVE_DYN_HOISTED,
        &INITIAL_HOISTS,
        &WAVE_WORKERS,
        previous_pops,
        workers,
        credit_tracking,
    );
    if fast {
        fast_pop::clear();
    }
    if SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
        a2_first_tally::QUEUE.wave(SPLIT_EPOCH.load(Ordering::Acquire));
    }

    let mode = lpt_mode();
    let a1_first = a1_first_enabled() && SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    if mode != LptMode::Off && (room > 0 || a2_first_enabled() || a1_first) {
        // SAFETY: we exclusively hold `queue_mutex` and workers have not yet been woken.
        unsafe {
            let ring = (base + 0x9C3_BA30) as *mut usize;
            let write_idx = ((base + 0x9C3_BE48) as *const u32).read_volatile() as usize;
            let read_idx = ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize;
            let count = ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize;

            if count > 1 && count <= 120 && (read_idx + count) % 128 == write_idx % 128 {
                let bounded = (0..count).take_while(|&j| ring.add((read_idx + 1 + j) & 127).read() != 0).count();
                let pinned = carried.min(bounded);
                let read_idx = read_idx + pinned;
                let count = bounded - pinned;
                let mut tasks: [(usize, u32, u8); 128] = [(0, 0, 0); 128];
                let use_ema = matches!(mode, LptMode::Dynamic | LptMode::All);
                // `LARP_LPT_HOIST_DEP`:
                //   "0"/"off"  -> never hoist `dep_sem != 0` phases
                //   "cap6"     -> hoist ready `dep_sem != 0` phases but cap total hoisted
                //                 ahead of FIFO task[0] to 6 (keeping 2 workers draining FIFO!)
                //   "ready"    -> hoist all ready (`sem_val < 0`) `dep_sem != 0` phases
                static DEP_CFG: OnceLock<(bool, usize, &'static str)> = OnceLock::new();
                let &(allow_dep, cap_hoist, dep_mode_name) = DEP_CFG.get_or_init(|| {
                    let s = std::env::var("LARP_LPT_HOIST_DEP")
                        .ok()
                        .unwrap_or_else(|| "cap6".to_string())
                        .trim()
                        .to_ascii_lowercase();
                    match s.as_str() {
                        "0" | "off" | "false" | "no" => (false, 128, "off"),
                        "cap5" => (true, 5, "cap5"),
                        "cap7" => (true, 7, "cap7"),
                        "ready" => (true, 128, "ready"),
                        _ => (true, 6, "cap6"),
                    }
                });
                let limit = initial_hoist_limit(mode, cap_hoist, room);
                let mut dep_total = 0u32;
                let mut dep_ready = 0u32;
                let mut dep_neg = 0u32;
                let mut dep_zero = 0u32;
                let mut dep_pos = 0u32;
                for j in 0..count {
                    let ptr = ring.add((read_idx + 1 + j) % 128).read();
                    let weight: u32 = if ptr != 0 {
                        let phase = (ptr as *const usize).read();
                        if phase != 0 {
                            let dep_sem = (phase as *const usize).read();
                            let is_ready = if dep_sem == 0 {
                                true
                            } else {
                                dep_total += 1;
                                let sem_val = (*(dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire);
                                if sem_val < 0 {
                                    dep_neg += 1;
                                    dep_ready += 1;
                                    allow_dep
                                } else if sem_val == 0 {
                                    dep_zero += 1;
                                    false
                                } else {
                                    dep_pos += 1;
                                    false
                                }
                            };
                            if is_ready {
                                let fn_ptr = ((phase + 0x08) as *const usize).read();
                                let pid = ((phase + 0x1C) as *const u32).read();
                                if (phase == (&raw const P11_B_PHASE) as usize
                                    && !P11_READY_FAST.load(Ordering::Acquire))
                                    || is_part_c_blocked_on_a1(phase)
                                {
                                    0
                                } else {
                                    let ema = if use_ema {
                                        let slot = lpt_ema_slot(phase, base, fn_ptr, pid);
                                        LPT_EMA_US[slot].load(Ordering::Relaxed)
                                    } else {
                                        0
                                    };
                                    if ema > 0 {
                                        ema
                                    } else if phase == (&raw const PART_A2_PHASE) as usize {
                                        6_000
                                    } else if phase == (&raw const PART_B_PHASE) as usize {
                                        if SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 7_500 } else { 22_500 }
                                    } else if phase == (&raw const PART_C_PHASE) as usize {
                                        5_500
                                    } else if phase == (&raw const P11_B_PHASE) as usize {
                                        5_200
                                    } else {
                                        let fn_rva = fn_ptr.wrapping_sub(base);
                                        if fn_rva == 0x015b_4aa0 && SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                                            5_000
                                        } else if fn_rva == 0x015b_4aa0 && SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                                            11_000
                                        } else if fn_rva == 0x0125_8ad0 && P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                                            4_800
                                        } else {
                                            u32::from(lpt_phase_weight(pid, fn_rva)) * 100
                                        }
                                    }
                                }
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    tasks[j] = (ptr, weight, j as u8);
                }
                static DEP_LOG_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if dep_total > 0 {
                    let n = DEP_LOG_N.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n == 5 || n == 200 || n == 2000 {
                        tracing::info!(
                            "subrender LPT dep_sem stats (wave {n}): count={count} dep_total={dep_total} neg={dep_neg} zero={dep_zero} pos={dep_pos} ready={dep_ready} p11_split={} mode={dep_mode_name} dyn_hoists={} unready_skips={}",
                            P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed),
                            DYN_HOIST_COUNT.load(Ordering::Relaxed),
                            DYN_UNREADY_SKIP.load(Ordering::Relaxed),
                        );
                    }
                }

                let mut out: [usize; 128] = [0; 128];
                let mut initial = 0;
                match mode {
                    LptMode::Off => {}
                    LptMode::Dynamic | LptMode::All => {
                        // Hoist heavy ready phases (>= 1.2 ms EMA) descending, optionally
                        // capped to `cap_hoist` ahead of FIFO task[0] so at least 2 workers
                        // always drain FIFO from t=0 (preventing any hidden FIFO dep stall).
                        const HEAVY_US: u32 = 1_200;
                        let mut heavy: [(usize, u32, u8); 128] = [(0, 0, 0); 128];
                        let mut heavy_n = 0usize;
                        for j in 0..count {
                            if tasks[j].1 >= HEAVY_US {
                                heavy[heavy_n] = tasks[j];
                                heavy_n += 1;
                            }
                        }
                        heavy[..heavy_n].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
                        let take_n = heavy_n.min(limit);
                        initial = take_n;
                        let mut chosen = [false; 128];
                        let mut out_len = 0usize;
                        for j in 0..take_n {
                            chosen[heavy[j].2 as usize] = true;
                            out[out_len] = heavy[j].0;
                            out_len += 1;
                        }
                        for j in 0..count {
                            if !chosen[j] {
                                out[out_len] = tasks[j].0;
                                out_len += 1;
                            }
                        }
                    }
                    LptMode::TopN(_) => {
                        let mut chosen = [false; 128];
                        let mut out_len = 0usize;
                        for _ in 0..limit.min(count) {
                            let mut best_j: Option<usize> = None;
                            let mut best_w = 0u32;
                            for j in 0..count {
                                if !chosen[j] && tasks[j].1 > best_w {
                                    best_w = tasks[j].1;
                                    best_j = Some(j);
                                }
                            }
                            let Some(bj) = best_j else { break };
                            chosen[bj] = true;
                            out[out_len] = tasks[bj].0;
                            out_len += 1;
                        }
                        initial = out_len;
                        for j in 0..count {
                            if !chosen[j] {
                                out[out_len] = tasks[j].0;
                                out_len += 1;
                            }
                        }
                    }
                }

                if a2_first_enabled() && SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                    let mut a2 = None;
                    let mut b = None;
                    for &(task, weight, _) in &tasks[..count] {
                        if weight == 0 {
                            continue;
                        }
                        let phase = (task as *const usize).read();
                        if phase == (&raw const PART_A2_PHASE) as usize {
                            a2 = Some(task);
                        } else if phase == (&raw const PART_B_PHASE) as usize {
                            b = Some(task);
                        }
                    }
                    if let (Some(a2), Some(b)) = (a2, b)
                        && order_lighting_producer(&mut out[..count], a2, b)
                    {
                        a2_first_tally::QUEUE.decided(SPLIT_EPOCH.load(Ordering::Acquire), Decision::InitialSwap);
                    }
                }
                if a1_first {
                    let lighting = base + 0x015B_4AA0;
                    let a1 = tasks[..count].iter().map(|t| t.0).find(|&task| {
                        if task == 0 {
                            return false;
                        }
                        let phase = (task as *const usize).read();
                        phase != 0
                            && phase != (&raw const PART_A2_PHASE) as usize
                            && phase != (&raw const PART_B_PHASE) as usize
                            && phase != (&raw const PART_C_PHASE) as usize
                            && ((phase + 0x08) as *const usize).read() == lighting
                            && ((phase + 0x1C) as *const u32).read() == 1
                    });
                    if let Some(a1) = a1 {
                        order_lighting_first(&mut out[..count], a1);
                    }
                }
                grant_initial_credits(&ACTIVE_DYN_HOISTED, &INITIAL_HOISTS, initial as u32, credit_tracking);

                for j in 0..count {
                    ring.add((read_idx + 1 + j) % 128).write(out[j]);
                }
            }
        }
    }

    WakeAfterUnlock::current().at_lock(lpt_flush_pending_wakes);
    res
}

pub(crate) fn unlock_wake_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SUBRENDER_UNLOCK_WAKE").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

#[derive(Clone, Copy)]
struct WakeAfterUnlock(bool);

impl WakeAfterUnlock {
    fn current() -> Self {
        Self(UNLOCK_WAKE_READY.load(Ordering::Acquire))
    }

    fn at_lock(self, flush: impl FnOnce()) {
        if !self.0 {
            flush();
        }
    }
}

fn release_then_flush<R>(release: impl FnOnce() -> R, flush: impl FnOnce()) -> R {
    let res = release();
    flush();
    res
}

pub(crate) extern "system" fn lpt_unlock_and_wake(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    let unlock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x4E9_B630) };
    release_then_flush(|| unlock_fn(mutex), lpt_flush_pending_wakes)
}

/// Computes the ready status and EMA/seed weight (microseconds) for a queued phase object.
#[inline]
unsafe fn lpt_eval_phase(phase: usize, base: usize, use_ema: bool, weigh_blocked: bool) -> (bool, u32) {
    unsafe {
        if phase == 0 {
            return (true, 0);
        }
        let dep_sem = (phase as *const usize).read();
        let ready = (if dep_sem == 0 {
            true
        } else {
            (*(dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) < 0
        }) && (phase != (&raw const P11_B_PHASE) as usize || P11_READY_FAST.load(Ordering::Acquire))
            && !is_part_c_blocked_on_a1(phase);
        if !ready && !weigh_blocked {
            return (false, 0);
        }
        let fn_ptr = ((phase + 0x08) as *const usize).read();
        let pid = ((phase + 0x1C) as *const u32).read();
        let ema = if use_ema {
            let slot = lpt_ema_slot(phase, base, fn_ptr, pid);
            LPT_EMA_US[slot].load(Ordering::Relaxed)
        } else {
            0
        };
        let w = if ema > 0 {
            ema
        } else if phase == (&raw const PART_A2_PHASE) as usize {
            6_000
        } else if phase == (&raw const PART_B_PHASE) as usize {
            if SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 7_500 } else { 22_500 }
        } else if phase == (&raw const PART_C_PHASE) as usize {
            5_500
        } else if phase == (&raw const P11_B_PHASE) as usize {
            5_200
        } else {
            let fn_rva = fn_ptr.wrapping_sub(base);
            if fn_rva == 0x015b_4aa0 && SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                5_000
            } else if fn_rva == 0x015b_4aa0 && SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                11_000
            } else if fn_rva == 0x0125_8ad0 && P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                4_800
            } else {
                u32::from(lpt_phase_weight(pid, fn_rva)) * 100
            }
        };
        (ready, w)
    }
}

/// Replaces `0x43c42ac: call 0x4e9b640` (`lock(queue_mutex)` in the subrender worker pop loop).
/// While holding `queue_mutex`, if a heavy phase whose `dep_sem` was still unready at wave start
/// (e.g. RT BVH `phase=78`, `phase=67/69/76`, `phase=11`) has now become ready (`*dep_sem < 0`),
/// rotates it to the ring head so this worker pops it immediately instead of leaving it stranded
/// at the tail of FIFO. Keeps at least 2 of 8 workers draining strict FIFO (`ACTIVE_DYN_HOISTED < 6`)
/// and never swaps across a NULL wave sentinel.
pub(crate) fn is_task_ready_for_lend(task: usize, base: usize) -> bool {
    if task == 0 || base == 0 {
        return false;
    }
    // SAFETY: caller holds `queue_mutex`; `task` is a live ring entry.
    unsafe {
        let phase = (task as *const usize).read();
        lpt_eval_phase(phase, base, false, false).0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingHoistCredit {
    None,
    CountPopOnly,
    KeptHeadA2,
    InheritInitial,
    DynamicHoist { a2_steered: bool, unready_skip: bool },
}

/// Reconciles a prepaid initial hoist credit when the final picked task replaced the head
/// or dropped `queue_mutex` while waiting, so `active` always returns cleanly to `0`.
#[inline]
fn reconcile_displaced_pop_credit(
    credit: PendingHoistCredit,
    wave_pops: &AtomicU32,
    initial: &AtomicU32,
    active: &AtomicU32,
) -> bool {
    if matches!(credit, PendingHoistCredit::None) {
        return false;
    }
    let consumed_pop = wave_pops.fetch_add(1, Ordering::Relaxed);
    if consumed_pop < initial.load(Ordering::Relaxed) {
        release_credit(active);
        true
    } else {
        false
    }
}

#[inline]
fn commit_hoist_credit(credit: PendingHoistCredit) {
    match credit {
        PendingHoistCredit::None => {}
        PendingHoistCredit::CountPopOnly => {
            LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
        }
        PendingHoistCredit::KeptHeadA2 => {
            LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
            a2_first_tally::QUEUE.decided(SPLIT_EPOCH.load(Ordering::Acquire), Decision::KeptHead);
        }
        PendingHoistCredit::InheritInitial => {
            LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
            TLS_DYN_HOISTED.with(|c| c.set(true));
        }
        PendingHoistCredit::DynamicHoist { a2_steered, unready_skip } => {
            LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
            if a2_steered {
                a2_first_tally::QUEUE.decided(SPLIT_EPOCH.load(Ordering::Acquire), Decision::DynamicHoist);
            }
            ACTIVE_DYN_HOISTED.fetch_add(1, Ordering::AcqRel);
            TLS_DYN_HOISTED.with(|c| c.set(true));
            if unready_skip {
                DYN_UNREADY_SKIP.fetch_add(1, Ordering::Relaxed);
            } else {
                DYN_HOIST_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(crate) extern "system" fn lpt_worker_lock_and_pick(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x4e9b640` is the queue mutex lock function.
    let lock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x4E9_B640) };
    let res = lock_fn(mutex);
    let credit = lpt_worker_pick_reorder(base, mutex);
    if !crate::async_lend::is_armed_fast() {
        commit_hoist_credit(credit);
        return res;
    }
    match crate::async_lend::ensure_loan_for_head_pop(base, mutex) {
        crate::async_lend::PopOutcome::KeptHead => commit_hoist_credit(credit),
        crate::async_lend::PopOutcome::ReplacedHead
        | crate::async_lend::PopOutcome::WaitedThenPicked => {
            // Do not charge stale dynamic hoist credits when waiting dropped the mutex or head
            // changed; release any prepaid `initial` credit consumed by this pop index.
            reconcile_displaced_pop_credit(
                credit,
                &LPT_WAVE_POPS,
                &INITIAL_HOISTS,
                &ACTIVE_DYN_HOISTED,
            );
        }
        crate::async_lend::PopOutcome::EmptyOrNull => {}
    }
    res
}

fn lpt_worker_pick_reorder(base: usize, _mutex: usize) -> PendingHoistCredit {
    if base == 0 || lpt_mode() == LptMode::Off || !CREDIT_HOOKS_READY.load(Ordering::Relaxed) {
        return PendingHoistCredit::None;
    }

    // SAFETY: we exclusively hold `queue_mutex` right before `0x43c42b1` pops `ring[(read_idx + 1) % 128]`.
    unsafe {
        let count = ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize;
        let fast = fast_pop_enabled();
        if count == 0 {
            return PendingHoistCredit::None;
        }
        let read_idx = ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize;
        let ring = (base + 0x9C3_BA30) as *mut usize;
        let slot0 = (read_idx + 1) & 127;
        let head_ptr = ring.add(slot0).read();
        if head_ptr == 0 {
            return PendingHoistCredit::None;
        }

        // Read pop index without charging credits until final task selection completes.
        let pop_idx = LPT_WAVE_POPS.load(Ordering::Relaxed);
        match pop_credit(
            pop_idx,
            INITIAL_HOISTS.load(Ordering::Relaxed),
            WAVE_WORKERS.load(Ordering::Relaxed),
            ACTIVE_DYN_HOISTED.load(Ordering::Acquire),
            count,
        ) {
            PopCredit::InheritInitial => return PendingHoistCredit::InheritInitial,
            PopCredit::Fifo => return PendingHoistCredit::CountPopOnly,
            PopCredit::MayHoist if !lpt_dynamic_pop_enabled() => {
                return PendingHoistCredit::CountPopOnly;
            }
            PopCredit::MayHoist => {}
        }

        let use_ema = matches!(lpt_mode(), LptMode::Dynamic | LptMode::All);
        let head_phase = (head_ptr as *const usize).read();
        let revision = fast.then(fast_pop::revision);
        let (head_ready, head_w) = lpt_eval_phase(head_phase, base, use_ema, fast);
        let favor_a2 = a2_first_enabled() && SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
        let a2 = (&raw const PART_A2_PHASE) as usize;
        let b = (&raw const PART_B_PHASE) as usize;
        let write_idx = ((base + 0x9C3_BE48) as *const u32).read_volatile() as u64 & 127;
        if let Some(revision) = revision
            && fast_pop::can_skip(revision, write_idx, slot0, head_ready, head_w, favor_a2)
        {
            return PendingHoistCredit::CountPopOnly;
        }

        let mut best_j = 0usize;
        let mut best_w = 0u32;
        let mut bound = 0u32;
        let mut segment_end = (slot0 + count) & 127;
        let (mut a2_pick, mut b_pick) = (None, None);
        for j in 1..count {
            let ptr = ring.add((read_idx + 1 + j) & 127).read();
            if ptr == 0 {
                segment_end = (slot0 + j) & 127;
                break;
            }
            let phase = (ptr as *const usize).read();
            let (ready, w) = lpt_eval_phase(phase, base, use_ema, fast);
            bound = bound.max(w);
            if ready {
                if favor_a2 {
                    if phase == a2 { a2_pick = Some((j, w)); }
                    if phase == b { b_pick = Some(j); }
                }
                if w > best_w {
                    best_w = w;
                    best_j = j;
                }
            }
        }
        if let Some(revision) = revision {
            fast_pop::publish(revision, write_idx, slot0, segment_end, bound);
        }

        let mut prioritize_producer = false;
        let mut a2_steered = false;
        let best_beats_ready_head = best_w >= DYN_HEAVY_US && best_w > head_w;
        if let Some((a2_j, a2_w)) = a2_pick {
            prioritize_producer = head_ready && head_phase == b;
            if prioritize_producer || b_pick == Some(best_j) {
                a2_steered = best_j != a2_j || !best_beats_ready_head;
                best_j = a2_j;
                if prioritize_producer {
                    best_w = a2_w;
                }
            }
        } else if favor_a2 && head_ready && head_phase == a2 && b_pick == Some(best_j) {
            return if best_beats_ready_head {
                PendingHoistCredit::KeptHeadA2
            } else {
                PendingHoistCredit::CountPopOnly
            };
        }
        let should_hoist = best_j > 0
            && (prioritize_producer || !head_ready || (best_w >= DYN_HEAVY_US && best_w > head_w));
        if should_hoist {
            let best_ptr = ring.add((read_idx + 1 + best_j) & 127).read();
            // Rotate ring[0..=best_j] right by 1 so all remaining tasks preserve exact FIFO order.
            for k in (1..=best_j).rev() {
                let src = (read_idx + 1 + k - 1) & 127;
                let dst = (read_idx + 1 + k) & 127;
                ring.add(dst).write(ring.add(src).read());
            }
            ring.add(slot0).write(best_ptr);
            PendingHoistCredit::DynamicHoist {
                a2_steered,
                unready_skip: !head_ready,
            }
        } else {
            PendingHoistCredit::CountPopOnly
        }
    }
}

fn lighting_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_LIGHTING_BOOST").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

fn boost_priority() -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_TIME_CRITICAL};
    static PRIORITY: OnceLock<i32> = OnceLock::new();
    *PRIORITY.get_or_init(|| {
        let capped = boost_capped(std::env::var("LARP_BOOST_CAP").ok().as_deref());
        tracing::info!("perf: lighting/RT phase boost priority capped at HIGHEST (LARP_BOOST_CAP) on={capped}");
        if capped { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_TIME_CRITICAL }
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct BoostedPhase {
    is_stock: bool,
    is_scene: bool,
    is_hud: bool,
}

impl BoostedPhase {
    fn target(self, boosts_critical_phases: bool, stock: impl FnOnce() -> i32) -> Option<i32> {
        use windows_sys::Win32::System::Threading::THREAD_PRIORITY_TIME_CRITICAL;
        if boosts_critical_phases {
            (self.is_stock || self.is_scene || self.is_hud).then_some(THREAD_PRIORITY_TIME_CRITICAL)
        } else {
            self.is_stock.then(stock)
        }
    }
}

fn raise_this_thread(target: i32) -> Option<i32> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;
    // SAFETY: Win32 pseudo-handle for current thread.
    unsafe {
        let h = GetCurrentThread();
        let old = GetThreadPriority(h);
        if old != THREAD_PRIORITY_ERROR_RETURN && old < target {
            SetThreadPriority(h, target);
            Some(old)
        } else {
            None
        }
    }
}

fn put_priority_back(raised_from: Option<i32>) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    if let Some(old) = raised_from {
        // SAFETY: restore original subrender worker priority.
        unsafe {
            SetThreadPriority(GetCurrentThread(), old);
        }
    }
}

fn boost_capped(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "false" | "off" | "no"))
}

pub(crate) fn lighting_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on_switch(std::env::var("LARP_LIGHTING_SPLIT").ok().as_deref()))
}

pub(crate) fn lighting_split_3way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        lighting_split_enabled()
            && !matches!(
                std::env::var("LARP_LIGHTING_SPLIT_3WAY").ok().as_deref().map(str::trim),
                Some("0" | "false" | "off" | "no")
            )
    })
}

pub(crate) fn lighting_split_4way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        lighting_split_3way_enabled()
            && !matches!(
                std::env::var("LARP_LIGHTING_SPLIT_4WAY").ok().as_deref().map(str::trim),
                Some("0" | "false" | "off" | "no")
            )
    })
}

fn rt_phase_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_RT_PHASE_BOOST").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!("perf: critical-path priority boost + heap-pass deferral for RT phase=78 (LARP_RT_PHASE_BOOST) on={on}");
        on
    })
}

/// Pure parser for `LARP_P11_SPLIT`.
///
/// Defaults OFF (opt-in via `1`/`true`/`on`/`yes`): splitting `phase=11`
/// (`0x1258ad0`) lets `P11-B` (`0x6d..0x6f`) skip 21 markers (`0x58..0x6c`) on
/// a separate worker `gctx`/TLS while executing concurrently with `P11-A`
/// (signaled at entry before `0x58..0x6c` runs), causing sky black-spec/block
/// corruption with DLSS RR + upscaling on RTX 50-series GPUs.
fn parse_p11_split(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) => matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
        None => false,
    }
}

pub(crate) fn p11_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_p11_split(std::env::var("LARP_P11_SPLIT").ok().as_deref()))
}

fn parity_phase_id() -> u32 {
    static PID: OnceLock<u32> = OnceLock::new();
    *PID.get_or_init(|| {
        std::env::var("LARP_PARITY_PHASE")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ThreeWaySync {
    None,
    Past46,
    Past47,
    Full,
}

pub(crate) fn lighting_3way_sync() -> ThreeWaySync {
    static MODE: OnceLock<ThreeWaySync> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_LIGHTING_3WAY_SYNC") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "none" | "0" | "off" => ThreeWaySync::None,
            "past46" | "46" => ThreeWaySync::Past46,
            "past47" | "47" => ThreeWaySync::Past47,
            "full" | "all" => ThreeWaySync::Full,
            _ => ThreeWaySync::None,
        },
        Err(_) => ThreeWaySync::None,
    })
}

fn lighting_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_LIGHTING_PROF").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

// ============================================================================
// Target #4 — Parallel Split of Lighting Phase (`phase=1`, `0x15b4aa0`/`0x15b4ab0`)
// ============================================================================
// Splits `0x15b4ab0` at the exact RT-depth=0, crossing-branches=0 boundary
// before Marker `0x49` (`0x15b5c3c`):
//   - Part A (`0x3e..0x48`): executes Prolog, Markers `0x3e..0x48`, signals
//     `PAST_46` at `0x47` (`0x15b58ae`) and `PART_A_DONE` at `0x49` (`0x15b5c66`),
//     then jumps directly to Epilog (`0x15b6d84`).
//   - Part B (`0x49..0x53`): injected right after Part A in `run_phases`'s list
//     so the guest engine's own `subrender_exec_task` allocates adjacent GPU command lists
//     in exact submission order (`task[k]` then `task[k+1]`) with native
//     `title_tex_track` cross-list barrier resolution. Executes Prolog, binds
//     per-thread `gctx` globals (`0x50ccb70`, `0x1d9c50`, `0x1d9cf0`), sets
//     `rdi = rbx`, jumps to `0x15b5c3c`, runs `0x49..0x4b` concurrently with
//     Part A, waits for `PAST_46` before `49b` (`0x15b6207`) and `PART_A_DONE`
//     before `0x4e` (`0x15b644a`), then completes `0x4e..0x53` + Epilog.

#[repr(C, align(64))]
struct RagePhase {
    dep_sem: usize,  // +0x00
    fn_ptr: usize,   // +0x08
    this_ptr: usize, // +0x10
    arg_u32: u32,    // +0x18
    phase_id: u32,   // +0x1C
    _pad: [u64; 4],  // +0x20..+0x40
}

static mut PART_A2_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};

static mut PART_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};

static mut PART_C_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};

static mut P11_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x0B,
    _pad: [0; 4],
};

pub(crate) static SPLIT_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static SPLIT_3WAY_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static SPLIT_4WAY_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPLIT_ACTIVE_THIS_FRAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPLIT_3WAY_ACTIVE_THIS_FRAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPLIT_4WAY_ACTIVE_THIS_FRAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static P11_SPLIT_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static P11_SPLIT_ACTIVE_THIS_FRAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static P11_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P11_READY_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static P11_SYNC: (std::sync::Mutex<(u64, bool)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, true)), std::sync::Condvar::new());
static P11_PROF_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P11_PROF_A_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P11_PROF_B_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SPLIT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PAST_46_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static PAST_47_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static PART_A_DONE_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static PART_B_DONE_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static PART_A1_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
// (epoch, past_46, past_47, part_a_done, part_b_done, part_a1_done)
static LIGHT_SYNC: (std::sync::Mutex<(u64, bool, bool, bool, bool, bool)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, true, true, true, true, true)), std::sync::Condvar::new());

pub(crate) static ORIG_FREE_PHASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_MARKER_369A50: AtomicUsize = AtomicUsize::new(0);
pub(crate) static TITLE_TLS_INDEX: AtomicUsize = AtomicUsize::new(0);
pub(crate) static LIGHT_MARKER_TARGET: AtomicUsize = AtomicUsize::new(0);
pub(crate) static LIGHT_5120_TARGET: AtomicUsize = AtomicUsize::new(0);
pub(crate) static LIGHT_63B4_TARGET: AtomicUsize = AtomicUsize::new(0);

// Lightweight optional profiler counters (`LARP_LIGHTING_PROF=1`)
static LIGHT_PROF_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_A_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_A2_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_B_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_C_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_B_WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIGHT_PROF_C_WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// 0 = normal/unsplit, 1 = Part A / A1, 2 = Part B, 3 = Part C, 4 = Part A2 (4-way)
    static TLS_LIGHT_ROLE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TLS_LIGHT_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 0 = normal/unsplit, 1 = P11 Part A (0x58..0x6c), 2 = P11 Part B (0x6d..0x6f)
    static TLS_P11_ROLE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[inline]
fn lighting_split_installed() -> bool {
    SPLIT_INSTALLED.load(Ordering::Acquire)
}

#[inline]
fn p11_split_installed() -> bool {
    P11_SPLIT_INSTALLED.load(Ordering::Acquire)
}

#[inline]
fn light_prof_now_us() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

#[inline]
pub(crate) unsafe fn read_tls_base() -> usize {
    let idx = TITLE_TLS_INDEX.load(Ordering::Relaxed);
    let table: *const usize;
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) table, options(nostack, readonly, preserves_flags));
        *table.add(idx)
    }
}

fn light_sync_reset(three_way: bool) -> u64 {
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.0 = g.0.wrapping_add(1);
    g.1 = false;
    g.2 = false;
    g.3 = false;
    g.4 = false;
    g.5 = !three_way;
    let epoch = g.0;
    SPLIT_EPOCH.store(epoch, Ordering::Release);
    PAST_46_FAST.store(false, Ordering::Release);
    PAST_47_FAST.store(false, Ordering::Release);
    PART_A_DONE_FAST.store(false, Ordering::Release);
    PART_B_DONE_FAST.store(false, Ordering::Release);
    PART_A1_PENDING.store(three_way, Ordering::Release);
    LIGHT_SYNC.1.notify_all();
    epoch
}

fn light_sync_release_all() {
    if !PART_A1_PENDING.load(Ordering::Acquire)
        && PART_A_DONE_FAST.load(Ordering::Acquire)
        && PART_B_DONE_FAST.load(Ordering::Acquire)
    {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    g.2 = true;
    g.3 = true;
    g.4 = true;
    g.5 = true;
    PAST_46_FAST.store(true, Ordering::Release);
    PAST_47_FAST.store(true, Ordering::Release);
    PART_A_DONE_FAST.store(true, Ordering::Release);
    PART_B_DONE_FAST.store(true, Ordering::Release);
    PART_A1_PENDING.store(false, Ordering::Release);
    LIGHT_SYNC.1.notify_all();
}

fn light_signal_part_a1_done() {
    if !PART_A1_PENDING.load(Ordering::Acquire) {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.5 = true;
    PART_A1_PENDING.store(false, Ordering::Release);
    LIGHT_SYNC.1.notify_all();
}

fn light_wait_part_a1() {
    if !PART_A1_PENDING.load(Ordering::Acquire) {
        return;
    }
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    let t0 = if lighting_prof_enabled() { light_prof_now_us() } else { 0 };
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    while g.0 == my_epoch && !g.5 {
        g = LIGHT_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    drop(g);
    if t0 != 0 {
        LIGHT_PROF_C_WAIT_US.fetch_add(light_prof_now_us().saturating_sub(t0), Ordering::Relaxed);
    }
}

fn light_signal_past_46() {
    if PAST_46_FAST.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    LIGHT_SYNC.1.notify_all();
}

fn light_signal_past_47() {
    PAST_46_FAST.store(true, Ordering::Release);
    if PAST_47_FAST.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    g.2 = true;
    LIGHT_SYNC.1.notify_all();
}

fn light_signal_part_a_done() {
    PAST_46_FAST.store(true, Ordering::Release);
    PAST_47_FAST.store(true, Ordering::Release);
    if PART_A_DONE_FAST.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    g.2 = true;
    g.3 = true;
    LIGHT_SYNC.1.notify_all();
}

fn light_signal_part_b_done() {
    if PART_B_DONE_FAST.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.4 = true;
    LIGHT_SYNC.1.notify_all();
}

fn light_wait_past_46() {
    if PAST_46_FAST.load(Ordering::Acquire) {
        return;
    }
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    let prof = lighting_prof_enabled();
    let phase_log = larp_core::phase::enabled();
    let time_wait = prof || phase_log || a2_first_enabled();
    let start = time_wait.then(light_prof_now_us);
    let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    while g.0 == my_epoch && !g.1 {
        g = LIGHT_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    drop(g);
    a2_first_tally::b_took_slow_path();
    if let Some(start) = start {
        let elapsed = light_prof_now_us().saturating_sub(start);
        a2_first_tally::b_blocked(elapsed);
        TLS_B_BLOCKED_US.with(|wait| wait.set(wait.get().saturating_add(elapsed)));
        if prof {
            LIGHT_PROF_B_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
        }
        if phase_log {
            larp_core::phase::subrender_role_wait(elapsed);
        }
    }
}

fn light_wait_part_c() {
    let mode = lighting_3way_sync();
    if mode == ThreeWaySync::None {
        return;
    }
    let t0 = if lighting_prof_enabled() { light_prof_now_us() } else { 0 };
    let ready_fast = || match mode {
        ThreeWaySync::None => true,
        ThreeWaySync::Past46 => PAST_46_FAST.load(Ordering::Acquire),
        ThreeWaySync::Past47 => PAST_47_FAST.load(Ordering::Acquire),
        ThreeWaySync::Full => PART_A_DONE_FAST.load(Ordering::Acquire) && PART_B_DONE_FAST.load(Ordering::Acquire),
    };
    if !ready_fast() {
        let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
        let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
        while g.0 == my_epoch
            && !match mode {
                ThreeWaySync::None => true,
                ThreeWaySync::Past46 => g.1,
                ThreeWaySync::Past47 => g.2,
                ThreeWaySync::Full => g.3 && g.4,
            }
        {
            g = LIGHT_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    if t0 != 0 {
        LIGHT_PROF_C_WAIT_US.fetch_add(light_prof_now_us().saturating_sub(t0), Ordering::Relaxed);
    }
}

fn light_wait_at_4e(role: u8) {
    if role != 2 {
        return;
    }
    let t0 = if lighting_prof_enabled() { light_prof_now_us() } else { 0 };
    if !PART_A_DONE_FAST.load(Ordering::Acquire) {
        let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
        let mut g = LIGHT_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
        while g.0 == my_epoch && !g.3 {
            g = LIGHT_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    if t0 != 0 {
        LIGHT_PROF_B_WAIT_US.fetch_add(light_prof_now_us().saturating_sub(t0), Ordering::Relaxed);
    }
}

// The render thread publishes one predicate for each injected A2 task.
static PART_A2_DIL: AtomicBool = AtomicBool::new(false);

/// Retail reads these two fields from a single lighting-state pointer at
/// 0x15b4dd8. Capture them before the render phase fan-out while the title's
/// lighting state is live. A2 can run before A1, so it cannot borrow A1's registers.
unsafe fn lighting_dil_snapshot(state: *const *const u8) -> Option<bool> {
    // SAFETY: this build's lighting-state pointer is in the mapped title data.
    let p = unsafe { state.read_volatile() };
    if p.is_null() {
        return None;
    }
    // SAFETY: the title initializes this object before it queues lighting and
    // tears it down after the render phases drain. These are aligned retail fields.
    let (shadow_state, lights) = unsafe {
        (p.add(0x248).cast::<u64>().read_volatile(), p.add(8).cast::<u32>().read_volatile())
    };
    Some(shadow_state != 0 && lights != 0)
}

static PART_A2_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PART_B_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PART_C_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P11_B_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Entry point of the injected Part A2 `RagePhase` (4-way lighting): invokes
/// `0x15b4ab0` directly so Prolog runs on Part A2's worker thread and
/// `larp_light_at_3f` redirects to `0x15b5120` (after depth copy + `UnlockRT`).
#[inline(never)]
extern "system" fn lighting_part_a2_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_A2_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected Part B `RagePhase`: invokes `0x15b4ab0` directly
/// so Prolog runs on Part B's worker thread and `larp_light_at_3f` redirects to
/// `0x15b5c3c` (`Marker 0x49`). Distinct static counter prevents `/OPT:ICF`
/// folding with `lighting_part_c_entry`.
#[inline(never)]
extern "system" fn lighting_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected Part C `RagePhase`: invokes `0x15b4ab0` directly
/// so Prolog runs on Part C's worker thread and `larp_light_at_3f` redirects to
/// `0x15b63ab` (`LockRT(1)` + `Marker 0x4e..0x53`).
#[inline(never)]
extern "system" fn lighting_part_c_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_C_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected `phase=11` Part B `RagePhase`: invokes `0x1258ae0`
/// directly so Prolog runs on Part B's worker thread and `larp_p11_at_58`
/// redirects to `0x12590b2` (`Marker 0x6d..0x6f` + Epilog).
#[inline(never)]
extern "system" fn p11_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    P11_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x0125_8AE0) };
    body(this_ptr, arg_u32)
}

/// Detour of `0x4ea5b20(mgr, phase)` (returns a completed `RagePhase` to the
/// title's intrusive free list). Prevents our static injected phases from ever
/// entering the title's pool while still clearing `tls[0x10e8] = 0`.
pub(crate) extern "system" fn safe_free_phase(mgr: usize, phase: usize) -> u64 {
    if phase == (&raw const PART_A2_PHASE) as usize
        || phase == (&raw const PART_B_PHASE) as usize
        || phase == (&raw const PART_C_PHASE) as usize
        || phase == (&raw const P11_B_PHASE) as usize
    {
        // SAFETY: matches `0x4ea5b43: mov qword ptr [rax + 0x10e8], 0`.
        unsafe {
            let tls = read_tls_base();
            *((tls + 0x10E8) as *mut usize) = 0;
        }
        return 0;
    }
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(ORIG_FREE_PHASE.load(Ordering::Acquire)) };
    orig(mgr, phase)
}

/// Scans `run_phases(list)`'s 128-entry ring buffer and inserts Lighting split
/// phases (`&PART_A2_PHASE`, `&PART_B_PHASE`, `&PART_C_PHASE`) immediately
/// after `phase=1` (`0x15b4aa0`, `dep_sem == 0`, parallel flag set).
/// Returns `(split_active, three_way_active, four_way_active)`.
fn inject_lighting_split(list: usize, base: usize) -> (bool, bool, bool) {
    if list == 0 || !lighting_split_enabled() {
        return (false, false, false);
    }
    let want_3way = SPLIT_3WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_3way_enabled();
    let want_4way = want_3way && SPLIT_4WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_4way_enabled();
    let max_added = if want_4way { 3usize } else if want_3way { 2usize } else { 1usize };
    // SAFETY: called on the single Render thread at entry of `run_phases(list)`
    // before `run_phases` pops from the ring buffer.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + max_added > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return (false, false, false);
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 4) as *const u32) == 0x8000_0000 {
            return (false, false, false);
        }

        let target_fn = base + 0x015B_4AA0;
        let part_a2_addr = (&raw mut PART_A2_PHASE) as usize;
        let part_b_addr = (&raw mut PART_B_PHASE) as usize;
        let part_c_addr = (&raw mut PART_C_PHASE) as usize;
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == part_a2_addr || phase == part_b_addr || phase == part_c_addr {
                continue;
            }
            let dep_sem = (phase as *const usize).read();
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if dep_sem == 0 && fn_ptr == target_fn && phase_id == 1 {
                found_j = Some(j);
                break;
            }
        }
        let Some(lj) = found_j else {
            return (false, false, false);
        };

        let src_phase = entries.add((read_idx + 1 + lj) % 128).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();

        let a2_dil = if want_4way {
            lighting_dil_snapshot((base + 0x08FD_C570) as *const *const u8)
        } else {
            None
        };
        let want_4way = a2_dil.is_some();
        let add_n = if want_4way { 3 } else if want_3way { 2 } else { 1 };
        if let Some(dil) = a2_dil {
            PART_A2_DIL.store(dil, Ordering::Release);
            PART_A2_PHASE.dep_sem = 0;
            PART_A2_PHASE.fn_ptr = lighting_part_a2_entry as *const () as usize;
            PART_A2_PHASE.this_ptr = src_this;
            PART_A2_PHASE.arg_u32 = src_arg;
            PART_A2_PHASE.phase_id = 1;
        }

        PART_B_PHASE.dep_sem = 0;
        PART_B_PHASE.fn_ptr = lighting_part_b_entry as *const () as usize;
        PART_B_PHASE.this_ptr = src_this;
        PART_B_PHASE.arg_u32 = src_arg;
        PART_B_PHASE.phase_id = 1;

        if want_3way {
            PART_C_PHASE.dep_sem = 0;
            PART_C_PHASE.fn_ptr = lighting_part_c_entry as *const () as usize;
            PART_C_PHASE.this_ptr = src_this;
            PART_C_PHASE.arg_u32 = src_arg;
            PART_C_PHASE.phase_id = 1;
        }

        for j in (lj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + add_n) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        if want_4way {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_a2_addr);
            entries.add((read_idx + 1 + lj + 2) % 128).write(part_b_addr);
            entries.add((read_idx + 1 + lj + 3) % 128).write(part_c_addr);
        } else {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_b_addr);
            if want_3way {
                entries.add((read_idx + 1 + lj + 2) % 128).write(part_c_addr);
            }
        }
        write_ptr.write(((write_idx + add_n) % 128) as u32);
        count_ptr.write((count + add_n) as u32);

        light_sync_reset(want_3way);
        (true, want_3way, want_4way)
    }
}

fn p11_sync_reset(already_ready: bool) {
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.0 = g.0.wrapping_add(1);
    g.1 = already_ready;
    P11_EPOCH.store(g.0, Ordering::Release);
    P11_READY_FAST.store(already_ready, Ordering::Release);
}

fn p11_signal_ready() {
    if P11_READY_FAST.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    P11_SYNC.1.notify_all();
}

fn p11_wait_ready() {
    if P11_READY_FAST.load(Ordering::Acquire) {
        return;
    }
    let my_epoch = P11_EPOCH.load(Ordering::Acquire);
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    while g.0 == my_epoch && !g.1 {
        g = P11_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Scans `run_phases(list)`'s 128-entry ring buffer and inserts `&P11_B_PHASE`
/// immediately after `phase=11` (`0x1258ad0`, parallel flag set) so the guest engine
/// submits `P11-A` (`0x58..0x6c`) and `P11-B` (`0x6d..0x6f`) as adjacent GPU
/// command lists with native `title_tex_track` barriers. When `phase=11` has a
/// non-null `dep_sem`, `P11-A` keeps it and signals `P11_READY` immediately
/// upon passing the semaphore wait (`lpt_exec_task` entry), while `P11-B`
/// waits on `P11_READY` if `dep_sem` wasn't already signaled.
fn inject_p11_split(list: usize, base: usize) -> bool {
    if list == 0 || !p11_split_enabled() {
        return false;
    }
    // SAFETY: called on the single Render thread at entry of `run_phases(list)`.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + 1 > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return false;
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 0x0B * 4) as *const u32) == 0x8000_0000 {
            return false;
        }

        let target_fn = base + 0x0125_8AD0;
        let p11_b_addr = (&raw mut P11_B_PHASE) as usize;
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == p11_b_addr {
                continue;
            }
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if fn_ptr == target_fn && phase_id == 0x0B {
                found_j = Some(j);
                break;
            }
        }
        let Some(pj) = found_j else {
            return false;
        };

        let src_phase = entries.add((read_idx + 1 + pj) % 128).read();
        let src_dep_sem = (src_phase as *const usize).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();
        let already_ready = if src_dep_sem == 0 {
            true
        } else {
            (*(src_dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) < 0
        };

        P11_B_PHASE.dep_sem = 0;
        P11_B_PHASE.fn_ptr = p11_part_b_entry as *const () as usize;
        P11_B_PHASE.this_ptr = src_this;
        P11_B_PHASE.arg_u32 = src_arg;
        P11_B_PHASE.phase_id = 0x0B;

        for j in (pj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + 1) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        entries.add((read_idx + 1 + pj + 1) % 128).write(p11_b_addr);
        write_ptr.write(((write_idx + 1) % 128) as u32);
        count_ptr.write((count + 1) as u32);
        p11_sync_reset(already_ready);
        true
    }
}


static LIGHTING_SLOT_PROBE_ENABLED: AtomicBool = AtomicBool::new(false);
static LIGHTING_SEED_6SLOTS_ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn init_lighting_slot_flags() {
    let probe = parse_lighting_slot_probe(std::env::var("LARP_LIGHTING_SLOT_PROBE").ok().as_deref());
    let seed = lighting_split_enabled()
        && parse_default_on_switch(std::env::var("LARP_LIGHTING_SEED_6SLOTS").ok().as_deref());
    LIGHTING_SLOT_PROBE_ENABLED.store(probe, Ordering::Release);
    LIGHTING_SEED_6SLOTS_ENABLED.store(seed, Ordering::Release);
    tracing::info!(on = seed, "lighting split: dynamic 6-slot seed (LARP_LIGHTING_SEED_6SLOTS)");
}

#[inline]
pub(crate) fn lighting_slot_probe_enabled() -> bool {
    LIGHTING_SLOT_PROBE_ENABLED.load(Ordering::Acquire)
}

pub(crate) fn log_lighting_seed_exit_summary() {
    // Part B/C already count admissions. The startup flag is fixed for the
    // session, so OFF needs no extra work at either phase entry or the hook.
    let disabled_phase_calls = if lighting_seed_6slots_enabled() {
        0
    } else {
        PART_B_CALLS.load(Ordering::Relaxed) + PART_C_CALLS.load(Ordering::Relaxed)
    };
    lighting_seed_6slots::log_exit_summary(disabled_phase_calls);
}

pub(crate) fn log_lighting_slot_probe_exit_summary() {
    lighting_slot_probe::log_exit_summary();
}

mod lighting_slot_probe {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    pub(super) const SPLIT_B: usize = 0;
    pub(super) const SPLIT_B_POST: usize = 1;
    pub(super) const SPLIT_C: usize = 2;
    pub(super) const SPLIT_C_POST: usize = 3;
    pub(super) const UNSPLIT_B: usize = 4;
    pub(super) const UNSPLIT_C: usize = 5;

    const BUCKET_NAMES: [&str; 6] = [
        "split_b",
        "split_b_post",
        "split_c",
        "split_c_post",
        "unsplit_b",
        "unsplit_c",
    ];
    const SLOT_VARS: [usize; 6] = [
        0x0876_CF94,
        0x08D4_1DFC,
        0x08D4_1E0A,
        0x0876_A794,
        0x0876_A79A,
        0x0876_EA44,
    ];
    const GCTX_SRV_TABLE_OFF: usize = 0x40;
    const TLS_INIT_FLAG_OFF: usize = 0x08;
    const TLS_GCTX_OFF: usize = 0x12A8;
    const MAX_DISTINCT_PTRS: usize = 256;

    #[derive(Default)]
    pub(super) struct SlotStats {
        pub(super) samples: u64,
        pub(super) zero_id: u64,
        pub(super) null_ptr: u64,
        pub(super) first_id: u16,
        pub(super) last_id: u16,
        pub(super) id_changed: bool,
        pub(super) last_ptr: u64,
        pub(super) distinct_nonzero: HashSet<u64>,
        pub(super) distinct_overflow: bool,
    }

    impl SlotStats {
        pub(super) fn record(&mut self, id: u16, ptr: u64) {
            self.samples += 1;
            if id == 0 {
                self.zero_id += 1;
                return;
            }
            if self.first_id == 0 {
                self.first_id = id;
            } else if self.first_id != id {
                self.id_changed = true;
            }
            self.last_id = id;
            self.last_ptr = ptr;
            if ptr == 0 {
                self.null_ptr += 1;
            } else if !self.distinct_nonzero.contains(&ptr) {
                if self.distinct_nonzero.len() < MAX_DISTINCT_PTRS {
                    self.distinct_nonzero.insert(ptr);
                } else {
                    self.distinct_overflow = true;
                }
            }
        }
    }

    #[derive(Default)]
    struct State {
        buckets: [[SlotStats; SLOT_VARS.len()]; BUCKET_NAMES.len()],
    }

    fn state() -> &'static Mutex<State> {
        static STATE: OnceLock<Mutex<State>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(State::default()))
    }

    #[inline]
    unsafe fn read_srv_slot_ptr(gctx: usize, id: u16) -> u64 {
        let slot = usize::from(id >> 2);
        if id == 0 || slot >= super::lighting_seed_6slots::GCTX_SRV_MAX_SLOTS {
            0
        } else {
            // SAFETY: caller guarantees valid `gctx`; `slot` is strictly within the SRV table (< 0x730).
            unsafe { ((gctx + GCTX_SRV_TABLE_OFF + slot * 8) as *const u64).read_volatile() }
        }
    }

    #[inline]
    pub(super) unsafe fn sample(bucket: usize, base: usize, gctx: usize) {
        if gctx == 0 {
            return;
        }
        let mut entries = [(0u16, 0u64); SLOT_VARS.len()];
        for (i, &id_rva) in SLOT_VARS.iter().enumerate() {
            // SAFETY: title global slot ID table and per-thread `gctx` SRV table.
            let id = unsafe { ((base + id_rva) as *const u16).read_volatile() };
            let ptr = unsafe { read_srv_slot_ptr(gctx, id) };
            entries[i] = (id, ptr);
        }
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        for (i, (id, ptr)) in entries.into_iter().enumerate() {
            guard.buckets[bucket][i].record(id, ptr);
        }
    }

    #[inline]
    pub(super) unsafe fn sample_current_thread(bucket: usize) {
        let base = super::LPT_BASE.load(std::sync::atomic::Ordering::Relaxed);
        if base == 0 {
            return;
        }
        // SAFETY: called on the lighting worker after TLS initialization.
        unsafe {
            let tls = super::read_tls_base();
            if tls == 0 || ((tls + TLS_INIT_FLAG_OFF) as *const u8).read() == 0 {
                return;
            }
            let gctx = ((tls + TLS_GCTX_OFF) as *const usize).read();
            sample(bucket, base, gctx);
        }
    }

    pub(super) fn format_slot_line(phase: &str, var_rva: usize, stats: &SlotStats) -> String {
        let id = stats.last_id;
        let slot = usize::from(id >> 2);
        let overflow = if stats.distinct_overflow { "+" } else { "" };
        format!(
            "lighting slot probe: phase={phase} var={var_rva:#x} samples={} id={id:#x} id_changed={} slot={slot} zero_id={} null={} distinct_nonzero={}{overflow} last_ptr={:#x}",
            stats.samples,
            stats.id_changed,
            stats.zero_id,
            stats.null_ptr,
            stats.distinct_nonzero.len(),
            stats.last_ptr,
        )
    }

    pub(super) fn log_exit_summary() {
        let guard = state().lock().unwrap_or_else(|e| e.into_inner());
        let mut total = 0u64;
        for (bucket_idx, phase) in BUCKET_NAMES.iter().enumerate() {
            let bucket = &guard.buckets[bucket_idx];
            if bucket.iter().all(|s| s.samples == 0) {
                continue;
            }
            total += bucket[0].samples;
            for (var_idx, &var_rva) in SLOT_VARS.iter().enumerate() {
                tracing::info!("{}", format_slot_line(phase, var_rva, &bucket[var_idx]));
            }
        }
        if total == 0 {
            tracing::info!("lighting slot probe: 0 samples recorded");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn slot_stats_tracks_zero_id_null_and_distinct_ptrs() {
            let mut s = SlotStats::default();
            s.record(0, 0x9999);
            s.record(0x40, 0);
            s.record(0x40, 0x1000);
            s.record(0x40, 0x1000);
            s.record(0x44, 0x2000);

            assert_eq!(s.samples, 5);
            assert_eq!(s.zero_id, 1);
            assert_eq!(s.null_ptr, 1);
            assert_eq!(s.first_id, 0x40);
            assert_eq!(s.last_id, 0x44);
            assert!(s.id_changed);
            assert_eq!(s.distinct_nonzero.len(), 2);
            assert!(!s.distinct_overflow);
            assert_eq!(s.last_ptr, 0x2000);

            let line = format_slot_line("split_b", 0x0876_CF94, &s);
            assert!(line.contains("phase=split_b"));
            assert!(line.contains("var=0x876cf94"));
            assert!(line.contains("slot=17"));
            assert!(line.contains("null=1"));
            assert!(line.contains("distinct_nonzero=2"));
        }

        #[test]
        fn slot_stats_caps_distinct_tracking() {
            let mut s = SlotStats::default();
            for i in 1..=(MAX_DISTINCT_PTRS as u64 + 5) {
                s.record(0x20, i * 0x100);
            }
            assert_eq!(s.distinct_nonzero.len(), MAX_DISTINCT_PTRS);
            assert!(s.distinct_overflow);
            let line = format_slot_line("split_c", 0x0876_EA44, &s);
            assert!(line.contains(&format!("distinct_nonzero={MAX_DISTINCT_PTRS}+")));
        }

        #[test]
        fn post_seed_buckets_format_clearly() {
            let mut s = SlotStats::default();
            s.record(0x941, 0x115D_3D4C0);
            let b = format_slot_line(BUCKET_NAMES[SPLIT_B_POST], 0x0876_CF94, &s);
            let c = format_slot_line(BUCKET_NAMES[SPLIT_C_POST], 0x0876_CF94, &s);
            assert!(b.contains("phase=split_b_post"));
            assert!(b.contains("null=0"));
            assert!(c.contains("phase=split_c_post"));
            assert!(c.contains("null=0"));
        }

        #[test]
        fn probe_read_respects_real_srv_capacity() {
            let mut gctx = vec![0u8; super::super::lighting_seed_6slots::GCTX_UAV_TABLE_OFF + 8];
            let gctx_ptr = gctx.as_mut_ptr() as usize;
            let last_slot = super::super::lighting_seed_6slots::GCTX_SRV_MAX_SLOTS - 1;
            assert_eq!(last_slot, 0x72f);
            let sentinel = 0xDEAD_BEEF_CAFE_BABEu64;
            unsafe {
                *((gctx_ptr + GCTX_SRV_TABLE_OFF + last_slot * 8) as *mut u64) = 0x1111_2222;
                *((gctx_ptr + super::super::lighting_seed_6slots::GCTX_UAV_TABLE_OFF) as *mut u64) = sentinel;
                assert_eq!(read_srv_slot_ptr(gctx_ptr, 0), 0);
                assert_eq!(read_srv_slot_ptr(gctx_ptr, (0x72fu16) << 2), 0x1111_2222);
                assert_eq!(read_srv_slot_ptr(gctx_ptr, (0x730u16) << 2), 0);
                assert_eq!(read_srv_slot_ptr(gctx_ptr, ((0x730u16) << 2) | 1), 0);
            }
        }
    }
}

fn parse_lighting_slot_probe(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

#[inline]
pub(crate) fn lighting_seed_6slots_enabled() -> bool {
    LIGHTING_SEED_6SLOTS_ENABLED.load(Ordering::Acquire)
}

/// Resolves and binds the 6 lighting SRV/buffer slots that Part B (`role == 2`)
/// and Part C (`role == 3`) inherit from earlier thread state in unsplit mode.
/// Every pointer is read live from the title's own globals per frame with no
/// cross-frame caching, matching the retail binding sites in `0x3584530`,
/// `0x35886f0`, `0x35d9a60`, `0x14280c0`, `0x3567d20`, `0x356fd10`, `0x35713e0`,
/// and `0x35915a0` (`0x55bef00(1)`).
mod lighting_seed_6slots {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const SLOT_COUNT: usize = 6;

    // Calls are seeder invocations. All outcomes are counts of individual slots.
    #[derive(Default, Debug, PartialEq, Eq)]
    struct Counts {
        calls: u64,
        bound_nonzero: u64,
        cleared_zero: u64,
        skipped_disabled: u64,
        skipped_oob_or_null: u64,
    }

    struct Counters {
        calls: AtomicU64,
        bound_nonzero: AtomicU64,
        cleared_zero: AtomicU64,
        skipped_disabled: AtomicU64,
        skipped_oob_or_null: AtomicU64,
    }

    impl Counters {
        const fn new() -> Self {
            Self {
                calls: AtomicU64::new(0),
                bound_nonzero: AtomicU64::new(0),
                cleared_zero: AtomicU64::new(0),
                skipped_disabled: AtomicU64::new(0),
                skipped_oob_or_null: AtomicU64::new(0),
            }
        }

        fn record(&self, counts: Counts) {
            self.calls.fetch_add(counts.calls, Relaxed);
            for (counter, count) in [
                (&self.bound_nonzero, counts.bound_nonzero),
                (&self.cleared_zero, counts.cleared_zero),
                (&self.skipped_disabled, counts.skipped_disabled),
                (&self.skipped_oob_or_null, counts.skipped_oob_or_null),
            ] {
                if count != 0 {
                    counter.fetch_add(count, Relaxed);
                }
            }
        }

        fn snapshot(&self, disabled_phase_calls: u64) -> Counts {
            Counts {
                calls: self.calls.load(Relaxed),
                bound_nonzero: self.bound_nonzero.load(Relaxed),
                cleared_zero: self.cleared_zero.load(Relaxed),
                skipped_disabled: self.skipped_disabled.load(Relaxed)
                    + disabled_phase_calls * SLOT_COUNT as u64,
                skipped_oob_or_null: self.skipped_oob_or_null.load(Relaxed),
            }
        }
    }

    static COUNTERS: Counters = Counters::new();

    pub(super) fn log_exit_summary(disabled_phase_calls: u64) {
        let Counts { calls, bound_nonzero, cleared_zero, skipped_disabled, skipped_oob_or_null } =
            COUNTERS.snapshot(disabled_phase_calls);
        tracing::info!(
            calls, bound_nonzero, cleared_zero, skipped_disabled, skipped_oob_or_null,
            "lighting_seed_6slots: exit summary"
        );
    }

    pub(super) const GCTX_SRV_TABLE_OFF: usize = 0x40;
    pub(super) const GCTX_UAV_TABLE_OFF: usize = 0x39C0;
    pub(super) const GCTX_SRV_FLAGS_OFF: usize = 0x6200;
    pub(super) const GCTX_DIRTY_OFF: usize = 0x20;
    // UAV table starts at +0x39C0 (retail 0x356ff0a-0x356ff14); capacity is 0x730 (1,840).
    pub(super) const GCTX_SRV_MAX_SLOTS: usize = (GCTX_UAV_TABLE_OFF - GCTX_SRV_TABLE_OFF) / 8;

    const RVA_NOTIFY_SRV_SLOT: usize = 0x04D9_DCB0;

    // Global slot ID table RVAs (u16; slot = id >> 2, dirty bit = 1 << (id & 3)).
    pub(super) const ID_TILE_LIST: usize = 0x0876_CF94;
    pub(super) const ID_LOCAL_SHADOW_TILES: usize = 0x08D4_1DFC;
    pub(super) const ID_LOCAL_SHADOW_LOOKUP: usize = 0x08D4_1E0A;
    pub(super) const ID_PREV_PIC_A: usize = 0x0876_A794;
    pub(super) const ID_PREV_PIC_B: usize = 0x0876_A79A;
    pub(super) const ID_STOCHASTIC_PREV: usize = 0x0876_EA44;

    // Tile list (phase-mutated during Part B: 0x3584ddb at B vs 0x3588c3b at C).
    pub(super) const RVA_TILE_LIST_ENABLE: usize = 0x0876_D283;
    pub(super) const RVA_TILE_LIST_B: usize = 0x0876_CBE0;
    pub(super) const RVA_TILE_LIST_C: usize = 0x0876_C9B0;

    // Local-light shadow tiles at the handoff (0x15b5826 -> 0x35d9a60 @ 0x35daae8).
    pub(super) const RVA_LOCAL_SHADOW_TILES_PTR: usize = 0x08D4_1F80;

    // Local-light shadow lookup (session-static, null on frame 0: 0x1428277 / 0x50d0ad0).
    pub(super) const RVA_LOCAL_SHADOW_LOOKUP_IDX: usize = 0x08D4_2238;
    pub(super) const RVA_LOCAL_SHADOW_LOOKUP_ARR: usize = 0x08D4_2120;

    // Previous-frame picture SRVs (0x3571820 -> 0x3567d20/0x35713e0, 0x356fd10).
    pub(super) const RVA_PREV_PIC_ENABLE_A: usize = 0x0876_A0D8;
    pub(super) const RVA_PREV_PIC_ENABLE_B: usize = 0x0876_A180;
    pub(super) const RVA_PREV_PIC_IDX: usize = 0x0876_A128;
    pub(super) const RVA_PREV_PIC_ARR: usize = 0x0876_A270;
    // 0x876a794 is phase-mutated during Part B: 0x3565e70 at B vs 0x3570bb9 at C.
    pub(super) const RVA_PREV_PIC_A_SRC_B: usize = 0x08D4_2A80;
    pub(super) const RVA_PREV_PIC_A_SRC_C: usize = 0x0876_A2E0;

    // Stochastic RT reflections prev-frame picture (0x3598ef0 -> 0x35915a0 -> 0x55bef00(1)).
    pub(super) const RVA_STOCHASTIC_ENABLE_A: usize = 0x0876_E10C;
    pub(super) const RVA_STOCHASTIC_ENABLE_B: usize = 0x0876_E1C0;
    pub(super) const RVA_STOCHASTIC_FALLBACK_NULL: usize = 0x0A95_8670;
    pub(super) const RVA_STOCHASTIC_FALLBACK_OFF: usize = 0x0876_A850;

    #[inline]
    unsafe fn read_u8(addr: usize) -> u8 {
        unsafe { (addr as *const u8).read_volatile() }
    }

    #[inline]
    unsafe fn read_u16(addr: usize) -> u16 {
        unsafe { (addr as *const u16).read_volatile() }
    }

    #[inline]
    unsafe fn read_u32(addr: usize) -> u32 {
        unsafe { (addr as *const u32).read_volatile() }
    }

    #[inline]
    unsafe fn read_u64(addr: usize) -> u64 {
        unsafe { (addr as *const u64).read_volatile() }
    }

    #[inline]
    fn is_valid_srv_id(id: u16) -> bool {
        id != 0 && usize::from(id >> 2) < GCTX_SRV_MAX_SLOTS
    }

    #[inline]
    unsafe fn read_view_28(obj: u64) -> Option<u64> {
        if obj == 0 {
            None
        } else {
            Some(unsafe { read_u64(obj as usize + 0x28) })
        }
    }

    #[inline]
    unsafe fn read_nested_view_28(obj: u64) -> Option<u64> {
        if obj == 0 {
            None
        } else {
            let inner = unsafe { read_u64(obj as usize + 0x08) };
            unsafe { read_view_28(inner) }
        }
    }

    /// Resolves (encoded ID, live view, enabled) from live globals.
    /// A missing view skips the binding. Some(0) clears a stale binding.
    unsafe fn resolve_all(base: usize, is_part_c: bool) -> [(u16, Option<u64>, bool); SLOT_COUNT] {
        // SAFETY: caller guarantees `base` points at a mapped image (or test mirror).
        unsafe {
            let tile_list_id = read_u16(base + ID_TILE_LIST);
            let tile_list_on =
                is_valid_srv_id(tile_list_id) && read_u8(base + RVA_TILE_LIST_ENABLE) == 1;
            let tile_list_ptr = if tile_list_on {
                let src_rva = if is_part_c { RVA_TILE_LIST_C } else { RVA_TILE_LIST_B };
                read_view_28(read_u64(base + src_rva))
            } else {
                None
            };

            let local_tiles_id = read_u16(base + ID_LOCAL_SHADOW_TILES);
            let local_tiles_ptr = if is_valid_srv_id(local_tiles_id) {
                read_nested_view_28(read_u64(base + RVA_LOCAL_SHADOW_TILES_PTR))
            } else {
                None
            };

            let local_lookup_id = read_u16(base + ID_LOCAL_SHADOW_LOOKUP);
            let local_lookup_ptr = if is_valid_srv_id(local_lookup_id) {
                let lookup_idx = read_u32(base + RVA_LOCAL_SHADOW_LOOKUP_IDX);
                if lookup_idx < 2 {
                    read_view_28(read_u64(base + RVA_LOCAL_SHADOW_LOOKUP_ARR + (lookup_idx as usize) * 8))
                } else {
                    None
                }
            } else {
                None
            };

            let prev_on = read_u8(base + RVA_PREV_PIC_ENABLE_A) == 1;
            let prev_b_on = prev_on && read_u8(base + RVA_PREV_PIC_ENABLE_B) == 1;
            let prev_idx = read_u32(base + RVA_PREV_PIC_IDX);

            let prev_a_id = read_u16(base + ID_PREV_PIC_A);
            let prev_a_ptr = if is_valid_srv_id(prev_a_id) && prev_b_on {
                let src_rva = if is_part_c { RVA_PREV_PIC_A_SRC_C } else { RVA_PREV_PIC_A_SRC_B };
                read_nested_view_28(read_u64(base + src_rva))
            } else {
                None
            };

            let prev_b_id = read_u16(base + ID_PREV_PIC_B);
            let prev_b_ptr = if is_valid_srv_id(prev_b_id) && prev_b_on && prev_idx < 2 {
                read_nested_view_28(read_u64(base + RVA_PREV_PIC_ARR + (prev_idx as usize) * 8))
            } else {
                None
            };

            let stochastic_id = read_u16(base + ID_STOCHASTIC_PREV);
            let stochastic_on = is_valid_srv_id(stochastic_id)
                && read_u8(base + RVA_STOCHASTIC_ENABLE_A) == 1
                && read_u8(base + RVA_STOCHASTIC_ENABLE_B) == 1;
            let stochastic_ptr = if stochastic_on {
                if prev_on {
                    if prev_idx < 2 {
                        let obj = read_u64(base + RVA_PREV_PIC_ARR + (prev_idx as usize) * 8);
                        let inner = if obj != 0 {
                            read_u64(obj as usize + 0x08)
                        } else {
                            read_u64(base + RVA_STOCHASTIC_FALLBACK_NULL)
                        };
                        read_view_28(inner)
                    } else {
                        None
                    }
                } else {
                    read_view_28(read_u64(base + RVA_STOCHASTIC_FALLBACK_OFF))
                }
            } else {
                None
            };

            [
                (tile_list_id, tile_list_ptr, tile_list_on),
                (local_tiles_id, local_tiles_ptr, true),
                (local_lookup_id, local_lookup_ptr, true),
                (prev_a_id, prev_a_ptr, prev_b_on),
                (prev_b_id, prev_b_ptr, prev_b_on),
                (stochastic_id, stochastic_ptr, stochastic_on),
            ]
        }
    }

    /// Writes a single SRV slot into `gctx` matching retail inline binding
    /// sequences (e.g. `0x3584df7-0x3584e20`): updates `gctx+0x40+slot*8`
    /// (including `0` to clear a stale view), sets dirty bit `1 << (id & 3)` in
    /// `gctx+0x20`, calls `0x4d9dcb0(gctx, id, 0)`, and zeroes `u16` flags at
    /// `gctx+0x6200+slot*2`. Returns `true` if updated.
    #[inline]
    pub(super) unsafe fn write_srv_slot(
        gctx: usize,
        id: u16,
        ptr: u64,
        notify: extern "system" fn(usize, u16, u64),
    ) -> bool {
        if gctx == 0 || !is_valid_srv_id(id) {
            return false;
        }
        let slot = usize::from(id >> 2);
        // SAFETY: caller guarantees `gctx` is a valid per-thread graphics context.
        unsafe {
            let cell = (gctx + GCTX_SRV_TABLE_OFF + slot * 8) as *mut u64;
            if cell.read() == ptr {
                return false;
            }
            cell.write(ptr);
            let dirty = (gctx + GCTX_DIRTY_OFF) as *mut u64;
            dirty.write(dirty.read() | (1u64 << (id & 3)));
            notify(gctx, id, 0);
            *((gctx + GCTX_SRV_FLAGS_OFF + slot * 2) as *mut u16) = 0;
            true
        }
    }

    unsafe fn seed_with_notify(
        base: usize,
        gctx: usize,
        is_part_c: bool,
        notify: extern "system" fn(usize, u16, u64),
    ) -> Counts {
        let mut counts = Counts { calls: 1, ..Counts::default() };
        // SAFETY: caller guarantees mapped base and a valid per-thread gctx.
        for (id, view, enabled) in unsafe { resolve_all(base, is_part_c) } {
            if let Some(ptr) = view {
                if unsafe { write_srv_slot(gctx, id, ptr, notify) } {
                    counts.cleared_zero += u64::from(ptr == 0);
                    counts.bound_nonzero += u64::from(ptr != 0);
                }
            } else if !enabled && is_valid_srv_id(id) {
                counts.skipped_disabled += 1;
            } else {
                counts.skipped_oob_or_null += 1;
            }
        }
        counts
    }

    pub(super) unsafe fn seed(base: usize, gctx: usize, is_part_c: bool) -> bool {
        if base == 0 || gctx == 0 {
            COUNTERS.record(Counts {
                calls: 1,
                skipped_oob_or_null: SLOT_COUNT as u64,
                ..Counts::default()
            });
            return false;
        }
        // SAFETY: the caller supplies valid base/gctx. The RVA is the slot notifier.
        unsafe {
            let notify: extern "system" fn(usize, u16, u64) =
                std::mem::transmute(base + RVA_NOTIFY_SRV_SLOT);
            COUNTERS.record(seed_with_notify(base, gctx, is_part_c, notify));
        }
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::Mutex;

        static NOTIFY_LOG: Mutex<Vec<(usize, u16, u64)>> = Mutex::new(Vec::new());
        static NOTIFY_TEST_LOCK: Mutex<()> = Mutex::new(());

        extern "system" fn mock_notify(gctx: usize, id: u16, value: u64) {
            NOTIFY_LOG.lock().unwrap().push((gctx, id, value));
        }

        // Compact fake image holding only the RVAs touched by `resolve_all`.
        struct FakeImage {
            buf: Vec<u8>,
        }

        const FAKE_BASE_RVA: usize = 0x0876_A000;
        const FAKE_LEN: usize = 0x0220_0000; // covers 0x0876_A000..0x0A96_A000

        impl FakeImage {
            fn new() -> Self {
                Self { buf: vec![0u8; FAKE_LEN] }
            }

            fn fake_base(&self) -> usize {
                self.buf.as_ptr() as usize - FAKE_BASE_RVA
            }

            fn put_u8(&mut self, rva: usize, v: u8) {
                self.buf[rva - FAKE_BASE_RVA] = v;
            }

            fn put_u16(&mut self, rva: usize, v: u16) {
                let off = rva - FAKE_BASE_RVA;
                self.buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }

            fn put_u32(&mut self, rva: usize, v: u32) {
                let off = rva - FAKE_BASE_RVA;
                self.buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }

            fn put_u64(&mut self, rva: usize, v: u64) {
                let off = rva - FAKE_BASE_RVA;
                self.buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
            }
        }

        #[repr(align(16))]
        struct ObjView {
            bytes: [u8; 0x38],
        }

        impl ObjView {
            fn with_ptr28(ptr28: u64) -> Self {
                let mut o = Self { bytes: [0; 0x38] };
                o.bytes[0x28..0x30].copy_from_slice(&ptr28.to_le_bytes());
                o
            }

            fn with_inner(inner_ptr: u64) -> Self {
                let mut o = Self { bytes: [0; 0x38] };
                o.bytes[0x08..0x10].copy_from_slice(&inner_ptr.to_le_bytes());
                o
            }

            fn addr(&self) -> u64 {
                self.bytes.as_ptr() as u64
            }
        }

        unsafe fn seed_writes(base: usize, gctx: usize, is_part_c: bool) -> u64 {
            let counts = unsafe { seed_with_notify(base, gctx, is_part_c, mock_notify) };
            counts.bound_nonzero + counts.cleared_zero
        }

        #[test]
        fn exit_counts_bind_clear_and_disabled_skip() {
            let _test_guard = NOTIFY_TEST_LOCK.lock().unwrap();
            let counters = Counters::new();
            let mut img = FakeImage::new();
            img.put_u16(ID_TILE_LIST, 0x941);
            img.put_u8(RVA_TILE_LIST_ENABLE, 1);
            let bound = ObjView::with_ptr28(0x1234);
            let cleared = ObjView::with_ptr28(0);
            img.put_u64(RVA_TILE_LIST_B, bound.addr());
            let mut gctx = make_gctx();
            let gctx = gctx.as_mut_ptr() as usize;
            NOTIFY_LOG.lock().unwrap().clear();

            counters.record(unsafe { seed_with_notify(img.fake_base(), gctx, false, mock_notify) });
            // A repeated bind is a no-op. Only changes count as writes.
            counters.record(unsafe { seed_with_notify(img.fake_base(), gctx, false, mock_notify) });
            img.put_u64(RVA_TILE_LIST_B, cleared.addr());
            counters.record(unsafe { seed_with_notify(img.fake_base(), gctx, false, mock_notify) });
            img.put_u8(RVA_TILE_LIST_ENABLE, 0);
            counters.record(unsafe { seed_with_notify(img.fake_base(), gctx, false, mock_notify) });

            assert_eq!(NOTIFY_LOG.lock().unwrap().len(), 2);
            assert_eq!(counters.snapshot(0), Counts {
                calls: 4,
                bound_nonzero: 1,
                cleared_zero: 1,
                skipped_disabled: 1,
                skipped_oob_or_null: 20,
            });
            // An OFF phase bypasses the seeder and skips each of its six slots.
            assert_eq!(Counters::new().snapshot(1), Counts {
                skipped_disabled: 6,
                ..Counts::default()
            });
        }

        fn make_gctx() -> Vec<u8> {
            // Covers SRV table (0x40..0x39C0), UAV table, and SRV flags (0x6200..0x7060).
            vec![0u8; 0x7100]
        }

        #[test]
        fn lighting_seed_6slots_defaults_on_with_the_split_and_allows_explicit_disable() {
            use crate::flag_child::assert_in_flag_child;
            const TEST: &str = concat!(module_path!(), "::lighting_seed_6slots_defaults_on_with_the_split_and_allows_explicit_disable");
            let check = |seed: bool, probe: bool| {
                super::super::init_lighting_slot_flags();
                assert_eq!(super::super::lighting_seed_6slots_enabled(), seed);
                assert_eq!(super::super::lighting_slot_probe_enabled(), probe);
            };
            assert_in_flag_child(TEST, &[], || check(true, false));
            for off in ["0", "false", "off"] {
                assert_in_flag_child(TEST, &[("LARP_LIGHTING_SEED_6SLOTS", off)], || check(false, false));
            }
            assert_in_flag_child(TEST, &[("LARP_LIGHTING_SPLIT", "0")], || check(false, false));
            assert_in_flag_child(TEST, &[("LARP_LIGHTING_SLOT_PROBE", "1")], || check(true, true));
        }

        #[test]
        fn slot_probe_defaults_off_and_accepts_opt_in() {
            for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no"), Some("2")] {
                assert!(!super::super::parse_lighting_slot_probe(off), "{off:?}");
            }
            for on in ["1", " 1 ", "true", "TRUE", "on", "ON", "yes", "Yes"] {
                assert!(super::super::parse_lighting_slot_probe(Some(on)), "{on}");
            }
        }

        #[test]
        fn seeds_all_6_slots_for_part_b_and_part_c_with_exact_divergence() {
            let _test_guard = NOTIFY_TEST_LOCK.lock().unwrap();
            let mut img = FakeImage::new();
            // Retail slot IDs observed in live probe.
            let ids = [0x941u16, 0x991, 0xE9D, 0xB85, 0xB7D, 0xFE1];
            img.put_u16(ID_TILE_LIST, ids[0]);
            img.put_u16(ID_LOCAL_SHADOW_TILES, ids[1]);
            img.put_u16(ID_LOCAL_SHADOW_LOOKUP, ids[2]);
            img.put_u16(ID_PREV_PIC_A, ids[3]);
            img.put_u16(ID_PREV_PIC_B, ids[4]);
            img.put_u16(ID_STOCHASTIC_PREV, ids[5]);

            // Enable flags.
            img.put_u8(RVA_TILE_LIST_ENABLE, 1);
            img.put_u8(RVA_PREV_PIC_ENABLE_A, 1);
            img.put_u8(RVA_PREV_PIC_ENABLE_B, 1);
            img.put_u8(RVA_STOCHASTIC_ENABLE_A, 1);
            img.put_u8(RVA_STOCHASTIC_ENABLE_B, 1);

            let tile_b = ObjView::with_ptr28(0x115D_3D4C0);
            let tile_c = ObjView::with_ptr28(0x115D_3E0C0);
            img.put_u64(RVA_TILE_LIST_B, tile_b.addr());
            img.put_u64(RVA_TILE_LIST_C, tile_c.addr());

            let dfc_inner = ObjView::with_ptr28(0x2000_0612);
            let dfc_outer = ObjView::with_inner(dfc_inner.addr());
            img.put_u64(RVA_LOCAL_SHADOW_TILES_PTR, dfc_outer.addr());

            let e0a_0 = ObjView::with_ptr28(0x2000_0935);
            let e0a_1 = ObjView::with_ptr28(0x2000_1935);
            img.put_u32(RVA_LOCAL_SHADOW_LOOKUP_IDX, 0);
            img.put_u64(RVA_LOCAL_SHADOW_LOOKUP_ARR, e0a_0.addr());
            img.put_u64(RVA_LOCAL_SHADOW_LOOKUP_ARR + 8, e0a_1.addr());

            let a794_b_inner = ObjView::with_ptr28(0x1191_00E80);
            let a794_b_outer = ObjView::with_inner(a794_b_inner.addr());
            let a794_c_inner = ObjView::with_ptr28(0x1199_126C0);
            let a794_c_outer = ObjView::with_inner(a794_c_inner.addr());
            img.put_u64(RVA_PREV_PIC_A_SRC_B, a794_b_outer.addr());
            img.put_u64(RVA_PREV_PIC_A_SRC_C, a794_c_outer.addr());

            let pp0_inner = ObjView::with_ptr28(0x3000_0735);
            let pp0_outer = ObjView::with_inner(pp0_inner.addr());
            let pp1_inner = ObjView::with_ptr28(0x3000_1735);
            let pp1_outer = ObjView::with_inner(pp1_inner.addr());
            img.put_u32(RVA_PREV_PIC_IDX, 0);
            img.put_u64(RVA_PREV_PIC_ARR, pp0_outer.addr());
            img.put_u64(RVA_PREV_PIC_ARR + 8, pp1_outer.addr());

            // Seed Part B.
            let mut gctx_b = make_gctx();
            let gctx_b_ptr = gctx_b.as_mut_ptr() as usize;
            // Pre-poison flags to prove seeding zeroes them to 0.
            for &id in &ids {
                let slot = usize::from(id >> 2);
                unsafe {
                    *((gctx_b_ptr + GCTX_SRV_FLAGS_OFF + slot * 2) as *mut u16) = 0xBEEF;
                }
            }
            NOTIFY_LOG.lock().unwrap().clear();
            let written_b = unsafe { seed_writes(img.fake_base(), gctx_b_ptr, false) };
            assert_eq!(written_b, 6);
            let expected_b = [
                0x115D_3D4C0u64,
                0x2000_0612,
                0x2000_0935,
                0x1191_00E80,
                0x3000_0735,
                0x3000_0735, // 0x876ea44 aliases 0x876a79a when 0x876a0d8 == 1
            ];
            let mut expected_dirty = 0u64;
            for (&id, &exp) in ids.iter().zip(expected_b.iter()) {
                let slot = usize::from(id >> 2);
                unsafe {
                    assert_eq!(*((gctx_b_ptr + GCTX_SRV_TABLE_OFF + slot * 8) as *const u64), exp);
                    assert_eq!(*((gctx_b_ptr + GCTX_SRV_FLAGS_OFF + slot * 2) as *const u16), 0);
                }
                expected_dirty |= 1u64 << (id & 3);
            }
            assert_eq!(unsafe { *((gctx_b_ptr + GCTX_DIRTY_OFF) as *const u64) }, expected_dirty);
            assert_eq!(NOTIFY_LOG.lock().unwrap().len(), 6);
            assert_eq!(
                NOTIFY_LOG.lock().unwrap()[0],
                (gctx_b_ptr, ids[0], 0)
            );

            // Re-running with unchanged live pointers is a no-op (zero extra notifies).
            NOTIFY_LOG.lock().unwrap().clear();
            assert_eq!(unsafe { seed_writes(img.fake_base(), gctx_b_ptr, false) }, 0);
            assert!(NOTIFY_LOG.lock().unwrap().is_empty());

            // Flip ping-pong indices across frames: fresh pointers bind immediately (no stale cache).
            img.put_u32(RVA_LOCAL_SHADOW_LOOKUP_IDX, 1);
            img.put_u32(RVA_PREV_PIC_IDX, 1);
            let mut gctx_c = make_gctx();
            let gctx_c_ptr = gctx_c.as_mut_ptr() as usize;
            NOTIFY_LOG.lock().unwrap().clear();
            let written_c = unsafe { seed_writes(img.fake_base(), gctx_c_ptr, true) };
            assert_eq!(written_c, 6);
            let expected_c = [
                0x115D_3E0C0u64, // Part C tile list
                0x2000_0612,     // session-static
                0x2000_1935,     // flipped lookup idx=1
                0x1199_126C0,    // Part C prev pic A
                0x3000_1735,     // flipped prev pic idx=1
                0x3000_1735,     // flipped alias
            ];
            for (&id, &exp) in ids.iter().zip(expected_c.iter()) {
                let slot = usize::from(id >> 2);
                unsafe {
                    assert_eq!(*((gctx_c_ptr + GCTX_SRV_TABLE_OFF + slot * 8) as *const u64), exp);
                    assert_eq!(*((gctx_c_ptr + GCTX_SRV_FLAGS_OFF + slot * 2) as *const u16), 0);
                }
            }
            assert_eq!(NOTIFY_LOG.lock().unwrap().len(), 6);
        }

        #[test]
        fn frame0_nulls_and_disabled_flags_are_safe() {
            let _test_guard = NOTIFY_TEST_LOCK.lock().unwrap();
            let mut img = FakeImage::new();
            img.put_u16(ID_TILE_LIST, 0x941);
            img.put_u16(ID_LOCAL_SHADOW_TILES, 0x991);
            img.put_u16(ID_LOCAL_SHADOW_LOOKUP, 0xE9D);
            img.put_u16(ID_PREV_PIC_A, 0xB85);
            img.put_u16(ID_PREV_PIC_B, 0xB7D);
            img.put_u16(ID_STOCHASTIC_PREV, 0xFE1);

            // All globals zero (frame 0): zero writes, zero notifies, zero crashes.
            let mut gctx = make_gctx();
            let gctx_ptr = gctx.as_mut_ptr() as usize;
            NOTIFY_LOG.lock().unwrap().clear();
            assert_eq!(unsafe { seed_writes(img.fake_base(), gctx_ptr, false) }, 0);
            assert_eq!(unsafe { *((gctx_ptr + GCTX_DIRTY_OFF) as *const u64) }, 0);
            assert!(NOTIFY_LOG.lock().unwrap().is_empty());

            // Out-of-range ping-pong indices (>= 2) are skipped safely.
            img.put_u8(RVA_PREV_PIC_ENABLE_A, 1);
            img.put_u8(RVA_PREV_PIC_ENABLE_B, 1);
            img.put_u8(RVA_STOCHASTIC_ENABLE_A, 1);
            img.put_u8(RVA_STOCHASTIC_ENABLE_B, 1);
            img.put_u32(RVA_LOCAL_SHADOW_LOOKUP_IDX, 2);
            img.put_u32(RVA_PREV_PIC_IDX, 3);
            let resolved = unsafe { resolve_all(img.fake_base(), true) };
            assert!(resolved.iter().all(|&(_, p, _)| p.is_none()));

            // Stochastic fallbacks match 0x55bef00(1):
            // 1) prev_on=1 with null arr[idx] -> uses 0x0a95_8670.
            let fb_null = ObjView::with_ptr28(0x4000_0001);
            img.put_u32(RVA_PREV_PIC_IDX, 0);
            img.put_u64(RVA_STOCHASTIC_FALLBACK_NULL, fb_null.addr());
            let r1 = unsafe { resolve_all(img.fake_base(), false) };
            assert_eq!(r1[5], (0xFE1, Some(0x4000_0001), true));

            // 2) prev_on=0 -> uses 0x0876_a850.
            let fb_off = ObjView::with_ptr28(0x4000_0002);
            img.put_u8(RVA_PREV_PIC_ENABLE_A, 0);
            img.put_u64(RVA_STOCHASTIC_FALLBACK_OFF, fb_off.addr());
            let r2 = unsafe { resolve_all(img.fake_base(), false) };
            assert_eq!(r2[5], (0xFE1, Some(0x4000_0002), true));

            // Real SRV capacity is 0x730 (1,840): 0x72f passes, 0x730 is rejected without touching UAV table at +0x39C0.
            assert_eq!(GCTX_SRV_MAX_SLOTS, 0x730);
            let sentinel = 0xDEAD_BEEF_CAFE_BABEu64;
            unsafe {
                *((gctx_ptr + GCTX_UAV_TABLE_OFF) as *mut u64) = sentinel;
            }
            assert!(unsafe { write_srv_slot(gctx_ptr, 0x72fu16 << 2, 0x1234, mock_notify) });
            NOTIFY_LOG.lock().unwrap().clear();
            assert!(!unsafe { write_srv_slot(gctx_ptr, 0, 0x1234, mock_notify) });
            assert!(!unsafe { write_srv_slot(gctx_ptr, 0x730u16 << 2, 0x1234, mock_notify) });
            assert!(!unsafe { write_srv_slot(gctx_ptr, (0x730u16 << 2) | 1, 0x1234, mock_notify) });
            assert!(!unsafe { write_srv_slot(0, 0x941, 0x1234, mock_notify) });
            // Already-zero slot remains a no-op when written with 0.
            assert!(!unsafe { write_srv_slot(gctx_ptr, 0x941, 0, mock_notify) });
            assert_eq!(unsafe { *((gctx_ptr + GCTX_UAV_TABLE_OFF) as *const u64) }, sentinel);
            assert!(NOTIFY_LOG.lock().unwrap().is_empty());
        }

        #[test]
        fn slot_1016_clears_stale_binding_when_view_becomes_zero() {
            let _test_guard = NOTIFY_TEST_LOCK.lock().unwrap();
            let mut img = FakeImage::new();
            let id_1016 = 0xFE1u16; // slot 1016, dirty bit 1 << 1
            let slot = usize::from(id_1016 >> 2);
            assert_eq!(slot, 1016);
            img.put_u16(ID_STOCHASTIC_PREV, id_1016);
            img.put_u8(RVA_STOCHASTIC_ENABLE_A, 1);
            img.put_u8(RVA_STOCHASTIC_ENABLE_B, 1);
            img.put_u8(RVA_PREV_PIC_ENABLE_A, 1);
            img.put_u32(RVA_PREV_PIC_IDX, 0);

            let mut inner = ObjView::with_ptr28(0x5555_1016);
            let outer = ObjView::with_inner(inner.addr());
            img.put_u64(RVA_PREV_PIC_ARR, outer.addr());

            let mut gctx = make_gctx();
            let gctx_ptr = gctx.as_mut_ptr() as usize;
            NOTIFY_LOG.lock().unwrap().clear();
            assert_eq!(unsafe { seed_writes(img.fake_base(), gctx_ptr, false) }, 1);
            unsafe {
                assert_eq!(*((gctx_ptr + GCTX_SRV_TABLE_OFF + slot * 8) as *const u64), 0x5555_1016);
                // Reset dirty and poison flags so the P -> 0 clear must update both.
                *((gctx_ptr + GCTX_DIRTY_OFF) as *mut u64) = 0;
                *((gctx_ptr + GCTX_SRV_FLAGS_OFF + slot * 2) as *mut u16) = 0xCAFE;
            }
            NOTIFY_LOG.lock().unwrap().clear();

            // Enabled object stays valid, but its +0x28 view transitions P -> 0.
            inner.bytes[0x28..0x30].copy_from_slice(&0u64.to_le_bytes());
            assert_eq!(unsafe { seed_writes(img.fake_base(), gctx_ptr, false) }, 1);
            unsafe {
                assert_eq!(*((gctx_ptr + GCTX_SRV_TABLE_OFF + slot * 8) as *const u64), 0);
                assert_eq!(*((gctx_ptr + GCTX_DIRTY_OFF) as *const u64), 1u64 << (id_1016 & 3));
                assert_eq!(*((gctx_ptr + GCTX_SRV_FLAGS_OFF + slot * 2) as *const u16), 0);
            }
            assert_eq!(*NOTIFY_LOG.lock().unwrap(), vec![(gctx_ptr, id_1016, 0)]);

            // Missing intermediate object or disabled pass skips (None) rather than clearing.
            let mut inner_zero = ObjView::with_inner(0);
            img.put_u64(RVA_PREV_PIC_ARR, inner_zero.addr());
            assert_eq!(unsafe { resolve_all(img.fake_base(), false) }[5], (id_1016, None, true));
            inner_zero.bytes[0x08..0x10].copy_from_slice(&inner.addr().to_le_bytes());
            img.put_u8(RVA_STOCHASTIC_ENABLE_B, 0);
            assert_eq!(unsafe { resolve_all(img.fake_base(), false) }[5], (id_1016, None, false));
        }
    }
}

/// Binds a static global CBV (`base + cbv_rva`) into `gctx + 0x5540` under the
/// engine's global var ID at `base + id_rva`, matching `0x3574440` / `0x1d9c50`.
#[inline]
unsafe fn bind_static_cbv(base: usize, gctx: usize, id_rva: usize, cbv_rva: usize) {
    unsafe {
        let id = *((base + id_rva) as *const u16) as u32;
        if id == 0 {
            return;
        }
        let slot = (id >> 2) as usize;
        let cbv = (base + cbv_rva) as u64;
        let cell = (gctx + 0x5540 + slot * 8) as *mut u64;
        if cell.read() != cbv {
            cell.write(cbv);
            let dirty = (gctx + 0x20) as *mut u64;
            dirty.write(dirty.read() | (0x1000u64 << (id & 3)));
            let notify: extern "system" fn(usize, u32, u32) = std::mem::transmute(base + 0x04DA_8E20);
            notify(gctx, id, 0);
            *((gctx + 0x70C0 + slot * 2) as *mut u16) = 0;
        }
    }
}

/// Called by `larp_light_at_3f` (`0x15b4b71`). For Part A2 (`role == 4`),
/// Part B (`role == 2`), or Part C (`role == 3`), binds the pure per-thread
/// `gctx` deferred lighting globals and returns the target address. The out
/// byte supplies either A2's retail DIL or the marker for B/C's full pointer.
extern "C" fn on_light_at_3f(redirect_dil: &mut u8) -> usize {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role != 2 && role != 3 && role != 4 {
        return 0;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: called on Part A2/B/C's subrender worker after Prolog initialized TLS
    // and `gctx`; these helpers are verified pure per-thread `gctx` bindings
    // with zero draws and zero shared global writes.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        // Depth copy (`0x11018c0`) is executed by Part A1 on GPU before Part A2/B/C submits.
        *((tls + 0x973) as *mut u8) = 1;
        *((tls + 0x974) as *mut u32) = 0;
        if role != 4 {
            // Stochastic RT Reflections per-thread TLS state set by Part A2 (`0x15b5723` ->
            // `0x358f5a0(0)` and `0x15b5728` -> `0x3598ef0`) and read by Part B & C.
            *((tls + 0x9A0) as *mut u32) = 0;
            *((tls + 0x9A4) as *mut u8) = 1;
            *((tls + 0x9A5) as *mut u8) = 0;
        }

        let bind_gbuffers: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        if role != 4 {
            let bind_depth_srv: extern "system" fn() = std::mem::transmute(base + 0x050C_CB70);
            let bind_cbv_1: extern "system" fn() = std::mem::transmute(base + 0x001D_9C50);
            let bind_cbv_2: extern "system" fn() = std::mem::transmute(base + 0x001D_9CF0);
            let bind_gi_cbv: extern "system" fn() = std::mem::transmute(base + 0x0357_4440);
            bind_depth_srv();
            bind_cbv_1();
            bind_cbv_2();
            bind_gi_cbv();
            if role == 3 && gctx != 0 {
                rebind_deferred_mirror_cbvs(base, gctx);
            }
            let probe = lighting_slot_probe_enabled() && (role == 2 || role == 3);
            if probe {
                let bucket = if role == 2 {
                    lighting_slot_probe::SPLIT_B
                } else {
                    lighting_slot_probe::SPLIT_C
                };
                lighting_slot_probe::sample(bucket, base, gctx);
            }
            if lighting_seed_6slots_enabled() && lighting_seed_6slots::seed(base, gctx, role == 3) {
                if probe {
                    let post_bucket = if role == 2 {
                        lighting_slot_probe::SPLIT_B_POST
                    } else {
                        lighting_slot_probe::SPLIT_C_POST
                    };
                    lighting_slot_probe::sample(post_bucket, base, gctx);
                }
            }
        }
    }
    *redirect_dil = if role == 4 { u8::from(PART_A2_DIL.load(Ordering::Acquire)) } else { 2 };
    match role {
        4 => base + 0x015B_5120,
        3 => base + 0x015B_63AB,
        _ => base + 0x015B_5C3C,
    }
}

/// Called by `larp_light_at_5120` (`0x15b5120: call 0x50ccb70`, right after
/// depth copy + `UnlockRT(0x4fa7ab0)`, at exact RT-depth=0, crossing=0).
/// In 4-way split mode, Part A1 (`role == 1`) jumps directly to Epilog.
extern "C" fn on_light_at_5120() -> usize {
    let is_4way = SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    if !is_4way && !SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
        return 0;
    }
    if TLS_LIGHT_ROLE.with(|c| c.get()) == 1 {
        light_signal_part_a1_done();
        if is_4way {
            return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
        }
    }
    0
}

/// Called by `larp_light_at_49` (`0x15b5c66`). For Part A (`role == 1` in 2/3-way)
/// or Part A2 (`role == 4` in 4-way), signals `PART_A_DONE` and returns Epilog.
extern "C" fn on_light_at_49() -> usize {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if lighting_slot_probe_enabled() && role == 0 {
        // SAFETY: unsplit single-pass probe at Part B equivalent marker 0x49.
        unsafe { lighting_slot_probe::sample_current_thread(lighting_slot_probe::UNSPLIT_B) };
    }
    if role != 1 && role != 4 {
        return 0;
    }
    light_signal_part_a_done();
    LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84
}

/// Called by `larp_p11_at_58` (`0x1258b62: call 0x369a50`, Marker `0x58`).
/// For P11 Part B (`role == 2`), binds the per-worker viewport (`0x5003ee0`)
/// and depth/color global (`0x50cc3c0(0)`), then jumps to `0x12590b2` (`0x6d`).
extern "C" fn on_p11_at_58(this_ptr: usize) -> usize {
    if TLS_P11_ROLE.with(|c| c.get()) != 2 {
        return 0;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: called on P11 Part B's worker after Prolog set `r15 = tls+0x12a8`,
    // `rsi = gctx`, `rdi = this_ptr`. Replays the exact per-worker viewport and
    // global binding active at `0x12590b2`.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        let worker_idx = *((tls + 0x1294) as *const u8) as usize;
        let vp_ptr = this_ptr + 0x7C0 + worker_idx * 0x730;
        let set_vp: extern "system" fn(usize) = std::mem::transmute(base + 0x0500_3EE0);
        let bind_g0: extern "system" fn(u32) = std::mem::transmute(base + 0x050C_C3C0);
        let bind_gbuffers: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
        let bind_depth_srv: extern "system" fn() = std::mem::transmute(base + 0x050C_CB70);
        let bind_cbv_1: extern "system" fn() = std::mem::transmute(base + 0x001D_9C50);
        let bind_cbv_2: extern "system" fn() = std::mem::transmute(base + 0x001D_9CF0);
        let bind_gi_cbv: extern "system" fn() = std::mem::transmute(base + 0x0357_4440);
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        set_vp(vp_ptr);
        bind_g0(0);
        bind_depth_srv();
        bind_cbv_1();
        bind_cbv_2();
        bind_gi_cbv();
    }
    base + 0x0125_90B2
}

/// Called by `larp_p11_at_6d` (`0x12590ba: call 0x369a50`, Marker `0x6d`).
/// For P11 Part A (`role == 1`), returns Epilog (`0x1259375`).
extern "C" fn on_p11_at_6d() -> usize {
    if TLS_P11_ROLE.with(|c| c.get()) == 1 {
        return LPT_BASE.load(Ordering::Relaxed) + 0x0125_9375;
    }
    0
}

/// Called by `larp_light_at_63b4` (`0x15b63b4: call 0x52d22e0`, right before
/// `LockRT(1)` + `Marker 0x4e..0x53`, at exact RT-depth=0).
/// - In 3-way split mode, Part B (`role == 2`) signals `PART_B_DONE` and jumps
///   directly to Epilog (`0x15b6d84`).
/// - Part C (`role == 3`) waits for the configured sync point before calling
///   `0x52d22e0` (`LockRT(1)`) and executing `0x4e..0x53`.
extern "C" fn on_light_at_63b4() -> usize {
    if lighting_slot_probe_enabled() && TLS_LIGHT_ROLE.with(|c| c.get()) == 0 {
        // SAFETY: unsplit single-pass probe at Part C equivalent call 0x15b63b4.
        unsafe { lighting_slot_probe::sample_current_thread(lighting_slot_probe::UNSPLIT_C) };
    }
    if !SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
        return 0;
    }
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 2 {
        light_signal_part_b_done();
        return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
    }
    if role == 3 {
        if c_after_a1_enabled() {
            FrameRole::Batch.scope(light_wait_part_a1);
        }
        FrameRole::Batch.scope(light_wait_part_c);
    }
    0
}

/// Replaces `0x15b58ae: call 0x369a50` (`Marker 0x47`). Part A / A2 signals `PAST_46`.
pub(crate) extern "system" fn light_at_47(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 1 || role == 4 {
        light_signal_past_46();
    }
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

/// Replaces `0x15b5c14: call 0x369a50` (`Marker 0x48`). Part A / A2 signals `PAST_47`.
pub(crate) extern "system" fn light_at_48(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 1 || role == 4 {
        light_signal_past_47();
    }
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

#[repr(C, align(16))]
struct DeferredMirrorConstants<T>(T);

fn deferred_mirror_flags(value: u32) -> DeferredMirrorConstants<[u32; 4]> {
    DeferredMirrorConstants([value, 0, 0, 0])
}

fn deferred_mirror_blend(
    [s0, s1, s2, s3, s6]: [f32; 5],
    dt: f32,
    mut get_tau: impl FnMut() -> f32,
    expf: impl Fn(f32) -> f32,
) -> DeferredMirrorConstants<[f32; 12]> {
    let s4 = expf(-dt / get_tau());
    let s5 = expf(dt / (get_tau() * -0.5));
    DeferredMirrorConstants([s0, s1, s2, s3, s6, 0.0, 0.0, 0.0, s4, s5, 0.0, 0.0])
}

unsafe fn rebind_deferred_mirror_state(base: usize) {
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        if gctx == 0 {
            return;
        }

        let bind_uav: extern "system" fn(usize, u8) = std::mem::transmute(base + 0x0202_E7D0);
        bind_uav(gctx, 0);
        rebind_deferred_mirror_cbvs(base, gctx);
    }
}

unsafe fn rebind_deferred_mirror_cbvs(base: usize, gctx: usize) {
    unsafe {
        let upload_cbv: extern "system" fn(usize, u32, *const u8, usize) -> usize = std::mem::transmute(base + 0x04E3_D460);
        let notify_cbv: extern "system" fn(usize, u32, usize) = std::mem::transmute(base + 0x04DA_8E20);
        let bind_cbv = |id: u16, data: *const u8, len: usize| {
            let dst = upload_cbv(gctx, u32::from(id), data, len);
            notify_cbv(gctx, u32::from(id), dst);
            *((gctx + 0x70C0 + usize::from(id >> 2) * 2) as *mut u16) = 0;
        };

        let id0 = *((base + 0x0765_8A00) as *const u16);
        if id0 != 0 {
            let flags = deferred_mirror_flags(*((base + 0x0765_8974) as *const u32));
            bind_cbv(id0, flags.0.as_ptr().cast(), size_of_val(&flags));
        }

        let id2 = *((base + 0x0765_8A02) as *const u16);
        if id2 != 0 {
            let get_weights: extern "system" fn() -> *const f32 = std::mem::transmute(base + 0x025E_85C0);
            let get_tau: extern "system" fn() -> f32 = std::mem::transmute(base + 0x025E_6980);
            let title_expf: extern "system" fn(f32) -> f32 = std::mem::transmute(base + 0x05F4_0780);
            let weights = get_weights().cast::<[f32; 5]>();
            let dt = *((base + 0x0A94_3794) as *const f32);
            let blend = deferred_mirror_blend(*weights, dt, || get_tau(), |x| title_expf(x));
            bind_cbv(id2, blend.0.as_ptr().cast(), size_of_val(&blend));
        }
    }
}

/// Replaces `0x15b6207: call 0x3298510` (`49b`). Part B waits for `PAST_46`
/// before `0x25eed00` could touch ping-pong history `0x076b9000`.
pub(crate) extern "system" fn light_at_49b(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let part_b = TLS_LIGHT_ROLE.with(|cell| cell.get()) == 2;
    if part_b {
        FrameRole::Batch.scope(light_wait_past_46);
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    let f: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(base + 0x0329_8510) };
    let result = f(a, b, c, d);
    if part_b {
        unsafe { rebind_deferred_mirror_state(base) };
    }
    result
}

/// Replaces `0x15b644a: call 0x369a50` (`Marker 0x4e`). In 2-way mode, Part B
/// waits for `PART_A_DONE`; in 3-way mode, Part C syncs at `0x15b63b4` via
/// `LARP_LIGHTING_3WAY_SYNC` (default `none`).
pub(crate) extern "system" fn light_at_4e(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 2 || role == 3 {
        FrameRole::Batch.scope(|| light_wait_at_4e(role));
    }
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

/// Optional detour on `0x369a50` installed ONLY when `LARP_LIGHTING_PARITY` is
/// enabled, so every recorded draw/dispatch carries its exact lighting marker ID.
pub(crate) extern "system" fn light_parity_marker(ctx: usize, marker_id: u32) -> u64 {
    larp_core::phase::parity_set_marker(marker_id as u8);
    let orig: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(ORIG_MARKER_369A50.load(Ordering::Acquire)) };
    orig(ctx, marker_id)
}

unsafe extern "C" {
    pub(crate) fn larp_light_at_3f();
    pub(crate) fn larp_light_at_5120();
    pub(crate) fn larp_light_at_49();
    pub(crate) fn larp_light_at_63b4();
    pub(crate) fn larp_p11_at_58();
    pub(crate) fn larp_p11_at_6d();
}

// A2 resumes before retail restores all of RDI at 0x15b59ed. B/C resume
// after that instruction and still need this_ptr. R11 is volatile at the call.
macro_rules! light_redirect_rdi {
    () => {
        "
        cmp r11b, 2
        je 8f
        mov dil, r11b
        jmp 9f
    8:
        mov rdi, rbx
    9:
        "
    };
}

std::arch::global_asm!(
    "
    .globl larp_light_at_3f
larp_light_at_3f:
    push rcx
    push rdx
    sub rsp, 0x28
    lea rcx, [rsp + 0x20]
    call {on_3f}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    mov r11b, byte ptr [rsp + 0x20]
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    ",
    light_redirect_rdi!(),
    "
    jmp rax

    .globl larp_light_at_5120
larp_light_at_5120:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_5120}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {target_5120}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    jmp rax

    .globl larp_light_at_49
larp_light_at_49:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_49}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    jmp rax

    .globl larp_light_at_63b4
larp_light_at_63b4:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_63b4}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {target_63b4}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    jmp rax

    .globl larp_p11_at_58
larp_p11_at_58:
    push rcx
    push rdx
    sub rsp, 0x28
    mov rcx, rdi
    call {on_p11_58}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    jmp rax

    .globl larp_p11_at_6d
larp_p11_at_6d:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_p11_6d}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    add rsp, 8
    jmp rax
    ",
    on_3f = sym on_light_at_3f,
    on_5120 = sym on_light_at_5120,
    on_49 = sym on_light_at_49,
    on_63b4 = sym on_light_at_63b4,
    on_p11_58 = sym on_p11_at_58,
    on_p11_6d = sym on_p11_at_6d,
    marker_target = sym LIGHT_MARKER_TARGET,
    target_5120 = sym LIGHT_5120_TARGET,
    target_63b4 = sym LIGHT_63B4_TARGET,
);

struct LightingExitGuard {
    light_kind: u8,
    is_4way: bool,
    parity_phase_1: bool,
}

impl Drop for LightingExitGuard {
    fn drop(&mut self) {
        if self.light_kind == 1 {
            light_signal_part_a1_done();
            if !self.is_4way {
                light_signal_part_a_done();
            }
        } else if self.light_kind == 5 {
            light_signal_part_a_done();
        } else if self.light_kind == 2 {
            light_signal_part_b_done();
        }
        TLS_LIGHT_ROLE.with(|c| c.set(0));
        if self.parity_phase_1 {
            larp_core::phase::parity_set_role(0, 0);
        }
    }
}

pub(crate) extern "system" fn recording_task(task: usize, gctx: usize, async_ctx: usize) -> u64 {
    FrameRole::Recording.scope(|| lpt_exec_task(task, gctx, async_ctx))
}

/// Replaces `0x43c430f: call 0x43c4370` in the subrender worker loop so the
/// critical-path lighting phase (`Part A1/A2/B/C`) defers the ~3 ms
/// once-per-frame `heap_buffers` sweep, runs at `TIME_CRITICAL`, tracks split
/// roles / parity / profiling cleanly, and feeds the live dynamic EMA LPT table.
pub(crate) extern "system" fn lpt_exec_task(task: usize, gctx: usize, async_ctx: usize) -> u64 {
    const HUD_PHASE: (u32, usize) = (30, 0x00FD_AAD0);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // light_kind: 0 = normal, 1 = Part A / A1, 2 = Part B, 3 = Part C, 4 = Lighting unsplit, 5 = Part A2 (4-way)
    // p11_kind:   0 = normal, 1 = P11 Part A, 2 = P11 Part B, 3 = P11 unsplit
    let mut light_kind: u8 = 0;
    let mut p11_kind: u8 = 0;
    let mut is_rt_bvh = false;
    let mut is_hud = false;
    let mut ema_slot: Option<usize> = None;
    if task != 0 && base != 0 {
        // SAFETY: `task` is a live record in `[0x9c3be60..]`; `[task]` is the phase object.
        unsafe {
            let phase = (task as *const usize).read();
            if phase != 0 {
                let fn_ptr = ((phase + 0x08) as *const usize).read();
                let pid = ((phase + 0x1C) as *const u32).read();
                ema_slot = Some(lpt_ema_slot(phase, base, fn_ptr, pid));
                if phase == (&raw const PART_A2_PHASE) as usize {
                    light_kind = 5;
                } else if phase == (&raw const PART_B_PHASE) as usize {
                    light_kind = 2;
                } else if phase == (&raw const PART_C_PHASE) as usize {
                    light_kind = 3;
                } else if phase == (&raw const P11_B_PHASE) as usize {
                    p11_kind = 2;
                } else {
                    let fn_rva = fn_ptr.wrapping_sub(base);
                    if fn_rva == 0x015B_4AA0 {
                        light_kind = if SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 1 } else { 4 };
                    } else if fn_rva == 0x0125_8AD0 {
                        p11_kind = if P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 1 } else { 3 };
                    } else if pid == 0x4E && fn_rva == 0x0093_CD10 {
                        is_rt_bvh = true;
                    } else {
                        is_hud = (pid, fn_rva) == HUD_PHASE;
                    }
                }
            }
        }
    }
    let is_lighting = light_kind != 0;
    let rt_boost = is_rt_bvh && rt_phase_boost_enabled();
    let is_4way = SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    let defers_heap_pass = is_lighting || rt_boost;
    if defers_heap_pass {
        larp_hle::set_defer_heap_pass(true);
    }
    let boosted = BoostedPhase {
        is_stock: rt_boost || (is_lighting && lighting_boost_enabled() && light_kind != 3),
        is_scene: p11_kind != 0,
        is_hud,
    };
    let prev_prio = boosted
        .target(larp_hle::modules::placement::boosts_critical_phases(), boost_priority)
        .and_then(raise_this_thread);

    let lighting_guard = if is_lighting {
        let tls_role = match light_kind {
            1 => 1,
            2 => 2,
            3 => 3,
            5 => 4,
            _ => 0,
        };
        TLS_LIGHT_ROLE.with(|c| c.set(tls_role));
        TLS_LIGHT_EPOCH.with(|c| c.set(SPLIT_EPOCH.load(Ordering::Acquire)));
        let parity_phase_1 = parity_phase_id() == 1;
        if parity_phase_1 {
            let (parity_role, parity_start_marker) = if is_4way {
                match light_kind {
                    5 => (2, 0x46),
                    2 => (3, 0x49),
                    3 => (4, 0x49),
                    _ => (1, 0x3e),
                }
            } else {
                match light_kind {
                    2 => (2, 0x49),
                    3 => (3, 0x49),
                    _ => (1, 0x3e),
                }
            };
            larp_core::phase::parity_set_role(parity_role, parity_start_marker);
        }
        Some(LightingExitGuard { light_kind, is_4way, parity_phase_1 })
    } else {
        None
    };
    if !is_lighting && p11_kind != 0 {
        if p11_kind == 1 {
            // `subrender_exec_task` runs right after `0x43c42f1` cleared `dep_sem`.
            p11_signal_ready();
        } else if p11_kind == 2 {
            FrameRole::Batch.scope(p11_wait_ready);
        }
        let p11_role = if p11_kind == 1 || p11_kind == 2 { p11_kind } else { 0 };
        TLS_P11_ROLE.with(|c| c.set(p11_role));
        if parity_phase_id() == 11 {
            let (pr, pm) = if p11_kind == 2 { (2, 0x6d) } else { (1, 0x58) };
            larp_core::phase::parity_set_role(pr, pm);
        }
    }

    let track_ema = ema_slot.is_some() && matches!(lpt_mode(), LptMode::Dynamic | LptMode::All);
    let t0 = if track_ema || (is_lighting && lighting_prof_enabled()) {
        light_prof_now_us()
    } else {
        0
    };

    let phase_log = larp_core::phase::enabled();
    if phase_log {
        use larp_core::phase::SubrenderRole;
        let role = match (light_kind, p11_kind) {
            (1, _) if is_4way => SubrenderRole::A1,
            (1, _) => SubrenderRole::A,
            (5, _) => SubrenderRole::A2,
            (2, _) => SubrenderRole::B,
            (3, _) => SubrenderRole::C,
            (_, 1) => SubrenderRole::P11A,
            (_, 2) => SubrenderRole::P11B,
            _ => SubrenderRole::None,
        };
        larp_core::phase::set_subrender_role(role);
    }
    if light_kind == 2 {
        TLS_B_BLOCKED_US.with(|wait| wait.set(0));
    }

    // SAFETY: `base + 0x43c4370` is `subrender_exec_task`.
    let exec: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(base + 0x43C_4370) };
    let res = if !crate::async_lend::is_active_for_exec_fast() {
        // Always consume and return any held pop reservation before taking the fast branch
        // so a worker paused between pop and exec can never leak its reservation across disarm.
        if crate::async_lend::active()
            && let Some(stale) = crate::async_lend::take_tls_loan()
        {
            crate::async_lend::rollback_loan_for_requeue(stale);
        }
        exec(task, gctx, async_ctx)
    } else {
        struct LoanDropGuard(Option<crate::async_lend::ActiveLoan>);
        impl Drop for LoanDropGuard {
            fn drop(&mut self) {
                if let Some(loan) = self.0.take() {
                    crate::async_lend::release_loan(loan);
                }
            }
        }
        struct ScopedTaskGuard(Option<crate::async_lend::ScopedTaskToken>);
        impl Drop for ScopedTaskGuard {
            fn drop(&mut self) {
                if let Some(tok) = self.0.take() {
                    let _ = crate::async_lend::finish_scoped_task(tok);
                }
            }
        }
        let is_scoped = crate::async_lend::is_scoped_task(base, task);
        let mut loaned = match crate::async_lend::take_tls_loan() {
            Some(l) if !is_scoped && l.task == task => Some(l),
            Some(stale) => {
                crate::async_lend::rollback_loan_for_requeue(stale);
                if is_scoped {
                    None
                } else {
                    crate::async_lend::reserve_loan_for_exec(base, task)
                }
            }
            None if is_scoped => None,
            None => crate::async_lend::reserve_loan_for_exec(base, task),
        };
        // Bind both partner directions using the actual `exec` `gctx` argument right before retail runs.
        if let Some(ref mut loan) = loaned {
            crate::async_lend::bind_loan_partners(loan, gctx);
        }
        let effective_async = loaned.map_or(async_ctx, |l| l.async_ctx);
        let _loan_guard = LoanDropGuard(loaned);
        let mut scoped_guard = if is_scoped {
            ScopedTaskGuard(crate::async_lend::begin_scoped_task(base, task, gctx))
        } else {
            ScopedTaskGuard(None)
        };
        crate::async_lend::guard_producer_has_loan(base, task, effective_async);
        let lend_gen = crate::async_order_ring::current_generation();
        let lend_ow = if task != 0 {
            crate::async_lend::read_task_order_word(task)
        } else {
            None
        };
        let r = exec(task, gctx, effective_async);
        let scope_ran = scoped_guard
            .0
            .take()
            .is_some_and(crate::async_lend::finish_scoped_task);
        drop(_loan_guard);
        crate::async_lend::on_task_done(base, lend_gen, lend_ow, effective_async != 0 || scope_ran);
        r
    };
    drop(lighting_guard);

    let dt = if t0 != 0 { light_prof_now_us().saturating_sub(t0) } else { 0 };
    if phase_log {
        larp_core::phase::set_subrender_role(larp_core::phase::SubrenderRole::None);
    }
    if track_ema {
        if let Some(slot) = ema_slot {
            let elapsed = if is_4way && light_kind == 2 && a2_first_enabled() {
                let blocked = TLS_B_BLOCKED_US.with(std::cell::Cell::get);
                if blocked != 0 {
                    a2_first_tally::b_ema_subtracted();
                }
                dt.saturating_sub(blocked)
            } else {
                dt
            };
            lpt_ema_update(slot, elapsed.min(u64::from(u32::MAX)) as u32);
        }
    }

    if is_lighting {
        if lighting_prof_enabled() && dt >= 1000 {
            if light_kind == 5 {
                LIGHT_PROF_A2_US.fetch_add(dt, Ordering::Relaxed);
            } else if light_kind == 2 {
                LIGHT_PROF_B_US.fetch_add(dt, Ordering::Relaxed);
            } else if light_kind == 3 {
                LIGHT_PROF_C_US.fetch_add(dt, Ordering::Relaxed);
            } else {
                LIGHT_PROF_A_US.fetch_add(dt, Ordering::Relaxed);
                let fr = LIGHT_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = LIGHT_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let a2_ms = LIGHT_PROF_A2_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = LIGHT_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let c_ms = LIGHT_PROF_C_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wb_ms = LIGHT_PROF_B_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wc_ms = LIGHT_PROF_C_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!(
                        "LIGHTING_SPLIT_PROF (120fr): partA1={a_ms:.2}ms partA2={a2_ms:.2}ms partB={b_ms:.2}ms(wait={wb_ms:.2}ms) partC={c_ms:.2}ms(wait4e={wc_ms:.2}ms)"
                    );
                }
            }
        }
    } else if p11_kind != 0 {
        if p11_kind == 1 {
            p11_signal_ready();
        }
        TLS_P11_ROLE.with(|c| c.set(0));
        if parity_phase_id() == 11 {
            larp_core::phase::parity_set_role(0, 0);
        }
        if lighting_prof_enabled() && dt >= 500 {
            if p11_kind == 2 {
                P11_PROF_B_US.fetch_add(dt, Ordering::Relaxed);
            } else {
                P11_PROF_A_US.fetch_add(dt, Ordering::Relaxed);
                let fr = P11_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = P11_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = P11_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!("P11_SPLIT_PROF (120fr): p11A={a_ms:.2}ms p11B={b_ms:.2}ms");
                }
            }
        }
    }
    put_priority_back(prev_prio);
    if defers_heap_pass {
        larp_hle::set_defer_heap_pass(false);
    }
    if TLS_DYN_HOISTED.with(|c| c.replace(false)) {
        release_credit(&ACTIVE_DYN_HOISTED);
    }
    res
}

#[cfg(test)]
std::arch::global_asm!(
    "
    .globl larp_test_light_redirect_rdi
larp_test_light_redirect_rdi:
    push rbx
    push rdi
    mov rbx, rcx
    mov rdi, rdx
    mov r11b, r8b
    ",
    light_redirect_rdi!(),
    "
    mov rax, rdi
    pop rdi
    pop rbx
    ret
    ",
);

#[cfg(test)]
#[test]
fn lighting_a2_keeps_the_retail_shadow_predicate_for_aligned_this() {
    unsafe extern "system" {
        fn larp_test_light_redirect_rdi(this: usize, rdi: usize, redirect_dil: u8) -> usize;
    }

    #[repr(C, align(256))]
    struct LightingState {
        before_count: u64,
        lights: u32,
        pad: [u8; 0x248 - 12],
        shadow_state: u64,
    }

    let incoming_rdi = 0x1234_ff;
    for (shadow_state, lights, expected) in [(1 << 32, 1 << 16, true), (0, 1, false), (1, 0, false)] {
        let lighting = LightingState { before_count: 0, lights, pad: [0; 0x248 - 12], shadow_state };
        let state = (&raw const lighting).cast::<u8>();
        let this = state as usize;
        assert_eq!(this & 0xff, 0);
        let dil = unsafe { lighting_dil_snapshot(&raw const state) }.unwrap();
        assert_eq!(dil, expected);
        let resumed = unsafe { larp_test_light_redirect_rdi(this, incoming_rdi, u8::from(dil)) };
        assert_eq!(resumed, (incoming_rdi & !0xff) | usize::from(expected));
        let unaligned = this + 1;
        assert_eq!(unsafe { larp_test_light_redirect_rdi(unaligned, incoming_rdi, 2) }, unaligned);
    }
    assert_eq!(unsafe { lighting_dil_snapshot(&std::ptr::null()) }, None);
}

/// After call `k` of `built`, whose rcx was `first`: the same for each
/// added thread's element, which lies as far behind the build's last as
/// its index says.
pub(crate) fn built(first: usize, k: usize) {
    let Some(live) = LIVE.get() else { return };
    let built = &live.table.built[k];
    let (count, _) = elements(built.by, 0);
    let rel = i32::from_le_bytes([built.call.bytes[1], built.call.bytes[2], built.call.bytes[3], built.call.bytes[4]]);
    let callee = (live.base + built.call.rva + 5).wrapping_add_signed(rel as isize);
    for &row in built.rows {
        let last = first.wrapping_add_signed(row);
        for (k, &index) in live.added.iter().enumerate() {
            let added = match built.into {
                Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
            };
            // SAFETY: an element of an array of ours, or of an object the
            // title allocated as long as `grown` says; the function is the
            // one the title's call names, which takes the element only.
            unsafe {
                match built.act {
                    Act::Call => {
                        let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                        call(added);
                    }
                    Act::Copy => std::ptr::copy_nonoverlapping(last as *const u8, added as *mut u8, built.stride),
                }
            }
        }
    }
}

/// The functions that make and that refresh the slots' viewports, as they
/// were.
pub(crate) static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

/// The added threads' viewports of the table of seven: allocated if the
/// build's last is and they are not, and its bytes.
fn slot_viewports() {
    let Some(live) = LIVE.get() else { return };
    let v = &live.table.slot_viewports;
    let table = live.homes[v.table] as *mut usize;
    // SAFETY: the table of ours, as long as the highest index needs; the
    // title's allocator, on a thread of the title's.
    unsafe {
        let last = table.add(BUILT + 1).read();
        if last == 0 {
            return;
        }
        let allocate: extern "system" fn(usize) -> usize = std::mem::transmute(live.base + v.allocate);
        for &index in live.added {
            // A thread's slot, and the one after it.
            for entry in [index as usize + 1, index as usize + 2] {
                let mut viewport = table.add(entry).read();
                if viewport == 0 {
                    viewport = allocate(v.size);
                    if viewport == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                table.add(entry).write(viewport);
            }
        }
    }
}

pub(crate) extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

pub(crate) extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

/// The particle manager's three arrays at its end: (offset, bytes, fill).
fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

/// The particle manager's constructor as it was.
pub(crate) static PARTICLES: AtomicUsize = AtomicUsize::new(0);

/// In place of the particle manager's constructor: the constructor, then
/// the arrays at the object's end filled as it fills the build's.
pub(crate) extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> usize = unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
    let result = original(this, b, c, d);
    if let Some(live) = LIVE.get() {
        for (at, bytes, fill) in particle_arrays(live.table).0 {
            // SAFETY: the object is allocated as long as these arrays need.
            unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
        }
    }
    result
}

/// The async queue's length with an event for every slot.
fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8).next_multiple_of(16)
}

/// In place of the call of the async queue's constructor: the call, then
/// an event for every slot behind the build's six.
pub(crate) extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(live) = LIVE.get() else { return 0 };
    let q = &live.table.async_queue;
    let rel = i32::from_le_bytes([q.construct.bytes[1], q.construct.bytes[2], q.construct.bytes[3], q.construct.bytes[4]]);
    let target = (live.base + q.construct.rva + 5).wrapping_add_signed(rel as isize);
    // SAFETY: the constructor the title's call names, and its own maker of
    // these events; the object is allocated as long as the events need.
    unsafe {
        let constructor: extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(target);
        let result = constructor(this, b, c, d);
        let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
        for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
            ((this + q.events_at + slot * 8) as *mut usize).write(create());
        }
        result
    }
}

fn worker_setting(name: &str, most: usize) -> Option<usize> {
    let text = std::env::var(name).ok()?;
    match text.trim().parse::<usize>() {
        Ok(0) if name == "LARP_SUBRENDER_CAP" => None,
        Ok(n) if (1..=most).contains(&n) => Some(n),
        _ => {
            tracing::warn!("{name}={text} is outside 1..={most}; ignoring it");
            None
        }
    }
}

fn worker_count_for_topology(
    requested: Option<usize>,
    cap: Option<usize>,
    most: usize,
    logical: Option<usize>,
    hybrid: Option<&larp_core::thread_policy::HybridTopology>,
) -> usize {
    let default = logical.map_or(most, |logical| {
        most.min(larp_core::thread_policy::recommended_subrender_workers_for_topology(logical, hybrid))
    });
    requested.unwrap_or(default).min(cap.unwrap_or(most))
}

#[cfg(test)]
fn worker_count(requested: Option<usize>, cap: Option<usize>, most: usize, logical: Option<usize>) -> usize {
    worker_count_for_topology(requested, cap, most, logical, None)
}

pub(crate) fn asked(most: usize) -> usize {
    let count = if std::env::var_os("LARP_SUBRENDER_WORKERS").is_some() {
        Some(worker_setting("LARP_SUBRENDER_WORKERS", most).unwrap_or(BUILT))
    } else {
        worker_setting("LARP_RECORDER_WORKERS", most)
    };
    worker_count_for_topology(
        count,
        worker_setting("LARP_SUBRENDER_CAP", most),
        most,
        std::thread::available_parallelism().ok().map(std::num::NonZeroUsize::get),
        larp_core::thread_policy::hybrid_topology(),
    )
}

const BAKED_MAGIC: &[u8; 8] = b"NVISR01\0";
const BAKED_CAPACITY: u32 = 8;
const BAKED_RECORDS_AT: usize = 16;
const BAKED_RECORD_LEN: usize = 16;

pub(crate) fn baked_homes(s: &Subrender, section_rva: u32, virtual_size: u32, marker: &[u8]) -> Result<Vec<u32>, String> {
    let word = |at: usize| {
        marker
            .get(at..at + 4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .ok_or_else(|| format!(".nvsr ends before the marker word at {at:#x}"))
    };
    if marker.get(..BAKED_MAGIC.len()) != Some(BAKED_MAGIC.as_slice()) {
        return Err(".nvsr does not start with the NVISR01 marker".into());
    }
    let (capacity, count) = (word(8)?, word(12)?);
    if capacity != BAKED_CAPACITY || count as usize != s.tables.len() {
        return Err(format!(
            ".nvsr holds {count} arrays for {capacity} threads, not {} for {BAKED_CAPACITY}",
            s.tables.len()
        ));
    }
    let overflow = || ".nvsr layout overflows 32 bits".to_string();
    let highest = *s.added.iter().max().unwrap_or(&0);
    let mut cursor = u32::try_from(BAKED_RECORDS_AT + BAKED_RECORD_LEN * s.tables.len())
        .ok()
        .and_then(|header| header.checked_next_multiple_of(64))
        .ok_or_else(overflow)?;
    let mut homes = Vec::with_capacity(s.tables.len());
    for (i, t) in s.tables.iter().enumerate() {
        let at = BAKED_RECORDS_AT + BAKED_RECORD_LEN * i;
        let record = [word(at)?, word(at + 4)?, word(at + 8)?, word(at + 12)?];
        let rva = u32::try_from(t.rva).map_err(|_| overflow())?;
        let len = u32::try_from(t.len).map_err(|_| overflow())?;
        let room = u32::try_from(room(t, highest)).map_err(|_| overflow())?;
        let low = rva & 63;
        let home = section_rva.checked_add(cursor).and_then(|start| start.checked_add(low)).ok_or_else(overflow)?;
        if record != [rva, home, len, room] {
            return Err(format!(".nvsr record {i} is {record:x?}, not {:x?}", [rva, home, len, room]));
        }
        cursor = low
            .checked_add(room)
            .and_then(|span| span.checked_next_multiple_of(64))
            .and_then(|span| cursor.checked_add(span))
            .filter(|&end| end <= virtual_size)
            .ok_or_else(|| format!(".nvsr record {i} ends beyond the section's {virtual_size:#x} bytes"))?;
        homes.push(home);
    }
    if cursor != virtual_size {
        return Err(format!(".nvsr arrays end at {cursor:#x}, not at the section's {virtual_size:#x} bytes"));
    }
    Ok(homes)
}

pub(crate) fn baked_wait_events(s: &Subrender, homes: &[usize]) -> Option<usize> {
    let table = s.tables.iter().position(|t| t.rva == larp_recomp::sync::GFX_FLUSH_EVENT_TABLE_RVA)?;
    homes.get(table).copied()
}

#[cfg(test)]
pub(crate) mod nvsr_fixture {
    use larp_game::subrender::Subrender;

    pub(crate) const RVA: u32 = 0x0B3E_E000;
    pub(crate) const SIZE: u32 = 0xD_8B00;
    pub(crate) const HOMES: [u32; 52] = [
        0xB3EE3A0, 0xB3EE480, 0xB3F6B80, 0xB402680, 0xB4027B0, 0xB40E2E0, 0xB42EF50, 0xB489090,
        0xB489100, 0xB4891E8, 0xB4892B8, 0xB4893E0, 0xB489482, 0xB4894C0, 0xB489540, 0xB4895E0,
        0xB4896A0, 0xB4896E8, 0xB489770, 0xB4952A0, 0xB4953A0, 0xB495440, 0xB495570, 0xB495660,
        0xB495820, 0xB4A1320, 0xB4ACE00, 0xB4ACE45, 0xB4ACEB0, 0xB4AD570, 0xB4AD740, 0xB4AD900,
        0xB4AE0A0, 0xB4AEE60, 0xB4AF5C0, 0xB4B19C0, 0xB4BF1B0, 0xB4C3710, 0xB4C38A0, 0xB4C5720,
        0xB4C5E80, 0xB4C5F54, 0xB4C5FA0, 0xB4C6040, 0xB4C60E0, 0xB4C61D0, 0xB4C62D0, 0xB4C6370,
        0xB4C6420, 0xB4C6470, 0xB4C6670, 0xB4C6AB0,
    ];
    pub(crate) const ROOMS: [u32; 52] = [
        216, 34560, 47840, 224, 47840, 134208, 368928, 104, 172, 104, 208, 108, 26,
        128, 104, 104, 27, 39, 47840, 208, 104, 208, 208, 416, 47840, 47840,
        26, 26, 1664, 416, 416, 1872, 3456, 1836, 9180, 55188, 17712, 324, 7776,
        1836, 156, 27, 108, 108, 216, 216, 104, 104, 26, 416, 1024, 64,
    ];

    pub(crate) fn retail() -> &'static Subrender {
        larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|hooks| hooks.subrender)
            .expect("the retail recording-thread table")
    }

    pub(crate) fn marker() -> Vec<u8> {
        let mut marker = b"NVISR01\0".to_vec();
        marker.extend(8u32.to_le_bytes());
        marker.extend(52u32.to_le_bytes());
        for ((t, home), room) in retail().tables.iter().zip(HOMES).zip(ROOMS) {
            for word in [t.rva as u32, home, t.len as u32, room] {
                marker.extend(word.to_le_bytes());
            }
        }
        marker.resize(0x380, 0);
        marker
    }
}

#[cfg(test)]
mod baked_tests {
    use super::nvsr_fixture::{HOMES, RVA, SIZE, marker, retail};
    use super::{baked_homes, baked_wait_events};

    const RECORDS_END: usize = 16 + 16 * 52;

    #[test]
    fn the_patcher_marker_gives_the_52_homes_of_the_relocation_map() {
        let s = retail();
        let homes = baked_homes(s, RVA, SIZE, &marker()).expect("the patcher's marker");
        assert_eq!(homes, HOMES);
        assert_eq!((homes[0], homes[13], homes[51]), (0x0B3E_E3A0, 0x0B48_94C0, 0x0B4C_6AB0));
        for (t, home) in s.tables.iter().zip(&homes) {
            assert_eq!(home & 63, t.rva as u32 & 63, "{:#x}", t.rva);
        }
        let references: usize = s.tables.iter().map(|t| t.sites as usize + t.extra.len() + t.fields.len()).sum();
        assert_eq!(references, 4228);
    }

    #[test]
    fn a_marker_with_any_changed_byte_is_refused() {
        let s = retail();
        let good = marker();
        for at in 0..RECORDS_END {
            let mut changed = good.clone();
            changed[at] ^= 1;
            assert!(baked_homes(s, RVA, SIZE, &changed).is_err(), "byte {at:#x}");
        }
        for (at, value) in [(8usize, 7u32), (8, 5), (12, 51), (12, 53), (12, 0)] {
            let mut changed = good.clone();
            changed[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(baked_homes(s, RVA, SIZE, &changed).is_err(), "word {at} = {value}");
        }
    }

    #[test]
    fn a_short_marker_a_moved_section_or_a_bad_cursor_is_refused() {
        let s = retail();
        let good = marker();
        for short in [0, 7, 8, 15, 16, RECORDS_END - 1] {
            assert!(baked_homes(s, RVA, SIZE, &good[..short]).is_err(), "{short} bytes");
        }
        assert!(baked_homes(s, RVA, SIZE, &good[..RECORDS_END]).is_ok());
        for rva in [RVA + 64, RVA - 64, 0, u32::MAX - 0x1000] {
            assert!(baked_homes(s, rva, SIZE, &good).is_err(), "section at {rva:#x}");
        }
        for size in [SIZE - 64, SIZE - 1, SIZE + 1, SIZE + 64, 0x380, 0, u32::MAX] {
            assert!(baked_homes(s, RVA, size, &good).is_err(), "section of {size:#x} bytes");
        }
    }

    #[test]
    fn the_baked_wait_events_are_the_home_of_the_title_flush_event_table() {
        let s = retail();
        let homes: Vec<usize> = HOMES.iter().map(|&home| 0x1_4000_0000 + home as usize).collect();
        assert_eq!(s.tables[13].rva, larp_recomp::sync::GFX_FLUSH_EVENT_TABLE_RVA);
        assert_eq!(baked_wait_events(s, &homes), Some(0x1_4B48_94C0));
        assert_eq!(baked_wait_events(s, &homes[..13]), None);
    }
}

#[cfg(test)]
mod worker_cap_tests {
    use super::*;

    static FRAME_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn batch_reset_is_synchronous_drains_recorders_and_rearms_two_fifo_batches() {
        let _serial = FRAME_TEST.lock().unwrap();
        let (done, result) = std::sync::mpsc::channel();
        let owner = std::thread::spawn(move || {
            let value = with_frame_batch(|| {
                let (entered, ready) = std::sync::mpsc::channel();
                let drained = AtomicBool::new(false);
                std::thread::scope(|scope| {
                    let finished = &drained;
                    scope.spawn(move || FrameRole::Recording.scope(|| {
                        entered.send(()).unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        finished.store(true, Ordering::Release);
                    }));
                    ready.recv().unwrap();
                    let value = reset_frame(|| {
                        assert!(drained.load(Ordering::Acquire));
                        assert!(FRAME_BATCHES.try_lock().is_err());
                        assert_eq!(RECORDERS.load(Ordering::Acquire), RESETTING);
                        reset_frame(|| 0x1234_5678_9abc_def0_u64)
                    });
                    assert!(FRAME_ROLE.get() == FrameRole::Batch);
                    value
                })
            });
            for expected in [true, true, false] {
                with_frame_batch(|| assert_eq!(BATCH_FIFO.load(Ordering::Acquire), expected));
            }
            done.send(value).unwrap();
        });
        assert_eq!(result.recv_timeout(std::time::Duration::from_secs(3)).unwrap(), 0x1234_5678_9abc_def0);
        owner.join().unwrap();
    }

    #[test]
    fn recording_worker_can_reset_while_the_batch_owner_joins() {
        let _serial = FRAME_TEST.lock().unwrap();
        let (done, result) = std::sync::mpsc::channel();
        let owner = std::thread::spawn(move || {
            with_frame_batch(|| {
                let worker = std::thread::spawn(|| FrameRole::Recording.scope(|| {
                    let value = reset_frame(|| {
                        assert!(FRAME_BATCHES.try_lock().is_err());
                        assert_eq!(RECORDERS.load(Ordering::Acquire), RESETTING);
                        42
                    });
                    assert_eq!(RECORDERS.load(Ordering::Acquire), 1);
                    value
                }));
                assert_eq!(worker.join().unwrap(), 42);
            });
            assert_eq!(RECORDERS.load(Ordering::Acquire), 0);
            done.send(()).unwrap();
        });
        result.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        owner.join().unwrap();
    }

    #[test]
    fn reset_drains_active_batches_and_excludes_new_batches_until_done() {
        let _serial = FRAME_TEST.lock().unwrap();
        let (in_batch, wait_batch) = std::sync::mpsc::channel();
        let (end_batch, release_batch) = std::sync::mpsc::channel();
        let (enter_reset, wait_reset) = std::sync::mpsc::channel();
        let batch_drained = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let drained = &batch_drained;
            scope.spawn(move || {
                with_frame_batch(|| {
                    with_frame_batch(|| assert!(FRAME_BATCHES.try_lock().is_err()));
                    in_batch.send(()).unwrap();
                    release_batch.recv().unwrap();
                    drained.store(true, Ordering::Release);
                });
            });
            wait_batch.recv().unwrap();
            assert!(FRAME_BATCHES.try_lock().is_err());
            scope.spawn(move || {
                enter_reset.send(()).unwrap();
                reset_frame(|| {
                    assert!(drained.load(Ordering::Acquire));
                    assert!(FRAME_BATCHES.try_lock().is_err());
                    reset_frame(|| assert!(FRAME_BATCHES.try_lock().is_err()));
                    with_frame_batch(|| assert!(FRAME_BATCHES.try_lock().is_err()));
                });
            });
            wait_reset.recv().unwrap();
            end_batch.send(()).unwrap();
        });
    }

    #[test]
    fn live_reset_inhibits_reordering_for_the_next_two_batches() {
        let mut batches = FrameBatches::default();
        batches.reset();
        assert!(!batches.begin(), "boot settings must leave the configured scheduling mode intact");
        batches.reset();
        assert!(batches.begin());
        assert!(batches.begin());
        assert!(!batches.begin());
        batches.reset();
        assert!(batches.begin());
        batches.reset();
        assert!(batches.begin());
        assert!(batches.begin());
        assert!(!batches.begin());
    }

    #[test]
    fn worker_cap_respects_explicit_counts_and_reaches_one() {
        for cap in 1..=8 {
            assert_eq!(worker_count(None, Some(cap), 8, Some(16)), cap);
            for requested in 1..=8 {
                assert_eq!(worker_count(Some(requested), Some(cap), 8, Some(12)), requested.min(cap));
            }
        }
        assert_eq!(worker_count(None, None, 8, Some(16)), 8);
        assert_eq!(worker_count(Some(5), None, 8, Some(16)), 5);
    }

    #[test]
    fn direct_start_scales_with_logical_processors_and_respects_cap() {
        assert_eq!(worker_count(None, None, 8, Some(8)), 5);
        assert_eq!(worker_count(None, None, 8, Some(11)), 5);
        assert_eq!(worker_count(None, None, 8, Some(12)), 8);
        assert_eq!(worker_count(None, None, 8, Some(15)), 8);
        assert_eq!(worker_count(None, None, 8, Some(16)), 8);
        assert_eq!(worker_count(None, None, 6, Some(16)), 6);
        assert_eq!(worker_count(None, Some(7), 8, Some(12)), 7);
        assert_eq!(worker_count(None, Some(3), 8, Some(12)), 3);
        assert_eq!(worker_count(None, None, 8, None), 8);
    }
}

#[cfg(test)]
mod unlock_wake_tests {
    use super::*;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    const WORKERS: usize = 8;
    const ROUNDS: usize = 150;
    const HOLD: Duration = Duration::from_micros(40);
    const STRANDED: Duration = Duration::from_secs(5);

    struct Event {
        set: Mutex<bool>,
        cv: Condvar,
    }

    impl Event {
        fn signal(&self) {
            *self.set.lock().unwrap() = true;
            self.cv.notify_one();
        }

        fn wait(&self) -> bool {
            let guard = self.set.lock().unwrap();
            let (mut guard, timeout) = self.cv.wait_timeout_while(guard, STRANDED, |set| !*set).unwrap();
            *guard = false;
            !timeout.timed_out()
        }
    }

    struct Shared {
        queue: Mutex<Vec<usize>>,
        producer_holds: AtomicBool,
        events: Vec<Event>,
        popped: AtomicUsize,
        convoys: AtomicUsize,
        stranded: AtomicUsize,
    }

    struct Outcome {
        convoys: usize,
        stranded: usize,
        elapsed: Duration,
    }

    fn spin_for(d: Duration) {
        let end = Instant::now() + d;
        while Instant::now() < end {
            std::hint::spin_loop();
        }
    }

    fn run(placement: WakeAfterUnlock, count: usize) -> Outcome {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Vec::new()),
            producer_holds: AtomicBool::new(false),
            events: (0..count).map(|_| Event { set: Mutex::new(false), cv: Condvar::new() }).collect(),
            popped: AtomicUsize::new(0),
            convoys: AtomicUsize::new(0),
            stranded: AtomicUsize::new(0),
        });
        let workers: Vec<_> = (0..count)
            .map(|i| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    for _ in 0..ROUNDS {
                        if !shared.events[i].wait() {
                            shared.stranded.fetch_add(1, Ordering::SeqCst);
                            return;
                        }
                        let mut queue = match shared.queue.try_lock() {
                            Ok(queue) => queue,
                            Err(_) => {
                                if shared.producer_holds.load(Ordering::SeqCst) {
                                    shared.convoys.fetch_add(1, Ordering::SeqCst);
                                }
                                shared.queue.lock().unwrap()
                            }
                        };
                        queue.pop();
                        drop(queue);
                        shared.popped.fetch_add(1, Ordering::SeqCst);
                    }
                })
            })
            .collect();

        let start = Instant::now();
        let pending = Mutex::new(Vec::<usize>::new());
        let flush = || {
            for i in pending.lock().unwrap().drain(..) {
                shared.events[i].signal();
            }
        };
        for round in 0..ROUNDS {
            pending.lock().unwrap().extend(0..count);
            let mut queue = shared.queue.lock().unwrap();
            shared.producer_holds.store(true, Ordering::SeqCst);
            queue.extend(0..count);
            placement.at_lock(flush);
            spin_for(HOLD);
            release_then_flush(
                || {
                    shared.producer_holds.store(false, Ordering::SeqCst);
                    drop(queue);
                },
                flush,
            );
            let deadline = Instant::now() + STRANDED;
            while shared.popped.load(Ordering::SeqCst) < (round + 1) * count {
                if Instant::now() > deadline || shared.stranded.load(Ordering::SeqCst) != 0 {
                    break;
                }
                std::thread::yield_now();
            }
            if shared.popped.load(Ordering::SeqCst) < (round + 1) * count {
                break;
            }
        }
        let elapsed = start.elapsed();
        for event in &shared.events {
            event.signal();
        }
        for worker in workers {
            worker.join().unwrap();
        }
        Outcome {
            convoys: shared.convoys.load(Ordering::SeqCst),
            stranded: shared.stranded.load(Ordering::SeqCst) + ROUNDS * count - shared.popped.load(Ordering::SeqCst).min(ROUNDS * count),
            elapsed,
        }
    }

    #[test]
    fn wakes_after_unlock_never_strand_a_worker_or_convoy_on_the_held_queue_lock() {
        let under = run(WakeAfterUnlock(false), WORKERS);
        let after = run(WakeAfterUnlock(true), WORKERS);
        println!(
            "queue-lock convoys under producer hold: under_lock={} after_unlock={} ({} wakes each); elapsed under_lock={:?} after_unlock={:?}",
            under.convoys,
            after.convoys,
            ROUNDS * WORKERS,
            under.elapsed,
            after.elapsed,
        );
        assert_eq!(under.stranded, 0, "legacy placement stranded a wake");
        assert_eq!(after.stranded, 0, "after-unlock placement stranded a wake");
        assert_eq!(after.convoys, 0, "a woken worker found the producer still holding the queue lock");
    }

    #[test]
    fn a_single_recorder_drains_repeated_queue_waves() {
        for unlock_first in [false, true] {
            let outcome = run(WakeAfterUnlock(unlock_first), 1);
            assert_eq!(outcome.stranded, 0);
        }
    }

    #[test]
    fn exactly_one_placement_flushes_each_pending_wake() {
        for ready in [false, true] {
            let flushes = std::cell::Cell::new(0);
            let released = std::cell::Cell::new(false);
            let flushed_after_release = std::cell::Cell::new(false);
            let flush = || {
                flushes.set(flushes.get() + 1);
                flushed_after_release.set(released.get());
            };
            WakeAfterUnlock(ready).at_lock(flush);
            if !ready {
                assert_eq!(flushes.get(), 1);
                assert!(!flushed_after_release.get());
            }
            flushes.set(0);
            release_then_flush(|| released.set(true), flush);
            assert_eq!(flushes.get(), 1, "unlock hook must always drain");
            assert!(flushed_after_release.get(), "unlock hook drained before release");
        }
    }
}

#[cfg(test)]
#[test]
fn boost_cap_defaults_to_highest_with_zero_restoring_time_critical() {
    for raw in [None, Some(""), Some("1"), Some("on")] {
        assert!(boost_capped(raw), "{raw:?}");
    }
    for raw in ["0", " off ", "false", "no"] {
        assert!(!boost_capped(Some(raw)), "{raw}");
    }
}

#[cfg(test)]
#[test]
fn only_a_priority_policy_boosts_the_scene_and_hud_phases() {
    const STOCK: i32 = 2;
    let phase = |is_stock, is_scene, is_hud| BoostedPhase { is_stock, is_scene, is_hud };
    for (boosted, stock, title) in [
        (phase(false, false, false), None, None),
        (phase(true, false, false), Some(STOCK), Some(15)),
        (phase(false, true, false), None, Some(15)),
        (phase(false, false, true), None, Some(15)),
    ] {
        assert_eq!(boosted.target(false, || STOCK), stock, "{boosted:?}");
        assert_eq!(boosted.target(true, || STOCK), title, "{boosted:?}");
    }
}

#[cfg(test)]
#[test]
fn a_raised_recorder_returns_to_the_priority_it_had() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    let now = || unsafe { GetThreadPriority(GetCurrentThread()) };
    std::thread::spawn(move || {
        assert_eq!(now(), 0);
        let raised_from = raise_this_thread(15);
        assert_eq!((raised_from, now()), (Some(0), 15));
        assert_eq!(raise_this_thread(2), None, "a boost never lowers a thread");
        assert_eq!(now(), 15);
        put_priority_back(raised_from);
        assert_eq!(now(), 0);
        put_priority_back(None);
        assert_eq!(now(), 0);
    })
    .join()
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_mirror_cbv_layout_and_blend() {
        let flags = deferred_mirror_flags(0x1234_5678);
        assert_eq!(size_of_val(&flags), 16);
        assert_eq!(flags.0.as_ptr().align_offset(16), 0);
        assert_eq!(flags.0, [0x1234_5678, 0, 0, 0]);

        let weights = [0.125, 0.25, 0.5, 1.0, 2.0];
        let mut taus = [4.0, 2.0].into_iter();
        let blend = deferred_mirror_blend(weights, 1.0, || taus.next().unwrap(), f32::exp);
        assert_eq!(taus.next(), None);
        assert_eq!(size_of_val(&blend), 48);
        assert_eq!(blend.0.as_ptr().align_offset(16), 0);
        assert_eq!(&blend.0[..5], &weights);
        assert_eq!(&blend.0[5..8], &[0.0; 3]);
        assert_eq!(blend.0[8], (-0.25_f32).exp());
        assert_eq!(blend.0[9], (-1.0_f32).exp());
        assert_eq!(&blend.0[10..], &[0.0; 2]);
    }

    #[test]
    fn p11_split_defaults_off_and_accepts_explicit_opt_in() {
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no"), Some("auto")] {
            assert!(!parse_p11_split(off), "{off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "yes"] {
            assert!(parse_p11_split(Some(on)), "{on}");
        }
    }

    #[test]
    fn a2_first_defaults_on_and_zero_switches_it_off() {
        const CHILD: &str = "LARP_TEST_A2_FIRST_CHILD";
        const FLAG: &str = "LARP_SUBRENDER_A2_FIRST";
        if let Ok(expected) = std::env::var(CHILD) {
            assert_eq!(a2_first_enabled(), expected == "on");
            return;
        }
        let name = concat!(module_path!(), "::a2_first_defaults_on_and_zero_switches_it_off")
            .split_once("::").unwrap().1;
        for (value, expected) in
            [(None, "on"), (Some("1"), "on"), (Some("0"), "off"), (Some("off"), "off"), (Some("false"), "off")]
        {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", name]).env_remove(FLAG).env(CHILD, expected);
            if let Some(value) = value {
                child.env(FLAG, value);
            }
            let output = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{value:?} {stdout}");
        }
    }

    #[test]
    fn lighting_split_defaults_on_with_kill_switch_while_p11_split_stays_opt_in() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("on"), Some("yes"), Some("auto")] {
            assert!(parse_default_on_switch(on), "default-on {on:?}");
        }
        for off in ["0", " 0 ", "false", "FALSE", "off", "OFF", "no", "No"] {
            assert!(!parse_default_on_switch(Some(off)), "default-on kill-switch {off}");
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no"), Some("auto")] {
            assert!(!parse_p11_split(off), "p11 {off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "yes"] {
            assert!(parse_p11_split(Some(on)), "p11 {on}");
        }
    }

    #[test]
    fn only_part_c_waits_when_the_gate_is_enabled_and_a1_is_pending() {
        let part_c = (&raw const PART_C_PHASE) as usize;
        let phases = [0x015B_4AA0, (&raw const PART_A2_PHASE) as usize, (&raw const PART_B_PHASE) as usize];
        for (enabled, pending, part_c_blocked) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            assert_eq!(part_c_waiting_on_a1(part_c, part_c, enabled, pending), part_c_blocked);
            for phase in phases {
                assert!(!part_c_waiting_on_a1(phase, part_c, enabled, pending));
            }
        }
    }

    #[test]
    fn four_way_part_c_waits_for_part_a1_and_never_deadlocks() {
        fn waiter(epoch: u64) -> (std::sync::mpsc::Receiver<()>, std::thread::JoinHandle<()>) {
            let (said, heard) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
                light_wait_part_a1();
                said.send(()).unwrap();
            });
            (heard, thread)
        }
        let soon = std::time::Duration::from_millis(80);
        let late = std::time::Duration::from_secs(10);

        let epoch = light_sync_reset(true);
        let part_c = (&raw const PART_C_PHASE) as usize;
        let c_after_a1 = c_after_a1_enabled();
        // SAFETY: PART_C_PHASE is initialized and no runtime injection runs in this test.
        let (pending, pending_fast) = unsafe {
            (lpt_eval_phase(part_c, 0, false, false), lpt_eval_phase(part_c, 0, false, true))
        };
        let (heard, thread) = waiter(epoch);
        assert!(heard.recv_timeout(soon).is_err(), "Part C waits while Part A1 records");
        light_signal_part_a1_done();
        heard.recv_timeout(late).expect("Part C goes on when Part A1 ends");
        thread.join().unwrap();
        // SAFETY: PART_C_PHASE is initialized and no runtime injection runs in this test.
        let completed = unsafe { lpt_eval_phase(part_c, 0, false, false) };
        assert_eq!(pending, if c_after_a1 { (false, 0) } else { (true, 5_500) });
        assert_eq!(pending_fast, (!c_after_a1, 5_500));
        assert_eq!(completed, (true, 5_500));

        let epoch = light_sync_reset(true);
        light_signal_part_a1_done();
        let (heard, thread) = waiter(epoch);
        heard.recv_timeout(late).expect("nothing to wait for");
        thread.join().unwrap();

        let epoch = light_sync_reset(true);
        let (heard, thread) = waiter(epoch);
        assert!(heard.recv_timeout(soon).is_err());
        let panicked = std::panic::catch_unwind(|| {
            TLS_LIGHT_ROLE.with(|c| c.set(1));
            let _guard = LightingExitGuard { light_kind: 1, is_4way: true, parity_phase_1: false };
            panic!("simulated Part A1 early abort");
        });
        assert!(panicked.is_err());
        assert_eq!(TLS_LIGHT_ROLE.with(|c| c.get()), 0, "TLS role cleared on unwind");
        heard.recv_timeout(late).expect("Part C unblocked when Part A1 aborts");
        thread.join().unwrap();

        let epoch = light_sync_reset(true);
        let (heard, thread) = waiter(epoch);
        assert!(heard.recv_timeout(soon).is_err());
        light_sync_release_all();
        heard.recv_timeout(late).expect("Part C released at run_phases exit");
        thread.join().unwrap();

        let epoch = light_sync_reset(true);
        let (heard, thread) = waiter(epoch);
        assert!(heard.recv_timeout(soon).is_err());
        light_sync_reset(true);
        heard.recv_timeout(late).expect("released at next frame reset");
        thread.join().unwrap();
        light_signal_part_a1_done();

        let epoch = light_sync_reset(true);
        let (heard, thread) = waiter(epoch);
        assert!(heard.recv_timeout(soon).is_err());
        {
            TLS_LIGHT_ROLE.with(|c| c.set(1));
            let _guard = LightingExitGuard { light_kind: 1, is_4way: false, parity_phase_1: false };
        }
        assert_eq!(TLS_LIGHT_ROLE.with(|c| c.get()), 0, "TLS role cleared on 3-way exit");
        heard.recv_timeout(late).expect("Part C unblocked when 3-way Part A exits early");
        thread.join().unwrap();

        let epoch = light_sync_reset(false);
        let (heard, thread) = waiter(epoch);
        heard.recv_timeout(late).expect("no wait in 2-way");
        thread.join().unwrap();
        light_sync_release_all();
    }

    #[test]
    fn four_way_a1_head_move_preserves_credit_balance_across_worker_counts() {
        for workers in [5u32, 6, 7, 8] {
            let active = AtomicU32::new(0);
            let initial = AtomicU32::new(0);
            let wave = AtomicU32::new(workers);
            let (room, carried) = begin_wave_credits(&active, &initial, &wave, 0, workers, true);
            assert_eq!(carried, 0);
            assert_eq!(room, (workers - 2) as usize);
            let limit = initial_hoist_limit(LptMode::Dynamic, 6, room);
            let hoisted = limit.min(4);
            let mut out = [101usize, 102, 103, 104, 201, 202, 10, 203];
            order_lighting_first(&mut out, 10);
            assert_eq!(out[0], 10, "Part A1 must be first for {workers} workers");
            grant_initial_credits(&active, &initial, hoisted as u32, true);
            assert_eq!(active.load(Ordering::Acquire), hoisted as u32);
            let mut inherited = 0u32;
            for pop_idx in 0..workers {
                let credit = pop_credit(
                    pop_idx,
                    initial.load(Ordering::Relaxed),
                    workers,
                    active.load(Ordering::Acquire),
                    out.len() - pop_idx as usize,
                );
                if pop_idx < hoisted as u32 {
                    assert_eq!(credit, PopCredit::InheritInitial);
                    inherited += 1;
                } else {
                    assert_eq!(credit, PopCredit::Fifo);
                }
            }
            assert_eq!(inherited, hoisted as u32);
            for _ in 0..inherited {
                release_credit(&active);
            }
            assert_eq!(active.load(Ordering::Acquire), 0, "credits balanced for {workers} workers");
        }
    }

    #[test]
    fn worker_count_for_topology_uses_p_cores_on_hybrids_and_honors_override() {
        use larp_core::thread_policy::HybridTopology;

        // Core Ultra 9 285K/275HX: 8P/8T + 16E = 24 LPs -> 6 workers (not 8!).
        let mut cores_285k: Vec<(u8, u64)> = (0..8).map(|i| (1, 1u64 << i)).collect();
        cores_285k.extend((8..24).map(|lp| (0, 1u64 << lp)));
        let topo_285k = HybridTopology::from_masks(&cores_285k, &[(36 << 20, (1u64 << 24) - 1)], (1u64 << 24) - 1).unwrap();
        assert_eq!(worker_count_for_topology(None, None, 8, Some(24), Some(&topo_285k)), 6);
        assert_eq!(worker_count_for_topology(Some(8), None, 8, Some(24), Some(&topo_285k)), 8);

        // Core Ultra 9 185H: 6P/12T + 8E + 2LP-E = 22 LPs -> 5 workers (not 8!).
        let mut cores_185h: Vec<(u8, u64)> = (0..6).map(|i| (1, 0b11u64 << (i * 2))).collect();
        cores_185h.extend((12..22).map(|lp| (0, 1u64 << lp)));
        let topo_185h = HybridTopology::from_masks(&cores_185h, &[(24 << 20, 0x000F_FFFF)], 0x003F_FFFF).unwrap();
        assert_eq!(worker_count_for_topology(None, None, 8, Some(22), Some(&topo_185h)), 5);
        assert_eq!(worker_count_for_topology(Some(7), None, 8, Some(22), Some(&topo_185h)), 7);

        // Ryzen 7 9800X3D: 8C/16T uniform -> 8 workers unchanged.
        let cores_9800: Vec<(u8, u64)> = (0..8).map(|i| (0, 0b11u64 << (i * 2))).collect();
        let topo_9800 = HybridTopology::from_masks(&cores_9800, &[(96 << 20, 0xFFFF)], 0xFFFF).unwrap();
        assert_eq!(worker_count_for_topology(None, None, 8, Some(16), Some(&topo_9800)), 8);
    }
}
