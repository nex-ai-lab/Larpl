//! Opt-in timing at guest payload boundaries. Tick durations are elapsed TSC time,
//! including preemption inside a callback. Known nested payloads and waits are
//! charged to their own rows. Phase rows are inclusive wall spans.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::GetCurrentThreadId;

const THREADS: usize = 64;
const SLOTS: usize = 4096;
const RING_DEFAULT: usize = 8192;
const RING_MIN: usize = 1024;
const RING_MAX: usize = 524_288;
const WAIT: u32 = 1 << 31;
const PHASE: u32 = 1 << 30;
const SIGNAL: u32 = 1 << 29;
const DISPATCH: u32 = 1 << 28;
const EVENT_KIND: u32 = WAIT | PHASE | SIGNAL | DISPATCH;
const OPEN_ENDED: u32 = SIGNAL | DISPATCH;
const PERIOD: u64 = 300;
const TRAMPOLINE: u32 = 0x0512_9810;
const UNWRAPPED: u32 = 1 << 27;
const KEY_FLAGS: u32 = EVENT_KIND | UNWRAPPED;
const ANIM_TASK: u32 = 0x048b_4670;
const ANIM_PRE_JOB: u32 = 0x048b_4600;
const ANIM_POST_JOB: u32 = 0x048b_47c0;
const ANIM_SPAWN_JOB: u32 = 0x048b_4840;
const EVALUATES: u32 = 1 << 16;
const RESUMED: u32 = 1 << 17;
const PUSH_JOB: u32 = 0x04da_41a0;
const WAKE_WORKERS: u32 = 0x04da_4240;
const GRAPH_JOIN: u32 = 0x0509_8988;
const DESCRIPTOR_JOIN: u32 = 0x005d_f640;
const JOIN_CALLER: usize = 0x28;
const WORKER_RETURN: u32 = 0x0221_c29c;
const NODE_RETURN: u32 = 0x0006_3e78;
const GRAPH_NODE_RETURN: u32 = 0x0257_035e;
const PENDING_DEPTH: usize = 8;
const MAILBOXES: usize = 1024;
const MAILBOX_PROBES: usize = 32;
const JOIN_ROWS: usize = 512;
const LOGGED_ROWS: usize = 50;
pub(crate) static BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static SIZE: AtomicUsize = AtomicUsize::new(0);
static MAIN_TID: AtomicU32 = AtomicU32::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static REPORT_AT: AtomicU64 = AtomicU64::new(0);
pub(crate) static REPORT_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
static EXITED: AtomicBool = AtomicBool::new(false);
pub(crate) static RING: AtomicUsize = AtomicUsize::new(0);
pub(crate) static MIN_TICKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Default)]
struct Totals {
    ticks: u64,
    calls: u64,
    max: u64,
}

impl Totals {
    fn merge(&mut self, other: Self) {
        self.ticks += other.ticks;
        self.calls += other.calls;
        self.max = self.max.max(other.max);
    }
}

struct Entry {
    key: AtomicU32,
    version: AtomicU32,
    ticks: AtomicU64,
    calls: AtomicU64,
    max: AtomicU64,
}

impl Entry {
    const fn new() -> Self {
        Self {
            key: AtomicU32::new(0),
            version: AtomicU32::new(0),
            ticks: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }
    }

    fn add(&self, key: u32, ticks: u64) {
        // Only the shard's owning thread writes. x86 preserves store order.
        let v = self.version.load(Relaxed);
        self.version.store(v.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        self.key.store(key, Relaxed);
        self.ticks.store(self.ticks.load(Relaxed) + ticks, Relaxed);
        self.calls.store(self.calls.load(Relaxed) + 1, Relaxed);
        self.max.store(self.max.load(Relaxed).max(ticks), Relaxed);
        self.version.store(v.wrapping_add(2), Release);
    }

    fn read(&self) -> Result<Option<(u32, Totals)>, ()> {
        for _ in 0..4 {
            let v = self.version.load(Acquire);
            if v & 1 != 0 {
                continue;
            }
            let key = self.key.load(Relaxed);
            if key == 0 {
                return Ok(None);
            }
            let totals = Totals {
                ticks: self.ticks.load(Relaxed),
                calls: self.calls.load(Relaxed),
                max: self.max.load(Relaxed),
            };
            std::sync::atomic::fence(Acquire);
            if v == self.version.load(Relaxed) {
                return Ok(Some((key, totals)));
            }
        }
        Err(())
    }
}

// The writer clears the commit timestamp before changing a slot, then
// publishes its new timestamp. The reader validates the timestamp again
// after its loads. All accesses are atomic even if the snapshot races a wrap.
struct Event {
    end: AtomicU64,
    start: AtomicU64,
    subject: AtomicU64,
    tag: AtomicU64,
}

impl Event {
    const fn new() -> Self {
        Self {
            end: AtomicU64::new(0),
            start: AtomicU64::new(0),
            subject: AtomicU64::new(0),
            tag: AtomicU64::new(0),
        }
    }

    fn write(&self, start: u64, end: u64, subject: usize, key: u32, detail: u32) {
        self.end.store(0, Relaxed);
        std::sync::atomic::fence(Release);
        self.start.store(start, Relaxed);
        self.subject.store(subject as u64, Relaxed);
        self.tag
            .store((u64::from(key) << 32) | u64::from(detail), Relaxed);
        self.end.store(end, Release);
    }

    fn read(&self) -> Option<(u64, u64, u64, u64)> {
        for _ in 0..4 {
            let end = self.end.load(Acquire);
            if end == 0 {
                // May be empty or in the process of wrapping.
                continue;
            }
            let start = self.start.load(Relaxed);
            let subject = self.subject.load(Relaxed);
            let tag = self.tag.load(Relaxed);
            std::sync::atomic::fence(Acquire);
            if end == self.end.load(Relaxed) {
                return Some((start, end, subject, tag));
            }
        }
        None
    }
}

#[repr(align(64))]
struct Shard {
    tid: AtomicU32,
    entries: Box<[Entry]>,
    ring: OnceLock<Box<[Event]>>,
    written: AtomicUsize,
    filtered: AtomicU64,
    min_ticks: AtomicU64,
    pending: AtomicUsize,
}

impl Shard {
    fn new() -> Self {
        let mut entries = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            entries.push(Entry::new());
        }
        Self {
            tid: AtomicU32::new(0),
            entries: entries.into_boxed_slice(),
            ring: OnceLock::new(),
            written: AtomicUsize::new(0),
            filtered: AtomicU64::new(0),
            min_ticks: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
        }
    }

    fn claim(&self, ring_len: usize, min_ticks: u64) {
        self.min_ticks.store(min_ticks, Relaxed);
        if ring_len != 0 {
            self.ring
                .get_or_init(|| (0..ring_len).map(|_| Event::new()).collect());
        }
    }

    fn event(&self, start: u64, end: u64, subject: usize, key: u32, detail: u32) {
        let Some(ring) = self.ring.get() else { return };
        let n = self.written.load(Relaxed);
        ring[n & (ring.len() - 1)].write(start, end, subject, key, detail);
        self.written.store(n.wrapping_add(1), Relaxed);
    }

    fn trace(&self, start: u64, end: u64, subject: usize, key: u32, detail: u32, ticks: u64) {
        if retains(key, end.saturating_sub(start), self.min_ticks.load(Relaxed)) {
            self.event(start, end, subject, key, detail);
        } else {
            self.filtered
                .store(self.filtered.load(Relaxed) + 1, Relaxed);
        }
        self.record(key & !UNWRAPPED, ticks);
    }

    fn record(&self, key: u32, ticks: u64) {
        let start = (key.wrapping_mul(0x9e37_79b9) >> 20) as usize;
        for probe in 0..SLOTS {
            let entry = &self.entries[(start + probe) & (SLOTS - 1)];
            let current = entry.key.load(Relaxed);
            if current == 0 || current == key {
                entry.add(key, ticks);
                return;
            }
        }
        DROPPED.fetch_add(1, Relaxed);
    }
}

static TABLES: OnceLock<Box<[Shard]>> = OnceLock::new();

fn tables() -> &'static [Shard] {
    TABLES.get_or_init(|| {
        let mut shards = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            shards.push(Shard::new());
        }
        shards.into_boxed_slice()
    })
}

pub(crate) fn init_tables() {
    let _ = tables();
}

fn tables_if_init() -> &'static [Shard] {
    TABLES.get().map_or(&[], |tables| &**tables)
}

thread_local! {
    static SHARD: Cell<Option<usize>> = const { Cell::new(None) };
    static CHILD_TICKS: Cell<u64> = const { Cell::new(0) };
    static ACTIVE_PAYLOAD: Cell<u32> = const { Cell::new(0) };
    static PENDING: RefCell<Pending> = const { RefCell::new(Pending::new()) };
}

fn shard() -> Option<&'static Shard> {
    let tables = tables();
    SHARD.with(|slot| {
        let index = slot.get().unwrap_or_else(|| {
            let index = NEXT.fetch_add(1, Relaxed);
            if let Some(shard) = tables.get(index) {
                shard.claim(RING.load(Relaxed), MIN_TICKS.load(Relaxed));
                shard.tid.store(unsafe { GetCurrentThreadId() }, Release);
            }
            slot.set(Some(index));
            index
        });
        tables.get(index)
    })
}

pub(crate) fn start_main() {
    MAIN_TID.store(unsafe { GetCurrentThreadId() }, Relaxed);
    larp_hle::modules::placement::title_thread();
}

#[inline]
pub(crate) fn tsc() -> u64 {
    // Fence both sides so the read brackets the callback's instructions.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        let tick = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        tick
    }
}

fn timed<T>(key: u32, subject: usize, detail: u32, f: impl FnOnce() -> T) -> T {
    let shard = shard();
    settle_here(tsc());
    let parent = CHILD_TICKS.with(|ticks| ticks.replace(0));
    let payload = (key & EVENT_KIND == 0)
        .then(|| ACTIVE_PAYLOAD.with(|active| active.replace(key & !KEY_FLAGS)));
    let begin = tsc();
    let result = f();
    let end = tsc();
    settle_here(end);
    let elapsed = end.saturating_sub(begin);
    let children = CHILD_TICKS.with(|ticks| ticks.replace(parent.saturating_add(elapsed)));
    if let Some(previous) = payload {
        ACTIVE_PAYLOAD.with(|active| active.set(previous));
    }
    if let Some(shard) = shard {
        let key = if key == 0 { DISPATCH } else { key };
        let ticks = if key & PHASE != 0 {
            elapsed
        } else {
            elapsed.saturating_sub(children)
        };
        shard.trace(begin, end, subject, key, detail, ticks);
    } else {
        DROPPED.fetch_add(1, Relaxed);
    }
    result
}

fn retains(key: u32, ticks: u64, min_ticks: u64) -> bool {
    ticks >= min_ticks || key & (WAIT | PHASE | SIGNAL) != 0
}

pub(crate) fn ring_len(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .map_or(RING_DEFAULT, |len| {
            len.clamp(RING_MIN, RING_MAX).next_power_of_two()
        })
}

pub(crate) fn min_us(value: Option<&str>) -> u64 {
    value
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(0)
}

fn us_to_ticks(us: u64, ticks: u64, elapsed: Duration) -> u64 {
    let scaled = u128::from(us)
        .saturating_mul(u128::from(ticks))
        .saturating_mul(1_000)
        / elapsed.as_nanos().max(1);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

pub(crate) fn calibrated_ticks(us: u64) -> u64 {
    if us == 0 {
        return 0;
    }
    let start = Instant::now();
    let begin = tsc();
    std::thread::sleep(Duration::from_millis(20));
    us_to_ticks(us, tsc().saturating_sub(begin), start.elapsed())
}

#[derive(Clone, Copy)]
struct Image {
    base: usize,
    size: usize,
}

impl Image {
    fn current() -> Self {
        Self {
            base: BASE.load(Relaxed),
            size: SIZE.load(Relaxed),
        }
    }

    fn rva(self, target: usize) -> u32 {
        let rva = target.wrapping_sub(self.base);
        if rva < self.size && rva < UNWRAPPED as usize {
            rva as u32
        } else {
            0
        }
    }

    fn follow_jmp(self, target: usize) -> usize {
        let rva = self.rva(target) as usize;
        let code = target as *const u8;
        if rva == 0 || rva + 5 > self.size || unsafe { code.read() } != 0xe9 {
            return target;
        }
        let rel = unsafe { code.add(1).cast::<i32>().read_unaligned() };
        target.wrapping_add(5).wrapping_add(rel as isize as usize)
    }
}

pub(crate) fn payload_rva(target: usize) -> u32 {
    Image::current().rva(target)
}

fn unwrap_trampoline(image: Image, context: usize, node: usize) -> (u32, usize, u32) {
    if context == 0 || node == 0 {
        return (TRAMPOLINE, node, 0);
    }
    let object = unsafe { (context as *const usize).read_unaligned() };
    let inner = unsafe { ((context + 8) as *const usize).read_unaligned() };
    let index = unsafe { ((node + 0x20) as *const u32).read_unaligned() };
    let key = match image.rva(image.follow_jmp(inner)) {
        0 => TRAMPOLINE,
        inner_rva => UNWRAPPED | inner_rva,
    };
    let subject = if object == 0 { context } else { object };
    (key, subject, index)
}

fn anim_subject(rva: u32, job: usize, detail: u32) -> (usize, u32) {
    let object = || unsafe { ((job + 0x20) as *const usize).read_unaligned() };
    match rva {
        ANIM_TASK => {
            let evaluates = unsafe { ((job + 0x30) as *const u8).read() } != 0;
            let resumed = unsafe { ((job + 0x50) as *const usize).read_unaligned() } != 0;
            let flags = (u32::from(evaluates) * EVALUATES) | (u32::from(resumed) * RESUMED);
            (object(), detail | flags)
        }
        ANIM_PRE_JOB | ANIM_POST_JOB | ANIM_SPAWN_JOB => (object(), detail),
        _ => (job, detail),
    }
}

extern "win64" fn dispatch(job: usize, b: usize, c: usize, d: usize) -> u64 {
    // SysDependency passes exactly one pointer. In particular the low byte
    // of the result controls whether the job yielded and should be queued again.
    let target = unsafe { (job as *const usize).read_unaligned() };
    let run: extern "win64" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(target) };
    let pool = unsafe { ((job + 0xb) as *const u8).read() };
    let priority = unsafe { ((job + 0xc) as *const u8).read() };
    let detail = (u32::from(pool) << 8) | u32::from(priority);
    let rva = payload_rva(target);
    let key = match rva {
        0 | 0x0257_0310 | 0x0256_fa70 | 0x04ea_a040 | 0x0257_05c0 => DISPATCH | rva,
        _ => rva,
    };
    let (subject, detail) = anim_subject(rva, job, detail);
    timed(key, subject, detail, || run(job, b, c, d))
}

// The verified payload sites set at most two integer arguments. Preserve
// the first three argument registers and all of RAX on return.
extern "win64" fn node(context: usize, node: usize, guest_r8: usize, target: usize) -> u64 {
    let run: extern "win64" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(target) };
    let rva = payload_rva(target);
    let (key, subject, detail) = if rva == TRAMPOLINE {
        unwrap_trampoline(Image::current(), context, node)
    } else {
        (rva, node, 0)
    };
    timed(key, subject, detail, || run(context, node, guest_r8))
}

extern "win64" fn closure(context: usize, guest_rdx: usize, guest_r8: usize, target: usize) -> u64 {
    let run: extern "win64" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(target) };
    timed(payload_rva(target), context, 0, || {
        run(context, guest_rdx, guest_r8)
    })
}

extern "win64" fn anim_callback(context: usize, _rdx: usize, _r8: usize, target: usize) {
    let run: extern "win64" fn(usize) = unsafe { std::mem::transmute(target) };
    timed(payload_rva(target), context, 0, || run(context));
}

fn instant_on(shard: Option<&Shard>, key: u32, subject: usize, detail: u32) {
    let now = tsc();
    if let Some(shard) = shard {
        shard.trace(now, now, subject, key, detail, 0);
    } else {
        DROPPED.fetch_add(1, Relaxed);
    }
}

pub(crate) fn instant(key: u32, subject: usize, detail: u32) {
    instant_on(shard(), key, subject, detail);
}

pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

#[derive(Clone, Copy)]
struct Frame {
    key: u32,
    detail: u32,
    subject: usize,
    rsp: usize,
    returns_to: usize,
    caller: Option<(usize, usize)>,
    begin: u64,
    outer_ticks: u64,
}

#[derive(Clone, Copy)]
struct Finished {
    frame: Frame,
    ticks: u64,
}

struct Guest<F> {
    rsp: usize,
    word: F,
}

impl<F: Fn(usize) -> Option<usize>> Guest<F> {
    fn returned_from(&self, frame: &Frame) -> bool {
        self.rsp >= frame.rsp
            || (self.word)(frame.rsp.wrapping_sub(8)).is_some_and(|word| word != frame.returns_to)
    }

    fn still_in_caller_of(&self, frame: &Frame) -> bool {
        self.rsp == frame.rsp
            || frame
                .caller
                .is_some_and(|(at, value)| self.rsp <= at && (self.word)(at) == Some(value))
    }
}

struct Pending {
    frames: [Frame; PENDING_DEPTH],
    depth: usize,
    recent: Option<Finished>,
}

impl Pending {
    const fn new() -> Self {
        const EMPTY: Frame = Frame {
            key: 0,
            detail: 0,
            subject: 0,
            rsp: 0,
            returns_to: 0,
            caller: None,
            begin: 0,
            outer_ticks: 0,
        };
        Self {
            frames: [EMPTY; PENDING_DEPTH],
            depth: 0,
            recent: None,
        }
    }

    fn push(&mut self, frame: Frame, children: &Cell<u64>) -> bool {
        self.recent = None;
        let Some(slot) = self.frames.get_mut(self.depth) else {
            return false;
        };
        *slot = Frame {
            outer_ticks: children.replace(0),
            ..frame
        };
        self.depth += 1;
        true
    }

    fn settle<F: Fn(usize) -> Option<usize>>(
        &mut self,
        guest: &Guest<F>,
        now: u64,
        children: &Cell<u64>,
        shard: Option<&Shard>,
    ) {
        let open = &self.frames[..self.depth];
        let Some(first) = open.iter().position(|frame| guest.returned_from(frame)) else {
            return;
        };
        let bounded = first > 0 || guest.still_in_caller_of(&self.frames[first]);
        for index in (first..self.depth).rev() {
            let frame = self.frames[index];
            let elapsed = now.saturating_sub(frame.begin);
            let nested = children.get();
            let (key, charged) = if bounded {
                (frame.key, elapsed)
            } else {
                ((frame.key & !KEY_FLAGS) | OPEN_ENDED, nested)
            };
            children.set(frame.outer_ticks.saturating_add(charged));
            if let Some(shard) = shard {
                let own = elapsed.saturating_sub(nested);
                shard.trace(frame.begin, now, frame.subject, key, frame.detail, own);
            } else {
                DROPPED.fetch_add(1, Relaxed);
            }
            self.recent = bounded.then_some(Finished {
                frame,
                ticks: elapsed,
            });
        }
        self.depth = first;
        if let Some(shard) = shard {
            shard.pending.store(first, Relaxed);
        }
    }

    fn finisher<F: Fn(usize) -> Option<usize>>(
        &self,
        guest: &Guest<F>,
        now: u64,
    ) -> Option<(u32, u64)> {
        let open = self.depth.checked_sub(1).map(|top| &self.frames[top]);
        let recent = self.recent.filter(|done| {
            guest.still_in_caller_of(&done.frame)
                || open.is_some_and(|frame| frame.key & DISPATCH != 0)
        });
        recent
            .map(|done| (done.frame.key & !KEY_FLAGS, done.ticks))
            .or_else(|| open.map(|frame| (frame.key & !KEY_FLAGS, now.saturating_sub(frame.begin))))
    }
}

static OVERFLOWED: AtomicU64 = AtomicU64::new(0);

fn stack_word(at: usize) -> Option<usize> {
    let (top, bottom): (usize, usize);
    unsafe {
        core::arch::asm!(
            "mov {}, gs:[0x08]", "mov {}, gs:[0x10]", out(reg) top, out(reg) bottom,
            options(nostack, readonly, preserves_flags)
        );
    }
    let held = bottom <= at && at.is_multiple_of(8) && at.checked_add(8)? <= top;
    held.then(|| unsafe { (at as *const usize).read_volatile() })
}

#[inline(always)]
fn stack_pointer() -> usize {
    let rsp: usize;
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) rsp, options(nostack, nomem, preserves_flags));
    }
    rsp
}

#[inline]
fn settle_here(now: u64) {
    if active() {
        let guest = Guest {
            rsp: stack_pointer(),
            word: stack_word,
        };
        settle(&guest, now, shard());
    }
}

fn settle<F: Fn(usize) -> Option<usize>>(
    guest: &Guest<F>,
    now: u64,
    shard: Option<&Shard>,
) -> Option<(u32, u64)> {
    PENDING.with_borrow_mut(|pending| {
        CHILD_TICKS.with(|children| pending.settle(guest, now, children, shard));
        pending.finisher(guest, now)
    })
}

fn caller_offset(returns_to: u32) -> Option<usize> {
    Some(match returns_to {
        WORKER_RETURN => 0x178,
        NODE_RETURN => 0xb28,
        0x0256_fb83 | 0x0256_fbdf => 0x98,
        GRAPH_NODE_RETURN => 0x48,
        0x0257_065b => 0x38,
        0x0258_dc1d => 0x58,
        0x048b_46be | 0x048b_4722 => 0x68,
        _ => return None,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Dispatched {
    pub(crate) target: usize,
    pub(crate) rsp: usize,
    pub(crate) returns_to: usize,
    pub(crate) context: usize,
    pub(crate) node: usize,
}

impl Dispatched {
    fn classify(&self, image: Image) -> (u32, usize, u32) {
        let rva = image.rva(self.target);
        match image.rva(self.returns_to) {
            WORKER_RETURN => {
                let byte = |offset: usize| {
                    u32::from(unsafe { ((self.context + offset) as *const u8).read() })
                };
                let (subject, detail) =
                    anim_subject(rva, self.context, (byte(0xb) << 8) | byte(0xc));
                let key = match rva {
                    0 | 0x0257_0310 | 0x0256_fa70 | 0x04ea_a040 | 0x0257_05c0 => DISPATCH | rva,
                    _ => rva,
                };
                (key, subject, detail)
            }
            NODE_RETURN | GRAPH_NODE_RETURN if rva == TRAMPOLINE => {
                unwrap_trampoline(image, self.context, self.node)
            }
            NODE_RETURN | GRAPH_NODE_RETURN => (rva, self.node, 0),
            _ => (rva, self.context, 0),
        }
    }
}

pub(crate) fn dispatched(call: Dispatched) {
    if active() {
        enter(call, stack_word, shard());
    }
}

fn enter<F: Fn(usize) -> Option<usize>>(call: Dispatched, word: F, shard: Option<&Shard>) {
    let now = tsc();
    let image = Image::current();
    let (key, subject, detail) = call.classify(image);
    let key = if key == 0 { DISPATCH } else { key };
    let caller = caller_offset(image.rva(call.returns_to)).and_then(|offset| {
        let at = call.rsp + offset;
        word(at).map(|value| (at, value))
    });
    let guest = Guest {
        rsp: call.rsp,
        word,
    };
    settle(&guest, now, shard);
    PENDING.with_borrow_mut(|pending| {
        let frame = Frame {
            key,
            detail,
            subject,
            rsp: call.rsp,
            returns_to: call.returns_to,
            caller,
            begin: 0,
            outer_ticks: 0,
        };
        if !CHILD_TICKS.with(|children| pending.push(frame, children)) {
            OVERFLOWED.fetch_add(1, Relaxed);
            instant_on(shard, key, subject, detail);
            return;
        }
        if let Some(shard) = shard {
            shard.pending.store(pending.depth, Relaxed);
        }
        pending.frames[pending.depth - 1].begin = tsc();
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Finisher {
    job: u32,
    site: u32,
    ticks: u64,
}

struct Mailbox {
    event: AtomicUsize,
    full: AtomicBool,
    job: AtomicU32,
    site: AtomicU32,
    ticks: AtomicU64,
}

impl Mailbox {
    const fn new() -> Self {
        Self {
            event: AtomicUsize::new(0),
            full: AtomicBool::new(false),
            job: AtomicU32::new(0),
            site: AtomicU32::new(0),
            ticks: AtomicU64::new(0),
        }
    }
}

static MAILBOX: [Mailbox; MAILBOXES] = [const { Mailbox::new() }; MAILBOXES];

fn bucket(key: u64, len: usize) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize % len
}

fn mailbox(boxes: &[Mailbox], event: usize, claim: bool) -> Option<&Mailbox> {
    let start = bucket(event as u64, boxes.len());
    (0..MAILBOX_PROBES.min(boxes.len()))
        .map(|probe| &boxes[(start + probe) % boxes.len()])
        .find(|slot| match slot.event.load(Acquire) {
            0 if claim => slot
                .event
                .compare_exchange(0, event, AcqRel, Acquire)
                .map_or_else(|holder| holder == event, |_| true),
            holder => holder == event,
        })
        .filter(|_| event != 0)
}

#[derive(Debug, PartialEq, Eq)]
enum Posted {
    Fresh,
    Superseded,
    Full,
}

fn post(boxes: &[Mailbox], event: usize, finisher: Finisher) -> Posted {
    let Some(slot) = mailbox(boxes, event, event != 0) else {
        return Posted::Full;
    };
    let superseded = slot.full.swap(false, AcqRel);
    slot.job.store(finisher.job, Relaxed);
    slot.site.store(finisher.site, Relaxed);
    slot.ticks.store(finisher.ticks, Relaxed);
    slot.full.store(true, Release);
    if superseded {
        Posted::Superseded
    } else {
        Posted::Fresh
    }
}

fn collect(boxes: &[Mailbox], event: usize) -> Option<Finisher> {
    let slot = mailbox(boxes, event, false)?;
    slot.full.swap(false, AcqRel).then(|| Finisher {
        job: slot.job.load(Relaxed),
        site: slot.site.load(Relaxed),
        ticks: slot.ticks.load(Relaxed),
    })
}

struct Join {
    calls: AtomicU64,
    join: AtomicU64,
    last: AtomicU64,
    payload_ticks: AtomicU64,
    wait_ticks: AtomicU64,
}

impl Join {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            join: AtomicU64::new(0),
            last: AtomicU64::new(0),
            payload_ticks: AtomicU64::new(0),
            wait_ticks: AtomicU64::new(0),
        }
    }
}

static JOINS: [Join; JOIN_ROWS] = [const { Join::new() }; JOIN_ROWS];
static JOINS_DROPPED: AtomicU64 = AtomicU64::new(0);
static JOIN_SIGNALS: AtomicU64 = AtomicU64::new(0);
static SIGNALS_SUPERSEDED: AtomicU64 = AtomicU64::new(0);
static SIGNALS_UNPOSTED: AtomicU64 = AtomicU64::new(0);
static OFF_MAIN_WAITS: AtomicU64 = AtomicU64::new(0);

const UNCORRELATED: u64 = u64::MAX;

fn pair(high: u32, low: u32) -> u64 {
    (u64::from(high) << 32) | u64::from(low)
}

fn halves(pair: u64) -> (u32, u32) {
    ((pair >> 32) as u32, pair as u32)
}

fn note_join(
    joins: &[Join],
    wait: u32,
    caller: u32,
    finisher: Option<Finisher>,
    wait_ticks: u64,
) -> bool {
    let join = pair(wait, caller);
    let last = finisher.map_or(UNCORRELATED, |done| pair(done.site, done.job));
    let start = bucket(join ^ last.rotate_left(17), joins.len());
    for probe in 0..joins.len() {
        let row = &joins[(start + probe) % joins.len()];
        let calls = row.calls.load(Relaxed);
        if calls == 0 {
            row.join.store(join, Relaxed);
            row.last.store(last, Relaxed);
        } else if row.join.load(Relaxed) != join || row.last.load(Relaxed) != last {
            continue;
        }
        let add = |total: &AtomicU64, ticks| total.store(total.load(Relaxed) + ticks, Relaxed);
        add(&row.payload_ticks, finisher.map_or(0, |done| done.ticks));
        add(&row.wait_ticks, wait_ticks);
        row.calls.store(calls + 1, Release);
        return true;
    }
    false
}

fn wake_event(
    pool_id: u32,
    ask: i32,
    awake: usize,
    sleepers: usize,
    weight: u32,
    has_published: bool,
    woken: u32,
) -> (usize, u32) {
    let subject = ((weight as usize) << 32)
        | (((pool_id & 0xff) as usize) << 24)
        | ((ask.clamp(0, 255) as usize) << 16)
        | (awake.min(255) << 8)
        | (woken.min(255) as usize);
    let detail = (u32::from(has_published) << 31)
        | ((sleepers.min(255) as u32) << 23)
        | (weight & 0x007f_ffff);
    (subject, detail)
}

pub(crate) fn note_wake(
    pool_id: u32,
    ask: i32,
    awake: usize,
    sleepers: usize,
    weight: u32,
    has_published: bool,
    woken: u32,
) {
    settle_here(tsc());
    let (subject, detail) = wake_event(pool_id, ask, awake, sleepers, weight, has_published, woken);
    instant(SIGNAL | WAKE_WORKERS, subject, detail);
}

fn anim_push(image: Image, job: usize) -> Option<(usize, u32)> {
    if job == 0 || image.rva(unsafe { (job as *const usize).read_unaligned() }) != ANIM_TASK {
        return None;
    }
    let byte = |offset: usize| u32::from(unsafe { ((job + offset) as *const u8).read() });
    let object = unsafe { ((job + 0x20) as *const usize).read_unaligned() };
    let resumed = unsafe { ((job + 0x50) as *const usize).read_unaligned() } != 0;
    let detail = (u32::from(resumed) << 24) | (byte(0xd) << 16) | (byte(0xb) << 8) | byte(0xc);
    Some((object, detail))
}

fn note_push(image: Image, job: usize) {
    if let Some((object, detail)) = anim_push(image, job) {
        instant(SIGNAL | PUSH_JOB, object, detail);
    }
}

extern "win64" fn push_job(queues: usize, job: usize) {
    settle_here(tsc());
    note_push(Image::current(), job);
    let address = BASE.load(Relaxed) + PUSH_JOB as usize;
    let original: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(address) };
    original(queues, job);
}

pub(crate) fn park<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    timed(WAIT | 0x0221_c3bd, slot, 0, f)
}

pub(crate) fn tick<T>(f: impl FnOnce() -> T) -> T {
    timed(PHASE | 0x0081_2620, 0, 0, f)
}

fn join_caller(rva: u32, rsp: usize) -> u32 {
    match rva {
        GRAPH_JOIN | DESCRIPTOR_JOIN => {
            stack_word(rsp + JOIN_CALLER).map_or(0, |caller| Image::current().rva(caller))
        }
        _ => 0,
    }
}

fn main_wait<T>(rva: u32, event: usize, rsp: usize, f: impl FnOnce() -> T) -> T {
    if unsafe { GetCurrentThreadId() } != MAIN_TID.load(Relaxed) {
        settle_here(tsc());
        let result = f();
        if active() && collect(&MAILBOX, event).is_some() {
            OFF_MAIN_WAITS.fetch_add(1, Relaxed);
        }
        return result;
    }
    if !active() {
        return timed(WAIT | rva, event, 0, f);
    }
    let caller = join_caller(rva, rsp);
    let begin = tsc();
    let result = timed(WAIT | rva, event, 0, f);
    let waited = tsc().saturating_sub(begin);
    if !note_join(&JOINS, rva, caller, collect(&MAILBOX, event), waited) {
        JOINS_DROPPED.fetch_add(1, Relaxed);
    }
    result
}

#[unsafe(naked)]
pub(crate) unsafe extern "system" fn descriptor_wait(event: usize) -> u32 {
    core::arch::naked_asm!("lea rdx, [rsp+8]", "jmp {wait}", wait = sym descriptor_wait_at)
}

unsafe extern "system" fn descriptor_wait_at(event: usize, rsp: usize) -> u32 {
    main_wait(DESCRIPTOR_JOIN, event, rsp, || unsafe {
        larp_hle::joinwake::desc_wait(event)
    })
}

#[unsafe(naked)]
extern "win64" fn wait<const RVA: u32>(event: usize) -> u32 {
    core::arch::naked_asm!("lea rdx, [rsp+8]", "jmp {wait}", wait = sym wait_at::<RVA>)
}

extern "win64" fn wait_at<const RVA: u32>(event: usize, rsp: usize) -> u32 {
    // Original one-argument thunk sets timeout=INFINITE and forwards to
    // the same title IAT. Keep its return value and Win32 last error.
    let address = BASE.load(Relaxed) + 0x17_84d0;
    let original: extern "win64" fn(usize) -> u32 = unsafe { std::mem::transmute(address) };
    main_wait(RVA, event, rsp, || original(event))
}

#[unsafe(naked)]
extern "win64" fn signal<const RVA: u32>(event: usize) -> i32 {
    core::arch::naked_asm!("lea rdx, [rsp+8]", "jmp {signal}", signal = sym signal_at::<RVA>)
}

extern "win64" fn signal_at<const RVA: u32>(event: usize, rsp: usize) -> i32 {
    let address = BASE.load(Relaxed) + 0x5930;
    let set_event: extern "win64" fn(usize) -> i32 = unsafe { std::mem::transmute(address) };
    signaled(RVA, event, rsp, || set_event(event))
}

fn signaled<T>(rva: u32, event: usize, rsp: usize, f: impl FnOnce() -> T) -> T {
    let mut job = ACTIVE_PAYLOAD.with(Cell::get);
    if active() {
        let guest = Guest {
            rsp,
            word: stack_word,
        };
        let (last, ticks) = settle(&guest, tsc(), shard()).unwrap_or((job, 0));
        job = last;
        JOIN_SIGNALS.fetch_add(1, Relaxed);
        let finisher = Finisher {
            job,
            site: rva,
            ticks,
        };
        match post(&MAILBOX, event, finisher) {
            Posted::Fresh => {}
            Posted::Superseded => {
                SIGNALS_SUPERSEDED.fetch_add(1, Relaxed);
            }
            Posted::Full => {
                SIGNALS_UNPOSTED.fetch_add(1, Relaxed);
            }
        }
    }
    timed(SIGNAL | rva, event, job, f)
}

extern "win64" fn flip(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let address = BASE.load(Relaxed) + 0x26786c0;
    let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(address) };
    timed(PHASE | 0x26786c0, 0, 0, || original(a, b, c, d))
}

extern "win64" fn phase1<const RVA: u32>(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let address = BASE.load(Relaxed) + RVA as usize;
    let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(address) };
    timed(PHASE | RVA, a, 0, || original(a, b, c, d))
}

pub(crate) struct Place {
    pub(crate) rva: usize,
    pub(crate) target: usize,
}

const CORE_COUNT: usize = 22;
const PUSH_COUNT: usize = 5;
pub(crate) static CORE_INSTALLED: AtomicUsize = AtomicUsize::new(0);
pub(crate) static PUSH_MASK: AtomicU32 = AtomicU32::new(0);

pub(crate) fn core_sites() -> [Place; CORE_COUNT] {
    [
        // 0x63cd0's loop can run several nodes and skip some entirely. Time
        // the payload call itself, after the gate and begin hook.
        Place {
            rva: 0x63e71,
            target: node as *const () as usize,
        },
        Place {
            rva: 0x2570357,
            target: node as *const () as usize,
        },
        Place {
            rva: 0x256fb79,
            target: closure as *const () as usize,
        },
        Place {
            rva: 0x256fbd5,
            target: closure as *const () as usize,
        },
        // 0x25705c0 delegates to 0x2570630. Preserve its TLS tag store.
        Place {
            rva: 0x2570651,
            target: closure as *const () as usize,
        },
        // Inline main-thread render graph nodes have a one-argument callback.
        Place {
            rva: 0x258dc16,
            target: closure as *const () as usize,
        },
        Place {
            rva: 0x48b46b9,
            target: anim_callback as *const () as usize,
        },
        Place {
            rva: 0x48b471d,
            target: anim_callback as *const () as usize,
        },
        Place {
            rva: 0x5098988,
            target: wait::<0x5098988> as *const () as usize,
        },
        Place {
            rva: 0x2064e5a,
            target: wait::<0x2064e5a> as *const () as usize,
        },
        Place {
            rva: 0x5180d5e,
            target: wait::<0x5180d5e> as *const () as usize,
        },
        Place {
            rva: 0x258dba1,
            target: wait::<0x258dba1> as *const () as usize,
        },
        Place {
            rva: 0x3d9739a,
            target: wait::<0x3d9739a> as *const () as usize,
        },
        Place {
            rva: 0x4e53aac,
            target: signal::<0x4e53aac> as *const () as usize,
        },
        Place {
            rva: 0x1f6587d,
            target: signal::<0x1f6587d> as *const () as usize,
        },
        Place {
            rva: 0x3921c1c,
            target: signal::<0x3921c1c> as *const () as usize,
        },
        Place {
            rva: 0x21c3b7d,
            target: signal::<0x21c3b7d> as *const () as usize,
        },
        Place {
            rva: 0x3d97304,
            target: flip as *const () as usize,
        },
        Place {
            rva: 0x3d97310,
            target: phase1::<0x2097ac0> as *const () as usize,
        },
        Place {
            rva: 0x3d9731c,
            target: phase1::<0x3d97350> as *const () as usize,
        },
        Place {
            rva: 0x511a91,
            target: phase1::<0x511b10> as *const () as usize,
        },
        // Keep dispatch last. It suppresses wrappers with nested payload sites.
        // 0x221c29a: call [rbx]. Include mov rcx,rbx for a five-byte replacement.
        Place {
            rva: 0x221c297,
            target: dispatch as *const () as usize,
        },
    ]
}

pub(crate) fn push_sites() -> [Place; PUSH_COUNT] {
    [
        Place {
            rva: 0x221c315,
            target: push_job as *const () as usize,
        },
        Place {
            rva: 0x221c34a,
            target: push_job as *const () as usize,
        },
        Place {
            rva: 0x4da415c,
            target: push_job as *const () as usize,
        },
        Place {
            rva: 0x50f6be1,
            target: push_job as *const () as usize,
        },
        Place {
            rva: 0x5271933,
            target: push_job as *const () as usize,
        },
    ]
}

pub(crate) fn push_sites_installed() -> u32 {
    PUSH_MASK.load(Acquire)
}

pub(crate) struct Report {
    pub(crate) start: Instant,
    pub(crate) tsc: u64,
    pub(crate) trace_path: PathBuf,
}

pub(crate) static REPORT: OnceLock<Report> = OnceLock::new();

pub(crate) fn report_worker() {
    let Some(report) = REPORT.get() else { return };
    let mut last = 0;
    while !EXITED.load(Acquire) {
        let frames = REPORT_AT.load(Acquire);
        if frames != last {
            report.dump(frames, false);
            last = frames;
        }
        std::thread::park();
    }
}

pub(crate) fn frame(interval_us: u32, total_draws: u64) {
    larp_loader::rea_profiler_frame(interval_us, total_draws);
    let frames = FRAMES.fetch_add(1, Relaxed) + 1;
    if frames.is_multiple_of(PERIOD)
        && let Some(worker) = REPORT_THREAD.get()
    {
        REPORT_AT.fetch_max(frames, Release);
        worker.unpark();
    }
}

pub(crate) extern "C" fn exit() {
    if let Some(report) = REPORT.get()
        && !EXITED.swap(true, AcqRel)
    {
        if let Some(worker) = REPORT_THREAD.get() {
            worker.unpark();
        }
        report.dump(FRAMES.load(Relaxed), true);
        match dump_ring(&report.trace_path, report.us_per_tick()) {
            Ok(()) => {
                tracing::info!(path = %report.trace_path.display(), "T_update rolling trace saved")
            }
            Err(error) => tracing::warn!(%error, "T_update rolling trace could not be saved"),
        }
    }
}

fn dump_ring(path: &Path, us_per_tick: f64) -> std::io::Result<()> {
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    write_ring(
        tables_if_init(),
        MAIN_TID.load(Relaxed),
        DROPPED.load(Relaxed),
        &mut out,
    )?;
    write_last_finishers(
        &last_finishers(&JOINS),
        JoinHealth::current(),
        us_per_tick,
        &mut out,
    )?;
    out.flush()
}

fn write_ring<'a>(
    shards: impl IntoIterator<Item = &'a Shard>,
    main_tid: u32,
    dropped: u64,
    out: &mut impl Write,
) -> std::io::Result<()> {
    let mut events = Vec::new();
    let mut overwritten = 0usize;
    let mut filtered = 0u64;
    let mut ring_len = 0usize;
    for shard in shards {
        let tid = shard.tid.load(Acquire);
        if tid == 0 {
            continue;
        }
        filtered += shard.filtered.load(Relaxed);
        if let Some(ring) = shard.ring.get() {
            ring_len = ring_len.max(ring.len());
            overwritten += shard.written.load(Relaxed).saturating_sub(ring.len());
            events.extend(
                ring.iter()
                    .filter_map(Event::read)
                    .map(|(start, end, subject, tag)| (start, end, tid, subject, tag)),
            );
        }
    }
    events.sort_unstable();
    writeln!(
        out,
        "# main_tid={main_tid} overwritten={overwritten} dropped={dropped} ring_len={ring_len} filtered={filtered} core={}/{CORE_COUNT} push_mask={:#x}",
        CORE_INSTALLED.load(Acquire),
        push_sites_installed()
    )?;
    writeln!(out, "start_tsc\tend_tsc\ttid\tkind\trva\tsubject\tdetail")?;
    for (start, end, tid, subject, tag) in events {
        let key = (tag >> 32) as u32;
        let kind = match key & EVENT_KIND {
            WAIT => "wait",
            PHASE => "phase",
            SIGNAL => "signal",
            DISPATCH => "dispatch",
            OPEN_ENDED => "open_ended",
            _ if key & UNWRAPPED != 0 => "unwrapped",
            _ => "payload",
        };
        writeln!(
            out,
            "{start}\t{end}\t{tid}\t{kind}\t{:#x}\t{subject:#x}\t{:#x}",
            key & !KEY_FLAGS,
            tag as u32
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LastFinisher {
    wait: u32,
    caller: u32,
    last: Option<(u32, u32)>,
    count: u64,
    share_pct: f64,
    payload_ticks: u64,
    wait_ticks: u64,
}

impl LastFinisher {
    fn job(&self) -> String {
        self.last
            .map_or_else(|| "uncorrelated".into(), |(_, job)| format!("{job:#x}"))
    }

    fn signal(&self) -> String {
        self.last
            .map_or_else(|| "none".into(), |(site, _)| format!("{site:#x}"))
    }

    fn mean_us(&self, ticks: u64, us_per_tick: f64) -> f64 {
        ticks as f64 * us_per_tick / self.count.max(1) as f64
    }
}

fn last_finishers(joins: &[Join]) -> Vec<LastFinisher> {
    let mut totals: HashMap<u64, u64> = HashMap::new();
    let mut rows = Vec::new();
    for row in joins {
        let count = row.calls.load(Acquire);
        if count == 0 {
            continue;
        }
        let join = row.join.load(Relaxed);
        let last = row.last.load(Relaxed);
        let (wait, caller) = halves(join);
        *totals.entry(join).or_default() += count;
        rows.push(LastFinisher {
            wait,
            caller,
            last: (last != UNCORRELATED).then(|| halves(last)),
            count,
            share_pct: 0.0,
            payload_ticks: row.payload_ticks.load(Relaxed),
            wait_ticks: row.wait_ticks.load(Relaxed),
        });
    }
    for row in &mut rows {
        row.share_pct = row.count as f64 * 100.0 / totals[&pair(row.wait, row.caller)] as f64;
    }
    rows.sort_unstable_by_key(|row| {
        (
            std::cmp::Reverse(row.count),
            std::cmp::Reverse(row.wait_ticks),
            row.wait,
            row.caller,
            row.last,
        )
    });
    rows
}

#[derive(Clone, Copy, Default)]
struct JoinHealth {
    signals: u64,
    superseded: u64,
    unposted: u64,
    off_main_waits: u64,
    rows_dropped: u64,
    pending_unclosed: usize,
    pending_overflowed: u64,
}

impl JoinHealth {
    fn current() -> Self {
        Self {
            signals: JOIN_SIGNALS.load(Relaxed),
            superseded: SIGNALS_SUPERSEDED.load(Relaxed),
            unposted: SIGNALS_UNPOSTED.load(Relaxed),
            off_main_waits: OFF_MAIN_WAITS.load(Relaxed),
            rows_dropped: JOINS_DROPPED.load(Relaxed),
            pending_unclosed: tables_if_init()
                .iter()
                .map(|shard| shard.pending.load(Relaxed))
                .sum(),
            pending_overflowed: OVERFLOWED.load(Relaxed),
        }
    }
}

fn correlation(rows: &[LastFinisher]) -> (u64, u64) {
    let count = |hit: bool| {
        rows.iter()
            .filter(|row| row.last.is_some() == hit)
            .map(|row| row.count)
            .sum()
    };
    (count(true), count(false))
}

fn write_last_finishers(
    rows: &[LastFinisher],
    health: JoinHealth,
    us_per_tick: f64,
    out: &mut impl Write,
) -> std::io::Result<()> {
    let (correlated, uncorrelated) = correlation(rows);
    writeln!(out, "# LAST_FINISHERS_PER_JOIN")?;
    writeln!(
        out,
        "# last_finishers_correlated={correlated} last_finishers_uncorrelated={uncorrelated} signals={} superseded={} unposted={} off_main_waits={} rows_dropped={} pending_unclosed={} pending_overflowed={}",
        health.signals,
        health.superseded,
        health.unposted,
        health.off_main_waits,
        health.rows_dropped,
        health.pending_unclosed,
        health.pending_overflowed
    )?;
    writeln!(
        out,
        "# join_rva\tcaller_rva\tlast_job_rva\tcount\tshare_pct\tmean_payload_us\tmean_wait_us\tsignal_rva"
    )?;
    for row in rows {
        writeln!(
            out,
            "# {:#x}\t{:#x}\t{}\t{}\t{:.2}\t{:.3}\t{:.3}\t{}",
            row.wait,
            row.caller,
            row.job(),
            row.count,
            row.share_pct,
            row.mean_us(row.payload_ticks, us_per_tick),
            row.mean_us(row.wait_ticks, us_per_tick),
            row.signal()
        )?;
    }
    Ok(())
}

fn log_last_finishers(rows: &[LastFinisher], health: JoinHealth, us_per_tick: f64) {
    let (last_finishers_correlated, last_finishers_uncorrelated) = correlation(rows);
    tracing::info!(
        last_finishers_correlated,
        last_finishers_uncorrelated,
        signals = health.signals,
        superseded = health.superseded,
        unposted = health.unposted,
        off_main_waits = health.off_main_waits,
        rows_dropped = health.rows_dropped,
        pending_unclosed = health.pending_unclosed,
        pending_overflowed = health.pending_overflowed,
        rows = rows.len(),
        "# LAST_FINISHERS_PER_JOIN"
    );
    for row in rows.iter().take(LOGGED_ROWS) {
        tracing::info!(
            join = format_args!("{:#x}", row.wait),
            caller = format_args!("{:#x}", row.caller),
            last_job_rva = %row.job(),
            count = row.count,
            share_pct = row.share_pct,
            mean_payload_us = row.mean_us(row.payload_ticks, us_per_tick),
            mean_wait_us = row.mean_us(row.wait_ticks, us_per_tick),
            signal_rva = %row.signal(),
            "T_update last finisher"
        );
    }
}

#[derive(Clone, Copy, Default)]
struct Payload {
    rva: u32,
    all: Totals,
    main: Totals,
    open_ended: Totals,
}

type Rows = HashMap<u32, (Totals, Totals)>;

fn rank_payloads(rows: Rows) -> (Vec<Payload>, Rows) {
    let mut payloads: HashMap<u32, Payload> = HashMap::new();
    let mut other = Rows::new();
    for (key, (all, main)) in rows {
        let kind = key & EVENT_KIND;
        if kind != 0 && kind != OPEN_ENDED {
            other.insert(key, (all, main));
            continue;
        }
        let rva = key & !EVENT_KIND;
        let row = payloads.entry(rva).or_default();
        row.rva = rva;
        if kind == OPEN_ENDED {
            row.open_ended = all;
        } else {
            (row.all, row.main) = (all, main);
        }
    }
    let mut payloads: Vec<_> = payloads.into_values().collect();
    payloads.sort_unstable_by_key(|row| {
        (
            std::cmp::Reverse(row.all.ticks),
            std::cmp::Reverse(row.open_ended.ticks),
            row.rva,
        )
    });
    payloads.truncate(LOGGED_ROWS);
    (payloads, other)
}

impl Report {
    fn us_per_tick(&self) -> f64 {
        let elapsed_ticks = tsc().saturating_sub(self.tsc);
        self.start.elapsed().as_secs_f64() * 1_000_000.0 / elapsed_ticks.max(1) as f64
    }

    fn dump(&self, frame_count: u64, exit: bool) {
        let us_per_tick = self.us_per_tick();
        let frames = frame_count.max(1) as f64;
        let main_tid = MAIN_TID.load(Relaxed);
        let mut rows: HashMap<u32, (Totals, Totals)> = HashMap::new();
        let mut busy_rows = 0usize;
        for shard in tables_if_init() {
            let tid = shard.tid.load(Acquire);
            if tid == 0 {
                continue;
            }
            for entry in &shard.entries {
                match entry.read() {
                    Ok(Some((key, totals))) => {
                        let (all, main) = rows.entry(key & !UNWRAPPED).or_default();
                        all.merge(totals);
                        if tid == main_tid {
                            main.merge(totals);
                        }
                    }
                    Ok(None) => {}
                    Err(()) => busy_rows += 1,
                }
            }
        }
        tracing::info!(
            frames = frame_count,
            exit,
            dropped = DROPPED.load(Relaxed),
            busy_rows,
            "T_update cumulative elapsed TSC profile"
        );
        let (jobs, other) = rank_payloads(rows);
        for (key, (all, main)) in other {
            let rva = key & !EVENT_KIND;
            tracing::info!(
                rva = format_args!("{rva:#x}"),
                calls_per_frame = all.calls as f64 / frames,
                worker_ms_per_frame =
                    all.ticks.saturating_sub(main.ticks) as f64 * us_per_tick / (1_000.0 * frames),
                main_thread_ms_per_frame = main.ticks as f64 * us_per_tick / (1_000.0 * frames),
                max_us = all.max as f64 * us_per_tick,
                kind = key & EVENT_KIND,
                "T_update scheduler or phase"
            );
        }
        for row in jobs {
            tracing::info!(
                rva = format_args!("{:#x}", row.rva),
                core_ms_per_frame = row.all.ticks as f64 * us_per_tick / (1_000.0 * frames),
                main_thread_ms_per_frame = row.main.ticks as f64 * us_per_tick / (1_000.0 * frames),
                calls_per_frame = row.all.calls as f64 / frames,
                max_us = row.all.max as f64 * us_per_tick,
                open_ended_calls_per_frame = row.open_ended.calls as f64 / frames,
                open_ended_ms_per_frame =
                    row.open_ended.ticks as f64 * us_per_tick / (1_000.0 * frames),
                "T_update payload"
            );
        }
        log_last_finishers(&last_finishers(&JOINS), JoinHealth::current(), us_per_tick);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_handles_hash_collisions_and_keeps_maximum() {
        let shard = Box::new(Shard::new());
        // Consecutive low buckets collide when only these high bits differ.
        let first = 0x1234;
        let second = (1..u32::MAX)
            .find(|&key| {
                key != first
                    && (key.wrapping_mul(0x9e37_79b9) >> 20)
                        == (first.wrapping_mul(0x9e37_79b9) >> 20)
            })
            .unwrap();
        shard.record(first, 10);
        shard.record(second, 24);
        shard.record(first, 11);
        let rows: HashMap<_, _> = shard
            .entries
            .iter()
            .filter_map(|entry| entry.read().unwrap())
            .collect();
        assert_eq!(
            (rows[&first].ticks, rows[&first].calls, rows[&first].max),
            (21, 2, 11)
        );
        assert_eq!(
            (rows[&second].ticks, rows[&second].calls, rows[&second].max),
            (24, 1, 24)
        );
    }

    #[test]
    fn ring_wrap_retains_complete_records() {
        let shard = Box::new(Shard::new());
        shard.claim(RING_DEFAULT, 0);
        for n in 1..=RING_DEFAULT + 3 {
            shard.event(n as u64, n as u64 + 1, n, WAIT | 0x5098988, n as u32);
        }
        let ring = shard.ring.get().unwrap();
        let mut events: Vec<_> = ring.iter().filter_map(Event::read).collect();
        events.sort_unstable();
        assert_eq!(events.len(), RING_DEFAULT);
        for (index, (start, end, subject, tag)) in events.into_iter().enumerate() {
            assert_eq!(start, index as u64 + 4);
            assert_eq!(end, start + 1);
            assert_eq!(subject, start);
            assert_eq!(tag, (u64::from(WAIT | 0x5098988) << 32) | start);
        }
    }

    fn image(code: &[u8]) -> Image {
        Image {
            base: code.as_ptr() as usize,
            size: code.len(),
        }
    }

    fn jmp(code: &mut [u8], at: usize, to: usize) {
        let rel = to as i64 - (at as i64 + 5);
        code[at] = 0xe9;
        code[at + 1..at + 5].copy_from_slice(&i32::try_from(rel).unwrap().to_le_bytes());
    }

    #[test]
    fn follow_jmp_resolves_one_rel32_hop_inside_the_image() {
        let mut code = vec![0xccu8; 64];
        jmp(&mut code, 16, 40);
        jmp(&mut code, 48, 4);
        code[8] = 0x89;
        let image = image(&code);
        let base = image.base;
        assert_eq!(image.follow_jmp(base + 16), base + 40);
        assert_eq!(image.follow_jmp(base + 48), base + 4);
        assert_eq!(image.follow_jmp(base + 8), base + 8);
        assert_eq!(image.follow_jmp(base + 40), base + 40);
    }

    #[test]
    fn follow_jmp_never_reads_past_the_image() {
        let mut code = vec![0xccu8; 40];
        jmp(&mut code, 30, 3);
        let exact = image(&code[..35]);
        let base = exact.base;
        assert_eq!(exact.follow_jmp(base + 30), base + 3);
        let short = image(&code[..34]);
        assert_eq!(short.follow_jmp(base + 30), base + 30);
        assert_eq!(short.follow_jmp(base + 34), base + 34);
        assert_eq!(short.follow_jmp(base), base);
        assert_eq!(short.follow_jmp(0), 0);
        assert_eq!(short.follow_jmp(usize::MAX), usize::MAX);
    }

    #[test]
    fn image_rvas_stay_below_the_key_flag_bits() {
        let image = Image {
            base: 0x1000,
            size: usize::MAX,
        };
        assert_eq!(image.rva(0x1000 + TRAMPOLINE as usize), TRAMPOLINE);
        assert_eq!(image.rva(0x1000 + UNWRAPPED as usize - 1), UNWRAPPED - 1);
        assert_eq!(image.rva(0x1000 + UNWRAPPED as usize), 0);
        assert_eq!(image.rva(0x1000 + DISPATCH as usize), 0);
        assert_eq!(image.rva(0xfff), 0);
    }

    #[test]
    fn trampoline_reads_unaligned_closures_and_jobs() {
        let mut code = vec![0xccu8; 64];
        jmp(&mut code, 16, 40);
        let image = image(&code);
        let mut context = [0u8; 24];
        context[1..9].copy_from_slice(&0x7000_1230usize.to_le_bytes());
        context[9..17].copy_from_slice(&(image.base + 16).to_le_bytes());
        let mut job = [0u8; 0x30];
        job[0x21..0x25].copy_from_slice(&0xab12_3456u32.to_le_bytes());
        let closure = context.as_ptr() as usize + 1;
        let node = job.as_ptr() as usize + 1;
        assert_eq!(
            unwrap_trampoline(image, closure, node),
            (UNWRAPPED | 40, 0x7000_1230, 0xab12_3456)
        );
    }

    #[test]
    fn anim_task_reads_unaligned_jobs() {
        let mut job = [0u8; 0x60];
        job[0x21..0x29].copy_from_slice(&0x9abcusize.to_le_bytes());
        job[0x31] = 1;
        job[0x51..0x59].copy_from_slice(&0x4000usize.to_le_bytes());
        let address = job.as_ptr() as usize + 1;
        assert_eq!(
            anim_subject(ANIM_TASK, address, 0x0306),
            (0x9abc, 0x0306 | EVALUATES | RESUMED)
        );
        assert_eq!(
            anim_subject(ANIM_POST_JOB, address, 0x0306),
            (0x9abc, 0x0306)
        );
    }

    #[test]
    fn trampoline_unwraps_member_closures_to_the_resolved_inner_target() {
        let mut code = vec![0xccu8; 64];
        jmp(&mut code, 16, 40);
        let image = image(&code);
        let context = [0x7000_1230usize, image.base + 16, 0, 0];
        let mut job = [0u32; 16];
        job[8] = 0xab12_3456;
        let (key, subject, detail) =
            unwrap_trampoline(image, context.as_ptr() as usize, job.as_ptr() as usize);
        assert_eq!(
            (key, subject, detail),
            (UNWRAPPED | 40, 0x7000_1230, 0xab12_3456)
        );
    }

    #[test]
    fn trampoline_unwraps_free_functions_to_the_closure_and_keeps_preamble_thunks() {
        let mut code = vec![0xccu8; 64];
        code[24] = 0x89;
        let image = image(&code);
        let context = [0usize, image.base + 24, 0, 0];
        let mut job = [0u32; 16];
        job[8] = 7;
        let closure = context.as_ptr() as usize;
        let (key, subject, detail) = unwrap_trampoline(image, closure, job.as_ptr() as usize);
        assert_eq!((key, subject, detail), (UNWRAPPED | 24, closure, 7));
    }

    #[test]
    fn trampoline_keeps_its_own_key_when_the_inner_target_leaves_the_image() {
        let mut code = vec![0xccu8; 64];
        jmp(&mut code, 16, 0);
        let image = image(&code);
        let mut job = [0u32; 16];
        job[8] = u32::MAX;
        for inner in [image.base + 16, image.base + 64, 0] {
            let context = [0x55usize, inner, 0, 0];
            let (key, subject, detail) =
                unwrap_trampoline(image, context.as_ptr() as usize, job.as_ptr() as usize);
            assert_eq!((key, subject, detail), (TRAMPOLINE, 0x55, u32::MAX));
        }
        let node = job.as_ptr() as usize;
        assert_eq!(unwrap_trampoline(image, 0, node), (TRAMPOLINE, node, 0));
        assert_eq!(unwrap_trampoline(image, 8, 0), (TRAMPOLINE, 0, 0));
    }

    fn anim_job(object: usize, evaluate: u8, flag_31: u8, cursor: usize) -> [usize; 12] {
        let mut job = [0usize; 12];
        job[4] = object;
        job[6] = usize::from(evaluate) | (usize::from(flag_31) << 8) | (0xdead << 16);
        job[10] = cursor;
        job
    }

    #[test]
    fn anim_task_is_keyed_by_entity_with_path_flags() {
        let detail = 0x0306;
        for (evaluate, flag_31, cursor, flags) in [
            (0, 0, 0, 0),
            (1, 0, 0, EVALUATES),
            (0, 1, 0, 0),
            (0, 0, 0x4000, RESUMED),
            (2, 1, 1, EVALUATES | RESUMED),
        ] {
            let job = anim_job(0x1234_5678, evaluate, flag_31, cursor);
            assert_eq!(
                anim_subject(ANIM_TASK, job.as_ptr() as usize, detail),
                (0x1234_5678, detail | flags)
            );
        }
    }

    #[test]
    fn anim_sibling_jobs_take_the_entity_without_reading_flags() {
        let job = anim_job(0x9abc, 1, 1, 1);
        let address = job.as_ptr() as usize;
        for rva in [ANIM_PRE_JOB, ANIM_POST_JOB, ANIM_SPAWN_JOB] {
            assert_eq!(anim_subject(rva, address, 0x0102), (0x9abc, 0x0102));
        }
        for rva in [0, 0x048b_4671, 0x0257_0310] {
            assert_eq!(anim_subject(rva, address, 0x0102), (address, 0x0102));
        }
    }

    fn push_image() -> Image {
        Image {
            base: 0x1_4000_0000,
            size: 0x0800_0000,
        }
    }

    fn push_job_bytes(target: usize, cursor: usize) -> Vec<u8> {
        let mut job = vec![0u8; 0x60];
        job[1..9].copy_from_slice(&target.to_le_bytes());
        job[1 + 0xb] = 2;
        job[1 + 0xc] = 5;
        job[1 + 0xd] = 16;
        job[0x21..0x29].copy_from_slice(&0x9abc_def0usize.to_le_bytes());
        job[0x51..0x59].copy_from_slice(&cursor.to_le_bytes());
        job
    }

    #[test]
    fn wake_event_packs_every_field_and_saturates() {
        assert_eq!(
            wake_event(0, 3, 2, 5, 0x30, true, 1),
            (
                (0x30 << 32) | (3 << 16) | (2 << 8) | 1,
                (1 << 31) | (5 << 23) | 0x30
            )
        );
        assert_eq!(
            wake_event(0x1ff, 999, 300, 400, u32::MAX, false, 300),
            (
                (0xffff_ffff << 32) | (0xff << 24) | (0xff << 16) | (0xff << 8) | 0xff,
                (0xff << 23) | 0x007f_ffff
            )
        );
        assert_eq!(wake_event(1, -4, 0, 0, 0, false, 0), (1 << 24, 0));
    }

    #[test]
    fn push_events_pack_only_anim_task_jobs_from_unaligned_reads() {
        let image = push_image();
        let anim = image.base + ANIM_TASK as usize;
        let job = push_job_bytes(anim, 0x4000);
        let address = job.as_ptr() as usize + 1;
        assert_eq!(
            anim_push(image, address),
            Some((0x9abc_def0, (1 << 24) | (16 << 16) | (2 << 8) | 5))
        );
        let job = push_job_bytes(anim, 0);
        assert_eq!(
            anim_push(image, job.as_ptr() as usize + 1),
            Some((0x9abc_def0, (16 << 16) | (2 << 8) | 5))
        );
        for target in [
            image.base + ANIM_PRE_JOB as usize,
            image.base + ANIM_TASK as usize + 1,
            anim + image.size,
            0,
        ] {
            let job = push_job_bytes(target, 0x4000);
            assert_eq!(anim_push(image, job.as_ptr() as usize + 1), None);
        }
        assert_eq!(anim_push(image, 0), None);
    }

    #[test]
    fn instant_events_survive_the_minimum_duration_filter() {
        let shard = Box::new(Shard::new());
        shard.claim(RING_MIN, u64::MAX);
        instant_on(Some(&*shard), SIGNAL | PUSH_JOB, 0x9abc, 0x0102_0304);
        let events: Vec<_> = shard
            .ring
            .get()
            .unwrap()
            .iter()
            .filter_map(Event::read)
            .collect();
        assert_eq!(events.len(), 1);
        let (start, end, subject, tag) = events[0];
        assert_eq!(start, end);
        assert_eq!(subject, 0x9abc);
        assert_eq!(tag, (u64::from(SIGNAL | PUSH_JOB) << 32) | 0x0102_0304);
        assert_eq!(shard.filtered.load(Relaxed), 0);
        assert_eq!(totals(&shard, SIGNAL | PUSH_JOB), (0, 1));
        let dropped = DROPPED.load(Relaxed);
        instant_on(None, SIGNAL | PUSH_JOB, 0x9abc, 0);
        assert!(DROPPED.load(Relaxed) > dropped);
    }

    #[test]
    fn wake_and_push_notes_record_instant_events_on_the_calling_thread() {
        RING.store(RING_MIN, Relaxed);
        let image = push_image();
        let events = std::thread::spawn(move || {
            let anim = push_job_bytes(image.base + ANIM_TASK as usize, 0);
            let other = push_job_bytes(image.base + ANIM_POST_JOB as usize, 0);
            note_wake(0, 3, 2, 5, 0x30, true, 1);
            note_push(image, other.as_ptr() as usize + 1);
            note_push(image, anim.as_ptr() as usize + 1);
            let index = SHARD.with(Cell::get).unwrap();
            let mut events: Vec<_> = tables()[index]
                .ring
                .get()
                .unwrap()
                .iter()
                .filter_map(Event::read)
                .collect();
            events.sort_unstable();
            events
        })
        .join()
        .unwrap();
        let seen: Vec<_> = events
            .iter()
            .map(|&(start, end, subject, tag)| (end - start, subject, tag))
            .collect();
        assert_eq!(
            seen,
            [
                (
                    0,
                    (0x30 << 32) | (3 << 16) | (2 << 8) | 1,
                    (u64::from(SIGNAL | WAKE_WORKERS) << 32) | (1 << 31) | (5 << 23) | 0x30
                ),
                (
                    0,
                    0x9abc_def0,
                    (u64::from(SIGNAL | PUSH_JOB) << 32) | (16 << 16) | (2 << 8) | 5
                ),
            ]
        );
        assert!(!active());
    }

    #[test]
    fn ring_length_is_a_clamped_power_of_two() {
        let max = usize::MAX.to_string();
        for (value, expected) in [
            (None, 8192),
            (Some(""), 8192),
            (Some("eight"), 8192),
            (Some("-4096"), 8192),
            (Some("0"), 1024),
            (Some("1000"), 1024),
            (Some("1024"), 1024),
            (Some("1025"), 2048),
            (Some(" 3000 "), 4096),
            (Some("262144"), 262_144),
            (Some("524288"), 524_288),
            (Some("524289"), 524_288),
            (Some(max.as_str()), 524_288),
        ] {
            assert_eq!(ring_len(value), expected, "{value:?}");
        }
    }

    #[test]
    fn minimum_duration_parses_and_converts_to_ticks() {
        assert_eq!(min_us(None), 0);
        assert_eq!(min_us(Some("")), 0);
        assert_eq!(min_us(Some("x")), 0);
        assert_eq!(min_us(Some(" 2 ")), 2);
        assert_eq!(us_to_ticks(2, 4_700_000, Duration::from_millis(1)), 9_400);
        assert_eq!(us_to_ticks(0, 4_700_000, Duration::from_millis(1)), 0);
        assert_eq!(
            us_to_ticks(u64::MAX, u64::MAX, Duration::from_nanos(1)),
            u64::MAX
        );
        assert_eq!(us_to_ticks(1, 1_000, Duration::ZERO), 1_000_000);
        assert_eq!(calibrated_ticks(0), 0);
    }

    fn keys(shard: &Shard) -> Vec<u32> {
        let mut events: Vec<_> = shard
            .ring
            .get()
            .unwrap()
            .iter()
            .filter_map(Event::read)
            .collect();
        events.sort_unstable();
        events
            .into_iter()
            .map(|(_, _, _, tag)| (tag >> 32) as u32)
            .collect()
    }

    fn totals(shard: &Shard, key: u32) -> (u64, u64) {
        shard
            .entries
            .iter()
            .filter_map(|entry| entry.read().unwrap())
            .find(|(found, _)| *found == key)
            .map(|(_, totals)| (totals.ticks, totals.calls))
            .unwrap()
    }

    #[test]
    fn minimum_duration_filters_short_payload_and_dispatch_ring_writes_only() {
        let shard = Box::new(Shard::new());
        shard.claim(RING_MIN, 100);
        let short = [
            0x1234,
            DISPATCH | 0x0257_0310,
            WAIT | 0x0221_c3bd,
            PHASE | 0x0081_2620,
            SIGNAL | 0x04e5_3aac,
        ];
        for (n, key) in short.into_iter().enumerate() {
            let start = 1_000 * (n as u64 + 1);
            shard.trace(start, start + 99, 0, key, 0, 99);
        }
        shard.trace(9_000, 9_100, 0, 0x1234, 0, 100);
        assert_eq!(
            keys(&shard),
            [
                WAIT | 0x0221_c3bd,
                PHASE | 0x0081_2620,
                SIGNAL | 0x04e5_3aac,
                0x1234
            ]
        );
        assert_eq!(shard.filtered.load(Relaxed), 2);
        assert_eq!(totals(&shard, 0x1234), (199, 2));
        assert_eq!(totals(&shard, DISPATCH | 0x0257_0310), (99, 1));
    }

    #[test]
    fn zero_minimum_duration_keeps_every_event() {
        let shard = Box::new(Shard::new());
        shard.claim(RING_MIN, 0);
        shard.trace(5, 5, 0, 0x1234, 0, 0);
        shard.trace(6, 7, 0, DISPATCH, 0, 1);
        assert_eq!(keys(&shard), [0x1234, DISPATCH]);
        assert_eq!(shard.filtered.load(Relaxed), 0);
    }

    #[test]
    fn unwrapped_and_direct_calls_share_one_totals_slot() {
        let shard = Box::new(Shard::new());
        shard.claim(RING_MIN, 0);
        shard.trace(1, 6, 0, 0x40, 0, 5);
        shard.trace(7, 14, 0, UNWRAPPED | 0x40, 0, 7);
        assert_eq!(keys(&shard), [0x40, UNWRAPPED | 0x40]);
        let occupied: Vec<_> = shard
            .entries
            .iter()
            .filter_map(|entry| entry.read().unwrap())
            .collect();
        assert_eq!(occupied.len(), 1);
        assert_eq!(totals(&shard, 0x40), (12, 2));
    }

    #[test]
    fn unclaimed_shards_allocate_no_ring_and_ignore_events() {
        let shard = Box::new(Shard::new());
        shard.claim(0, 0);
        shard.trace(1, 2, 3, 0x1234, 0, 1);
        assert!(shard.ring.get().is_none());
        assert_eq!(shard.written.load(Relaxed), 0);
        assert_eq!(totals(&shard, 0x1234), (1, 1));
    }

    fn rows(text: &str) -> Vec<Vec<&str>> {
        text.lines()
            .skip(2)
            .map(|line| line.split('\t').collect())
            .collect()
    }

    #[test]
    fn ring_dump_reads_only_published_shards_and_reports_wraps() {
        let wrapped = Box::new(Shard::new());
        wrapped.claim(RING_MIN, 10);
        wrapped.tid.store(7, Release);
        for n in 1..=RING_MIN as u64 + 5 {
            wrapped.trace(n * 100, n * 100 + 50, n as usize, 0x1234, 0, 50);
        }
        for n in 1..=3u64 {
            wrapped.trace(n, n + 1, 0, 0x1234, 0, 1);
        }
        let ringless = Box::new(Shard::new());
        ringless.claim(0, 0);
        ringless.tid.store(8, Release);
        ringless.trace(1, 2, 0, 0x1234, 0, 1);
        let unpublished = Box::new(Shard::new());
        unpublished.claim(RING_MIN, 0);
        unpublished.trace(1, 2, 0, 0x1234, 0, 1);
        let larger = Box::new(Shard::new());
        larger.claim(2 * RING_MIN, 0);
        larger.tid.store(9, Release);
        larger.trace(1, 2, 0xff, WAIT | 0x5098988, 3, 1);
        larger.trace(3, 4, 0x77, UNWRAPPED | 0x3d96500, 0xab12_3456, 1);
        larger.trace(5, 6, 0x78, TRAMPOLINE, 0x10, 1);

        let mut out = Vec::new();
        write_ring(
            [&*wrapped, &*ringless, &*unpublished, &*larger],
            1,
            4,
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(
            text.lines().next().unwrap(),
            "# main_tid=1 overwritten=5 dropped=4 ring_len=2048 filtered=3 core=0/22 push_mask=0x0"
        );
        assert_eq!(
            text.lines().nth(1).unwrap(),
            "start_tsc\tend_tsc\ttid\tkind\trva\tsubject\tdetail"
        );
        let rows = rows(&text);
        assert_eq!(rows.len(), RING_MIN + 3);
        assert_eq!(rows[0], ["1", "2", "9", "wait", "0x5098988", "0xff", "0x3"]);
        assert_eq!(
            rows[1],
            [
                "3",
                "4",
                "9",
                "unwrapped",
                "0x3d96500",
                "0x77",
                "0xab123456"
            ]
        );
        assert_eq!(
            rows[2],
            ["5", "6", "9", "payload", "0x5129810", "0x78", "0x10"]
        );
        for (index, row) in rows[3..].iter().enumerate() {
            let n = index as u64 + 6;
            let expected = [
                (n * 100).to_string(),
                (n * 100 + 50).to_string(),
                "7".into(),
                "payload".into(),
                "0x1234".into(),
                format!("{n:#x}"),
                "0x0".into(),
            ];
            assert_eq!(row.as_slice(), expected.as_slice());
        }
    }

    struct Stop<'a>(&'a AtomicBool);

    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Release);
        }
    }

    #[test]
    fn ring_dump_never_sees_torn_events_while_the_writer_wraps() {
        let shard = Box::new(Shard::new());
        let ready = std::sync::Barrier::new(2);
        let stop = AtomicBool::new(false);
        let mut scans = 0usize;
        let mut overlapped = 0usize;
        let mut seen = 0usize;
        let (first, last) = std::thread::scope(|scope| {
            scope.spawn(|| {
                shard.claim(RING_MIN, 0);
                shard.tid.store(3, Release);
                ready.wait();
                let mut n = 0u64;
                while !stop.load(Acquire) {
                    n += 1;
                    shard.trace(n, 2 * n, n as usize, 0x1234, n as u32, n);
                }
            });
            let stopping = Stop(&stop);
            ready.wait();
            let first = shard.written.load(Relaxed);
            while scans < 16 || overlapped < 4 || shard.written.load(Relaxed) < first + 4 * RING_MIN
            {
                let mut out = Vec::new();
                let before = shard.written.load(Relaxed);
                write_ring([&*shard], 0, 0, &mut out).unwrap();
                if shard.written.load(Relaxed) > before {
                    overlapped += 1;
                }
                let text = String::from_utf8(out).unwrap();
                let rows = rows(&text);
                assert!(rows.len() <= RING_MIN);
                for row in rows {
                    let start: u64 = row[0].parse().unwrap();
                    assert_eq!(row[1], (2 * start).to_string());
                    assert_eq!(row[5], format!("{start:#x}"));
                    assert_eq!(row[6], format!("{start:#x}"));
                    seen += 1;
                }
                scans += 1;
            }
            let last = shard.written.load(Relaxed);
            drop(stopping);
            (first, last)
        });
        assert!(scans >= 16);
        assert!(overlapped >= 4);
        assert!(last - first >= 4 * RING_MIN);
        assert!(seen > 0);
    }

    #[test]
    fn timed_claims_its_shard_before_starting_the_outer_timer() {
        RING.store(RING_MIN, Relaxed);
        let (index, outer, inner) = std::thread::spawn(|| {
            let mut probe = None;
            timed(0x0100, 0x11, 0, || {
                let index = SHARD
                    .with(Cell::get)
                    .expect("shard claimed before the timer");
                let shard = &tables()[index];
                let ring = shard
                    .ring
                    .get()
                    .expect("ring allocated before the timer")
                    .as_ptr();
                let written = shard.written.load(Relaxed);
                timed(UNWRAPPED | 0x0200, 0x22, 7, || {
                    assert_eq!(ACTIVE_PAYLOAD.with(Cell::get), 0x0200);
                });
                assert_eq!(ACTIVE_PAYLOAD.with(Cell::get), 0x0100);
                assert_eq!(shard.ring.get().unwrap().as_ptr(), ring);
                assert_eq!(shard.written.load(Relaxed), written + 1);
                probe = Some(index);
            });
            let index = probe.unwrap();
            let mut events: Vec<_> = tables()[index]
                .ring
                .get()
                .unwrap()
                .iter()
                .filter_map(Event::read)
                .collect();
            events.sort_unstable();
            assert_eq!(events.len(), 2);
            (index, events[0], events[1])
        })
        .join()
        .unwrap();
        let shard = &tables()[index];
        let (outer_start, outer_end, outer_subject, outer_tag) = outer;
        let (inner_start, inner_end, inner_subject, inner_tag) = inner;
        assert!(outer_start <= inner_start && inner_end <= outer_end);
        assert_eq!((outer_subject, outer_tag), (0x11, 0x0100u64 << 32));
        assert_eq!(
            (inner_subject, inner_tag),
            (0x22, (u64::from(UNWRAPPED | 0x0200) << 32) | 7)
        );
        let inner_ticks = inner_end - inner_start;
        assert_eq!(totals(shard, 0x0200), (inner_ticks, 1));
        assert_eq!(
            totals(shard, 0x0100),
            (outer_end - outer_start - inner_ticks, 1)
        );
    }

    const RETURN: usize = 0xaaaa;
    const CALLER: usize = 0xcafe;
    const CALLER_AT: usize = 0x178;

    struct Worker {
        pending: Pending,
        children: Cell<u64>,
        shard: Box<Shard>,
        stack: HashMap<usize, usize>,
    }

    impl Worker {
        fn new() -> Self {
            let shard = Box::new(Shard::new());
            shard.claim(RING_MIN, 0);
            Self {
                pending: Pending::new(),
                children: Cell::new(0),
                shard,
                stack: HashMap::new(),
            }
        }

        fn settle(&mut self, rsp: usize, now: u64) -> Option<(u32, u64)> {
            let stack = &self.stack;
            let guest = Guest {
                rsp,
                word: |at: usize| stack.get(&at).copied(),
            };
            self.pending
                .settle(&guest, now, &self.children, Some(&*self.shard));
            self.pending.finisher(&guest, now)
        }

        fn dispatch(&mut self, key: u32, rsp: usize, now: u64) -> bool {
            self.settle(rsp, now);
            self.stack.insert(rsp - 8, RETURN);
            self.stack.insert(rsp + CALLER_AT, CALLER);
            let frame = Frame {
                key,
                detail: 0,
                subject: 0,
                rsp,
                returns_to: RETURN,
                caller: Some((rsp + CALLER_AT, CALLER)),
                begin: now,
                outer_ticks: 0,
            };
            self.pending.push(frame, &self.children)
        }

        fn call_after_return(&mut self, rsp: usize) {
            self.stack.insert(rsp - 8, RETURN + 1);
        }

        fn rows(&self) -> HashMap<u32, (u64, u64)> {
            self.shard
                .entries
                .iter()
                .filter_map(|entry| entry.read().unwrap())
                .map(|(key, totals)| (key, (totals.ticks, totals.calls)))
                .collect()
        }
    }

    #[test]
    fn the_next_dispatch_at_the_same_depth_closes_the_previous_payload() {
        let mut worker = Worker::new();
        worker.dispatch(0x1234, 0x1_0000, 100);
        assert_eq!(worker.settle(0x8000, 200), Some((0x1234, 100)));
        assert!(worker.rows().is_empty());
        worker.dispatch(0x5678, 0x1_0000, 350);
        assert_eq!(worker.rows(), HashMap::from([(0x1234, (250, 1))]));
        worker.dispatch(0x1234, 0x1_0010, 400);
        assert_eq!(
            worker.rows(),
            HashMap::from([(0x1234, (250, 1)), (0x5678, (50, 1))])
        );
        let events: Vec<_> = worker
            .shard
            .ring
            .get()
            .unwrap()
            .iter()
            .filter_map(Event::read)
            .collect();
        assert_eq!(
            events,
            [
                (100, 350, 0, 0x1234u64 << 32),
                (350, 400, 0, 0x5678u64 << 32)
            ]
        );
    }

    #[test]
    fn nested_payloads_are_subtracted_from_the_outer_payload_once() {
        let mut worker = Worker::new();
        worker.dispatch(0x1000, 0x1_0000, 100);
        worker.dispatch(0x2000, 0x8000, 200);
        worker.dispatch(0x3000, 0x4000, 250);
        worker.dispatch(0x2000, 0x8000, 500);
        worker.settle(0x1_0000, 1_000);
        assert_eq!(
            worker.rows(),
            HashMap::from([(0x1000, (100, 1)), (0x2000, (550, 2)), (0x3000, (250, 1)),])
        );
        assert_eq!(worker.children.get(), 900);
        assert_eq!(worker.pending.depth, 0);
    }

    #[test]
    fn a_wait_inside_a_payload_is_not_part_of_its_own_time() {
        let mut worker = Worker::new();
        worker.dispatch(0x1000, 0x1_0000, 100);
        worker.children.set(worker.children.get() + 300);
        worker.settle(0x1_0000, 600);
        assert_eq!(worker.rows(), HashMap::from([(0x1000, (200, 1))]));
    }

    #[test]
    fn a_signal_after_the_payload_returned_names_that_payload() {
        let mut worker = Worker::new();
        worker.dispatch(DISPATCH | 0x1000, 0x1_0000, 100);
        worker.dispatch(0x2000, 0x8000, 200);
        worker.dispatch(0x3000, 0x8000, 300);
        assert_eq!(worker.settle(0x7000, 350), Some((0x3000, 50)));
        worker.call_after_return(0x8000);
        assert_eq!(worker.settle(0x7000, 420), Some((0x3000, 120)));
        assert_eq!(worker.settle(0x7000, 480), Some((0x3000, 120)));
        assert_eq!(worker.settle(0xf000, 500), Some((0x3000, 120)));
        assert_eq!(worker.rows()[&0x3000], (120, 1));
        worker.dispatch(0x4000, 0x6000, 600);
        assert_eq!(worker.settle(0x5000, 700), Some((0x4000, 100)));
    }

    #[test]
    fn a_job_that_keeps_running_after_its_nested_payload_owns_the_signal() {
        let mut worker = Worker::new();
        worker.dispatch(0x1000, 0x1_0000, 100);
        worker.dispatch(0x2000, 0x8000, 200);
        worker.stack.insert(0x8000 + CALLER_AT, CALLER + 1);
        assert_eq!(worker.settle(0x9000, 300), Some((0x1000, 200)));
        assert_eq!(worker.rows(), HashMap::from([(0x2000, (100, 1))]));
    }

    #[test]
    fn a_payload_with_no_known_end_is_reported_apart_from_measured_time() {
        let mut worker = Worker::new();
        worker.dispatch(0x1000, 0x8000, 100);
        worker.dispatch(0x2000, 0x4000, 200);
        worker.dispatch(0x3000, 0x4000, 260);
        worker.stack.insert(0x8000 + CALLER_AT, CALLER + 1);
        assert_eq!(worker.settle(0x9000, 9_000_000), None);
        assert_eq!(
            worker.rows(),
            HashMap::from([
                (0x2000, (60, 1)),
                (OPEN_ENDED | 0x3000, (8_999_740, 1)),
                (OPEN_ENDED | 0x1000, (8_999_840, 1)),
            ])
        );
        assert_eq!(worker.children.get(), 60);
    }

    #[test]
    fn dispatches_past_the_depth_limit_leave_the_outer_payloads_intact() {
        let mut worker = Worker::new();
        for depth in 0..PENDING_DEPTH + 3 {
            let now = 100 * depth as u64;
            let pushed = worker.dispatch(depth as u32 + 1, 0x1_0000 - 0x1000 * depth, now);
            assert_eq!(pushed, depth < PENDING_DEPTH);
        }
        assert_eq!(worker.pending.depth, PENDING_DEPTH);
        worker.settle(0x1_0000, 2_000);
        let mut expected: HashMap<_, _> = (1..PENDING_DEPTH as u32)
            .map(|key| (key, (100, 1)))
            .collect();
        expected.insert(PENDING_DEPTH as u32, (2_000 - 700, 1));
        assert_eq!(worker.rows(), expected);
        assert_eq!(worker.children.get(), 2_000);
    }

    #[test]
    fn payloads_rank_by_duration_and_not_by_address() {
        let ticks = |ticks| Totals {
            ticks,
            calls: 1,
            max: ticks,
        };
        let mut rows: Rows = (1..=60)
            .map(|rva| (rva, (ticks(u64::from(rva) * 10), ticks(0))))
            .collect();
        rows.insert(61, (ticks(0), ticks(0)));
        rows.insert(OPEN_ENDED | 60, (ticks(7), ticks(7)));
        rows.insert(OPEN_ENDED | 5, (ticks(1), ticks(1)));
        rows.insert(WAIT | 60, (ticks(9_999), ticks(0)));
        let (payloads, other) = rank_payloads(rows);
        let ranked: Vec<_> = payloads
            .iter()
            .map(|row| (row.rva, row.all.ticks))
            .collect();
        let expected: Vec<_> = (11..=60u32)
            .rev()
            .map(|rva| (rva, u64::from(rva) * 10))
            .collect();
        assert_eq!(ranked, expected);
        assert_eq!(payloads[0].open_ended.ticks, 7);
        assert_eq!(other.into_keys().collect::<Vec<_>>(), [WAIT | 60]);
    }

    fn finisher(job: u32, ticks: u64) -> Finisher {
        Finisher {
            job,
            site: 0x4e5_3aac,
            ticks,
        }
    }

    #[test]
    fn mailboxes_deliver_each_signal_to_one_wait_on_the_same_event() {
        let boxes: Vec<_> = (0..4).map(|_| Mailbox::new()).collect();
        assert_eq!(collect(&boxes, 0x10), None);
        assert_eq!(post(&boxes, 0x10, finisher(1, 10)), Posted::Fresh);
        assert_eq!(post(&boxes, 0x20, finisher(2, 20)), Posted::Fresh);
        assert_eq!(collect(&boxes, 0x30), None);
        assert_eq!(collect(&boxes, 0x10), Some(finisher(1, 10)));
        assert_eq!(collect(&boxes, 0x10), None);
        assert_eq!(post(&boxes, 0x20, finisher(3, 30)), Posted::Superseded);
        assert_eq!(collect(&boxes, 0x20), Some(finisher(3, 30)));
        assert_eq!(post(&boxes, 0x30, finisher(4, 40)), Posted::Fresh);
        assert_eq!(post(&boxes, 0x40, finisher(5, 50)), Posted::Fresh);
        assert_eq!(post(&boxes, 0x50, finisher(6, 60)), Posted::Full);
        assert_eq!(post(&boxes, 0, finisher(7, 70)), Posted::Full);
        assert_eq!(collect(&boxes, 0), None);
        assert_eq!(collect(&boxes, 0x40), Some(finisher(5, 50)));
    }

    #[test]
    fn last_finishers_are_grouped_per_join_and_reported_after_the_trace() {
        let joins: Vec<_> = (0..4).map(|_| Join::new()).collect();
        for ticks in [10, 30] {
            assert!(note_join(
                &joins,
                GRAPH_JOIN,
                0x67_4b2d,
                Some(finisher(0x7000, ticks)),
                100
            ));
        }
        assert!(note_join(&joins, GRAPH_JOIN, 0x67_4b2d, None, 400));
        assert!(note_join(
            &joins,
            DESCRIPTOR_JOIN,
            0x9000,
            Some(finisher(0x7000, 8)),
            50
        ));
        for ticks in [1, 2, 3] {
            assert!(note_join(
                &joins,
                GRAPH_JOIN,
                0x67_b779,
                Some(finisher(0x7000, ticks)),
                5
            ));
        }
        assert!(!note_join(
            &joins,
            GRAPH_JOIN,
            0x67_b779,
            Some(finisher(0x8000, 1)),
            5
        ));
        assert!(note_join(
            &joins,
            DESCRIPTOR_JOIN,
            0x9000,
            Some(finisher(0x7000, 4)),
            150
        ));
        let mut out = Vec::new();
        write_last_finishers(
            &last_finishers(&joins),
            JoinHealth::default(),
            0.5,
            &mut out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap().lines().collect::<Vec<_>>(),
            [
                "# LAST_FINISHERS_PER_JOIN",
                "# last_finishers_correlated=7 last_finishers_uncorrelated=1 signals=0 superseded=0 unposted=0 off_main_waits=0 rows_dropped=0 pending_unclosed=0 pending_overflowed=0",
                "# join_rva\tcaller_rva\tlast_job_rva\tcount\tshare_pct\tmean_payload_us\tmean_wait_us\tsignal_rva",
                "# 0x5098988\t0x67b779\t0x7000\t3\t100.00\t1.000\t2.500\t0x4e53aac",
                "# 0x5df640\t0x9000\t0x7000\t2\t100.00\t3.000\t50.000\t0x4e53aac",
                "# 0x5098988\t0x674b2d\t0x7000\t2\t66.67\t10.000\t50.000\t0x4e53aac",
                "# 0x5098988\t0x674b2d\tuncorrelated\t1\t33.33\t0.000\t200.000\tnone",
            ]
        );
    }

    #[test]
    fn the_final_completer_signal_and_both_joins_are_core_sites() {
        let sites = core_sites();
        let target = |rva: u32| {
            sites
                .iter()
                .find(|site| site.rva == rva as usize)
                .map(|site| site.target)
        };
        assert_eq!(
            target(0x4e5_3aac),
            Some(signal::<0x4e53aac> as *const () as usize)
        );
        assert_eq!(
            target(GRAPH_JOIN),
            Some(wait::<0x5098988> as *const () as usize)
        );
    }

    #[test]
    fn an_inactive_trace_never_touches_the_payload_stack() {
        std::thread::spawn(|| {
            assert!(!active());
            dispatched(Dispatched {
                target: 1,
                rsp: 1,
                returns_to: 1,
                context: 1,
                node: 1,
            });
            assert_eq!(SHARD.with(Cell::get), None);
            let event = 0x7777_0001;
            signaled(0x4e5_3aac, event, stack_pointer(), || ());
            park(0, || ());
            main_wait(GRAPH_JOIN, event, stack_pointer(), || ());
            PENDING.with_borrow(|pending| {
                assert_eq!(pending.depth, 0);
                assert!(pending.recent.is_none());
                assert!(pending.frames.iter().all(|frame| frame.rsp == 0));
            });
            assert!(mailbox(&MAILBOX, event, false).is_none());
        })
        .join()
        .unwrap();
    }

    extern "win64" fn probe(context: usize, rsp: usize, target: usize, returns_to: usize) {
        BASE.store(returns_to - WORKER_RETURN as usize, Relaxed);
        dispatched(Dispatched {
            target,
            rsp,
            returns_to,
            context,
            node: 0,
        });
    }

    type After = extern "win64" fn(usize, usize);

    #[unsafe(naked)]
    extern "win64" fn call_site(
        context: usize,
        target: extern "win64" fn(usize),
        after: After,
        event: usize,
    ) {
        core::arch::naked_asm!(
            "push rbx", "push rsi", "push rdi", "sub rsp, 0x160",
            "mov rbx, rdx", "mov rsi, r8", "mov rdi, r9",
            "call 2f",
            "mov rcx, rdi", "mov rdx, rsp", "call rsi",
            "add rsp, 0x160", "pop rdi", "pop rsi", "pop rbx", "ret",
            "2:",
            "push rcx", "sub rsp, 0x20",
            "lea rdx, [rsp+0x30]", "mov r8, rbx", "mov r9, [rsp+0x28]",
            "call {probe}",
            "add rsp, 0x20", "pop rcx", "jmp rbx",
            probe = sym probe
        )
    }

    fn spin(time: Duration) {
        let start = Instant::now();
        while start.elapsed() < time {
            std::hint::spin_loop();
        }
    }

    extern "win64" fn signal_after(event: usize, rsp: usize) {
        signaled(0x4e5_3aac, event, rsp, || ());
    }

    extern "win64" fn park_after(slot: usize, _: usize) {
        park(slot, || std::thread::sleep(Duration::from_millis(200)));
    }

    extern "win64" fn leaf_payload(_: usize) {
        spin(Duration::from_millis(4));
    }

    extern "win64" fn outer_payload(event: usize) {
        call_site(event, leaf_payload, signal_after, event);
        spin(Duration::from_millis(2));
    }

    #[test]
    fn tail_dispatched_payloads_are_timed_and_named_on_a_real_stack() {
        const CHILD: &str = "LARP_TEST_TUPDATE_CHILD";
        const NAME: &str =
            "tupdate_trace::tests::tail_dispatched_payloads_are_timed_and_named_on_a_real_stack";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{text}");
            assert!(text.contains("1 passed"), "{text}");
            return;
        }
        SIZE.store(UNWRAPPED as usize, Relaxed);
        RING.store(RING_MIN, Relaxed);
        MAIN_TID.store(unsafe { GetCurrentThreadId() }, Relaxed);
        ACTIVE.store(true, Release);

        let begin = tsc();
        let start = Instant::now();
        let job = [0u64; 2];
        let event = job.as_ptr() as usize;
        call_site(event, outer_payload, park_after, 0);
        main_wait(GRAPH_JOIN, event, stack_pointer(), || ());
        main_wait(GRAPH_JOIN, event, stack_pointer(), || ());
        let per_ms = tsc().saturating_sub(begin) as f64 / (start.elapsed().as_secs_f64() * 1e3);
        let leaf = payload_rva(leaf_payload as *const () as usize);
        let outer = payload_rva(outer_payload as *const () as usize);
        assert!(leaf != 0 && outer != 0 && leaf != outer);

        let shard = &tables()[SHARD.with(Cell::get).unwrap()];
        let ms = |key| {
            let (ticks, calls) = totals(shard, key);
            assert_eq!(calls, 1);
            ticks as f64 / per_ms
        };
        assert!((3.9..100.0).contains(&ms(leaf)), "leaf {}", ms(leaf));
        assert!((1.9..100.0).contains(&ms(outer)), "outer {}", ms(outer));
        assert!(ms(WAIT | 0x0221_c3bd) > 190.0);
        assert_eq!(shard.pending.load(Relaxed), 0);
        let rows = last_finishers(&JOINS);
        assert_eq!(correlation(&rows), (1, 1));
        let hit = rows.iter().find(|row| row.last.is_some()).unwrap();
        assert_eq!(hit.last, Some((0x4e5_3aac, leaf)));
        assert!(hit.payload_ticks as f64 / per_ms >= 3.9);
    }
}
