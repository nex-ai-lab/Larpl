//! Who touches the title memory of GPU-only buffers, by fault (`LARP_UMA_HARVEST=1`),
//! and whether its writes come inside a lock's write window (`LARP_WRITE_WINDOW_CHECK=1`).

use std::cell::Cell;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{
    AtomicU8, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
    fence,
};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
};

use crate::slot_census::{NOT_TITLE, title_offset};

const PAGE: usize = 4096;
const RANGES: usize = 4096;
const RING: usize = 4096;
const SEEN: usize = 8192;
const PROBES: usize = 64;
const RESERVED: usize = usize::MAX;
const NO_FUNCTION: u64 = u64::MAX;
const CONTROL_TAG: u32 = 0xC0DE_0001;
const UNCOMMITTED: u32 = 0;
const PERIOD: Duration = Duration::from_secs(15);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Mode {
    harvest: bool,
    window: bool,
}

impl Mode {
    fn from_switches(harvest: bool, window: bool) -> Option<Self> {
        (harvest || window).then_some(Self { harvest, window })
    }

    fn armed(self) -> u32 {
        if self.harvest { PAGE_NOACCESS } else { PAGE_READONLY }
    }
}

fn switch(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"))
}

static MODE: OnceLock<Option<Mode>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn harvesting_here(work: impl FnOnce()) {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_MODE.set(None);
        }
    }
    TEST_MODE.set(Mode::from_switches(true, true));
    let _restore = Restore;
    work();
}

fn mode() -> Option<Mode> {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return Some(mode);
    }
    *MODE.get_or_init(|| Mode::from_switches(switch("LARP_UMA_HARVEST"), switch("LARP_WRITE_WINDOW_CHECK")))
}

/// Whether `LARP_UMA_HARVEST` or `LARP_WRITE_WINDOW_CHECK` asked for the harvest (read once).
pub fn on() -> bool {
    mode().is_some()
}

struct Range {
    seq: AtomicU64,
    start: AtomicUsize,
    lo: AtomicUsize,
    hi: AtomicUsize,
    tag: AtomicU32,
    armed: AtomicU32,
    old: AtomicU32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RangeSnap {
    start: usize,
    lo: usize,
    hi: usize,
    tag: u32,
    armed: u32,
    old: u32,
}

impl RangeSnap {
    fn live(&self) -> bool {
        !matches!(self.start, 0 | RESERVED)
    }

    fn covers(&self, at: usize) -> bool {
        self.live() && self.lo <= at && at < self.hi
    }
}

impl Range {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Self = Self {
        seq: AtomicU64::new(0),
        start: AtomicUsize::new(0),
        lo: AtomicUsize::new(0),
        hi: AtomicUsize::new(0),
        tag: AtomicU32::new(0),
        armed: AtomicU32::new(0),
        old: AtomicU32::new(0),
    };

    fn write(&self, change: impl FnOnce(&Self)) {
        self.seq.fetch_add(1, Relaxed);
        fence(Release);
        change(self);
        self.seq.fetch_add(1, Release);
    }

    fn fill(&self, s: RangeSnap) {
        self.write(|r| {
            r.lo.store(s.lo, Relaxed);
            r.hi.store(s.hi, Relaxed);
            r.tag.store(s.tag, Relaxed);
            r.armed.store(s.armed, Relaxed);
            r.old.store(s.old, Relaxed);
            r.start.store(s.start, Relaxed);
        });
    }

    fn clear(&self) {
        self.write(|r| r.start.store(0, Relaxed));
    }

    fn snap(&self) -> RangeSnap {
        loop {
            let before = self.seq.load(Acquire);
            if before & 1 == 0 {
                let s = RangeSnap {
                    start: self.start.load(Relaxed),
                    lo: self.lo.load(Relaxed),
                    hi: self.hi.load(Relaxed),
                    tag: self.tag.load(Relaxed),
                    armed: self.armed.load(Relaxed),
                    old: self.old.load(Relaxed),
                };
                fence(Acquire);
                if self.seq.load(Relaxed) == before {
                    return s;
                }
            }
            std::hint::spin_loop();
        }
    }
}

struct Registry {
    ranges: [Range; RANGES],
    high: AtomicUsize,
}

static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

fn registry_held() -> MutexGuard<'static, ()> {
    REGISTRY_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

impl Registry {
    const fn new() -> Self {
        Self { ranges: [Range::EMPTY; RANGES], high: AtomicUsize::new(0) }
    }

    fn insert(&self, start: usize, lo: usize, hi: usize, tag: u32, armed: u32, old: u32) -> bool {
        for (i, r) in self.ranges.iter().enumerate() {
            if r.start.compare_exchange(0, RESERVED, AcqRel, Acquire).is_ok() {
                self.high.fetch_max(i + 1, AcqRel);
                r.fill(RangeSnap { start, lo, hi, tag, armed, old });
                return true;
            }
        }
        false
    }

    fn live(&self) -> impl Iterator<Item = &Range> {
        self.ranges[..self.high.load(Acquire)].iter().filter(|r| !matches!(r.start.load(Acquire), 0 | RESERVED))
    }

    fn find(&self, at: usize) -> Option<RangeSnap> {
        self.ranges[..self.high.load(Acquire)].iter().map(Range::snap).find(|s| s.covers(at))
    }

    fn starting(&self, start: usize) -> Option<&Range> {
        self.live().find(|r| r.start.load(Acquire) == start)
    }
}

struct Seen {
    rips: [AtomicU64; SEEN],
    tags: [AtomicU32; SEEN],
    state: [AtomicU8; SEEN],
    full: AtomicU64,
}

impl Seen {
    const fn new() -> Self {
        Self {
            rips: [const { AtomicU64::new(0) }; SEEN],
            tags: [const { AtomicU32::new(0) }; SEEN],
            state: [const { AtomicU8::new(0) }; SEEN],
            full: AtomicU64::new(0),
        }
    }

    fn first(&self, rip: u64, tag: u32) -> bool {
        let hash = (rip ^ u64::from(tag).rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        for probe in 0..PROBES {
            let i = (hash as usize + probe) % SEEN;
            loop {
                match self.state[i].load(Acquire) {
                    0 => {
                        if self.state[i].compare_exchange(0, 1, AcqRel, Acquire).is_ok() {
                            self.rips[i].store(rip, Relaxed);
                            self.tags[i].store(tag, Relaxed);
                            self.state[i].store(2, Release);
                            return true;
                        }
                    }
                    1 => std::hint::spin_loop(),
                    _ => break,
                }
            }
            if self.rips[i].load(Relaxed) == rip && self.tags[i].load(Relaxed) == tag {
                return false;
            }
        }
        self.full.fetch_add(1, Relaxed);
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fault {
    rip: u64,
    func: u64,
    offset: u64,
    tag: u32,
    write: bool,
    window: bool,
    first: bool,
}

impl Fault {
    fn packed(&self) -> u64 {
        u64::from(self.tag) | u64::from(self.write) << 32 | u64::from(self.window) << 33 | u64::from(self.first) << 34
    }

    fn unpacked(rip: u64, func: u64, offset: u64, packed: u64) -> Self {
        Self {
            rip,
            func,
            offset,
            tag: packed as u32,
            write: packed >> 32 & 1 != 0,
            window: packed >> 33 & 1 != 0,
            first: packed >> 34 & 1 != 0,
        }
    }

    fn json(&self) -> String {
        let func = if self.func == NO_FUNCTION { "null".to_string() } else { offset_json(self.func) };
        format!(
            "{{\"rip_rva\":{},\"func_rva\":{},\"is_write\":{},\"fault_offset\":{},\"alloc_tag\":\"{:#010x}\",\"bind\":\"{:#x}\",\"mem_flags\":\"{:#x}\",\"open_window\":{},\"first\":{},\"control\":{}}}",
            offset_json(self.rip),
            func,
            self.write,
            self.offset,
            self.tag,
            self.tag >> 16,
            self.tag & 0xffff,
            self.window,
            self.first,
            self.tag == CONTROL_TAG,
        )
    }
}

fn offset_json(offset: u64) -> String {
    if offset & NOT_TITLE == 0 {
        format!("\"{offset:#x}\"")
    } else {
        format!("\"outside:{:#x}\"", offset & (NOT_TITLE - 1))
    }
}

struct Slot {
    seq: AtomicU64,
    rip: AtomicU64,
    func: AtomicU64,
    offset: AtomicU64,
    packed: AtomicU64,
}

impl Slot {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Self = Self {
        seq: AtomicU64::new(0),
        rip: AtomicU64::new(0),
        func: AtomicU64::new(0),
        offset: AtomicU64::new(0),
        packed: AtomicU64::new(0),
    };
}

struct Ring {
    slots: [Slot; RING],
    head: AtomicU64,
    read: AtomicU64,
    dropped: AtomicU64,
}

impl Ring {
    const fn new() -> Self {
        Self { slots: [Slot::EMPTY; RING], head: AtomicU64::new(0), read: AtomicU64::new(0), dropped: AtomicU64::new(0) }
    }

    fn push(&self, f: Fault) {
        let n = self.head.fetch_add(1, AcqRel);
        let s = &self.slots[n as usize % RING];
        s.seq.store(0, Release);
        s.rip.store(f.rip, Relaxed);
        s.func.store(f.func, Relaxed);
        s.offset.store(f.offset, Relaxed);
        s.packed.store(f.packed(), Relaxed);
        s.seq.store(n + 1, Release);
    }

    fn drain(&self, out: &mut Vec<Fault>) {
        let head = self.head.load(Acquire);
        let mut n = self.read.load(Relaxed);
        if head - n > RING as u64 {
            self.dropped.fetch_add(head - n - RING as u64, Relaxed);
            n = head - RING as u64;
        }
        while n < head {
            let s = &self.slots[n as usize % RING];
            let seq = s.seq.load(Acquire);
            if seq < n + 1 {
                break;
            }
            let f = Fault::unpacked(s.rip.load(Relaxed), s.func.load(Relaxed), s.offset.load(Relaxed), s.packed.load(Relaxed));
            std::sync::atomic::fence(Acquire);
            if seq == n + 1 && s.seq.load(Relaxed) == n + 1 {
                out.push(f);
            } else {
                self.dropped.fetch_add(1, Relaxed);
            }
            n += 1;
        }
        self.read.store(n, Relaxed);
    }
}

static REGISTRY: Registry = Registry::new();
static SEEN_FAULTS: Seen = Seen::new();
static FAULTS: Ring = Ring::new();
static CONTROL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static STARTED: OnceLock<()> = OnceLock::new();
static FLUSHING: Mutex<()> = Mutex::new(());

thread_local! {
    static WINDOWS: Cell<u32> = const { Cell::new(0) };
}

pub(crate) fn window_opened() {
    WINDOWS.with(|w| w.set(w.get().saturating_add(1)));
}

#[cfg(test)]
pub(crate) fn windows_open_here() -> u32 {
    WINDOWS.with(Cell::get)
}

fn close_window() {
    WINDOWS.with(|w| w.set(w.get().saturating_sub(1)));
}

fn window_open() -> bool {
    WINDOWS.try_with(|w| w.get() > 0).unwrap_or(false)
}

/// Whether a lock's write window is open on this thread.
pub fn has_open_window() -> bool {
    window_open()
}

/// A write window over `[at, at + len)` closed on this thread (an unlock).
pub fn window_closed(at: usize, len: usize) {
    close_in(&REGISTRY, mode(), at, len);
}

fn close_in(reg: &Registry, mode: Option<Mode>, at: usize, len: usize) {
    let Some(mode) = mode else { return };
    close_window();
    if mode.window {
        rearm(reg, at, len);
    }
}

/// The title published `ranges` as final in one call (the pager write-back `0x50f75c0`): with the window check on every
/// tracked page of every range is armed again; no lock opened a window for them, so no window on this thread closes.
pub fn ranges_published(ranges: &[(usize, usize)]) {
    publish_in(&REGISTRY, mode(), ranges);
}

fn publish_in(reg: &Registry, mode: Option<Mode>, ranges: &[(usize, usize)]) {
    if mode.is_some_and(|m| m.window) {
        for &(at, len) in ranges {
            rearm(reg, at, len);
        }
    }
}

fn protect(at: usize, len: usize, protection: u32) -> Option<u32> {
    let mut old = 0;
    (unsafe { VirtualProtect(at as *const _, len, protection, &mut old) } != 0).then_some(old)
}

fn protection(at: usize) -> Option<u32> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0 && info.State == MEM_COMMIT).then_some(info.Protect)
}

fn full_pages(start: usize, len: usize) -> Option<(usize, usize)> {
    let lo = start.checked_add(PAGE - 1)? & !(PAGE - 1);
    let hi = start.checked_add(len)? & !(PAGE - 1);
    (lo < hi).then_some((lo, hi))
}

fn read_write(protection: u32) -> bool {
    protection & 0xff == PAGE_READWRITE
}

fn track_in(reg: &Registry, mode: Mode, start: usize, len: usize, tag: u32) -> bool {
    let Some((lo, hi)) = full_pages(start, len) else { return false };
    let _held = registry_held();
    let Some(old) = protection(lo).filter(|&p| read_write(p)) else { return false };
    let armed = mode.armed();
    if !reg.insert(start, lo, hi, tag, armed, old) {
        return false;
    }
    if protect(lo, hi - lo, armed).is_none() {
        if let Some(r) = reg.starting(start) {
            r.clear();
        }
        return false;
    }
    true
}

fn register_in(reg: &Registry, at: usize, len: usize, tag: u32) -> bool {
    let Some(end) = at.checked_add(len).filter(|_| len > 0) else { return false };
    let Some(hi) = end.checked_add(PAGE - 1).map(|e| e & !(PAGE - 1)) else { return false };
    let _held = registry_held();
    reg.insert(at, at & !(PAGE - 1), hi, tag, UNCOMMITTED, UNCOMMITTED)
}

fn untrack_in(reg: &Registry, start: usize) -> bool {
    let _held = registry_held();
    let Some(r) = reg.starting(start) else { return false };
    let (lo, hi) = (r.lo.load(Relaxed), r.hi.load(Relaxed));
    if r.armed.load(Relaxed) != UNCOMMITTED {
        protect(lo, hi - lo, r.old.load(Relaxed));
    }
    r.clear();
    true
}

fn rearm(reg: &Registry, at: usize, len: usize) {
    let _held = registry_held();
    let from = at & !(PAGE - 1);
    let to = at.saturating_add(len.max(1)).saturating_add(PAGE - 1) & !(PAGE - 1);
    for r in reg.live().filter(|r| r.armed.load(Relaxed) != UNCOMMITTED) {
        let lo = r.lo.load(Relaxed).max(from);
        let hi = r.hi.load(Relaxed).min(to);
        if lo < hi {
            protect(lo, hi - lo, r.armed.load(Relaxed));
        }
    }
}

/// Records every CPU touch of `[at, at + len)`, a reserve-only range with no pages behind it
/// The fault is noted and passed on.
pub fn register_range(at: usize, len: usize, tag: u32) -> bool {
    if !on() {
        return false;
    }
    start();
    register_in(&REGISTRY, at, len, tag)
}

/// Stops recording the range [`register_range`] took at `at`.
pub fn unregister_range(at: usize) -> bool {
    on() && untrack_in(&REGISTRY, at)
}

pub(crate) fn taken(at: usize, len: usize, tag: u32) {
    let Some(mode) = mode() else { return };
    start();
    track_in(&REGISTRY, mode, at, len, tag);
}

pub(crate) fn untaken(at: usize) {
    if on() {
        untrack_in(&REGISTRY, at);
    }
}

fn function_of(rip: u64) -> u64 {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    let mut base = 0u64;
    let entry = unsafe { RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut()) };
    if entry.is_null() {
        return NO_FUNCTION;
    }
    let begin = unsafe { (*entry).BeginAddress };
    title_offset((base + u64::from(begin)) as usize)
}

fn note(r: &RangeSnap, at: usize, rip: u64, write: bool) {
    let rip_rva = title_offset(rip as usize);
    let tag = r.tag;
    let window = window_open();
    if tag == CONTROL_TAG {
        CONTROL[usize::from(window)].fetch_add(1, AcqRel);
    }
    FAULTS.push(Fault {
        rip: rip_rva,
        func: function_of(rip),
        offset: at.wrapping_sub(r.start) as u64,
        tag,
        write,
        window,
        first: SEEN_FAULTS.first(rip_rva, tag),
    });
}

fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        const EXECUTE: usize = 8;
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] == EXECUTE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let Some(range) = REGISTRY.find(at) else { return EXCEPTION_CONTINUE_SEARCH };
        let page = at & !(PAGE - 1);
        let armed = range.armed;
        if armed == UNCOMMITTED {
            let rip = unsafe { (*(*info).ContextRecord).Rip };
            note(&range, at, rip, r.ExceptionInformation[0] != 0);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let old = range.old;
        let Some(was) = protect(page, PAGE, old) else { return EXCEPTION_CONTINUE_SEARCH };
        if was == old {
            return if read_write(old) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
        }
        if was != armed {
            protect(page, PAGE, was);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rip = unsafe { (*(*info).ContextRecord).Rip };
        note(&range, at, rip, r.ExceptionInformation[0] != 0);
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

fn control(mode: Mode) -> bool {
    install();
    let page = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
    if page == 0 {
        return false;
    }
    let held = WINDOWS.with(|w| w.replace(0));
    let before = [CONTROL[0].load(Acquire), CONTROL[1].load(Acquire)];
    let tracked = track_in(&REGISTRY, mode, page, PAGE, CONTROL_TAG);
    if tracked {
        unsafe { std::ptr::write_volatile((page + 8) as *mut u8, 1) };
        window_opened();
        rearm(&REGISTRY, page, PAGE);
        unsafe { std::ptr::write_volatile((page + 16) as *mut u8, 2) };
        close_window();
        untrack_in(&REGISTRY, page);
    }
    WINDOWS.with(|w| w.set(held));
    let after = [CONTROL[0].load(Acquire), CONTROL[1].load(Acquire)];
    unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    tracked && after[0] - before[0] == 1 && after[1] - before[1] == 1
}

fn out_path() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_UMA_HARVEST_OUT").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    std::env::var_os("LARP_DATA_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("uma_harvest.jsonl")
}

fn flush() {
    let _flushing = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let mut faults = Vec::new();
    FAULTS.drain(&mut faults);
    for f in faults.iter().filter(|f| f.first && f.tag != CONTROL_TAG) {
        tracing::info!(
            rip_rva = %offset_json(f.rip),
            write = f.write,
            alloc_tag = format_args!("{:#010x}", f.tag),
            open_window = f.window,
            "uma harvest: first touch of a GPU-only buffer from this site"
        );
    }
    if faults.is_empty() {
        return;
    }
    let text: String = faults.iter().map(|f| f.json() + "\n").collect();
    let path = out_path();
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut file| file.write_all(text.as_bytes()));
    if written.is_err() {
        tracing::warn!(path = %path.display(), "uma harvest: could not write");
    }
}

/// Installs the fault handler, runs its positive control and starts the flusher, when asked for.
pub fn start() {
    let Some(mode) = mode() else { return };
    STARTED.get_or_init(|| {
        let passed = control(mode);
        if passed {
            tracing::info!(harvest = mode.harvest, window_check = mode.window, "uma harvest: on, control passed");
        } else {
            tracing::warn!(harvest = mode.harvest, window_check = mode.window, "uma harvest: control FAILED");
        }
        let _ = std::thread::Builder::new().name("uma harvest".into()).spawn(|| loop {
            std::thread::sleep(PERIOD);
            flush();
        });
    });
}

/// Appends what is left to `uma_harvest.jsonl`, when the harvest ran.
pub fn finish() {
    if STARTED.get().is_some() {
        flush();
        tracing::info!(
            faults = FAULTS.head.load(Relaxed),
            dropped = FAULTS.dropped.load(Relaxed),
            seen_full = SEEN_FAULTS.full.load(Relaxed),
            tracked = REGISTRY.live().count(),
            "uma harvest: written"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fault_finds_its_range_only_on_the_full_pages_it_covers() {
        static REG: Registry = Registry::new();
        assert_eq!(full_pages(0x1_0010, 0x3000), Some((0x1_1000, 0x1_3000)));
        assert_eq!(full_pages(0x1_0010, 0x1000), None);
        assert!(REG.insert(0x1_0010, 0x1_1000, 0x1_3000, 7, PAGE_READONLY, PAGE_READWRITE));
        assert!(REG.insert(0x8_0000, 0x8_0000, 0x8_1000, 9, PAGE_NOACCESS, PAGE_READWRITE));
        assert!(REG.find(0x1_0fff).is_none());
        assert_eq!(REG.find(0x1_1000).map(|r| r.tag), Some(7));
        assert_eq!(REG.find(0x1_2fff).map(|r| r.tag), Some(7));
        assert!(REG.find(0x1_3000).is_none());
        assert!(read_write(PAGE_READWRITE | 0x400));
        assert!(!read_write(PAGE_READONLY));
        assert!(!read_write(PAGE_NOACCESS));
        assert_eq!(REG.find(0x8_0abc).map(|r| r.tag), Some(9));
        REG.starting(0x1_0010).unwrap().clear();
        assert!(REG.find(0x1_1000).is_none());
        assert!(REG.insert(0x2_0000, 0x2_0000, 0x2_2000, 11, PAGE_READONLY, PAGE_READWRITE));
        assert_eq!(REG.find(0x2_1000).map(|r| r.tag), Some(11));
        assert_eq!(REG.live().count(), 2);
    }

    #[test]
    fn each_site_and_allocation_kind_is_first_only_once() {
        static SEEN_HERE: Seen = Seen::new();
        assert!(SEEN_HERE.first(0x4e_8abe, 0x80_0001));
        assert!(!SEEN_HERE.first(0x4e_8abe, 0x80_0001));
        assert!(SEEN_HERE.first(0x4e_8abe, 0x80_0002));
        assert!(SEEN_HERE.first(NOT_TITLE | 0x1234, 0x80_0001));
        assert!(!SEEN_HERE.first(NOT_TITLE | 0x1234, 0x80_0001));
        assert_eq!(SEEN_HERE.full.load(Relaxed), 0);
    }

    #[test]
    fn windows_nest_per_thread_and_extra_closes_do_not_underflow() {
        assert!(!window_open());
        window_opened();
        window_opened();
        close_window();
        assert!(window_open());
        assert!(!std::thread::spawn(window_open).join().unwrap());
        close_window();
        assert!(!window_open());
        close_window();
        window_opened();
        assert!(window_open());
        close_window();
        assert!(!window_open());
    }

    #[test]
    fn the_ring_hands_back_faults_in_order_and_counts_what_it_lost() {
        static R: Ring = Ring::new();
        let fault = |i: u64| Fault { rip: i, func: NO_FUNCTION, offset: i * 8, tag: 3, write: i % 2 == 0, window: false, first: i == 0 };
        for i in 0..3 {
            R.push(fault(i));
        }
        let mut out = Vec::new();
        R.drain(&mut out);
        assert_eq!(out, (0..3).map(fault).collect::<Vec<_>>());
        for i in 0..RING as u64 + 5 {
            R.push(fault(i));
        }
        out.clear();
        R.drain(&mut out);
        assert_eq!(out.len(), RING);
        assert_eq!(out[0], fault(5));
        assert_eq!(R.dropped.load(Relaxed), 5);
        assert!(out[0].json().contains("\"fault_offset\":40"));
        assert!(out[0].json().contains("\"func_rva\":null"));
    }

    fn committed_page() -> usize {
        let page = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(page, 0);
        page
    }

    fn protections(pages: [usize; 3]) -> [Option<u32>; 3] {
        pages.map(|p| protection(p).map(|v| v & 0xff))
    }

    #[test]
    fn a_pager_publish_arms_every_range_again_only_when_the_check_is_on_and_leaves_lock_windows_open() {
        static REG: Registry = Registry::new();
        let window = Mode { harvest: false, window: true };
        let pages = [committed_page(), committed_page(), committed_page()];
        for &p in &pages[..2] {
            assert!(track_in(&REG, window, p, PAGE, 0x50F7_0001));
        }
        let promote = || {
            for &p in &pages[..2] {
                assert!(protect(p, PAGE, PAGE_READWRITE).is_some());
            }
        };
        let published = [(pages[0], PAGE), (pages[1] + 100, 8), (pages[2], PAGE)];
        let held = WINDOWS.with(|w| w.replace(0));

        promote();
        window_opened();
        window_opened();
        publish_in(&REG, None, &published);
        assert_eq!(protections(pages), [Some(PAGE_READWRITE); 3]);
        assert_eq!(WINDOWS.with(Cell::get), 2);

        publish_in(&REG, Some(window), &published);
        assert_eq!(protections(pages), [Some(PAGE_READONLY), Some(PAGE_READONLY), Some(PAGE_READWRITE)]);
        assert_eq!(WINDOWS.with(Cell::get), 2);

        promote();
        publish_in(&REG, Some(Mode { harvest: true, window: false }), &published);
        assert_eq!(protections(pages), [Some(PAGE_READWRITE); 3]);
        assert_eq!(WINDOWS.with(Cell::get), 2);

        WINDOWS.with(|w| w.set(held));
        for p in pages {
            untrack_in(&REG, p);
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_touch_of_a_reserve_only_range_is_noted_and_passed_on_and_an_unregistered_one_is_not() {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
            RemoveVectoredExceptionHandler,
        };
        const TAG: u32 = 0x0EED_0001;
        static TARGET: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn commit_last(info: *mut EXCEPTION_POINTERS) -> i32 {
            let r = unsafe { &*(*info).ExceptionRecord };
            let base = TARGET.load(Acquire);
            let at = if r.NumberParameters >= 2 { r.ExceptionInformation[1] } else { 0 };
            if base == 0 || at < base || at >= base + 2 * PAGE {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let page = at & !(PAGE - 1);
            if unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                EXCEPTION_CONTINUE_SEARCH
            } else {
                EXCEPTION_CONTINUE_EXECUTION
            }
        }
        let noted = || {
            FAULTS
                .slots
                .iter()
                .filter(|s| s.seq.load(Acquire) != 0 && s.packed.load(Relaxed) as u32 == TAG)
                .map(|s| Fault::unpacked(s.rip.load(Relaxed), s.func.load(Relaxed), s.offset.load(Relaxed), s.packed.load(Relaxed)))
                .collect::<Vec<_>>()
        };
        install();
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        TARGET.store(base, Release);
        let last = unsafe { AddVectoredExceptionHandler(0, Some(commit_last)) };
        assert!(!last.is_null());
        assert!(register_in(&REGISTRY, base + PAGE, PAGE, TAG));
        assert!(!register_in(&REGISTRY, base, 0, TAG));
        rearm(&REGISTRY, base, 2 * PAGE);
        assert!(noted().is_empty());

        unsafe { std::ptr::write_volatile((base + 24) as *mut u8, 1) };
        assert!(noted().is_empty(), "a page nobody registered is not the harvest's");
        unsafe { std::ptr::write_volatile((base + PAGE + 24) as *mut u8, 2) };
        let rows = noted();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert!(rows[0].write && rows[0].offset == 24 && rows[0].func != NO_FUNCTION, "{rows:?}");
        assert_eq!(unsafe { [std::ptr::read_volatile((base + 24) as *const u8), std::ptr::read_volatile((base + PAGE + 24) as *const u8)] }, [1, 2]);

        assert!(untrack_in(&REGISTRY, base + PAGE));
        assert!(REGISTRY.find(base + PAGE + 24).is_none());
        TARGET.store(0, Release);
        unsafe {
            RemoveVectoredExceptionHandler(last);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn an_unannounced_write_is_caught_and_an_announced_one_is_not_mistaken_for_it() {
        assert!(control(Mode { harvest: false, window: true }));
        assert!(control(Mode { harvest: true, window: false }));
        let mut out = Vec::new();
        FAULTS.drain(&mut out);
        let control_rows: Vec<_> = out.iter().filter(|f| f.tag == CONTROL_TAG).collect();
        assert_eq!(control_rows.len(), 4);
        assert!(control_rows.iter().all(|f| f.write && f.func != NO_FUNCTION), "{control_rows:?}");
        assert_eq!(control_rows.iter().map(|f| (f.offset, f.window)).collect::<Vec<_>>(), [(8, false), (16, true), (8, false), (16, true)]);
    }

    #[test]
    fn a_write_back_inside_a_lock_window_keeps_the_window_open_until_the_unlock() {
        const TAG: u32 = 0x4E4B_0001;
        let window = Mode { harvest: false, window: true };
        let noted = || {
            let mut rows: Vec<_> = FAULTS
                .slots
                .iter()
                .filter(|s| s.seq.load(Acquire) != 0 && s.packed.load(Relaxed) as u32 == TAG)
                .map(|s| Fault::unpacked(s.rip.load(Relaxed), s.func.load(Relaxed), s.offset.load(Relaxed), s.packed.load(Relaxed)))
                .map(|f| (f.offset, f.window))
                .collect();
            rows.sort_unstable();
            rows
        };
        install();
        let page = committed_page();
        let held = WINDOWS.with(|w| w.replace(0));
        assert!(track_in(&REGISTRY, window, page, PAGE, TAG));

        window_opened();
        unsafe { std::ptr::write_volatile((page + 8) as *mut u8, 1) };
        publish_in(&REGISTRY, Some(window), &[(page + 0x40, 0x80)]);
        assert!(has_open_window());
        assert_eq!(protection(page).map(|p| p & 0xff), Some(PAGE_READONLY));
        unsafe { std::ptr::write_volatile((page + 16) as *mut u8, 2) };
        assert!(has_open_window());
        close_in(&REGISTRY, Some(window), page, PAGE);
        assert!(!has_open_window());
        unsafe { std::ptr::write_volatile((page + 24) as *mut u8, 3) };

        assert_eq!(noted(), [(8, true), (16, true), (24, false)]);
        assert!(untrack_in(&REGISTRY, page));
        WINDOWS.with(|w| w.set(held));
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_lookup_waits_out_a_range_being_rewritten_and_never_hands_it_back_half_done() {
        static REG: Registry = Registry::new();
        const OLD: usize = 0x10_0000;
        const NEW: usize = 0x20_0000;
        assert!(REG.insert(OLD, OLD, OLD + PAGE, 1, UNCOMMITTED, UNCOMMITTED));
        let r = REG.starting(OLD).unwrap();
        r.seq.fetch_add(1, Relaxed);
        fence(Release);
        r.tag.store(2, Relaxed);
        let asking = std::sync::atomic::AtomicBool::new(false);
        let seen = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                asking.store(true, Release);
                REG.find(OLD + 8)
            });
            while !asking.load(Acquire) {
                std::hint::spin_loop();
            }
            std::thread::sleep(Duration::from_millis(50));
            r.lo.store(NEW, Relaxed);
            r.hi.store(NEW + PAGE, Relaxed);
            r.start.store(NEW, Relaxed);
            r.seq.fetch_add(1, Release);
            reader.join().unwrap()
        });
        assert_eq!(seen, None);
        assert_eq!(REG.find(NEW + 8), Some(RangeSnap { start: NEW, lo: NEW, hi: NEW + PAGE, tag: 2, armed: UNCOMMITTED, old: UNCOMMITTED }));
    }

    #[test]
    fn a_snapshot_of_a_range_rewritten_over_and_over_is_always_one_whole_version() {
        const WRITES: usize = 500_000;
        let range = Range::EMPTY;
        let versions = [
            RangeSnap { start: 0x10_0010, lo: 0x10_1000, hi: 0x10_3000, tag: 0xA, armed: PAGE_READONLY, old: PAGE_READWRITE },
            RangeSnap { start: 0x70_0000, lo: 0x70_0000, hi: 0x70_8000, tag: 0xB, armed: UNCOMMITTED, old: UNCOMMITTED },
        ];
        range.fill(versions[0]);
        let done = std::sync::atomic::AtomicBool::new(false);
        let torn = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while !done.load(Acquire) {
                        if !versions.contains(&range.snap()) {
                            torn.fetch_add(1, Relaxed);
                        }
                    }
                });
            }
            for n in 0..WRITES {
                range.fill(versions[n % 2]);
            }
            done.store(true, Release);
        });
        assert_eq!(torn.load(Relaxed), 0);
        assert_eq!(range.seq.load(Relaxed), 2 * (WRITES as u64 + 1));
    }

    #[test]
    fn concurrent_tracking_rearming_and_lookups_never_tear_a_range_or_leave_an_untracked_page_armed() {
        static REG: Registry = Registry::new();
        const OWNERS: usize = 3;
        const PAGES: usize = 4;
        const ROUNDS: usize = 600;
        const FLIPPERS: usize = 2;
        const FLIPS: usize = 200_000;
        let window = Mode { harvest: false, window: true };
        let span = OWNERS * PAGES * PAGE;
        let lookups = OWNERS * PAGES + 2 * FLIPPERS;
        let base = unsafe { VirtualAlloc(std::ptr::null(), span, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let tracked_tag = |start: usize| ((start >> 12) as u32) << 1;
        let registered_tag = |start: usize| tracked_tag(start) | 1;
        let whole = |s: &RangeSnap| {
            let shaped = s.start % PAGE == 0 && (base..base + lookups * PAGE).contains(&s.start) && s.lo == s.start && s.hi == s.start + PAGE;
            let tracked = s.armed == PAGE_READONLY && s.tag == tracked_tag(s.start) && read_write(s.old);
            let registered = s.armed == UNCOMMITTED && s.tag == registered_tag(s.start) && s.old == UNCOMMITTED;
            shaped && (tracked || registered)
        };
        let done = std::sync::atomic::AtomicBool::new(false);
        let torn = AtomicUsize::new(0);
        let looked = AtomicUsize::new(0);
        let downgraded = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    while !done.load(Acquire) {
                        rearm(&REG, base, span);
                    }
                });
            }
            for reader in 0..6 {
                let (done, torn, looked, whole) = (&done, &torn, &looked, &whole);
                scope.spawn(move || {
                    let mut i = reader;
                    while !done.load(Acquire) {
                        let at = base + (i % lookups) * PAGE + (i * 40) % PAGE;
                        if let Some(s) = REG.find(at) {
                            looked.fetch_add(1, Relaxed);
                            if !whole(&s) || !(s.lo..s.hi).contains(&at) {
                                torn.fetch_add(1, Relaxed);
                            }
                        }
                        i += 1;
                    }
                });
            }
            let flippers = (0..FLIPPERS).map(|flipper| {
                scope.spawn(move || {
                    let pages = [0, 1].map(|k| base + span + (2 * flipper + k) * PAGE);
                    for n in 0..FLIPS {
                        let p = pages[n % 2];
                        assert!(register_in(&REG, p, PAGE, registered_tag(p)));
                        assert!(untrack_in(&REG, p));
                    }
                })
            });
            let owners: Vec<_> = (0..OWNERS)
                .map(|owner| {
                    let downgraded = &downgraded;
                    scope.spawn(move || {
                        let pages: Vec<usize> = (0..PAGES).map(|k| base + (owner * PAGES + k) * PAGE).collect();
                        for _ in 0..ROUNDS {
                            for &p in &pages {
                                if !track_in(&REG, window, p, PAGE, tracked_tag(p)) {
                                    downgraded.fetch_add(1, Relaxed);
                                    protect(p, PAGE, PAGE_READWRITE);
                                    continue;
                                }
                                assert!(untrack_in(&REG, p));
                                if !protection(p).is_some_and(read_write) {
                                    downgraded.fetch_add(1, Relaxed);
                                }
                                assert!(register_in(&REG, p, PAGE, registered_tag(p)));
                                assert!(untrack_in(&REG, p));
                            }
                        }
                    })
                })
                .chain(flippers)
                .collect();
            let joined: Vec<_> = owners.into_iter().map(|o| o.join()).collect();
            done.store(true, Release);
            for j in joined {
                if let Err(panic) = j {
                    std::panic::resume_unwind(panic);
                }
            }
        });
        let stale: Vec<_> = (0..OWNERS * PAGES).map(|k| base + k * PAGE).filter(|&p| !protection(p).is_some_and(read_write)).collect();
        assert_eq!(REG.live().count(), 0);
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        assert!(looked.load(Relaxed) > 0);
        assert_eq!((torn.load(Relaxed), downgraded.load(Relaxed), stale.len()), (0, 0, 0), "looked {}", looked.load(Relaxed));
    }
}
