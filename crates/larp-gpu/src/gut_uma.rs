//! Live unified-memory gutting (`LARP_GUT_UMA`: off by default, `1`/`on`, `strict`, or `filemap`): the title's GPU-only
//! Heap 0/2 resource memory is served by [`crate::reverse_va`] in video memory at `CPU_VA == GPU_VA` above 4 GiB, and the
//! pinned buffer is that range's only copy. CPU-visible memory stays with the title's heaps; only `filemap` also maps
//! CPU-read memory, and CPU-write-only memory is never mapped.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}, fence};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};

use crate::reverse_va::{self, Allocation, Backing, CpuAccessClass, Request, ReverseVa};
use crate::slot_census::{NOT_TITLE, title_offset};

/// The smallest allocation served; smaller ones stay with the title's heaps.
pub const MIN_ROUTED: u64 = 64 << 10;
const PERIOD: Duration = Duration::from_secs(15);
const TICK: Duration = Duration::from_millis(4);
const SEEN: usize = 1024;
const PROBES: usize = 32;
const RING: usize = 256;
const SPANS: usize = 8192;
const CLAIMED: u64 = 1;
const MIB: u64 = 1 << 20;

/// What `LARP_GUT_UMA` asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    On,
    Strict,
    Filemap,
}

impl Mode {
    fn code(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::On => 1,
            Self::Strict => 2,
            Self::Filemap => 3,
        }
    }

    fn of_code(code: u8) -> Self {
        match code {
            1 => Self::On,
            2 => Self::Strict,
            3 => Self::Filemap,
            _ => Self::Off,
        }
    }
}

/// The mode a `LARP_GUT_UMA` value names; anything unrecognised is off.
pub fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1" | "on" | "true" | "yes") => Mode::On,
        Some("strict") => Mode::Strict,
        Some("filemap") => Mode::Filemap,
        _ => Mode::Off,
    }
}

static MODE: OnceLock<Mode> = OnceLock::new();

/// The mode `LARP_GUT_UMA` asked for, read once.
pub fn mode() -> Mode {
    *MODE.get_or_init(|| parse(std::env::var("LARP_GUT_UMA").ok().as_deref()))
}

/// Whether `LARP_GUT_UMA` asked for gutting in either mode.
pub fn on() -> bool {
    mode() != Mode::Off
}

/// Why an allocation stays with the title's heaps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Declined {
    Off,
    Small,
    Aligned,
    CpuVisible,
}

/// The pinning request for a title allocation, or why it stays with the title's heaps: GPU-only memory, and CPU-read
/// memory under `filemap`, keeps `K = 0` above 4 GiB and below 2^40, so the title's addresses are the GPU's.
pub fn route(mode: Mode, cpu_access: u8, size: u64, align: u64) -> Result<Request, Declined> {
    if mode == Mode::Off {
        return Err(Declined::Off);
    }
    if size < MIN_ROUTED {
        return Err(Declined::Small);
    }
    if align > reverse_va::ALIGN {
        return Err(Declined::Aligned);
    }
    let class = CpuAccessClass::of(cpu_access);
    match (mode, class) {
        (_, CpuAccessClass::GpuOnly) | (Mode::Filemap, CpuAccessClass::CpuRead) => {}
        _ => return Err(Declined::CpuVisible),
    }
    Ok(Request { require_k0: true, limit_40_bit: true, above_4gib: true, ..Request::new(class, size) })
}

/// The counters behind the summary line.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Counters {
    pub default_bytes: u64,
    pub filemap_bytes: u64,
    pub gpu_upload_bytes: u64,
    pub upload_bytes: u64,
    pub legacy_fallback_bytes: u64,
    pub cpu_visible_kept_bytes: u64,
    pub shadow_bypassed_bytes: u64,
    pub shadow_refresh_skipped: u64,
    pub write_watch_skipped: u64,
    pub mirror_skipped: u64,
    pub veh_promotions: u64,
    pub promoted_bytes: u64,
    pub promoted_copies: u64,
    pub taken_skips: u64,
    pub taken_skipped_bytes: u64,
    pub strict_faults: u64,
    pub live: u64,
    pub retiring: u64,
}

const DEFAULT_BYTES: usize = 0;
const FILEMAP_BYTES: usize = 1;
const GPU_UPLOAD_BYTES: usize = 2;
const UPLOAD_BYTES: usize = 3;
const LEGACY_BYTES: usize = 4;
const SHADOW_BYPASSED: usize = 5;
const REFRESH_SKIPPED: usize = 6;
const WATCH_SKIPPED: usize = 7;
const MIRROR_SKIPPED: usize = 8;
const PROMOTIONS: usize = 9;
const STRICT_FAULTS: usize = 10;
const CPU_VISIBLE_KEPT: usize = 11;
const PROMOTED_BYTES: usize = 12;
const PROMOTED_COPIES: usize = 13;
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn add(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// Everything counted since the process started.
pub fn counters() -> Counters {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    Counters {
        default_bytes: c(DEFAULT_BYTES),
        filemap_bytes: c(FILEMAP_BYTES),
        gpu_upload_bytes: c(GPU_UPLOAD_BYTES),
        upload_bytes: c(UPLOAD_BYTES),
        legacy_fallback_bytes: c(LEGACY_BYTES),
        cpu_visible_kept_bytes: c(CPU_VISIBLE_KEPT),
        shadow_bypassed_bytes: c(SHADOW_BYPASSED),
        shadow_refresh_skipped: c(REFRESH_SKIPPED),
        write_watch_skipped: c(WATCH_SKIPPED),
        mirror_skipped: c(MIRROR_SKIPPED),
        veh_promotions: c(PROMOTIONS),
        promoted_bytes: c(PROMOTED_BYTES),
        promoted_copies: c(PROMOTED_COPIES),
        taken_skips: reverse_va::taken_skipped().0,
        taken_skipped_bytes: reverse_va::taken_skipped().1,
        strict_faults: c(STRICT_FAULTS),
        live: ranges().len() as u64,
        retiring: RETIRING.len() as u64,
    }
}

/// The `gut_uma:` status line logged every 15 seconds and at shutdown.
pub fn summary_line(c: &Counters) -> String {
    let mib = |b: u64| b as f64 / MIB as f64;
    format!(
        "gut_uma: default_mib={:.1} filemap_mib={:.1} gpu_upload_mib={:.1} legacy_fallback_mib={:.1} cpu_visible_kept_mib={:.1} \
         shadow_bypassed_mib={:.1} write_watch_skipped={} veh_promotions={} promoted_mib={:.1} promoted_copies={} taken_skips={} taken_skipped_mib={:.1} upload_mib={:.1} shadow_refresh_skipped={} mirror_skipped={} strict_faults={} \
         live={} retiring={}",
        mib(c.default_bytes),
        mib(c.filemap_bytes),
        mib(c.gpu_upload_bytes),
        mib(c.legacy_fallback_bytes),
        mib(c.cpu_visible_kept_bytes),
        mib(c.shadow_bypassed_bytes),
        c.write_watch_skipped,
        c.veh_promotions,
        mib(c.promoted_bytes),
        c.promoted_copies,
        c.taken_skips,
        mib(c.taken_skipped_bytes),
        mib(c.upload_bytes),
        c.shadow_refresh_skipped,
        c.mirror_skipped,
        c.strict_faults,
        c.live,
        c.retiring,
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Gate {
    slot: usize,
    generation: u64,
}

struct Span {
    seq: AtomicU64,
    lo: AtomicU64,
    hi: AtomicU64,
    gate: AtomicU64,
}

impl Span {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Self = Self { seq: AtomicU64::new(0), lo: AtomicU64::new(0), hi: AtomicU64::new(0), gate: AtomicU64::new(0) };

    fn write(&self, change: impl FnOnce(&Self)) {
        self.seq.fetch_add(1, Relaxed);
        fence(Release);
        change(self);
        self.seq.fetch_add(1, Release);
    }

    fn snap(&self) -> Option<(u64, u64, u64)> {
        let before = self.seq.load(Acquire);
        if before & 1 != 0 {
            return None;
        }
        let seen = (self.lo.load(Relaxed), self.hi.load(Relaxed), self.gate.load(Relaxed));
        fence(Acquire);
        (self.seq.load(Relaxed) == before).then_some(seen)
    }
}

struct Spans {
    spans: [Span; SPANS],
    high: AtomicUsize,
    generations: AtomicU64,
}

impl Spans {
    const fn new() -> Self {
        Self { spans: [Span::EMPTY; SPANS], high: AtomicUsize::new(0), generations: AtomicU64::new(0) }
    }

    fn note(&self, lo: u64, hi: u64) -> Option<Gate> {
        let slot = self.spans.iter().position(|s| s.lo.compare_exchange(0, CLAIMED, AcqRel, Acquire).is_ok())?;
        let generation = self.generations.fetch_add(1, Relaxed) + 1;
        self.high.fetch_max(slot + 1, AcqRel);
        self.spans[slot].write(|s| {
            s.hi.store(hi, Relaxed);
            s.gate.store(generation << 1, Relaxed);
            s.lo.store(lo, Relaxed);
        });
        Some(Gate { slot, generation })
    }

    fn forget(&self, gate: Gate) {
        let span = &self.spans[gate.slot];
        span.write(|s| {
            s.hi.store(0, Relaxed);
            s.gate.store(0, Relaxed);
        });
        span.lo.store(0, Release);
    }

    fn find(&self, address: u64) -> Option<(u64, u64, Gate)> {
        self.spans[..self.high.load(Acquire)].iter().enumerate().find_map(|(slot, s)| {
            let (lo, hi, gate) = s.snap()?;
            (lo <= address && address < hi).then_some((lo, hi, Gate { slot, generation: gate >> 1 }))
        })
    }

    fn demoted(&self, gate: Gate) -> bool {
        self.spans[gate.slot].gate.load(Acquire) == gate.generation << 1 | 1
    }

    fn demote(&self, gate: Gate) -> bool {
        let live = gate.generation << 1;
        self.spans[gate.slot].gate.compare_exchange(live, live | 1, AcqRel, Acquire).is_ok()
    }
}

static SPAN_TABLE: Spans = Spans::new();
static STALE: AtomicBool = AtomicBool::new(false);

struct Pinned(Allocation);

unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

/// A teardown step of a released range, in the order taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    UnregisterVeh,
    ReleasePin,
}

#[cfg(test)]
thread_local! {
    static STEPS: std::cell::RefCell<Vec<Step>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn step(s: Step) {
    STEPS.with(|v| v.borrow_mut().push(s));
}

#[cfg(not(test))]
fn step(_: Step) {}

type Pin = Box<dyn std::any::Any + Send + Sync>;

struct Held {
    gate: Option<Gate>,
    pin: Option<Pin>,
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(gate) = self.gate {
            SPAN_TABLE.forget(gate);
            step(Step::UnregisterVeh);
        }
        if self.pin.take().is_some() {
            step(Step::ReleasePin);
        }
    }
}

struct Entry {
    at: u64,
    size: u64,
    gate: Option<Gate>,
    settled: AtomicBool,
    copy: Mutex<Option<Arc<crate::shadow::Shadow>>>,
    promoted: Mutex<Option<Arc<crate::shadow::Shadow>>>,
    held: Arc<Held>,
}

impl Entry {
    fn pinned(&self) -> Option<&Allocation> {
        self.held.pin.as_deref()?.downcast_ref::<Pinned>().map(|p| &p.0)
    }

    fn resource(&self) -> Option<ID3D12Resource> {
        self.pinned()?.resource().cloned()
    }

    fn covers(&self, at: u64, end: u64) -> bool {
        self.at <= at && end <= self.at + self.size
    }

    fn live(&self) -> bool {
        !self.gate.is_some_and(|g| SPAN_TABLE.demoted(g))
    }
}

static RANGES: RwLock<BTreeMap<u64, Arc<Entry>>> = RwLock::new(BTreeMap::new());
static ANY: AtomicBool = AtomicBool::new(false);

fn ranges() -> std::sync::RwLockReadGuard<'static, BTreeMap<u64, Arc<Entry>>> {
    RANGES.read().unwrap_or_else(|e| e.into_inner())
}

fn ranges_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<u64, Arc<Entry>>> {
    RANGES.write().unwrap_or_else(|e| e.into_inner())
}

fn holding(at: u64, end: u64) -> Option<Arc<Entry>> {
    ranges().range(..=at).next_back().map(|(_, e)| e).filter(|e| e.covers(at, end)).cloned()
}

fn insert(entry: Entry) {
    let mut map = ranges_mut();
    map.insert(entry.at, Arc::new(entry));
    ANY.store(true, Release);
}

fn remove(at: u64) -> Option<Arc<Entry>> {
    let mut map = ranges_mut();
    let entry = map.remove(&at);
    ANY.store(!map.is_empty(), Release);
    entry
}

/// Whether any range is served now; a single atomic load for the hot paths.
pub fn any() -> bool {
    ANY.load(Acquire)
}

/// Whether `[at, at + len)` lies wholly inside a served range that has not gone back to the legacy mirror.
pub fn owns(at: usize, len: usize) -> bool {
    if !any() {
        return false;
    }
    let Some(end) = (at as u64).checked_add(len.max(1) as u64) else { return false };
    holding(at as u64, end).is_some_and(|e| e.live())
}

/// Whether `[at, at + len)` lies wholly inside a served GPU-only range: no CPU pages back it, so only the card can copy
/// to or from it.
pub fn card_only(at: usize, len: usize) -> bool {
    if !any() {
        return false;
    }
    let Some(end) = (at as u64).checked_add(len.max(1) as u64) else { return false };
    holding(at as u64, end).is_some_and(|e| e.gate.is_some() && e.live())
}

/// In place of `xmem_cache_writeback_range(address, len)` over a served range, or over any range that meets a served
/// GPU-only one: 0 with nothing written back, since the pinned buffer is the range's only copy and a GPU-only range has
/// no CPU lines; none elsewhere.
pub fn written_back(address: usize, len: usize) -> Option<u64> {
    let end = (address as u64).saturating_add(len.max(1) as u64);
    if !owns(address, len) && !meets_card(address as u64, end) {
        return None;
    }
    mirror_skipped();
    Some(0)
}

pub(crate) fn overlaps_range(at: u64, end: u64) -> bool {
    any() && ranges().range(..end).next_back().is_some_and(|(_, e)| e.at + e.size > at)
}

fn meets_card(at: u64, end: u64) -> bool {
    any() && ranges().range(..end).rev().take_while(|(_, e)| e.at + e.size > at).any(|(_, e)| e.gate.is_some() && e.live())
}

pub(crate) fn without_owned(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let kept: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(start, end)| !owns(start, end.saturating_sub(start))).collect();
    add(WATCH_SKIPPED, (ranges.len() - kept.len()) as u64);
    kept
}

pub(crate) fn refresh_skipped() {
    add(REFRESH_SKIPPED, 1);
}

/// Counts a title write-back announcement inside a served range that no mirror needs.
pub fn mirror_skipped() {
    add(MIRROR_SKIPPED, 1);
}

pub(crate) fn copy_for(address: u64, len: u64) -> Option<Arc<crate::shadow::Shadow>> {
    if !any() {
        return None;
    }
    let entry = holding(address, address.checked_add(len.max(1))?)?;
    if !entry.live() {
        return promoted_copy(&entry);
    }
    let mut slot = entry.copy.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(copy) = slot.as_ref() {
        return Some(copy.clone());
    }
    let copy = Arc::new(crate::shadow::Shadow::gut_copy(entry.resource()?, entry.at, entry.size, entry.held.clone()));
    add(SHADOW_BYPASSED, entry.size);
    *slot = Some(copy.clone());
    Some(copy)
}

pub(crate) fn existing_copy(address: u64) -> Option<Arc<crate::shadow::Shadow>> {
    if !any() {
        return None;
    }
    let entry = holding(address, address.checked_add(1)?)?;
    let slot = if entry.live() { &entry.copy } else { &entry.promoted };
    let copy = slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
    copy
}

fn promoted_copy(entry: &Entry) -> Option<Arc<crate::shadow::Shadow>> {
    let mut slot = entry.promoted.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(copy) = slot.as_ref() {
        return Some(copy.clone());
    }
    let copy = Arc::new(crate::shadow::Shadow::promoted_copy(entry.at, entry.size)?);
    add(PROMOTED_COPIES, 1);
    *slot = Some(copy.clone());
    Some(copy)
}

fn settle() {
    if !STALE.swap(false, AcqRel) {
        return;
    }
    let demoted: Vec<Arc<Entry>> =
        ranges().values().filter(|e| !e.live() && !e.settled.swap(true, AcqRel)).cloned().collect();
    for entry in demoted {
        let copy = entry.copy.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(copy);
        crate::descriptor::stage::changed(entry.at, entry.at + entry.size);
    }
}

struct Retiring<T> {
    queue: Mutex<VecDeque<(u64, T)>>,
}

impl<T> Retiring<T> {
    const fn new() -> Self {
        Self { queue: Mutex::new(VecDeque::new()) }
    }

    fn push(&self, stamp: u64, item: T) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back((stamp, item));
    }

    fn take_finished(&self, finished: u64) -> Vec<T> {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = Vec::new();
        let mut kept = VecDeque::with_capacity(queue.len());
        for (stamp, item) in queue.drain(..) {
            if stamp <= finished { done.push(item) } else { kept.push_back((stamp, item)) }
        }
        *queue = kept;
        done
    }

    fn len(&self) -> usize {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

static RETIRING: Retiring<Arc<Entry>> = Retiring::new();

fn retire(finished: u64) {
    let done = RETIRING.take_finished(finished);
    drop(done);
}

fn release_at(at: u64, started: u64, finished: u64) -> bool {
    let Some(entry) = remove(at) else { return false };
    crate::descriptor::stage::changed(entry.at, entry.at + entry.size);
    RETIRING.push(started, entry);
    retire(finished);
    true
}

struct SeenRips {
    rips: [AtomicU64; SEEN],
    full: AtomicU64,
}

impl SeenRips {
    const fn new() -> Self {
        Self { rips: [const { AtomicU64::new(0) }; SEEN], full: AtomicU64::new(0) }
    }

    fn first(&self, rip: u64) -> bool {
        let key = rip.max(1);
        let hash = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        for probe in 0..PROBES {
            let slot = &self.rips[(hash as usize + probe) % SEEN];
            match slot.compare_exchange(0, key, AcqRel, Acquire) {
                Ok(_) => return true,
                Err(held) if held == key => return false,
                Err(_) => {}
            }
        }
        self.full.fetch_add(1, Relaxed);
        false
    }
}

static SEEN_RIPS: SeenRips = SeenRips::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fault {
    rip: u64,
    rva: u64,
    offset: u64,
    size: u64,
    write: bool,
    promoted: bool,
}

struct Faults {
    slots: [[AtomicU64; 5]; RING],
    head: AtomicU64,
    drained: Mutex<u64>,
}

impl Faults {
    const fn new() -> Self {
        Self { slots: [const { [const { AtomicU64::new(0) }; 5] }; RING], head: AtomicU64::new(0), drained: Mutex::new(0) }
    }

    fn push(&self, f: Fault) {
        let n = self.head.fetch_add(1, AcqRel);
        let slot = &self.slots[n as usize % RING];
        slot[0].store(f.rip, Relaxed);
        slot[1].store(f.rva, Relaxed);
        slot[2].store(f.offset, Relaxed);
        slot[3].store(f.size, Relaxed);
        slot[4].store(u64::from(f.write) | u64::from(f.promoted) << 1 | (n + 1) << 2, Release);
    }

    fn drain(&self) -> Vec<Fault> {
        let mut drained = self.drained.lock().unwrap_or_else(|e| e.into_inner());
        let head = self.head.load(Acquire);
        let from = (*drained).max(head.saturating_sub(RING as u64));
        let mut out = Vec::new();
        for n in from..head {
            let slot = &self.slots[n as usize % RING];
            let bits = slot[4].load(Acquire);
            if bits >> 2 != n + 1 {
                continue;
            }
            out.push(Fault {
                rip: slot[0].load(Relaxed),
                rva: slot[1].load(Relaxed),
                offset: slot[2].load(Relaxed),
                size: slot[3].load(Relaxed),
                write: bits & 1 != 0,
                promoted: bits & 2 != 0,
            });
        }
        *drained = head;
        out
    }
}

static FAULTS: Faults = Faults::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    Pass,
    Promoted,
    Audit,
}

fn commit(lo: u64, hi: u64) -> bool {
    !unsafe { VirtualAlloc(lo as *const c_void, (hi - lo) as usize, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

fn on_access(mode: Mode, address: u64, rip: u64, write: bool) -> Verdict {
    if mode == Mode::Off {
        return Verdict::Pass;
    }
    let Some((lo, hi, gate)) = SPAN_TABLE.find(address) else { return Verdict::Pass };
    let first = SEEN_RIPS.first(rip);
    let fault = |promoted| Fault { rip, rva: title_offset(rip as usize), offset: address - lo, size: hi - lo, write, promoted };
    if mode == Mode::Strict {
        add(STRICT_FAULTS, 1);
        FAULTS.push(fault(false));
        return Verdict::Audit;
    }
    if !commit(lo, hi) {
        return Verdict::Pass;
    }
    promote(gate, hi - lo);
    if first {
        FAULTS.push(fault(true));
    }
    Verdict::Promoted
}

fn promote(gate: Gate, bytes: u64) -> bool {
    if !SPAN_TABLE.demote(gate) {
        return false;
    }
    add(PROMOTIONS, 1);
    add(PROMOTED_BYTES, bytes);
    crate::descriptor::stage::buffers_moved();
    STALE.store(true, Release);
    true
}

static HANDLER_MODE: AtomicU8 = AtomicU8::new(0);

fn install(mode: Mode) {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        const EXECUTE: usize = 8;
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] == EXECUTE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rip = unsafe { (*(*info).ContextRecord).Rip };
        let mode = Mode::of_code(HANDLER_MODE.load(Acquire));
        match on_access(mode, r.ExceptionInformation[1] as u64, rip, r.ExceptionInformation[0] != 0) {
            Verdict::Promoted => EXCEPTION_CONTINUE_EXECUTION,
            Verdict::Pass | Verdict::Audit => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    HANDLER_MODE.store(mode.code(), Release);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(0, Some(on_fault));
    });
}

/// Installs the handler behind GPU-only ranges when gutting is on; called before the crash reporter adds its own, so a
/// CPU touch of such a range is answered before that handler reports it.
pub fn arm() {
    let mode = mode();
    if mode != Mode::Off {
        install(mode);
    }
}

fn log_faults() {
    for f in FAULTS.drain() {
        let site = if f.rva & NOT_TITLE != 0 { "layer" } else { "title" };
        tracing::warn!(
            rip = format_args!("{:#x}", f.rip),
            rva = format_args!("{:#x}", f.rva & !NOT_TITLE),
            site,
            module = %module_of(f.rip),
            offset = format_args!("{:#x}", f.offset),
            size = f.size,
            write = f.write,
            promoted = f.promoted,
            class = "gpu-only",
            "gut_uma: CPU touch of a GPU-only pinned range"
        );
    }
}

fn module_of(address: u64) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if unsafe { GetModuleHandleExW(flags, address as *const u16, &mut module) } == 0 {
        return String::new();
    }
    let mut path = [0u16; 260];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let name = path.rsplit(['\\', '/']).next().unwrap_or_default();
    format!("{name}+{:#x}", address - module as u64)
}

fn served_class(backing: Backing) -> usize {
    match backing {
        Backing::ReservedPin | Backing::CommittedPin => DEFAULT_BYTES,
        Backing::PinnedFileMapping => FILEMAP_BYTES,
        Backing::GpuUpload => GPU_UPLOAD_BYTES,
        Backing::Upload => UPLOAD_BYTES,
    }
}

fn register(a: Allocation, mode: Mode) -> u64 {
    let (at, size, backing) = (a.gpu_va(), a.size(), a.backing());
    let gate = if a.cpu().is_none() {
        install(mode);
        let Some(gate) = SPAN_TABLE.note(at, at + size) else {
            add(LEGACY_BYTES, size);
            return 0;
        };
        Some(gate)
    } else {
        None
    };
    add(served_class(backing), size);
    insert(Entry {
        at,
        size,
        gate,
        settled: AtomicBool::new(false),
        copy: Mutex::new(None),
        promoted: Mutex::new(None),
        held: Arc::new(Held { gate, pin: Some(Box::new(Pinned(a))) }),
    });
    at
}

fn place(va: &ReverseVa, mode: Mode, routed: Result<Request, Declined>, size: u64) -> u64 {
    let request = match routed {
        Ok(request) => request,
        Err(Declined::Off) => return 0,
        Err(Declined::CpuVisible) => {
            add(CPU_VISIBLE_KEPT, size);
            return 0;
        }
        Err(_) => {
            add(LEGACY_BYTES, size);
            return 0;
        }
    };
    match va.allocate(&request) {
        Ok(a) if a.k0() => register(a, mode),
        Ok(_) => {
            add(LEGACY_BYTES, size);
            0
        }
        Err(e) => {
            add(LEGACY_BYTES, size);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(class = ?request.class, size, error = %e, "gut_uma: not pinned, left to the title's heap");
            }
            0
        }
    }
}

struct Bridge {
    va: ReverseVa,
}

unsafe impl Send for Bridge {}
unsafe impl Sync for Bridge {}

static BRIDGE: OnceLock<Bridge> = OnceLock::new();

fn bridge() -> Option<&'static Bridge> {
    if let Some(b) = BRIDGE.get() {
        return Some(b);
    }
    let va = ReverseVa::new(&crate::host::made_host()?.device)?;
    let (blocks, bytes) = va.block_low_4gib();
    tracing::info!(blocks, mib = bytes / MIB, "gut_uma: GPU address space below 4 GiB held by reserved buffers, no memory committed");
    let bridge = BRIDGE.get_or_init(|| Bridge { va });
    start_status();
    Some(bridge)
}

fn start_status() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        tracing::info!(mode = ?mode(), "gut_uma: on");
        let _ = std::thread::Builder::new().name("gut uma".into()).spawn(|| {
            let mut said = Instant::now();
            loop {
                std::thread::sleep(TICK);
                settle();
                if said.elapsed() >= PERIOD {
                    said = Instant::now();
                    log_faults();
                    retire(crate::host::finished());
                    tracing::info!("{}", summary_line(&counters()));
                }
            }
        });
    });
}

/// Keeps served ranges out of the low-4 GiB span reserved for the title's `ADDRESS_32BIT` memory (`(start, bytes)`), or out
/// of the whole low 4 GiB when none could be reserved; nothing when gutting is off.
pub fn protect_low_4gib(reserved: Option<(u64, u64)>) {
    if on() {
        let (at, len) = kept_out_of(reserved);
        reverse_va::keep_out(at, len);
    }
}

fn kept_out_of(reserved: Option<(u64, u64)>) -> (u64, u64) {
    reserved.unwrap_or((0, reverse_va::LOW_4GIB))
}

/// Replaces a Heap 0/2 allocation for `larp_recomp::mem`: the address of a pinned range, or 0 to leave it to the
/// title's heap.
pub extern "system" fn title_place(size: u64, align: u64, cpu_access: u8, _heap_bits: u8) -> u64 {
    let mode = mode();
    if mode == Mode::Off {
        return 0;
    }
    settle();
    let Some(bridge) = bridge() else {
        add(LEGACY_BYTES, size);
        return 0;
    };
    retire(crate::host::finished());
    place(&bridge.va, mode, route(mode, cpu_access, size, align), size)
}

/// Replaces a Heap 0/2 free for `larp_recomp::mem`: 1 if `at` was served here and is released once the submissions
/// already started have finished, 0 to leave it to the title's heap.
pub extern "system" fn title_release(at: u64) -> u8 {
    if !any() {
        return 0;
    }
    settle();
    u8::from(release_at(at, crate::host::started(), crate::host::finished()))
}

/// Logs the caught CPU touches and the summary line when gutting is on.
pub fn finish() {
    if !on() {
        return;
    }
    settle();
    log_faults();
    retire(crate::host::finished());
    tracing::info!("{}", summary_line(&counters()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::stage;
    use crate::reverse_va::Caps;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualFree, VirtualQuery};

    static GLOBAL: Mutex<()> = Mutex::new(());

    fn global() -> std::sync::MutexGuard<'static, ()> {
        let guard = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        let left: Vec<u64> = ranges().keys().copied().collect();
        for at in left {
            release_at(at, 0, 0);
        }
        retire(u64::MAX);
        for span in SPAN_TABLE.spans.iter().filter(|span| span.lo.load(Acquire) != 0) {
            span.write(|span| {
                span.hi.store(0, Relaxed);
                span.gate.store(0, Relaxed);
            });
            span.lo.store(0, Release);
        }
        STALE.store(false, Release);
        let _ = steps();
        guard
    }

    fn state(at: u64) -> u32 {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert_ne!(unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) }, 0);
        info.State
    }

    fn reserve(size: u64) -> u64 {
        let at = unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
        assert_ne!(at, 0);
        at
    }

    fn free(at: u64) {
        assert_ne!(unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) }, 0);
    }

    fn entry(at: u64, size: u64, gate: Option<Gate>, pin: Option<Pin>) -> Entry {
        Entry {
            at,
            size,
            gate,
            settled: AtomicBool::new(false),
            copy: Mutex::new(None),
            promoted: Mutex::new(None),
            held: Arc::new(Held { gate, pin }),
        }
    }

    fn noted(at: u64) -> bool {
        SPAN_TABLE.find(at).is_some_and(|(lo, ..)| lo == at)
    }

    fn below_40_bit(at: u64, size: u64) -> bool {
        at.checked_add(size).is_some_and(|end| end <= reverse_va::RT_VA_LIMIT)
    }

    fn pin(va: &ReverseVa, mode: Mode, cpu_access: u8, size: u64) -> u64 {
        let routed = route(mode, cpu_access, size, 256).unwrap();
        place(va, mode, Ok(Request { limit_40_bit: false, ..routed }), size)
    }

    fn mapped(va: &ReverseVa, size: u64) -> u64 {
        pin(va, Mode::Filemap, 2, size)
    }

    fn card_pin(va: &ReverseVa, size: u64, test: &str) -> Option<u64> {
        let request = Request { limit_40_bit: false, ..route(Mode::On, 0, size, 256).unwrap() };
        match va.allocate(&request) {
            Ok(a) => {
                drop(a);
                let at = pin(va, Mode::On, 0, size);
                (at != 0).then_some(at)
            }
            Err(e) => {
                eprintln!("{test}: this device pins no GPU-only range ({e}), its card leg is left to hardware");
                None
            }
        }
    }

    fn stand_in(va: &ReverseVa, size: u64) -> (u64, Gate) {
        let request = Request { limit_40_bit: false, ..route(Mode::Filemap, 2, size, 256).unwrap() };
        let a = va.allocate(&request).expect("a mapped range");
        let at = a.gpu_va();
        let gate = SPAN_TABLE.note(at, at + size).unwrap();
        insert(entry(at, size, Some(gate), Some(Box::new(Pinned(a)))));
        (at, gate)
    }

    fn steps() -> Vec<Step> {
        STEPS.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }

    #[inline(never)]
    fn touch_a(at: u64) -> u32 {
        unsafe { std::ptr::read_volatile(at as *const u32) }
    }

    #[inline(never)]
    fn touch_b(at: u64) {
        unsafe { std::ptr::write_volatile(at as *mut u32, 0xD00D) }
    }

    const REBAR: Caps = Caps { gpu_upload_heap: true, va_bits_per_process: 44 };
    const NO_REBAR: Caps = Caps { gpu_upload_heap: false, va_bits_per_process: 40 };

    #[test]
    fn the_switch_is_off_by_default_and_names_on_strict_and_filemap() {
        assert_eq!(parse(None), Mode::Off);
        for off in ["", "0", "off", "false", "STRICT", "2", "FILEMAP", "3"] {
            assert_eq!(parse(Some(off)), Mode::Off, "{off:?}");
        }
        for one in ["1", "on", " true ", "yes"] {
            assert_eq!(parse(Some(one)), Mode::On, "{one:?}");
        }
        assert_eq!(parse(Some(" strict ")), Mode::Strict);
        assert_eq!(parse(Some(" filemap ")), Mode::Filemap);
        for m in [Mode::Off, Mode::On, Mode::Strict, Mode::Filemap] {
            assert_eq!(Mode::of_code(m.code()), m);
        }
        if std::env::var_os("LARP_GUT_UMA").is_none() {
            assert!(!on());
            assert_eq!(title_place(1 << 20, 256, 0, 2), 0);
        }
    }

    #[test]
    fn default_off_leaves_every_path_as_it_was() {
        let _g = global();
        assert!(ranges().is_empty() && !any());
        let before = counters();
        let asked = [(0x1_0000_0000usize, 0x1_0001_0000usize), (0x2000, 0x3000)];
        assert_eq!(without_owned(&asked), asked);
        assert!(!owns(0x1_0000_0000, 4096) && !card_only(0x1_0000_0000, 4096));
        assert_eq!(written_back(0x1_0000_0000, 4096), None);
        assert!(copy_for(0x1_0000_0000, 64).is_none());
        assert!(existing_copy(0x1_0000_0000).is_none());
        assert_eq!(title_release(0x1_0000_0000), 0);
        assert_eq!(route(Mode::Off, 3, 1 << 20, 256), Err(Declined::Off));
        assert_eq!(on_access(Mode::Off, 0x1_0000_0000, 0x1234, true), Verdict::Pass);
        assert_eq!(counters(), before);
    }

    #[test]
    fn gpu_only_memory_routes_to_video_memory_above_4gib_and_cpu_visible_memory_stays_with_the_title() {
        use Backing::*;
        let served = |mode, cpu_access| route(mode, cpu_access, MIN_ROUTED + 1, 256).map(|r| reverse_va::plan(&r, REBAR).unwrap().backing);
        for mode in [Mode::On, Mode::Strict, Mode::Filemap] {
            for caps in [REBAR, NO_REBAR] {
                let request = route(mode, 0, MIN_ROUTED + 1, 256).unwrap();
                assert!(request.limit_40_bit && request.require_k0 && request.above_4gib && !request.reserved && !request.address_32bit);
                let plan = reverse_va::plan(&request, caps).unwrap();
                assert_eq!((plan.backing, plan.k0, plan.size), (CommittedPin, true, 2 * reverse_va::ALIGN), "{mode:?} {caps:?}");
                assert!(plan.limit_40_bit && plan.above_4gib && !plan.low_4gib);
            }
            assert_eq!(served(mode, 1), Err(Declined::CpuVisible), "{mode:?}");
            assert_eq!(served(mode, 3), Err(Declined::CpuVisible), "{mode:?}");
        }
        assert_eq!(served(Mode::On, 2), Err(Declined::CpuVisible));
        assert_eq!(served(Mode::Strict, 2), Err(Declined::CpuVisible));
        assert_eq!(served(Mode::Filemap, 2), Ok(PinnedFileMapping));
        assert_eq!(route(Mode::On, 0, MIN_ROUTED - 1, 256), Err(Declined::Small));
        assert_eq!(route(Mode::On, 0, 1 << 20, 2 * reverse_va::ALIGN), Err(Declined::Aligned));
        assert!(route(Mode::On, 0, 1 << 20, reverse_va::ALIGN).is_ok());
    }

    #[test]
    fn cpu_write_only_memory_never_routes_to_system_memory_in_any_mode() {
        for mode in [Mode::Off, Mode::On, Mode::Strict, Mode::Filemap] {
            for cpu_access in 0..=u8::MAX {
                let Ok(request) = route(mode, cpu_access, 32 << 20, 256) else { continue };
                for caps in [REBAR, NO_REBAR] {
                    let backing = reverse_va::plan(&request, caps).unwrap().backing;
                    assert!(
                        !(request.class == CpuAccessClass::CpuWriteOnly && backing == Backing::PinnedFileMapping),
                        "{mode:?} cpu_access={cpu_access:#x} {caps:?}"
                    );
                    assert!(matches!(backing, Backing::CommittedPin | Backing::PinnedFileMapping), "{backing:?}");
                }
            }
            for cpu_access in [1u8, 3, 5, 0x41, 0xFF] {
                assert!(route(mode, cpu_access, 32 << 20, 256).is_err(), "{mode:?} {cpu_access:#x}");
            }
        }
    }

    #[test]
    fn cpu_visible_memory_left_to_the_title_is_counted_apart_from_failed_pins() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let before = counters();
        for cpu_access in [1u8, 2, 3] {
            assert_eq!(place(&va, Mode::On, route(Mode::On, cpu_access, 4 << 20, 256), 4 << 20), 0);
        }
        let after = counters();
        assert_eq!(after.cpu_visible_kept_bytes - before.cpu_visible_kept_bytes, 12 << 20);
        assert_eq!(after.legacy_fallback_bytes, before.legacy_fallback_bytes);
        assert!(ranges().is_empty());
    }

    #[test]
    fn address_32bit_memory_keeps_k0_below_4gib_and_routed_memory_is_not_address_32bit() {
        for class in [CpuAccessClass::GpuOnly, CpuAccessClass::CpuWriteOnly, CpuAccessClass::CpuRead, CpuAccessClass::CpuReadWrite] {
            let low = Request { address_32bit: true, require_k0: true, ..Request::new(class, 185 << 20) };
            let plan = reverse_va::plan(&low, REBAR).unwrap();
            assert!(plan.k0 && plan.low_4gib, "{class:?}");
        }
        for cpu_access in [0, 2] {
            let routed = route(Mode::Filemap, cpu_access, 185 << 20, 256).unwrap();
            let plan = reverse_va::plan(&routed, REBAR).unwrap();
            assert!(!routed.address_32bit && !plan.low_4gib && plan.above_4gib);
        }
    }

    #[test]
    fn the_kept_out_span_is_the_reserved_32bit_window_or_the_whole_low_4gib_without_one() {
        assert_eq!(kept_out_of(Some((0x0F40_0000, 512 << 20))), (0x0F40_0000, 512 << 20));
        assert_eq!(kept_out_of(None), (0, reverse_va::LOW_4GIB));
    }

    #[test]
    fn served_ranges_are_left_out_of_the_write_watch_and_the_mirror_and_counted() {
        let _g = global();
        let at = 0x7_0000_0000u64;
        insert(entry(at, 4 * reverse_va::ALIGN, None, None));
        let before = counters();
        let a = at as usize;
        let asked = [(a, a + 0x1000), (a + 0x3_0000, a + 0x4_0000), (0x1000, 0x2000), (a + 0x4_0000, a + 0x5_0000), (a - 0x1000, a + 1)];
        assert_eq!(without_owned(&asked), [(0x1000, 0x2000), (a + 0x4_0000, a + 0x5_0000), (a - 0x1000, a + 1)]);
        assert!(owns(a + 8, 8) && !owns(a + 0x4_0000, 8) && !owns(a + 0x3_fffc, 8));
        assert!(!card_only(a + 8, 8));
        refresh_skipped();
        refresh_skipped();
        mirror_skipped();
        let after = counters();
        assert_eq!(after.write_watch_skipped - before.write_watch_skipped, 2);
        assert_eq!(after.shadow_refresh_skipped - before.shadow_refresh_skipped, 2);
        assert_eq!(after.mirror_skipped - before.mirror_skipped, 1);
        assert!(release_at(at, 0, 0));
        assert!(!release_at(at, 0, 0));
        assert!(!any());
        assert_eq!(without_owned(&asked), asked);
        assert_eq!(counters().write_watch_skipped, after.write_watch_skipped);
    }

    #[test]
    fn a_write_back_over_a_served_range_writes_nothing_back_and_one_outside_is_left_alone() {
        let _g = global();
        let size = 2 * reverse_va::ALIGN;
        let gpu_only = reserve(size);
        let gate = SPAN_TABLE.note(gpu_only, gpu_only + size).unwrap();
        insert(entry(gpu_only, size, Some(gate), None));
        let mapped = 0x7_4000_0000u64;
        insert(entry(mapped, size, None, None));
        let before = counters().mirror_skipped;
        assert_eq!(written_back(gpu_only as usize + 64, 4096), Some(0));
        assert_eq!(written_back(mapped as usize, size as usize), Some(0));
        assert_eq!(written_back(mapped as usize + size as usize, 64), None);
        assert_eq!(written_back(mapped as usize + size as usize - 8, 64), None);
        assert_eq!(written_back(gpu_only as usize + size as usize - 8, 64), Some(0));
        assert_eq!(written_back(gpu_only as usize - 64, 128), Some(0));
        assert_eq!(written_back(gpu_only as usize - 64, size as usize + 128), Some(0));
        assert_eq!(written_back(gpu_only as usize - 64, 64), None);
        assert_eq!(counters().mirror_skipped - before, 5);
        assert!(card_only(gpu_only as usize, 64) && !card_only(mapped as usize, 64));
        assert_eq!(state(gpu_only), MEM_RESERVE);
        for at in [gpu_only, mapped] {
            assert!(release_at(at, 0, 0));
        }
        retire(u64::MAX);
        assert!(!noted(gpu_only));
        free(gpu_only);
    }

    #[test]
    fn a_cpu_touch_of_a_gpu_only_range_is_promoted_and_logged_once_per_instruction() {
        let _g = global();
        install(Mode::On);
        let size = 2 * reverse_va::ALIGN;
        let (one, two) = (reserve(size), reserve(size));
        let gates = [SPAN_TABLE.note(one, one + size).unwrap(), SPAN_TABLE.note(two, two + size).unwrap()];
        let _ = FAULTS.drain();
        let before = counters();
        let seq = stage::buffer_seq();
        assert_eq!(touch_a(one + 0x1_0010), 0);
        assert!(SPAN_TABLE.demoted(gates[0]) && !SPAN_TABLE.demoted(gates[1]));
        assert!(stage::buffer_seq() > seq);
        assert_eq!(state(one), MEM_COMMIT);
        assert_eq!(state(one + reverse_va::ALIGN), MEM_COMMIT);
        assert_eq!(touch_a(two + 8), 0);
        touch_b(two + 16);
        assert_eq!(touch_a(two + 16), 0xD00D);
        let after = counters();
        assert_eq!(after.veh_promotions - before.veh_promotions, 2);
        assert_eq!(after.promoted_bytes - before.promoted_bytes, 2 * size);
        assert_eq!(after.legacy_fallback_bytes, before.legacy_fallback_bytes);
        let faults = FAULTS.drain();
        assert_eq!(faults.len(), 1, "{faults:?}");
        assert_eq!((faults[0].offset, faults[0].size, faults[0].write, faults[0].promoted), (0x1_0010, size, false, true));
        assert_ne!(faults[0].rva & NOT_TITLE, 0);
        let module = module_of(faults[0].rip);
        assert!(module.contains(".exe+0x"), "{module}");
        assert_eq!(module_of(0x10), "");
        let three = reserve(size);
        let third = SPAN_TABLE.note(three, three + size).unwrap();
        touch_b(three + 4);
        let faults = FAULTS.drain();
        assert_eq!(faults.len(), 1, "{faults:?}");
        assert_eq!((faults[0].offset, faults[0].write), (4, true));
        for (at, gate) in [(one, gates[0]), (two, gates[1]), (three, third)] {
            SPAN_TABLE.forget(gate);
            free(at);
        }
    }

    #[test]
    fn strict_mode_audits_a_touch_and_leaves_the_range_reserved() {
        let _g = global();
        let size = reverse_va::ALIGN;
        let at = reserve(size);
        let gate = SPAN_TABLE.note(at, at + size).unwrap();
        let _ = FAULTS.drain();
        let before = counters();
        assert_eq!(on_access(Mode::Strict, at + 4, 0x4e_8abe, true), Verdict::Audit);
        assert_eq!(on_access(Mode::Strict, at + 8, 0x4e_8abe, false), Verdict::Audit);
        assert_eq!(on_access(Mode::Strict, at + size, 0x4e_8abe, false), Verdict::Pass);
        let after = counters();
        assert_eq!(after.strict_faults - before.strict_faults, 2);
        assert_eq!(after.veh_promotions, before.veh_promotions);
        assert!(!SPAN_TABLE.demoted(gate));
        assert_eq!(state(at), MEM_RESERVE);
        assert_eq!(FAULTS.drain().len(), 2);
        SPAN_TABLE.forget(gate);
        free(at);
    }

    #[test]
    fn the_handler_table_answers_while_one_of_its_slots_is_being_written() {
        let _g = global();
        let (a, b) = (0xA_0000_0000u64, 0xA_1000_0000u64);
        let first = SPAN_TABLE.note(a, a + reverse_va::ALIGN).unwrap();
        let second = SPAN_TABLE.note(b, b + reverse_va::ALIGN).unwrap();
        let mut seen = None;
        SPAN_TABLE.spans[second.slot].write(|_| seen = Some((SPAN_TABLE.find(a + 8), SPAN_TABLE.find(b + 8))));
        let (in_first, in_second) = seen.unwrap();
        assert_eq!(in_first, Some((a, a + reverse_va::ALIGN, first)));
        assert_eq!(in_second, None);
        assert_eq!(SPAN_TABLE.find(b + 8), Some((b, b + reverse_va::ALIGN, second)));
        assert_eq!(SPAN_TABLE.find(b + reverse_va::ALIGN), None);
        SPAN_TABLE.forget(first);
        SPAN_TABLE.forget(second);
        assert!(!noted(a) && !noted(b));
    }

    #[test]
    fn a_stale_fault_cannot_demote_the_range_that_reuses_its_slot() {
        let _g = global();
        let at = 0xA_2000_0000u64;
        let old = SPAN_TABLE.note(at, at + reverse_va::ALIGN).unwrap();
        SPAN_TABLE.forget(old);
        assert_eq!(SPAN_TABLE.find(at), None);
        let new = SPAN_TABLE.note(at, at + reverse_va::ALIGN).unwrap();
        assert_eq!(new.slot, old.slot);
        assert_ne!(new.generation, old.generation);
        assert!(!SPAN_TABLE.demote(old) && !SPAN_TABLE.demoted(new));
        assert!(SPAN_TABLE.demote(new) && SPAN_TABLE.demoted(new) && !SPAN_TABLE.demoted(old));
        SPAN_TABLE.forget(new);
    }

    #[test]
    fn a_full_handler_table_leaves_a_gpu_only_allocation_to_the_title() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let size = 2 * MIN_ROUTED;
        let Some(probe) = card_pin(&va, size, "a_full_handler_table") else { return };
        assert!(release_at(probe, 0, 0));
        retire(u64::MAX);
        let base = 0xB_0000_0000u64;
        let mut gates = Vec::new();
        while let Some(gate) = SPAN_TABLE.note(base + gates.len() as u64 * size, base + (gates.len() as u64 + 1) * size) {
            gates.push(gate);
        }
        assert_eq!(gates.len(), SPANS);
        let before = counters();
        assert_eq!(pin(&va, Mode::On, 0, size), 0);
        assert!(ranges().is_empty());
        assert_eq!(counters().legacy_fallback_bytes - before.legacy_fallback_bytes, size);
        for gate in gates {
            SPAN_TABLE.forget(gate);
        }
        let at = pin(&va, Mode::On, 0, size);
        assert_ne!(at, 0, "a GPU-only range pins once the table has room");
        assert!(noted(at) && card_only(at as usize, 64));
        assert!(release_at(at, 0, 0));
        retire(u64::MAX);
        assert!(!noted(at));
    }

    #[test]
    fn a_release_waits_for_its_submission_tells_the_caches_and_forgets_the_handler_before_the_pin_goes() {
        let _g = global();
        let at = 0x9_0000_0000u64;
        let gone = Arc::new(AtomicBool::new(false));
        struct Probe(u64, Arc<AtomicBool>);
        impl Drop for Probe {
            fn drop(&mut self) {
                assert!(!noted(self.0), "the handler still knows the range when its pin goes");
                self.1.store(true, Release);
            }
        }
        let gate = SPAN_TABLE.note(at, at + reverse_va::ALIGN).unwrap();
        insert(entry(at, reverse_va::ALIGN, Some(gate), Some(Box::new(Probe(at, gone.clone())))));
        let _ = steps();
        let stamp = stage::seq();
        let before = RETIRING.len();
        assert!(!stage::met_since(stamp, (at, at + reverse_va::ALIGN)));
        assert!(release_at(at, 7, 6));
        assert!(stage::met_since(stamp, (at + 64, at + 128)));
        assert!(!owns(at as usize, 1) && noted(at) && !gone.load(Acquire));
        assert_eq!(RETIRING.len(), before + 1);
        retire(6);
        assert!(!gone.load(Acquire) && noted(at));
        retire(7);
        assert!(gone.load(Acquire) && !noted(at));
        assert_eq!(RETIRING.len(), before);
        assert_eq!(steps(), [Step::UnregisterVeh, Step::ReleasePin]);
    }

    #[test]
    fn a_copy_between_served_ranges_is_made_on_the_card() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let size = 2 * MIN_ROUTED;
        let (from, beside) = (mapped(&va, size), mapped(&va, size));
        assert!(from != 0 && beside != 0, "{from:#x} {beside:#x}");
        let card = card_pin(&va, size, "a_copy_between_served_ranges").map(|card| (card, mapped(&va, size)));
        assert!(!card_only(from as usize, 64) && !card_only(beside as usize, 64));
        let pattern: Vec<u8> = (0..size as usize).map(|i| (i * 7 + 3) as u8).collect();
        let mut checked = vec![("between mapped ranges", beside)];
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), from as *mut u8, pattern.len());
            std::ptr::write_bytes(beside as *mut u8, 0, pattern.len());
        }
        let list = host.new_list().unwrap();
        assert!(crate::list::copy_owned(&list, beside, from, size));
        if let Some((card, into)) = card {
            assert!(into != 0 && card_only(card as usize, 64));
            unsafe { std::ptr::write_bytes(into as *mut u8, 0, pattern.len()) };
            assert!(crate::list::copy_owned(&list, card, from, size));
            assert!(crate::list::copy_owned(&list, into, card, size));
            checked.push(("through the card", into));
        }
        list.close();
        host.execute(&[&list]);
        drop(list);
        for (name, at) in checked {
            let copied = unsafe { std::slice::from_raw_parts(at as *const u8, pattern.len()) };
            let wrong = copied.iter().zip(&pattern).filter(|(a, b)| a != b).count();
            assert_eq!(wrong, 0, "bytes that differ from the source after the copy {name}");
        }
        let mut served = vec![from, beside];
        if let Some((card, into)) = card {
            assert!(card_only(card as usize, 64), "the card copy needs no CPU touch");
            served.extend([card, into]);
        }
        for at in served {
            assert!(release_at(at, 0, 0));
        }
        retire(u64::MAX);
    }

    #[test]
    fn a_copy_keeps_its_range_alive_past_its_release_and_takes_post_build_sizes() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let size = 2 * MIN_ROUTED;
        let at = mapped(&va, size);
        assert_ne!(at, 0);
        let copy = copy_for(at, 64).expect("a served range's copy");
        assert!(copy.gut() && copy.owned());
        assert!(crate::rt::takes_post_size(&copy, at + 8) && !crate::rt::takes_post_size(&copy, at + size - 4));
        let held = reverse_va::live();
        let _ = steps();
        assert!(release_at(at, 0, 0));
        retire(u64::MAX);
        assert!(!owns(at as usize, 1) && copy_for(at, 64).is_none());
        assert_eq!(reverse_va::live(), held, "the copy no longer holds its range");
        assert!(steps().is_empty());
        touch_b(at + 64);
        assert_eq!(touch_a(at + 64), 0xD00D);
        drop(copy);
        assert_eq!(steps(), [Step::ReleasePin]);
        assert_ne!(reverse_va::live(), held);
    }

    #[test]
    fn a_demoted_range_hands_out_its_own_title_memory_copy_and_tells_the_caches() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let size = 2 * MIN_ROUTED;
        let (at, gate) = stand_in(&va, size);
        assert!(card_only(at as usize, 64));
        let copy = copy_for(at, 64).expect("a served range's copy");
        assert!(existing_copy(at).is_some_and(|c| Arc::ptr_eq(&c, &copy)));
        let (stamp, seq) = (stage::seq(), stage::buffer_seq());
        assert!(!stage::met_since(stamp, (at, at + size)));
        assert!(promote(gate, size) && !promote(gate, size));
        assert!(!owns(at as usize, 1) && !card_only(at as usize, 1));
        assert!(existing_copy(at).is_none());
        let promoted = copy_for(at, 64).expect("a promoted range's copy");
        assert!(!Arc::ptr_eq(&promoted, &copy) && !promoted.gut() && promoted.span() == (at, size));
        assert!(existing_copy(at).is_some_and(|c| Arc::ptr_eq(&c, &promoted)));
        assert!(copy_for(at + size - 64, 64).is_some_and(|c| Arc::ptr_eq(&c, &promoted)));
        assert!(copy_for(at + size - 64, 128).is_none());
        assert!(stage::buffer_seq() > seq);
        let e = holding(at, at + 1).expect("a demoted range stays registered until its release");
        assert!(e.copy.lock().unwrap().is_some() && !stage::met_since(stamp, (at, at + size)));
        settle();
        assert!(e.copy.lock().unwrap().is_none());
        assert!(stage::met_since(stamp, (at + 64, at + 128)));
        drop((e, copy, promoted));
        assert!(release_at(at, 0, 0));
        retire(u64::MAX);
        assert!(!noted(at));
    }

    #[test]
    fn the_retire_queue_lets_go_only_what_is_finished_in_any_order() {
        let q: Retiring<u32> = Retiring::new();
        for (stamp, item) in [(5, 1), (9, 2), (3, 3), (7, 4)] {
            q.push(stamp, item);
        }
        assert!(q.take_finished(2).is_empty());
        assert_eq!(q.take_finished(5), [1, 3]);
        assert_eq!(q.len(), 2);
        assert_eq!(q.take_finished(8), [4]);
        assert_eq!(q.take_finished(u64::MAX), [2]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn the_summary_line_names_every_counter() {
        let c = Counters {
            default_bytes: 3 * MIB,
            filemap_bytes: MIB / 2,
            gpu_upload_bytes: 64 * MIB,
            upload_bytes: 2 * MIB,
            legacy_fallback_bytes: 0,
            cpu_visible_kept_bytes: 11 * MIB,
            shadow_bypassed_bytes: 10 * MIB,
            shadow_refresh_skipped: 4,
            write_watch_skipped: 5,
            mirror_skipped: 6,
            veh_promotions: 7,
            promoted_bytes: 12 * MIB,
            promoted_copies: 13,
            taken_skips: 14,
            taken_skipped_bytes: 15 * MIB,
            strict_faults: 8,
            live: 9,
            retiring: 10,
        };
        assert_eq!(
            summary_line(&c),
            "gut_uma: default_mib=3.0 filemap_mib=0.5 gpu_upload_mib=64.0 legacy_fallback_mib=0.0 cpu_visible_kept_mib=11.0 \
             shadow_bypassed_mib=10.0 write_watch_skipped=5 veh_promotions=7 promoted_mib=12.0 promoted_copies=13 taken_skips=14 taken_skipped_mib=15.0 upload_mib=2.0 shadow_refresh_skipped=4 mirror_skipped=6 strict_faults=8 \
             live=9 retiring=10"
        );
    }

    #[test]
    fn every_class_round_trips_through_the_bridge_on_the_wine_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
        let _g = global();
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("a D3D12 device under the test runner");
        let va = ReverseVa::on_device(&device.unwrap());
        eprintln!("gut_uma wine caps {:?} support {:?} low blocks {:?}", va.caps(), reverse_va::support(), va.block_low_4gib());
        let live_before = reverse_va::live();
        let window = (0x0D00_0000, 0x0300_0000);
        reverse_va::keep_out(window.0, window.1);
        let mut placed = [0; 2];
        let mut low = 0;
        for size in [2 * MIN_ROUTED, 32 << 20] {
        for (mode, cpu_access) in [Mode::On, Mode::Filemap].into_iter().flat_map(|m| (0u8..4).map(move |c| (m, c))) {
            let Ok(routed) = route(mode, cpu_access, size, 256) else {
                let before = counters().cpu_visible_kept_bytes;
                assert_eq!(place(&va, mode, route(mode, cpu_access, size, 256), size), 0);
                assert_eq!(counters().cpu_visible_kept_bytes - before, size);
                assert!(cpu_access != 0 && (mode, cpu_access) != (Mode::Filemap, 2));
                continue;
            };
            let passes = [
                ("as routed", routed),
                ("without the 2^40 limit", Request { limit_40_bit: false, ..routed }),
            ];
            for (pass, (how, request)) in passes.into_iter().enumerate() {
                let before = counters();
                let at = place(&va, mode, Ok(request), size);
                let after = counters();
                if at == 0 {
                    let why = va.allocate(&request).err().map(|e| e.to_string()).unwrap_or_default();
                    eprintln!("gut_uma wine {size:#x} cpu_access={cpu_access} {how}: left to the title's heap: {why}");
                    assert_eq!(after.legacy_fallback_bytes - before.legacy_fallback_bytes, size);
                    assert!(ranges().is_empty());
                    continue;
                }
                placed[pass] += 1;
                let e = holding(at, at + 1).expect("a served range is registered");
                let pinned = e.pinned().expect("a served range holds its allocation");
                let (backing, gpu) = (pinned.backing(), pinned.gpu_va());
                eprintln!("gut_uma wine {size:#x} cpu_access={cpu_access} {how}: {backing:?} at {at:#x} gpu {gpu:#x}");
                assert_eq!(at, gpu);
                assert_eq!((e.at, e.size), (at, size));
                assert!(at + size <= window.0 || at >= window.0 + window.1, "{at:#x} meets the kept-out window");
                low += u32::from(at < reverse_va::LOW_4GIB);
                assert!(!request.limit_40_bit || below_40_bit(at, size));
                let served = served_class(backing);
                let was = [before.default_bytes, before.filemap_bytes, before.gpu_upload_bytes, before.upload_bytes][served];
                assert_eq!(COUNTS[served].load(Relaxed), was + size);
                assert_eq!(after.legacy_fallback_bytes, before.legacy_fallback_bytes);
                match backing {
                    Backing::CommittedPin => {
                        assert_eq!(state(at), MEM_RESERVE);
                        assert!(noted(at) && card_only(at as usize, 64));
                    }
                    Backing::PinnedFileMapping => {
                        assert_eq!((mode, cpu_access), (Mode::Filemap, 2));
                        touch_b(at + 64);
                        assert_eq!(touch_a(at + 64), 0xD00D);
                        assert!(!card_only(at as usize, 64));
                    }
                    other => panic!("{other:?} served cpu_access={cpu_access}"),
                }
                assert!(owns(at as usize, 1) && without_owned(&[(at as usize, at as usize + 64)]).is_empty());
                assert!(e.resource().is_some());
                drop(e);
                assert!(release_at(at, u64::MAX, 0));
                assert!(!owns(at as usize, 1));
                retire(u64::MAX);
                assert!(!noted(at) && ranges().is_empty());
            }
        }
        }
        eprintln!("gut_uma wine: of 6, {} pinned as routed, {} without the 2^40 limit, {low} below 4 GiB", placed[0], placed[1]);
        assert!(placed.iter().sum::<u32>() > 0, "nothing pinned on this device at all");
        assert_eq!(low, 0, "a routed range pinned below 4 GiB");
        assert_eq!(reverse_va::live(), live_before);
    }

    #[test]
    fn every_gpu_only_size_up_to_128_mib_pins_k0_above_4gib_once_the_low_gpu_space_is_held() {
        let _g = global();
        let host = crate::host::host().expect("a software D3D12 device");
        let va = ReverseVa::on_device(&host.device);
        let (blocks, bytes) = va.block_low_4gib();
        eprintln!("gut_uma low blocks: {blocks} reserved buffers over {:#x} bytes", bytes);
        let Some(first) = card_pin(&va, MIB, "every_gpu_only_size_up_to_128_mib") else { return };
        assert!(release_at(first, 0, 0));
        retire(u64::MAX);
        let before = counters();
        let mut served = Vec::new();
        for mib in [1u64, 2, 4, 8, 16, 32, 42, 64, 96, 128, 1, 16, 42, 64] {
            let size = mib << 20;
            let at = pin(&va, Mode::On, 0, size);
            assert_ne!(at, 0, "{mib} MiB left to the title's heap");
            eprintln!("gut_uma gpu-only {mib} MiB pinned at {at:#x}");
            assert!(at >= reverse_va::LOW_4GIB, "{mib} MiB at {at:#x}");
            let e = holding(at, at + size).expect("a served range is registered");
            assert_eq!(e.pinned().map(|p| (p.backing(), p.gpu_va(), p.k0())), Some((Backing::CommittedPin, at, true)));
            assert_eq!(state(at), MEM_RESERVE);
            assert!(card_only(at as usize, size as usize));
            assert!(crate::watch::dirty_4k_spans(at as usize, size as usize, 0).is_some(), "{mib} MiB at {at:#x} is not write-watched");
            served.push((at, size));
        }
        let after = counters();
        assert_eq!(after.legacy_fallback_bytes, before.legacy_fallback_bytes);
        assert_eq!(after.default_bytes - before.default_bytes, served.iter().map(|&(_, size)| size).sum::<u64>());
        for (at, _) in served {
            assert!(release_at(at, 0, 0));
        }
        retire(u64::MAX);
    }

    fn watched(size: u64) -> u64 {
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let at = unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) } as u64;
        assert_ne!(at, 0);
        at
    }

    #[test]
    fn a_promoted_range_copies_only_the_pages_written_since_its_last_copy() {
        let _g = global();
        install(Mode::On);
        let page = crate::watch::PAGE as u64;
        for (size, offset) in [(50 << 16, 0x20), (3 << 16, 0)] {
            let at = watched(size);
            let gate = SPAN_TABLE.note(at, at + size).unwrap();
            insert(entry(at, size, Some(gate), None));
            let made = counters().promoted_copies;
            touch_b(at + offset);
            assert!(SPAN_TABLE.demoted(gate));
            for (from, len) in [(at + 0x100, 0), (at, size), (at + offset, size - offset)] {
                let copy = crate::shadow::find(from, len).expect("a copy of the promoted range");
                assert_eq!(copy.span(), (at, size));
                let asked = if len == 0 { at + size - from } else { len };
                copy.update(from as usize, asked as usize);
                let again = copy.update(from as usize, asked as usize) as u64;
                assert!(again < page, "size {size:#x}: an unwritten ask at +{:#x} copied {again} bytes again", from - at);
                touch_b(at + size - 0x10);
                let written = copy.update(from as usize, asked as usize) as u64;
                assert!(written <= 2 * page, "size {size:#x}: one written page copied {written} bytes");
                let exact = [(from as usize, (from + asked) as usize)];
                copy.take_exact(&exact);
                let (_, again, _) = copy.take_exact(&exact);
                assert!((again as u64) < page, "size {size:#x}: an unwritten exact range at +{:#x} copied {again} bytes again", from - at);
                touch_b(at + size - 0x10);
                let (_, written, _) = copy.take_exact(&exact);
                assert!(written as u64 <= 2 * page, "size {size:#x}: one written page taken exactly copied {written} bytes");
            }
            assert!(Arc::ptr_eq(&existing_copy(at).unwrap(), &crate::shadow::find(at, size).unwrap()));
            assert_eq!(counters().promoted_copies - made, 1);
            assert!(release_at(at, 0, 0));
            SPAN_TABLE.forget(gate);
            free(at);
        }
        retire(u64::MAX);
    }
}
