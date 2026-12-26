//! Lock-free 64-frame pre-submit & frame-gap flight recorder (`LARP_FLIGHT_RECORDER`)
//! plus always-on lightweight hitch and Bink duration counters.
//!
//! Zero heap allocation on the hot path: per-frame timestamps and durations are
//! accumulated in lock-free atomics and published into a fixed-size 64-slot
//! atomic ring buffer at `present_end`. When `LARP_FLIGHT_RECORDER=1` (or a file
//! path) is set and `frame_gap_ms > 33.3` or `pre_submit_gap_ms > 20.0`, a
//! snapshot of up to 64 recent frames is handed off via a lock-free 2-slot
//! mailbox to a dedicated background thread (`larp-flight-rec`) that formats and
//! writes the dump asynchronously.

use std::cell::UnsafeCell;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::thread::Thread;

/// Fixed ring buffer depth (power of two).
pub const RING_LEN: usize = 64;
const RING_MASK: usize = RING_LEN - 1;

/// Trigger threshold for total present-to-present frame gap (> 33.5 ms: safely above
/// 30.000 fps / 2x-FG-at-60Hz 33,333 us cadence while catching all real >33.5 ms hitches).
pub const FRAME_GAP_TRIGGER_US: u64 = 33_500;
/// Trigger threshold for pre-submit blind spot (`first_submit_begin - prev_present_end` > 20.0 ms).
pub const PRE_SUBMIT_TRIGGER_US: u64 = 20_000;
/// Minimum interval between asynchronous ring dumps (250 ms).
const DUMP_COOLDOWN_US: u64 = 250_000;

/// QPC hardware timestamp in raw ticks.
#[inline]
pub fn qpc_now() -> u64 {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
        }
        let mut ticks: i64 = 0;
        // SAFETY: valid aligned output pointer.
        unsafe {
            QueryPerformanceCounter(&mut ticks);
        }
        ticks.max(1) as u64
    }
    #[cfg(not(windows))]
    {
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        let t0 = EPOCH.get_or_init(std::time::Instant::now);
        (t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64).max(1)
    }
}

/// QPC frequency in ticks per second (guaranteed >= 1).
#[inline]
pub fn qpc_freq() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
            }
            let mut freq: i64 = 0;
            // SAFETY: valid aligned output pointer.
            unsafe {
                QueryPerformanceFrequency(&mut freq);
            }
            (freq.max(1)) as u64
        }
        #[cfg(not(windows))]
        {
            1_000_000_000
        }
    })
}

/// Converts a QPC tick delta to whole microseconds without overflow.
#[inline]
pub fn qpc_to_us(delta_ticks: u64, freq: u64) -> u64 {
    let f = u128::from(freq.max(1));
    ((u128::from(delta_ticks) * 1_000_000) / f) as u64
}

/// Reason a flight-recorder dump triggered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerReason {
    None,
    FrameGap,
    PreSubmitGap,
    Both,
}

impl TriggerReason {
    #[inline]
    pub const fn is_triggered(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FrameGap => "frame_gap>33.5ms",
            Self::PreSubmitGap => "pre_submit_gap>20.0ms",
            Self::Both => "frame_gap>33.5ms+pre_submit_gap>20.0ms",
        }
    }
}

/// Compact packed FG state stored per frame (`fg_state`).
/// - bits 0..2: backend (0=off, 1=streamline, 2=ngx, 3=xefg)
/// - bit 2: active (FG currently on)
/// - bit 3: tagged (frame had valid depth/mvec tags)
/// - bits 4..8: generated count (0..15)
/// - bits 8..16: consecutive untagged streak (0..255)
#[inline]
pub const fn encode_fg_state(backend: u8, active: bool, generated: u8, tagged: bool, untagged_streak: u8) -> u32 {
    ((backend as u32) & 0x3)
        | (if active { 1 << 2 } else { 0 })
        | (if tagged { 1 << 3 } else { 0 })
        | (((generated as u32) & 0xF) << 4)
        | ((untagged_streak as u32) << 8)
}

/// Human-readable formatting for a packed `fg_state`.
pub fn format_fg_state(packed: u32) -> String {
    let backend = match packed & 0x3 {
        0 => "off",
        1 => "sl",
        2 => "ngx",
        _ => "xefg",
    };
    if (packed & 0x3) == 0 {
        return "off".to_owned();
    }
    let active = (packed & (1 << 2)) != 0;
    let tagged = (packed & (1 << 3)) != 0;
    let generated = (packed >> 4) & 0xF;
    let streak = (packed >> 8) & 0xFF;
    if active {
        if tagged {
            format!("{backend}:on:{}x:tag", generated + 1)
        } else {
            format!("{backend}:on:{}x:untag{streak}", generated + 1)
        }
    } else if streak > 0 {
        format!("{backend}:off:untag{streak}")
    } else {
        format!("{backend}:off")
    }
}

/// Fixed-size per-present frame record stored in the 64-frame lock-free ring.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct FlightFrame {
    pub present_id: u64,
    pub prev_present_end: u64,
    pub phases_begin: u64,
    pub first_subrender_task: u64,
    pub first_submit_begin: u64,
    pub last_submit_end: u64,
    pub present_call: u64,
    pub present_end: u64,
    pub pso_wait_us: u64,
    pub bink_us: u64,
    pub tex_drain_us: u64,
    pub rt_compact_count: u32,
    pub draws: u32,
    pub fg_state: u32,
    pub submits: u32,
    pub max_submit_us: u32,
    pub mips_pre_us: u64,
    pub mips_us: u64,
    pub m6_drop_us: u64,
    pub ds_wait_us: u64,
    pub mips_deferred: u32,
}

impl FlightFrame {
    /// Total present-to-present duration in microseconds.
    #[inline]
    pub fn frame_gap_us(&self, freq: u64) -> u64 {
        if self.prev_present_end == 0 || self.present_end <= self.prev_present_end {
            return 0;
        }
        qpc_to_us(self.present_end - self.prev_present_end, freq)
    }

    /// Time from `prev_present_end` to `first_submit_begin` in microseconds.
    #[inline]
    pub fn pre_submit_gap_us(&self, freq: u64) -> u64 {
        if self.prev_present_end == 0 || self.first_submit_begin <= self.prev_present_end {
            return 0;
        }
        qpc_to_us(self.first_submit_begin - self.prev_present_end, freq)
    }

    /// Evaluates whether this frame trips the frame-gap or pre-submit trigger.
    #[inline]
    pub fn trigger_reason(&self, freq: u64) -> TriggerReason {
        if self.prev_present_end == 0 {
            return TriggerReason::None;
        }
        let gap = self.frame_gap_us(freq) > FRAME_GAP_TRIGGER_US;
        let pre = self.pre_submit_gap_us(freq) > PRE_SUBMIT_TRIGGER_US;
        match (gap, pre) {
            (true, true) => TriggerReason::Both,
            (true, false) => TriggerReason::FrameGap,
            (false, true) => TriggerReason::PreSubmitGap,
            (false, false) => TriggerReason::None,
        }
    }
}

/// Lock-free atomic slot inside the 64-frame ring buffer (per-slot seqlock).
struct AtomicFlightSlot {
    seq: AtomicU64,
    present_id: AtomicU64,
    prev_present_end: AtomicU64,
    phases_begin: AtomicU64,
    first_subrender_task: AtomicU64,
    first_submit_begin: AtomicU64,
    last_submit_end: AtomicU64,
    present_call: AtomicU64,
    present_end: AtomicU64,
    pso_wait_us: AtomicU64,
    bink_us: AtomicU64,
    tex_drain_us: AtomicU64,
    rt_compact_count: AtomicU32,
    draws: AtomicU32,
    fg_state: AtomicU32,
    submits: AtomicU32,
    max_submit_us: AtomicU32,
    mips_pre_us: AtomicU64,
    mips_us: AtomicU64,
    m6_drop_us: AtomicU64,
    ds_wait_us: AtomicU64,
    mips_deferred: AtomicU32,
}

impl AtomicFlightSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            present_id: AtomicU64::new(0),
            prev_present_end: AtomicU64::new(0),
            phases_begin: AtomicU64::new(0),
            first_subrender_task: AtomicU64::new(0),
            first_submit_begin: AtomicU64::new(0),
            last_submit_end: AtomicU64::new(0),
            present_call: AtomicU64::new(0),
            present_end: AtomicU64::new(0),
            pso_wait_us: AtomicU64::new(0),
            bink_us: AtomicU64::new(0),
            tex_drain_us: AtomicU64::new(0),
            rt_compact_count: AtomicU32::new(0),
            draws: AtomicU32::new(0),
            fg_state: AtomicU32::new(0),
            submits: AtomicU32::new(0),
            max_submit_us: AtomicU32::new(0),
            mips_pre_us: AtomicU64::new(0),
            mips_us: AtomicU64::new(0),
            m6_drop_us: AtomicU64::new(0),
            ds_wait_us: AtomicU64::new(0),
            mips_deferred: AtomicU32::new(0),
        }
    }

    fn write(&self, f: &FlightFrame) {
        let s = self.seq.load(Ordering::Relaxed);
        let writing = s.wrapping_add(1) | 1;
        self.seq.store(writing, Ordering::Release);
        fence(Ordering::Release);
        self.present_id.store(f.present_id, Ordering::Relaxed);
        self.prev_present_end.store(f.prev_present_end, Ordering::Relaxed);
        self.phases_begin.store(f.phases_begin, Ordering::Relaxed);
        self.first_subrender_task.store(f.first_subrender_task, Ordering::Relaxed);
        self.first_submit_begin.store(f.first_submit_begin, Ordering::Relaxed);
        self.last_submit_end.store(f.last_submit_end, Ordering::Relaxed);
        self.present_call.store(f.present_call, Ordering::Relaxed);
        self.present_end.store(f.present_end, Ordering::Relaxed);
        self.pso_wait_us.store(f.pso_wait_us, Ordering::Relaxed);
        self.bink_us.store(f.bink_us, Ordering::Relaxed);
        self.tex_drain_us.store(f.tex_drain_us, Ordering::Relaxed);
        self.rt_compact_count.store(f.rt_compact_count, Ordering::Relaxed);
        self.draws.store(f.draws, Ordering::Relaxed);
        self.fg_state.store(f.fg_state, Ordering::Relaxed);
        self.submits.store(f.submits, Ordering::Relaxed);
        self.max_submit_us.store(f.max_submit_us, Ordering::Relaxed);
        self.mips_pre_us.store(f.mips_pre_us, Ordering::Relaxed);
        self.mips_us.store(f.mips_us, Ordering::Relaxed);
        self.m6_drop_us.store(f.m6_drop_us, Ordering::Relaxed);
        self.ds_wait_us.store(f.ds_wait_us, Ordering::Relaxed);
        self.mips_deferred.store(f.mips_deferred, Ordering::Relaxed);
        self.seq.store(writing.wrapping_add(1), Ordering::Release);
    }

    fn read(&self) -> Option<FlightFrame> {
        for _ in 0..4 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 || (s1 & 1) != 0 {
                continue;
            }
            let frame = FlightFrame {
                present_id: self.present_id.load(Ordering::Relaxed),
                prev_present_end: self.prev_present_end.load(Ordering::Relaxed),
                phases_begin: self.phases_begin.load(Ordering::Relaxed),
                first_subrender_task: self.first_subrender_task.load(Ordering::Relaxed),
                first_submit_begin: self.first_submit_begin.load(Ordering::Relaxed),
                last_submit_end: self.last_submit_end.load(Ordering::Relaxed),
                present_call: self.present_call.load(Ordering::Relaxed),
                present_end: self.present_end.load(Ordering::Relaxed),
                pso_wait_us: self.pso_wait_us.load(Ordering::Relaxed),
                bink_us: self.bink_us.load(Ordering::Relaxed),
                tex_drain_us: self.tex_drain_us.load(Ordering::Relaxed),
                rt_compact_count: self.rt_compact_count.load(Ordering::Relaxed),
                draws: self.draws.load(Ordering::Relaxed),
                fg_state: self.fg_state.load(Ordering::Relaxed),
                submits: self.submits.load(Ordering::Relaxed),
                max_submit_us: self.max_submit_us.load(Ordering::Relaxed),
                mips_pre_us: self.mips_pre_us.load(Ordering::Relaxed),
                mips_us: self.mips_us.load(Ordering::Relaxed),
                m6_drop_us: self.m6_drop_us.load(Ordering::Relaxed),
                ds_wait_us: self.ds_wait_us.load(Ordering::Relaxed),
                mips_deferred: self.mips_deferred.load(Ordering::Relaxed),
            };
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(frame);
            }
        }
        None
    }
}

/// Fixed-size 64-frame lock-free ring buffer.
pub struct LockFreeFlightRing {
    write_cursor: AtomicU64,
    slots: [AtomicFlightSlot; RING_LEN],
}

impl LockFreeFlightRing {
    pub const fn new() -> Self {
        Self {
            write_cursor: AtomicU64::new(0),
            slots: [const { AtomicFlightSlot::new() }; RING_LEN],
        }
    }

    /// Publishes one completed frame into the next ring slot without locking or allocating.
    pub fn push(&self, frame: &FlightFrame) {
        let idx = self.write_cursor.fetch_add(1, Ordering::AcqRel);
        self.slots[(idx as usize) & RING_MASK].write(frame);
    }

    /// Copies up to 64 recent frames in chronological order into `out` without allocating.
    pub fn snapshot(&self, out: &mut [FlightFrame; RING_LEN]) -> usize {
        let end = self.write_cursor.load(Ordering::Acquire);
        let start = end.saturating_sub(RING_LEN as u64);
        let mut count = 0;
        for seq in start..end {
            if let Some(frame) = self.slots[(seq as usize) & RING_MASK].read() {
                out[count] = frame;
                count += 1;
            }
        }
        count
    }
}

impl Default for LockFreeFlightRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Snapshot dispatched to the background writer thread.
#[derive(Clone, Copy)]
pub struct DumpBatch {
    pub trigger_present_id: u64,
    pub reason: TriggerReason,
    pub freq: u64,
    pub suppressed: u64,
    pub len: usize,
    pub frames: [FlightFrame; RING_LEN],
}

impl Default for DumpBatch {
    fn default() -> Self {
        Self {
            trigger_present_id: 0,
            reason: TriggerReason::None,
            freq: 1,
            suppressed: 0,
            len: 0,
            frames: [FlightFrame::default(); RING_LEN],
        }
    }
}

// Lock-free 2-slot async dump mailbox (zero heap alloc on hot path or trigger path).
const MAILBOX_SLOTS: usize = 2;
const SLOT_EMPTY: u8 = 0;
const SLOT_WRITING: u8 = 1;
const SLOT_READY: u8 = 2;

struct DumpSlot {
    state: AtomicU8,
    batch: UnsafeCell<DumpBatch>,
}

// SAFETY: access to `batch` is strictly serialized by atomic `state` transitions:
// producer owns `batch` exclusively while `SLOT_WRITING`, consumer owns it while `SLOT_READY`.
unsafe impl Sync for DumpSlot {}

impl DumpSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            batch: UnsafeCell::new(DumpBatch {
                trigger_present_id: 0,
                reason: TriggerReason::None,
                freq: 1,
                suppressed: 0,
                len: 0,
                frames: [FlightFrame {
                    present_id: 0,
                    prev_present_end: 0,
                    phases_begin: 0,
                    first_subrender_task: 0,
                    first_submit_begin: 0,
                    last_submit_end: 0,
                    present_call: 0,
                    present_end: 0,
                    pso_wait_us: 0,
                    bink_us: 0,
                    tex_drain_us: 0,
                    rt_compact_count: 0,
                    draws: 0,
                    fg_state: 0,
                    submits: 0,
                    max_submit_us: 0,
                    mips_pre_us: 0,
                    mips_us: 0,
                    m6_drop_us: 0,
                    ds_wait_us: 0,
                    mips_deferred: 0,
                }; RING_LEN],
            }),
        }
    }
}

static DUMP_MAILBOX: [DumpSlot; MAILBOX_SLOTS] = [const { DumpSlot::new() }; MAILBOX_SLOTS];
static DUMP_WORKER: OnceLock<Option<Thread>> = OnceLock::new();
static DUMP_ENABLED: AtomicBool = AtomicBool::new(false);
static LAST_DUMP_QPC: AtomicU64 = AtomicU64::new(0);
static SUPPRESSED_DUMPS: AtomicU64 = AtomicU64::new(0);
static DROPPED_DUMPS: AtomicU64 = AtomicU64::new(0);
static COMPLETED_DUMPS: AtomicU64 = AtomicU64::new(0);

/// Parsed `LARP_FLIGHT_RECORDER` mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecorderMode {
    Off,
    Log,
    File(PathBuf),
}

pub fn parse_mode(raw: Option<&str>) -> RecorderMode {
    let Some(v) = raw.map(str::trim) else {
        return RecorderMode::Off;
    };
    if v.is_empty()
        || v == "0"
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
    {
        return RecorderMode::Off;
    }
    if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") {
        return RecorderMode::Log;
    }
    if v.contains('/') || v.contains('\\') || v.contains('.') {
        return RecorderMode::File(PathBuf::from(v));
    }
    tracing::warn!(value = v, "LARP_FLIGHT_RECORDER: expected 0, 1, or a file path; disabled");
    RecorderMode::Off
}

/// Initializes the flight recorder from `LARP_FLIGHT_RECORDER` (call once at startup).
pub fn init() {
    let mode = parse_mode(std::env::var("LARP_FLIGHT_RECORDER").ok().as_deref());
    if mode == RecorderMode::Off {
        return;
    }
    let _ = qpc_freq();
    DUMP_ENABLED.store(true, Ordering::Release);
    let _ = DUMP_WORKER.get_or_init(|| {
        let mode_for_thread = mode.clone();
        match std::thread::Builder::new().name("larp-flight-rec".into()).spawn(move || {
            dump_worker_loop(mode_for_thread);
        }) {
            Ok(handle) => {
                tracing::info!(?mode, "flight recorder: armed (64-frame lock-free ring, trigger >33.5ms gap or >20.0ms pre-submit)");
                Some(handle.thread().clone())
            }
            Err(e) => {
                DUMP_ENABLED.store(false, Ordering::Release);
                tracing::warn!("flight recorder: could not start writer thread: {e}");
                None
            }
        }
    });
}

/// Whether asynchronous flight-recorder ring dumps are enabled (`LARP_FLIGHT_RECORDER=1|<path>`).
#[inline]
pub fn enabled() -> bool {
    DUMP_ENABLED.load(Ordering::Relaxed)
}

fn dump_worker_loop(mode: RecorderMode) {
    loop {
        let mut did_work = false;
        for slot in &DUMP_MAILBOX {
            if slot.state.load(Ordering::Acquire) == SLOT_READY {
                // SAFETY: `SLOT_READY` grants exclusive read ownership to the single worker.
                let batch = unsafe { *slot.batch.get() };
                slot.state.store(SLOT_EMPTY, Ordering::Release);
                write_dump(&mode, &batch);
                COMPLETED_DUMPS.fetch_add(1, Ordering::Relaxed);
                did_work = true;
            }
        }
        if !did_work {
            std::thread::park();
        }
    }
}

/// Formats a flight-recorder dump into human-readable lines.
pub fn format_dump(batch: &DumpBatch) -> String {
    let mut out = String::with_capacity(batch.len * 160 + 160);
    let _ = std::fmt::Write::write_fmt(
        &mut out,
        format_args!(
            "flight recorder dump: present_id={} reason={} frames={} suppressed={}\n\
             present_id,gap_ms,pre_submit_ms,phases_ms,first_task_ms,submits,max_submit_ms,present_ms,pso_ms,bink_ms,tex_drain_ms,rt_compact,draws,fg,mips_pre_ms,mips_ms,m6_drop_ms,ds_wait_ms,mips_defer\n",
            batch.trigger_present_id,
            batch.reason.label(),
            batch.len,
            batch.suppressed,
        ),
    );
    let freq = batch.freq.max(1);
    for f in &batch.frames[..batch.len] {
        let base = f.prev_present_end;
        let rel_ms = |q: u64| -> f64 {
            if base == 0 || q == 0 {
                -1.0
            } else if q >= base {
                qpc_to_us(q - base, freq) as f64 / 1000.0
            } else {
                -(qpc_to_us(base - q, freq) as f64 / 1000.0)
            }
        };
        let gap_ms = f.frame_gap_us(freq) as f64 / 1000.0;
        let pre_ms = f.pre_submit_gap_us(freq) as f64 / 1000.0;
        let present_ms = if f.present_call != 0 && f.present_end >= f.present_call {
            qpc_to_us(f.present_end - f.present_call, freq) as f64 / 1000.0
        } else {
            -1.0
        };
        let _ = std::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "{},{:.2},{:.2},{:.2},{:.2},{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{:.2},{:.2},{:.2},{:.2},{}\n",
                f.present_id,
                gap_ms,
                pre_ms,
                rel_ms(f.phases_begin),
                rel_ms(f.first_subrender_task),
                f.submits,
                f.max_submit_us as f64 / 1000.0,
                present_ms,
                f.pso_wait_us as f64 / 1000.0,
                f.bink_us as f64 / 1000.0,
                f.tex_drain_us as f64 / 1000.0,
                f.rt_compact_count,
                f.draws,
                format_fg_state(f.fg_state),
                f.mips_pre_us as f64 / 1000.0,
                f.mips_us as f64 / 1000.0,
                f.m6_drop_us as f64 / 1000.0,
                f.ds_wait_us as f64 / 1000.0,
                f.mips_deferred,
            ),
        );
    }
    out
}

fn write_dump(mode: &RecorderMode, batch: &DumpBatch) {
    let text = format_dump(batch);
    match mode {
        RecorderMode::Off => {}
        RecorderMode::Log => {
            tracing::warn!(target: "larp_core::flight", "{text}");
        }
        RecorderMode::File(path) => {
            let ok = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| {
                    f.write_all(text.as_bytes())?;
                    f.flush()
                });
            match ok {
                Ok(()) => tracing::warn!(
                    target: "larp_core::flight",
                    present_id = batch.trigger_present_id,
                    reason = batch.reason.label(),
                    frames = batch.len,
                    path = %path.display(),
                    "flight recorder: wrote 64-frame hitch dump"
                ),
                Err(e) => tracing::warn!(
                    target: "larp_core::flight",
                    error = %e,
                    path = %path.display(),
                    "flight recorder: file write failed; dump follows:\n{text}"
                ),
            }
        }
    }
}

/// Evaluates trigger + cooldown and dispatches to the background thread if ready.
fn maybe_dispatch_dump(ring: &LockFreeFlightRing, frame: &FlightFrame, freq: u64) {
    let reason = frame.trigger_reason(freq);
    if !reason.is_triggered() {
        return;
    }
    let now = frame.present_end;
    let last = LAST_DUMP_QPC.load(Ordering::Relaxed);
    if last != 0 && now >= last && qpc_to_us(now - last, freq) < DUMP_COOLDOWN_US {
        SUPPRESSED_DUMPS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if LAST_DUMP_QPC
        .compare_exchange(last, now.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        SUPPRESSED_DUMPS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let Some(worker) = DUMP_WORKER.get().and_then(|w| w.as_ref()) else {
        return;
    };
    for slot in &DUMP_MAILBOX {
        if slot
            .state
            .compare_exchange(SLOT_EMPTY, SLOT_WRITING, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let suppressed = SUPPRESSED_DUMPS.swap(0, Ordering::Relaxed) + DROPPED_DUMPS.swap(0, Ordering::Relaxed);
            // SAFETY: `SLOT_WRITING` grants exclusive write ownership to this producer.
            let dst = unsafe { &mut *slot.batch.get() };
            dst.trigger_present_id = frame.present_id;
            dst.reason = reason;
            dst.freq = freq;
            dst.suppressed = suppressed;
            dst.len = ring.snapshot(&mut dst.frames);
            slot.state.store(SLOT_READY, Ordering::Release);
            worker.unpark();
            return;
        }
    }
    DROPPED_DUMPS.fetch_add(1, Ordering::Relaxed);
}

// --- Lock-free in-flight frame accumulator ---

struct ActiveFrame {
    present_id: AtomicU64,
    prev_present_end: AtomicU64,
    phases_begin: AtomicU64,
    first_subrender_task: AtomicU64,
    first_submit_begin: AtomicU64,
    last_submit_end: AtomicU64,
    present_call: AtomicU64,
    bink_us: AtomicU64,
    tex_drain_us: AtomicU64,
    submits: AtomicU32,
    max_submit_us: AtomicU32,
    mips_pre_ticks: AtomicU64,
    mips_ticks: AtomicU64,
    m6_drop_ticks: AtomicU64,
    ds_wait_ticks: AtomicU64,
    mips_deferred: AtomicU32,
}

impl ActiveFrame {
    const fn new() -> Self {
        Self {
            present_id: AtomicU64::new(0),
            prev_present_end: AtomicU64::new(0),
            phases_begin: AtomicU64::new(0),
            first_subrender_task: AtomicU64::new(0),
            first_submit_begin: AtomicU64::new(0),
            last_submit_end: AtomicU64::new(0),
            present_call: AtomicU64::new(0),
            bink_us: AtomicU64::new(0),
            tex_drain_us: AtomicU64::new(0),
            submits: AtomicU32::new(0),
            max_submit_us: AtomicU32::new(0),
            mips_pre_ticks: AtomicU64::new(0),
            mips_ticks: AtomicU64::new(0),
            m6_drop_ticks: AtomicU64::new(0),
            ds_wait_ticks: AtomicU64::new(0),
            mips_deferred: AtomicU32::new(0),
        }
    }
}

static ACTIVE: ActiveFrame = ActiveFrame::new();
static RING: LockFreeFlightRing = LockFreeFlightRing::new();

// Always-on lightweight hitch counters (zero alloc, relaxed atomics).
static OVER_33MS: AtomicU64 = AtomicU64::new(0);
static PRE_SUBMIT_OVER_20MS: AtomicU64 = AtomicU64::new(0);
static MAX_FRAME_GAP_US: AtomicU64 = AtomicU64::new(0);
static MAX_PRE_SUBMIT_US: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_first(slot: &AtomicU64, now: u64) {
    if slot.load(Ordering::Relaxed) == 0 {
        let _ = slot.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
    }
}

/// Records `phases_begin` (first `run_phases_enter` of the current frame).
#[inline]
pub fn note_phases_begin() {
    if !enabled() {
        return;
    }
    if ACTIVE.phases_begin.load(Ordering::Relaxed) == 0 {
        record_first(&ACTIVE.phases_begin, qpc_now());
    }
}

/// Records `first_subrender_task` (first subrender worker task of the current frame).
#[inline]
pub fn note_subrender_task() {
    if !enabled() {
        return;
    }
    if ACTIVE.first_subrender_task.load(Ordering::Relaxed) == 0 {
        record_first(&ACTIVE.first_subrender_task, qpc_now());
    }
}

/// Records the start of a `Host::submit` scope; returns the QPC start timestamp
/// for pairing with [`note_submit_end`]. Lightweight even when dumps are off so
/// `pre_submit_gap_ms > 20.0` counters stay live.
#[inline]
pub fn note_submit_begin() -> u64 {
    let first_unset = ACTIVE.first_submit_begin.load(Ordering::Relaxed) == 0;
    if !first_unset && !enabled() {
        return 0;
    }
    let now = qpc_now();
    if first_unset {
        record_first(&ACTIVE.first_submit_begin, now);
    }
    now
}

/// Records the end of a `Host::submit` scope paired with [`note_submit_begin`].
#[inline]
pub fn note_submit_end(start_qpc: u64) {
    ACTIVE.submits.fetch_add(1, Ordering::Relaxed);
    if !enabled() || start_qpc == 0 {
        return;
    }
    let end = qpc_now();
    ACTIVE.last_submit_end.fetch_max(end, Ordering::Relaxed);
    let dur_us = qpc_to_us(end.saturating_sub(start_qpc), qpc_freq()).min(u64::from(u32::MAX)) as u32;
    ACTIVE.max_submit_us.fetch_max(dur_us, Ordering::Relaxed);
}

/// Records `present_call` immediately before `IDXGISwapChain::Present`.
#[inline(never)]
pub fn note_present_call() {
    ACTIVE.present_call.store(qpc_now(), Ordering::Relaxed);
}

static LAST_CPU_US: AtomicU32 = AtomicU32::new(0);

pub fn last_cpu_ms() -> f32 {
    LAST_CPU_US.load(Ordering::Relaxed) as f32 / 1000.0
}

fn cpu_us(prev: u64, call: u64, freq: u64) -> u32 {
    if prev != 0 && call > prev {
        qpc_to_us(call - prev, freq).min(u64::from(u32::MAX)) as u32
    } else {
        0
    }
}

#[test]
fn cpu_duration_excludes_the_present_wait_and_needs_a_previous_end() {
    assert_eq!(cpu_us(0, 42_000, 1_000_000), 0);
    assert_eq!(cpu_us(1_000, 0, 1_000_000), 0);
    assert_eq!(cpu_us(1_000, 42_000, 1_000_000), 41_000);
    assert_eq!(cpu_us(1, u64::MAX, 1_000_000), u32::MAX);
}

/// Accumulates microseconds spent in `texevents::take()` during the current frame.
#[inline]
pub fn add_tex_drain_us(us: u64) {
    if us != 0 {
        ACTIVE.tex_drain_us.fetch_add(us, Ordering::Relaxed);
    }
}

/// Accumulates microseconds spent in Bink DLL/upload work during the current frame.
#[inline]
pub fn add_bink_us(us: u64) {
    if us != 0 {
        ACTIVE.bink_us.fetch_add(us, Ordering::Relaxed);
    }
}

fn ticks_since(began_qpc: u64) -> u64 {
    qpc_now().saturating_sub(began_qpc)
}

/// Completed presents so far (`0` during initial boot before the first present).
#[inline]
pub fn present_count() -> u64 {
    ACTIVE.present_id.load(Ordering::Relaxed)
}

/// Accumulates one mip residency pass begun at `began_qpc`: into the frame's
/// total, and into its pre-submit part while the frame has submitted nothing.
/// Returns the pass duration in microseconds.
#[inline]
pub fn add_mips_since(began_qpc: u64) -> u64 {
    let ticks = ticks_since(began_qpc);
    ACTIVE.mips_ticks.fetch_add(ticks, Ordering::Relaxed);
    if ACTIVE.first_submit_begin.load(Ordering::Relaxed) == 0 {
        ACTIVE.mips_pre_ticks.fetch_add(ticks, Ordering::Relaxed);
    }
    qpc_to_us(ticks, qpc_freq())
}

/// Records one pending mip job deferred to the next frame by the render-thread budget.
#[inline]
pub fn note_mips_deferred() {
    ACTIVE.mips_deferred.fetch_add(1, Ordering::Relaxed);
}

/// Accumulates a release of readback backings begun at `began_qpc`.
#[inline]
pub fn add_m6_drop_since(began_qpc: u64) {
    ACTIVE.m6_drop_ticks.fetch_add(ticks_since(began_qpc), Ordering::Relaxed);
}

/// Accumulates a sleep on a storage status begun at `began_qpc`.
#[inline]
pub fn add_ds_wait_since(began_qpc: u64) {
    ACTIVE.ds_wait_ticks.fetch_add(ticks_since(began_qpc), Ordering::Relaxed);
}

/// Finalizes the frame at `present_end`, updates lightweight hitch counters,
/// pushes into the lock-free 64-frame ring buffer, and triggers an async dump
/// when `LARP_FLIGHT_RECORDER` is enabled and either threshold trips.
pub fn on_present_end(now: u64, draws: u64, pso_wait_us: u64, rt_compact_count: u32, fg_state: u32) {
    let freq = qpc_freq();
    let present_id = ACTIVE.present_id.fetch_add(1, Ordering::Relaxed) + 1;
    let prev_present_end = ACTIVE.prev_present_end.swap(now, Ordering::AcqRel);
    let take_before_now = |slot: &AtomicU64| -> u64 {
        let v = slot.swap(0, Ordering::AcqRel);
        if v > now {
            // Timestamp belongs to frame N+1 (pipelined thread crossed `now`): restore it if unset.
            let _ = slot.compare_exchange(0, v, Ordering::AcqRel, Ordering::Relaxed);
            0
        } else {
            v
        }
    };
    let first_submit_begin = take_before_now(&ACTIVE.first_submit_begin);
    let phases_begin = take_before_now(&ACTIVE.phases_begin);
    let first_subrender_task = take_before_now(&ACTIVE.first_subrender_task);
    let last_submit_end = ACTIVE.last_submit_end.swap(0, Ordering::Relaxed);
    let present_call = take_before_now(&ACTIVE.present_call);
    LAST_CPU_US.store(cpu_us(prev_present_end, present_call, freq), Ordering::Relaxed);
    let bink_us = ACTIVE.bink_us.swap(0, Ordering::Relaxed);
    let tex_drain_us = ACTIVE.tex_drain_us.swap(0, Ordering::Relaxed);
    let submits = ACTIVE.submits.swap(0, Ordering::Relaxed);
    let max_submit_us = ACTIVE.max_submit_us.swap(0, Ordering::Relaxed);
    let mips_pre_us = qpc_to_us(ACTIVE.mips_pre_ticks.swap(0, Ordering::Relaxed), freq);
    let mips_us = qpc_to_us(ACTIVE.mips_ticks.swap(0, Ordering::Relaxed), freq);
    let m6_drop_us = qpc_to_us(ACTIVE.m6_drop_ticks.swap(0, Ordering::Relaxed), freq);
    let ds_wait_us = qpc_to_us(ACTIVE.ds_wait_ticks.swap(0, Ordering::Relaxed), freq);
    let mips_deferred = ACTIVE.mips_deferred.swap(0, Ordering::Relaxed);

    let frame = FlightFrame {
        present_id,
        prev_present_end,
        phases_begin,
        first_subrender_task,
        first_submit_begin,
        last_submit_end,
        present_call,
        present_end: now,
        pso_wait_us,
        bink_us,
        tex_drain_us,
        rt_compact_count,
        draws: draws.min(u64::from(u32::MAX)) as u32,
        fg_state,
        submits,
        max_submit_us,
        mips_pre_us,
        mips_us,
        m6_drop_us,
        ds_wait_us,
        mips_deferred,
    };

    if prev_present_end != 0 {
        let gap_us = frame.frame_gap_us(freq);
        let pre_us = frame.pre_submit_gap_us(freq);
        MAX_FRAME_GAP_US.fetch_max(gap_us, Ordering::Relaxed);
        MAX_PRE_SUBMIT_US.fetch_max(pre_us, Ordering::Relaxed);
        if gap_us > FRAME_GAP_TRIGGER_US {
            OVER_33MS.fetch_add(1, Ordering::Relaxed);
        }
        if pre_us > PRE_SUBMIT_TRIGGER_US {
            PRE_SUBMIT_OVER_20MS.fetch_add(1, Ordering::Relaxed);
        }
    }

    if enabled() {
        RING.push(&frame);
        maybe_dispatch_dump(&RING, &frame, freq);
    }
}

/// Lightweight always-on hitch counters for driving telemetry:
/// `[over_33ms, pre_submit_over_20ms, max_frame_gap_us, max_pre_submit_us, dumps_completed]`.
pub fn driving_counts() -> [u64; 5] {
    [
        OVER_33MS.load(Ordering::Relaxed),
        PRE_SUBMIT_OVER_20MS.load(Ordering::Relaxed),
        MAX_FRAME_GAP_US.load(Ordering::Relaxed),
        MAX_PRE_SUBMIT_US.load(Ordering::Relaxed),
        COMPLETED_DUMPS.load(Ordering::Relaxed),
    ]
}

// --- Always-on lightweight Bink duration & staging pool telemetry ---

static BINK_SIGHTINGS: AtomicU64 = AtomicU64::new(0);
static BINK_CALLS: AtomicU64 = AtomicU64::new(0);
static BINK_INIT_US: AtomicU64 = AtomicU64::new(0);
static BINK_DECODE_US: AtomicU64 = AtomicU64::new(0);
static BINK_WAIT_US: AtomicU64 = AtomicU64::new(0);
static BINK_UPLOAD_US: AtomicU64 = AtomicU64::new(0);
static BINK_MAX_US: AtomicU64 = AtomicU64::new(0);
static BINK_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static BINK_POOL_MISSES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BinkSnapshot {
    pub sightings: u64,
    pub calls: u64,
    pub init_us: u64,
    pub decode_us: u64,
    pub wait_us: u64,
    pub upload_us: u64,
    pub max_us: u64,
    pub pool_hits: u64,
    pub pool_misses: u64,
}

#[inline]
pub fn record_bink_init(us: u64) {
    BINK_SIGHTINGS.fetch_add(1, Ordering::Relaxed);
    BINK_INIT_US.fetch_add(us, Ordering::Relaxed);
    BINK_MAX_US.fetch_max(us, Ordering::Relaxed);
    add_bink_us(us);
}

#[inline]
pub fn record_bink_decode(us: u64) {
    BINK_CALLS.fetch_add(1, Ordering::Relaxed);
    BINK_DECODE_US.fetch_add(us, Ordering::Relaxed);
    BINK_MAX_US.fetch_max(us, Ordering::Relaxed);
    add_bink_us(us);
}

#[inline]
pub fn record_bink_wait(us: u64) {
    BINK_CALLS.fetch_add(1, Ordering::Relaxed);
    BINK_WAIT_US.fetch_add(us, Ordering::Relaxed);
    BINK_MAX_US.fetch_max(us, Ordering::Relaxed);
    add_bink_us(us);
}

#[inline]
pub fn record_bink_upload(us: u64) {
    BINK_UPLOAD_US.fetch_add(us, Ordering::Relaxed);
    BINK_MAX_US.fetch_max(us, Ordering::Relaxed);
    add_bink_us(us);
}

#[inline]
pub fn record_bink_pool(hit: bool) {
    if hit {
        BINK_POOL_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        BINK_POOL_MISSES.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn bink_snapshot() -> BinkSnapshot {
    BinkSnapshot {
        sightings: BINK_SIGHTINGS.load(Ordering::Relaxed),
        calls: BINK_CALLS.load(Ordering::Relaxed),
        init_us: BINK_INIT_US.load(Ordering::Relaxed),
        decode_us: BINK_DECODE_US.load(Ordering::Relaxed),
        wait_us: BINK_WAIT_US.load(Ordering::Relaxed),
        upload_us: BINK_UPLOAD_US.load(Ordering::Relaxed),
        max_us: BINK_MAX_US.load(Ordering::Relaxed),
        pool_hits: BINK_POOL_HITS.load(Ordering::Relaxed),
        pool_misses: BINK_POOL_MISSES.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREQ_10MHZ: u64 = 10_000_000; // 10,000 ticks/ms (standard Windows QPC)

    fn ticks(ms: f64) -> u64 {
        (ms * 10_000.0).round() as u64
    }

    #[test]
    fn triggers_on_pre_submit_gap_over_20ms_even_when_every_submit_is_under_5ms() {
        let base = ticks(1000.0);
        let f = FlightFrame {
            present_id: 42,
            prev_present_end: base,
            phases_begin: base + ticks(1.0),
            first_subrender_task: base + ticks(2.0),
            first_submit_begin: base + ticks(24.5), // 24.5 ms pre-submit blind spot
            last_submit_end: base + ticks(28.5),    // 4.0 ms total submit span
            present_call: base + ticks(28.8),
            present_end: base + ticks(29.2),        // total frame gap 29.2 ms (< 33.3 ms!)
            submits: 4,
            max_submit_us: 3_200,                   // 3.2 ms (< 5 ms!)
            draws: 6500,
            ..FlightFrame::default()
        };
        assert!(f.frame_gap_us(FREQ_10MHZ) < FRAME_GAP_TRIGGER_US);
        assert!(f.pre_submit_gap_us(FREQ_10MHZ) > PRE_SUBMIT_TRIGGER_US);
        assert!(f.max_submit_us < 5_000);
        assert_eq!(f.trigger_reason(FREQ_10MHZ), TriggerReason::PreSubmitGap);

        let ring = LockFreeFlightRing::new();
        ring.push(&f);
        let mut out = [FlightFrame::default(); RING_LEN];
        let n = ring.snapshot(&mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0], f);

        let batch = DumpBatch {
            trigger_present_id: f.present_id,
            reason: f.trigger_reason(FREQ_10MHZ),
            freq: FREQ_10MHZ,
            suppressed: 0,
            len: n,
            frames: out,
        };
        let text = format_dump(&batch);
        assert!(text.contains("reason=pre_submit_gap>20.0ms"));
        assert!(text.contains("42,29.20,24.50"));
    }

    #[test]
    fn a_dump_row_names_the_mip_readback_and_storage_time_of_its_frame() {
        let mut batch = DumpBatch { len: 1, freq: FREQ_10MHZ, ..DumpBatch::default() };
        batch.frames[0] = FlightFrame {
            mips_pre_us: 19_830,
            mips_us: 21_040,
            m6_drop_us: 8_800,
            ds_wait_us: 1_250,
            mips_deferred: 3,
            ..FlightFrame::default()
        };
        let text = format_dump(&batch);
        let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split(',').collect()).collect();
        assert_eq!(rows[0].len(), rows[1].len());
        let last = rows[0].len() - 5;
        assert_eq!(rows[0][last..], ["mips_pre_ms", "mips_ms", "m6_drop_ms", "ds_wait_ms", "mips_defer"]);
        assert_eq!(rows[1][last..], ["19.83", "21.04", "8.80", "1.25", "3"]);
    }

    #[test]
    fn spans_go_to_the_frame_they_ran_in_and_only_mips_before_its_first_submit_are_pre_submit() {
        let ago = |ms: u64| qpc_now() - qpc_freq() * ms / 1000;
        let newest = || RING.slots[(RING.write_cursor.load(Ordering::Acquire) - 1) as usize & RING_MASK].read().unwrap();
        DUMP_ENABLED.store(true, Ordering::Release);
        on_present_end(qpc_now(), 0, 0, 0, 0);
        add_mips_since(ago(40));
        note_submit_begin();
        add_mips_since(ago(200));
        add_m6_drop_since(ago(30));
        add_ds_wait_since(ago(60));
        note_mips_deferred();
        on_present_end(qpc_now(), 0, 0, 0, 0);
        let busy = newest();
        on_present_end(qpc_now(), 0, 0, 0, 0);
        let idle = newest();
        DUMP_ENABLED.store(false, Ordering::Release);
        assert!((40_000..200_000).contains(&busy.mips_pre_us), "{busy:?}");
        assert!(busy.mips_us >= busy.mips_pre_us + 200_000, "{busy:?}");
        assert!(busy.m6_drop_us >= 30_000 && busy.ds_wait_us >= 60_000, "{busy:?}");
        assert_eq!(busy.mips_deferred, 1);
        assert_eq!([idle.mips_pre_us, idle.mips_us, idle.m6_drop_us, idle.ds_wait_us], [0; 4]);
        assert_eq!(idle.mips_deferred, 0);
    }

    #[test]
    fn threshold_boundaries_distinguish_frame_gap_pre_submit_both_and_none() {
        let base = ticks(500.0);
        // Exact boundaries (<= 33.5 ms and <= 20.0 ms) and steady 30.0 fps (33.333 ms) must not trigger.
        let at_edge = FlightFrame {
            present_id: 1,
            prev_present_end: base,
            first_submit_begin: base + ticks(20.0),
            present_end: base + ticks(33.5),
            ..FlightFrame::default()
        };
        assert_eq!(at_edge.trigger_reason(FREQ_10MHZ), TriggerReason::None);

        // Steady 30 fps sequence (33,333 us/frame, e.g. Bink movie or 2x FG at 60 Hz): zero false triggers.
        for i in 0..10u64 {
            let start = base + i * 333_333;
            let f30 = FlightFrame {
                present_id: i + 10,
                prev_present_end: start,
                first_submit_begin: start + ticks(12.0),
                present_end: start + 333_333,
                ..FlightFrame::default()
            };
            assert_eq!(f30.trigger_reason(FREQ_10MHZ), TriggerReason::None, "30 fps frame {i} must not false-trigger");
        }

        // First frame (prev_present_end == 0) never triggers.
        let first = FlightFrame {
            present_id: 1,
            prev_present_end: 0,
            first_submit_begin: ticks(50.0),
            present_end: ticks(100.0),
            ..FlightFrame::default()
        };
        assert_eq!(first.trigger_reason(FREQ_10MHZ), TriggerReason::None);

        // Frame gap > 33.3 ms with small pre-submit triggers FrameGap only.
        let frame_only = FlightFrame {
            present_id: 2,
            prev_present_end: base,
            first_submit_begin: base + ticks(5.0),
            present_end: base + ticks(34.0),
            ..FlightFrame::default()
        };
        assert_eq!(frame_only.trigger_reason(FREQ_10MHZ), TriggerReason::FrameGap);

        // Both > 33.3 ms and > 20.0 ms triggers Both.
        let both = FlightFrame {
            present_id: 3,
            prev_present_end: base,
            first_submit_begin: base + ticks(25.0),
            present_end: base + ticks(40.0),
            ..FlightFrame::default()
        };
        assert_eq!(both.trigger_reason(FREQ_10MHZ), TriggerReason::Both);
    }

    #[test]
    fn lock_free_ring_buffer_wraps_at_64_frames_in_chronological_order() {
        let ring = LockFreeFlightRing::new();
        for id in 1..=100u64 {
            ring.push(&FlightFrame {
                present_id: id,
                draws: id as u32 * 10,
                ..FlightFrame::default()
            });
        }
        let mut out = [FlightFrame::default(); RING_LEN];
        let n = ring.snapshot(&mut out);
        assert_eq!(n, RING_LEN);
        for (i, frame) in out.iter().enumerate() {
            let expected_id = 37 + i as u64;
            assert_eq!(frame.present_id, expected_id);
            assert_eq!(frame.draws, expected_id as u32 * 10);
        }
    }

    #[test]
    fn parse_mode_and_fg_state_format() {
        assert_eq!(parse_mode(None), RecorderMode::Off);
        assert_eq!(parse_mode(Some("")), RecorderMode::Off);
        assert_eq!(parse_mode(Some("0")), RecorderMode::Off);
        assert_eq!(parse_mode(Some("OFF")), RecorderMode::Off);
        assert_eq!(parse_mode(Some("1")), RecorderMode::Log);
        assert_eq!(parse_mode(Some("true")), RecorderMode::Log);
        assert_eq!(parse_mode(Some("2")), RecorderMode::Off);
        assert_eq!(parse_mode(Some("C:\\temp\\flight.csv")), RecorderMode::File(PathBuf::from("C:\\temp\\flight.csv")));

        assert_eq!(format_fg_state(encode_fg_state(0, false, 0, false, 0)), "off");
        assert_eq!(format_fg_state(encode_fg_state(1, true, 1, true, 0)), "sl:on:2x:tag");
        assert_eq!(format_fg_state(encode_fg_state(1, true, 1, false, 2)), "sl:on:2x:untag2");
        assert_eq!(format_fg_state(encode_fg_state(1, false, 0, false, 3)), "sl:off:untag3");
    }

    #[test]
    fn bink_telemetry_tracks_all_categories_and_max() {
        let before = bink_snapshot();
        record_bink_init(120);
        record_bink_decode(450);
        record_bink_wait(30);
        record_bink_upload(980);
        record_bink_pool(true);
        record_bink_pool(false);
        let after = bink_snapshot();
        assert!(after.sightings >= before.sightings + 1);
        assert!(after.calls >= before.calls + 2);
        assert!(after.init_us >= before.init_us + 120);
        assert!(after.decode_us >= before.decode_us + 450);
        assert!(after.wait_us >= before.wait_us + 30);
        assert!(after.upload_us >= before.upload_us + 980);
        assert!(after.max_us >= 980);
        assert!(after.pool_hits >= before.pool_hits + 1);
        assert!(after.pool_misses >= before.pool_misses + 1);
    }
}
