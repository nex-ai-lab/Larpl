//! What our threads are waiting for when the title stops making frames.
//!
//! Each thread that waits at one of our locks or conditions notes what it
//! waits for in a slot of its own ([`doing`]: a word, an address or number,
//! and since when), and puts back what it noted before when the wait ends.
//! The noting is a few atomic stores, made only where a thread is about to
//! block (a lock found held, a condition waited on), so it costs nothing
//! on the paths that do not wait.
//!
//! A thread of ours ([`start`]) looks at the frame count once a second.
//! When no frame has begun for `LARP_STALL_S` seconds (20 by default) it
//! says, once per stall, every slot that is not idle: the
//! thread (its id and name), what it waits for, where, and for how long;
//! and the state of the locks it can look at without waiting (the guards'
//! and the journal's: held or free, and the thread that last took each).
//! One run stopped for 4 min 30 s with nothing said; this says who waits for
//! whom.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a thread is doing, as noted in its slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Doing {
    /// Nothing noted (running, or never waited).
    Nothing = 0,
    /// A kept thread with nothing to do (`crate::shadow`'s wide refresh).
    Idle,
    /// Waiting for the guards' lock (`crate::watch`).
    GuardsLock,
    /// Waiting for the write-watch journal's lock.
    JournalLock,
    /// Waiting to read title memory in place while the runtime changes its
    /// mapping (argument: the address).
    ReadingWait,
    /// The runtime waiting to change title memory's mapping until reads in
    /// place end (argument: the address).
    ChangeWait,
    /// Our handler of a write to a guarded block (argument: the address).
    Handler,
    /// Waiting for the card (a fence).
    CardWait,
    /// Waiting for the line of submissions sent ahead to move (a flight
    /// landed, joined, or the relay moved).
    LineWait,
    /// Waiting for the other threads' jobs of a wide refresh.
    WideWait,
    /// Waiting for a pipeline another thread makes.
    PipelineWait,
    /// Making a pipeline on this thread (a draw or dispatch waits for it).
    PipelineMake,
    CardSubmit,
}

impl Doing {
    fn from(n: u32) -> Doing {
        const ALL: [Doing; 13] = [
            Doing::Nothing,
            Doing::Idle,
            Doing::GuardsLock,
            Doing::JournalLock,
            Doing::ReadingWait,
            Doing::ChangeWait,
            Doing::Handler,
            Doing::CardWait,
            Doing::LineWait,
            Doing::WideWait,
            Doing::PipelineWait,
            Doing::PipelineMake,
            Doing::CardSubmit,
        ];
        ALL.get(n as usize).copied().unwrap_or(Doing::Nothing)
    }
}

/// Threads with a slot at most; later ones note nothing.
const SLOTS: usize = 256;

/// A cache line of its own: only its thread writes it, and a slot shared
/// a line with two others before (each store of one thread took the line
/// from the others).
#[repr(align(64))]
struct Slot {
    /// The thread's id (0: free).
    thread: AtomicU32,
    what: AtomicU32,
    arg: AtomicU64,
    /// Milliseconds since the process's clock began, as [`COARSE`] had it.
    since: AtomicU64,
    /// Coarse timestamp when this thread last took the shared journal read lock,
    /// kept in its private cache line to avoid bouncing [`TAKER`] across readers.
    journal_at: AtomicU64,
    /// Notes made ([`doing`]) and locks taken ([`took`]) by the thread
    /// (diagnostics; only the thread itself counts, with a plain store).
    #[cfg(feature = "diagnostics")]
    counts: [AtomicU64; 2],
}

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        thread: AtomicU32::new(0),
        what: AtomicU32::new(0),
        arg: AtomicU64::new(0),
        since: AtomicU64::new(0),
        journal_at: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        counts: [const { AtomicU64::new(0) }; 2],
    }
}; SLOTS];

/// The process's clock in milliseconds ([`now_ms`]) as the thread that
/// watches for stalls last read it (every 100 ms): what a note stores,
/// with no clock read of its own. One run: 8,346 notes and 26,239 locks
/// taken a frame, each with a read of the clock.
static COARSE: AtomicU64 = AtomicU64::new(0);

/// [`COARSE`], or the clock itself while nothing keeps it.
fn coarse() -> u64 {
    match COARSE.load(Relaxed) {
        0 => now_ms(),
        at => at,
    }
}
static TAKEN: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This thread's slot (`u32::MAX`: none yet; `SLOTS`: none left).
    static MINE: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn slot() -> Option<&'static Slot> {
    let i = MINE.try_with(|m| {
        if m.get() == u32::MAX {
            let i = TAKEN.fetch_add(1, Relaxed).min(SLOTS as u32);
            if (i as usize) < SLOTS {
                SLOT[i as usize].thread.store(thread_id(), Relaxed);
            }
            m.set(i);
        }
        m.get()
    });
    i.ok().and_then(|i| SLOT.get(i as usize))
}

/// What [`doing`] returns: puts the slot back as it was when dropped.
pub(crate) struct Noted {
    before: Option<(u32, u64, u64)>,
    /// The profiler's zone of it (`larp_tracy`).
    #[allow(dead_code)]
    zone: larp_tracy::Zone,
}

/// The profiler's zone of `what`.
fn zone(what: Doing) -> larp_tracy::Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return larp_tracy::Zone::off();
    }
    larp_tracy::Zone::at(match what {
        Doing::Nothing => return larp_tracy::Zone::off(),
        Doing::Idle => at!("idle"),
        Doing::GuardsLock => at!("wait: the guards' lock"),
        Doing::JournalLock => at!("wait: the write-watch journal's lock"),
        Doing::ReadingWait => at!("wait: reading in place while the mapping changes"),
        Doing::ChangeWait => at!("wait: a mapping change until reads in place end"),
        Doing::Handler => at!("guard fault: a write to a guarded block"),
        Doing::CardWait => at!("wait: the card (a fence)"),
        Doing::LineWait => at!("wait: the line of flights"),
        Doing::WideWait => at!("wait: the other threads' refresh jobs"),
        Doing::PipelineWait => at!("pipeline: wait for another thread's"),
        Doing::PipelineMake => at!("pipeline: make here"),
        Doing::CardSubmit => at!("submit: lists to the card's driver"),
    })
}

impl Drop for Noted {
    fn drop(&mut self) {
        if let (Some((what, arg, since)), Some(s)) = (self.before, slot()) {
            s.what.store(what, Relaxed);
            s.arg.store(arg, Relaxed);
            s.since.store(since, Relaxed);
        }
    }
}

/// Notes in this thread's slot that it is doing `what` (at `arg`) until
/// what this returns is dropped: plain stores into the thread's own cache
/// line, the time from [`COARSE`].
pub(crate) fn doing(what: Doing, arg: u64) -> Noted {
    let zone = zone(what);
    let Some(s) = slot() else {
        return Noted { before: None, zone };
    };
    #[cfg(feature = "diagnostics")]
    s.counts[0].store(s.counts[0].load(Relaxed) + 1, Relaxed);
    let before = (s.what.load(Relaxed), s.arg.load(Relaxed), s.since.load(Relaxed));
    s.arg.store(arg, Relaxed);
    s.since.store(noted_since(Doing::from(before.0), before.2, what, coarse()), Relaxed);
    s.what.store(what as u32, Relaxed);
    Noted { before: Some(before), zone }
}

/// Diagnostics: notes made ([`doing`]) and locks taken ([`took`]) since
/// the last call, all threads: summed from the slots.
#[cfg(feature = "diagnostics")]
pub(crate) fn notes() -> [u64; 2] {
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    std::array::from_fn(|i| {
        let all: u64 = SLOT[..taken].iter().map(|s| s.counts[i].load(Relaxed)).sum();
        all.saturating_sub(LAST[i].swap(all, Relaxed))
    })
}

/// Cache-line-isolated record of the thread that last took an exclusive lock
/// of [`crate::watch`] (0 the guards', 1 the journal's) and when ([`COARSE`]).
#[repr(align(64))]
pub(crate) struct Taker([AtomicU64; 2]);

pub(crate) static TAKER: [Taker; 2] = [const { Taker([const { AtomicU64::new(0) }; 2]) }; 2];

/// This thread took exclusive lock `which` of [`TAKER`]. Stored only where it
/// changes: a thread that takes the lock again and again within the same
/// tenth of a second reads the line and leaves it shared.
pub(crate) fn took(which: usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(s) = slot() {
        s.counts[1].store(s.counts[1].load(Relaxed) + 1, Relaxed);
    }
    let (thread, at) = (u64::from(thread_id()), coarse());
    let entry = &TAKER[which].0;
    if entry[0].load(Relaxed) != thread {
        entry[0].store(thread, Relaxed);
    }
    if entry[1].load(Relaxed) != at {
        entry[1].store(at, Relaxed);
    }
}

/// This thread took the shared read lock of the journal (`which == 1`):
/// records the coarse timestamp in its own cache-padded [`Slot`] so concurrent
/// readers never bounce a shared [`TAKER`] cache line between cores.
pub(crate) fn took_shared(which: usize) {
    if let Some(s) = slot() {
        #[cfg(feature = "diagnostics")]
        s.counts[1].store(s.counts[1].load(Relaxed) + 1, Relaxed);
        if which == 1 {
            let at = coarse();
            if s.journal_at.load(Relaxed) != at {
                s.journal_at.store(at, Relaxed);
            }
            return;
        }
    }
    took(which);
}

/// The seconds without a new frame after which the stall is said
/// (`LARP_STALL_S`, 20 by default; 0: never).
fn after_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| parse_stall_s(std::env::var("LARP_STALL_S").ok().as_deref()))
}

/// `LARP_STALL_S`'s value in seconds, 20 when unset or not a number.
/// Trimmed like the other env numbers: `set LARP_STALL_S=0 && ...` in
/// cmd keeps the space.
fn parse_stall_s(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(20)
}

#[cfg(test)]
mod tests {
    use super::parse_stall_s;

    #[test]
    fn parse_stall_s_reads_a_padded_number_and_defaults_to_20() {
        assert_eq!(parse_stall_s(None), 20);
        assert_eq!(parse_stall_s(Some("30")), 30);
        assert_eq!(parse_stall_s(Some(" 30 ")), 30);
        assert_eq!(parse_stall_s(Some("0 ")), 0);
        assert_eq!(parse_stall_s(Some("soon")), 20);
        assert_eq!(parse_stall_s(Some("-1")), 20);
    }
}

/// Starts the thread that watches for stalls, once.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        COARSE.store(now_ms(), Relaxed);
        let _ = std::thread::Builder::new().name("larp-stall-lease".into()).spawn(keep_lease);
        let _ = std::thread::Builder::new().name("larp-card-sample".into()).spawn(sample_card);
        let _ = std::thread::Builder::new().name("larp-stall".into()).spawn(|| {
            let mut frame = crate::frame::current();
            let mut since = std::time::Instant::now();
            // Said at the time, and once more at three times it (what
            // moved between the two tells a slow wait from a stuck one).
            let mut said = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                crate::host::tick();
                if let Some((seen, steps)) = TOLD.take() {
                    tell(seen, steps);
                }
                let now = crate::frame::current();
                if now != frame {
                    (frame, since, said) = (now, std::time::Instant::now(), 0);
                    continue;
                }
                let s = since.elapsed().as_secs();
                if after_s() > 0 && ((said == 0 && s >= after_s()) || (said == 1 && s >= 3 * after_s())) {
                    said += 1;
                    say(&format!("no frame begun for {s} s (frame {frame})"));
                    if said == 2 {
                        stacks("still no frame");
                    }
                }
            }
        });
    });
}

/// What prints every thread's stack (`larp_loader::dump_stacks`,
/// [`stacks_with`]).
static STACKS: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Keeps `dump` for [`stacks`].
pub(crate) fn stacks_with(dump: fn()) {
    let _ = STACKS.set(dump);
}

/// Every thread's stack, once per run: where each thread waits during a
/// stall (at a lock of ours, the title's, or in the system). At the second
/// report of a stall, three times `LARP_STALL_S` without a frame: a
/// title that has stopped for good says nothing else, and no debugger
/// attaches from outside under Proton. `LARP_STACKS` (diagnostics
/// builds) prints them at set times instead.
fn stacks(why: &str) {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(dump) = STACKS.get() else { return };
    if DONE.swap(true, Relaxed) {
        return;
    }
    tracing::warn!("stall: {why}; every thread's stack follows (said once)");
    dump();
}

/// The name a thread was given (`SetThreadDescription`), if any.
fn name_of(thread: u32) -> String {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    // SAFETY: a handle opened and closed here; the description is the
    // system's string, freed with `LocalFree`.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
        let mut name = String::new();
        if ok {
            let mut n = 0;
            while *text.add(n) != 0 && n < 256 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
        }
        CloseHandle(handle);
        name
    }
}

/// Says what every thread with a slot is waiting for, and the locks'
/// state, under `why`.
pub(crate) fn say(why: &str) {
    let now = now_ms();
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    let mut lines = Vec::new();
    let mut idle = 0;
    for s in &SLOT[..taken] {
        let what = Doing::from(s.what.load(Relaxed));
        match what {
            Doing::Nothing => continue,
            Doing::Idle => {
                idle += 1;
                continue;
            }
            _ => {}
        }
        let thread = s.thread.load(Relaxed);
        let arg = s.arg.load(Relaxed);
        let at = format!("at {arg:#x}");
        lines.push(format!(
            "thread {thread} \"{}\": {what:?} {at} for {} ms",
            name_of(thread),
            now.saturating_sub(s.since.load(Relaxed))
        ));
    }
    // What waiting queues hold: a title thread may wait for a fence whose
    // signal a queue holds behind a wait (`crate::queue::held_report`).
    let queues = crate::queue::held_report();
    let locks = crate::watch::locks_state();
    let taker = |w: usize| {
        let (mut t, mut at) = (TAKER[w].0[0].load(Relaxed), TAKER[w].0[1].load(Relaxed));
        if w == 1 {
            for s in &SLOT[..taken] {
                let s_at = s.journal_at.load(Relaxed);
                if s_at > at {
                    at = s_at;
                    t = u64::from(s.thread.load(Relaxed));
                }
            }
        }
        format!("last taken by thread {t} \"{}\" {} ms ago", name_of(t as u32), now.saturating_sub(at))
    };
    let head = format!(
        "stall: {why}; {}; {} threads of ours noted a wait ({idle} more idle); guards' lock {} ({}), journal's {} ({}); {}",
        crate::host::submitting_now(),
        lines.len(),
        if locks.0 { "held" } else { "free" },
        taker(0),
        if locks.1 { "held" } else { "free" },
        taker(1),
        locks.2
    );
    // Into a file of its own first (`stalls.log` in `LARP_DATA_DIR`):
    // if what stopped the title is the log itself (a writer that no
    // longer reads the output), the lines below never come out.
    if let Some(dir) = std::env::var_os("LARP_DATA_DIR") {
        use std::io::Write;
        if let Ok(mut file) =
            std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(&dir).join("stalls.log"))
        {
            let _ = writeln!(file, "{head}");
            for line in lines.iter().chain(&queues) {
                let _ = writeln!(file, "  {line}");
            }
        }
    }
    tracing::warn!("{head}");
    for line in lines.iter().chain(&queues) {
        tracing::warn!("  stall: {line}");
    }
}

const FEED_AFTER_MS: u64 = 2_000;
const TRIM_AFTER_MS: u64 = 5_000;
const FEED_CAP_MS: u64 = 120_000;
const FEED_LEASE_MS: u64 = 1_000;
const SAMPLE_EVERY_MS: u64 = 500;
const SAMPLE_FRESH_MS: u64 = 2_000;
const QUERY_STUCK_MS: u64 = 2_000;

static FEED_UNTIL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn feeds_title_watchdog() -> bool {
    leased(FEED_UNTIL.load(Relaxed), now_ms())
}

fn leased(until: u64, now: u64) -> bool {
    now < until
}

#[cfg(test)]
pub(crate) fn lease_for_test(ms: u64) {
    FEED_UNTIL.store(if ms == 0 { 0 } else { now_ms() + ms }, Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pressure {
    #[default]
    None,
    PastTarget,
    QueryStuck,
}

impl Pressure {
    fn from_word(word: u64) -> Pressure {
        [Pressure::None, Pressure::PastTarget, Pressure::QueryStuck].get(word as usize).copied().unwrap_or_default()
    }
}

struct Sample {
    started: AtomicU64,
    done: AtomicU64,
    past: AtomicU64,
}

impl Sample {
    const fn new() -> Sample {
        Sample { started: AtomicU64::new(0), done: AtomicU64::new(0), past: AtomicU64::new(0) }
    }

    fn begin(&self, now: u64) {
        self.started.store(now, Relaxed);
    }

    fn end(&self, past: Option<bool>, now: u64) {
        self.past.store(past.map_or(0, |p| 1 + u64::from(p)), Relaxed);
        self.done.store(now, std::sync::atomic::Ordering::Release);
    }

    fn pressure(&self, now: u64) -> Pressure {
        let done = self.done.load(std::sync::atomic::Ordering::Acquire);
        let started = self.started.load(Relaxed);
        if started > done && now.saturating_sub(started) >= QUERY_STUCK_MS {
            return Pressure::QueryStuck;
        }
        if done != 0 && self.past.load(Relaxed) == 2 && now.saturating_sub(done) <= SAMPLE_FRESH_MS {
            Pressure::PastTarget
        } else {
            Pressure::None
        }
    }
}

static SAMPLE: Sample = Sample::new();

fn sample_card() {
    loop {
        SAMPLE.begin(now_ms());
        let past = crate::cardmem::past_target_now();
        SAMPLE.end(past, now_ms());
        std::thread::sleep(std::time::Duration::from_millis(SAMPLE_EVERY_MS));
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Seen {
    now_ms: u64,
    frame_moved: bool,
    frameless_ms: u64,
    phase: u64,
    phase_ms: u64,
    pressure: Pressure,
    card_ms: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Steps {
    feed_until: u64,
    trim: bool,
    began: bool,
    capped: bool,
    ended: bool,
}

#[derive(Default)]
struct SubmissionStall {
    fed: bool,
    trimmed: bool,
    capped: bool,
}

impl SubmissionStall {
    fn see(&mut self, seen: Seen) -> Steps {
        let mut steps = Steps::default();
        if seen.frame_moved {
            steps.ended = self.fed;
            *self = Self::default();
            return steps;
        }
        if !matches!(seen.phase, 1 | 2) || seen.phase_ms < FEED_AFTER_MS {
            return steps;
        }
        if seen.phase == 1 && seen.phase_ms >= TRIM_AFTER_MS && seen.pressure == Pressure::PastTarget && !self.trimmed {
            self.trimmed = true;
            steps.trim = true;
        }
        if seen.frameless_ms >= FEED_CAP_MS {
            steps.capped = self.fed && !self.capped;
            self.capped = true;
            return steps;
        }
        if seen.pressure != Pressure::None || seen.card_ms >= FEED_AFTER_MS {
            steps.began = !self.fed;
            self.fed = true;
            steps.feed_until = seen.now_ms + FEED_LEASE_MS.min(FEED_CAP_MS - seen.frameless_ms);
        }
        steps
    }
}

fn noted_since(before: Doing, before_since: u64, what: Doing, now: u64) -> u64 {
    if waits_on_card(before) && waits_on_card(what) { before_since } else { now }
}

fn waits_on_card(doing: Doing) -> bool {
    matches!(doing, Doing::CardWait | Doing::CardSubmit)
}

fn slot_notes() -> impl Iterator<Item = (Doing, u64)> {
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    SLOT[..taken].iter().map(|s| (Doing::from(s.what.load(Relaxed)), s.since.load(Relaxed)))
}

fn card_ms(now: u64, notes: impl Iterator<Item = (Doing, u64)>) -> u64 {
    notes.filter(|&(doing, _)| waits_on_card(doing)).map(|(_, since)| now.saturating_sub(since)).max().unwrap_or(0)
}

const BEGAN: u64 = 1;
const TRIM: u64 = 2;
const CAPPED: u64 = 4;
const ENDED: u64 = 8;

struct Told {
    events: AtomicU64,
    seen: [AtomicU64; 5],
}

impl Told {
    const fn new() -> Told {
        Told { events: AtomicU64::new(0), seen: [const { AtomicU64::new(0) }; 5] }
    }

    fn publish(&self, seen: Seen, steps: Steps) {
        let events = [(steps.began, BEGAN), (steps.trim, TRIM), (steps.capped, CAPPED), (steps.ended, ENDED)]
            .iter()
            .filter(|&&(on, _)| on)
            .fold(0, |all, &(_, bit)| all | bit);
        if events == 0 {
            return;
        }
        let values = [seen.phase, seen.phase_ms, seen.frameless_ms, seen.card_ms, seen.pressure as u64];
        for (word, value) in self.seen.iter().zip(values) {
            word.store(value, Relaxed);
        }
        self.events.fetch_or(events, std::sync::atomic::Ordering::Release);
    }

    fn take(&self) -> Option<(Seen, Steps)> {
        let events = self.events.swap(0, std::sync::atomic::Ordering::Acquire);
        if events == 0 {
            return None;
        }
        let [phase, phase_ms, frameless_ms, card_ms, pressure] = self.seen.each_ref().map(|w| w.load(Relaxed));
        let seen = Seen { phase, phase_ms, frameless_ms, card_ms, pressure: Pressure::from_word(pressure), ..Seen::default() };
        let steps = Steps {
            began: events & BEGAN != 0,
            trim: events & TRIM != 0,
            capped: events & CAPPED != 0,
            ended: events & ENDED != 0,
            ..Steps::default()
        };
        Some((seen, steps))
    }
}

static TOLD: Told = Told::new();

struct Lease<'a> {
    stall: SubmissionStall,
    frame: u64,
    since: u64,
    until: &'a AtomicU64,
    told: &'a Told,
}

impl<'a> Lease<'a> {
    fn new(frame: u64, now: u64, until: &'a AtomicU64, told: &'a Told) -> Lease<'a> {
        Lease { stall: SubmissionStall::default(), frame, since: now, until, told }
    }

    fn tick(&mut self, now: u64, frame: u64, submitting: (u64, u64), pressure: Pressure, card_ms: u64) -> Steps {
        let frame_moved = frame != self.frame;
        let (phase, phase_ms) = submitting;
        let seen = Seen { now_ms: now, frame_moved, frameless_ms: now.saturating_sub(self.since), phase, phase_ms, pressure, card_ms };
        if frame_moved {
            (self.frame, self.since) = (frame, now);
        }
        let steps = self.stall.see(seen);
        self.until.store(steps.feed_until, Relaxed);
        self.told.publish(seen, steps);
        steps
    }
}

fn keep_lease() {
    let mut lease = Lease::new(crate::frame::current(), now_ms(), &FEED_UNTIL, &TOLD);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let now = now_ms();
        COARSE.store(now, Relaxed);
        lease.tick(
            now,
            crate::frame::current(),
            crate::host::submitting_phase(),
            SAMPLE.pressure(now),
            card_ms(now, slot_notes()),
        );
    }
}

fn tell(seen: Seen, steps: Steps) {
    let fed = crate::pipeline::make::title_watchdog_known();
    let phase = if seen.phase == 1 { "preparing a submission" } else { "waiting for the card to run a submission" };
    let why = match seen.pressure {
        Pressure::PastTarget => "the card's memory past larp's target under the system's budget".to_owned(),
        Pressure::QueryStuck => "the system's video memory query stuck for 2 s or more".to_owned(),
        Pressure::None => format!("the card's driver busy for {} ms", seen.card_ms),
    };
    if steps.began && fed {
        tracing::warn!(
            "stall: the submitting thread has been {phase} for {} ms with {why}; feeding the title's watchdog for \
             up to {} s without a frame",
            seen.phase_ms,
            FEED_CAP_MS / 1000
        );
    }
    if steps.trim {
        let what = match crate::cardmem::trim_spill_now() {
            crate::cardmem::SpillTrim::Started => "trimming spare card memory now",
            crate::cardmem::SpillTrim::StillRunning => "a trim asked before is still running",
            crate::cardmem::SpillTrim::NoThread => "no thread could be made to trim on",
        };
        tracing::warn!(
            "stall: the submitting thread has been {phase} for {} ms with the card's memory past larp's target under \
             the system's budget; {what}",
            seen.phase_ms
        );
    }
    if steps.capped && fed {
        tracing::warn!(
            "stall: no frame for {} s; this stall no longer feeds the title's watchdog, which ends the run unless \
             frames resume",
            seen.frameless_ms / 1000
        );
    }
    if steps.ended && fed {
        tracing::info!("stall: frames resumed after {} ms without one; the title's watchdog was fed through it", seen.frameless_ms);
    }
}

#[cfg(test)]
mod submission_stall_tests {
    use super::*;

    fn stalled(now_ms: u64, frameless_ms: u64, phase: u64, phase_ms: u64, pressure: bool, card_ms: u64) -> Seen {
        let pressure = if pressure { Pressure::PastTarget } else { Pressure::None };
        Seen { now_ms, frame_moved: false, frameless_ms, phase, phase_ms, pressure, card_ms }
    }

    #[test]
    fn nothing_is_fed_between_submissions_or_before_two_seconds_or_without_pressure_or_the_card() {
        let mut stall = SubmissionStall::default();
        assert_eq!(stall.see(stalled(10_000, 10_000, 0, 10_000, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 3, 10_000, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 1, 1_999, true, 10_000)), Steps::default());
        assert_eq!(stall.see(stalled(10_000, 10_000, 1, 4_000, false, 1_999)), Steps::default());
        assert!(!stall.fed);
    }

    #[test]
    fn a_driver_paging_stall_is_fed_on_a_one_second_lease_and_said_once() {
        let mut stall = SubmissionStall::default();
        let first = stall.see(stalled(50_000, 3_000, 2, 2_500, false, 2_500));
        assert_eq!(first, Steps { feed_until: 51_000, began: true, ..Steps::default() });
        let later = stall.see(stalled(70_000, 23_000, 2, 22_500, false, 22_500));
        assert_eq!(later, Steps { feed_until: 71_000, ..Steps::default() });
        let pressured = stall.see(stalled(90_000, 43_000, 1, 3_000, true, 0));
        assert_eq!(pressured.feed_until, 91_000);
        assert!(!pressured.began);
    }

    #[test]
    fn a_stuck_memory_query_feeds_but_never_trims() {
        let mut stall = SubmissionStall::default();
        let stuck = Seen { pressure: Pressure::QueryStuck, ..stalled(30_000, 9_000, 1, 9_000, false, 0) };
        assert_eq!(stall.see(stuck), Steps { feed_until: 31_000, began: true, ..Steps::default() });
    }

    #[test]
    fn the_feed_stops_at_120_seconds_without_a_frame_and_says_so_once() {
        let mut stall = SubmissionStall::default();
        assert_eq!(stall.see(stalled(100_000, 30_000, 2, 30_000, true, 30_000)).feed_until, 101_000);
        assert_eq!(stall.see(stalled(189_600, 119_600, 2, 119_600, true, 119_600)).feed_until, 190_000);
        let capped = stall.see(stalled(190_000, 120_000, 2, 120_000, true, 120_000));
        assert_eq!(capped, Steps { capped: true, ..Steps::default() });
        let after = stall.see(stalled(250_000, 180_000, 2, 180_000, true, 180_000));
        assert_eq!(after, Steps::default());
        assert!(stall.capped);
    }

    #[test]
    fn the_cap_counts_from_the_last_frame_not_from_the_submission() {
        let mut stall = SubmissionStall::default();
        let late = stall.see(stalled(200_000, 125_000, 1, 3_000, true, 3_000));
        assert_eq!(late, Steps::default());
    }

    #[test]
    fn a_frame_ends_the_stall_and_a_new_one_is_fed_and_capped_afresh() {
        let mut stall = SubmissionStall::default();
        stall.see(stalled(10_000, 10_000, 2, 10_000, true, 10_000));
        stall.see(stalled(130_000, 130_000, 2, 130_000, true, 130_000));
        let moved = stall.see(Seen { now_ms: 131_000, frame_moved: true, ..Seen::default() });
        assert_eq!(moved, Steps { ended: true, ..Steps::default() });
        let again = stall.see(stalled(140_000, 9_000, 2, 9_000, false, 9_000));
        assert_eq!(again, Steps { feed_until: 141_000, began: true, ..Steps::default() });
        let unfed_move = SubmissionStall::default().see(Seen { frame_moved: true, ..Seen::default() });
        assert_eq!(unfed_move, Steps::default());
    }

    #[test]
    fn a_trim_is_asked_once_per_stall_after_five_seconds_preparing_under_pressure() {
        let mut stall = SubmissionStall::default();
        assert!(!stall.see(stalled(10_000, 10_000, 1, 4_999, true, 0)).trim);
        assert!(!stall.see(stalled(10_000, 10_000, 1, 6_000, false, 6_000)).trim);
        assert!(!stall.see(stalled(10_000, 10_000, 2, 6_000, true, 6_000)).trim);
        let trimmed = stall.see(stalled(10_000, 10_000, 1, 5_000, true, 0));
        assert!(trimmed.trim);
        assert!(!stall.see(stalled(11_000, 11_000, 1, 6_000, true, 0)).trim);
        stall.see(Seen { frame_moved: true, ..Seen::default() });
        assert!(stall.see(stalled(20_000, 6_000, 1, 6_000, true, 0)).trim);
    }

    #[test]
    fn a_trim_is_still_asked_after_the_cap() {
        let mut stall = SubmissionStall::default();
        let late = stall.see(stalled(200_000, 150_000, 1, 6_000, true, 0));
        assert!(late.trim);
        assert_eq!(late.feed_until, 0);
    }

    #[test]
    fn the_feed_lapses_by_itself_when_its_lease_is_not_renewed() {
        assert!(leased(51_000, 50_000));
        assert!(leased(51_000, 50_999));
        assert!(!leased(51_000, 51_000));
        assert!(!leased(0, 50_000));
    }

    #[test]
    fn only_a_driver_call_or_a_wait_for_the_card_counts_as_the_card_busy() {
        for doing in (0..20).map(Doing::from) {
            assert_eq!(waits_on_card(doing), matches!(doing, Doing::CardWait | Doing::CardSubmit), "{doing:?}");
        }
    }

    #[test]
    fn the_card_is_busy_for_as_long_as_its_oldest_driver_call_or_wait() {
        let notes = [(Doing::GuardsLock, 1_000), (Doing::CardSubmit, 4_000), (Doing::CardWait, 7_000), (Doing::Nothing, 0)];
        assert_eq!(card_ms(10_000, notes.into_iter()), 6_000);
        assert_eq!(card_ms(10_000, notes[2..].iter().copied()), 3_000);
        assert_eq!(card_ms(10_000, notes[..1].iter().copied()), 0);
        assert_eq!(card_ms(10_000, std::iter::empty()), 0);
    }

    #[test]
    fn a_wait_for_the_card_inside_a_driver_call_keeps_the_call_s_start() {
        assert_eq!(noted_since(Doing::CardSubmit, 4_000, Doing::CardWait, 9_000), 4_000);
        assert_eq!(noted_since(Doing::CardWait, 4_000, Doing::CardSubmit, 9_000), 4_000);
        assert_eq!(noted_since(Doing::GuardsLock, 4_000, Doing::CardWait, 9_000), 9_000);
        assert_eq!(noted_since(Doing::CardSubmit, 4_000, Doing::PipelineWait, 9_000), 9_000);
    }

    #[test]
    fn the_memory_sample_presses_only_when_fresh_and_past_the_target_or_its_query_is_stuck() {
        let sample = Sample::new();
        assert_eq!(sample.pressure(60_000), Pressure::None);
        sample.begin(10_000);
        sample.end(Some(true), 10_010);
        assert_eq!(sample.pressure(12_010), Pressure::PastTarget);
        assert_eq!(sample.pressure(12_011), Pressure::None);
        sample.begin(10_500);
        sample.end(Some(false), 10_510);
        assert_eq!(sample.pressure(11_000), Pressure::None);
        sample.begin(10_600);
        sample.end(None, 10_610);
        assert_eq!(sample.pressure(11_000), Pressure::None);
        sample.begin(20_000);
        assert_eq!(sample.pressure(21_999), Pressure::None);
        assert_eq!(sample.pressure(22_000), Pressure::QueryStuck);
        sample.end(Some(true), 22_100);
        assert_eq!(sample.pressure(22_200), Pressure::PastTarget);
    }

    #[test]
    fn what_the_lease_thread_saw_reaches_the_reporting_thread_once() {
        let told = Told::new();
        assert_eq!(told.take(), None);
        let seen = Seen { pressure: Pressure::QueryStuck, ..stalled(5_000, 4_000, 1, 3_000, false, 2_500) };
        told.publish(seen, Steps::default());
        assert_eq!(told.take(), None);
        told.publish(seen, Steps { feed_until: 6_000, began: true, trim: true, ..Steps::default() });
        let (said, steps) = told.take().expect("told");
        assert_eq!(said, Seen { now_ms: 0, ..seen });
        assert_eq!(steps, Steps { began: true, trim: true, ..Steps::default() });
        told.publish(seen, Steps { capped: true, ..Steps::default() });
        told.publish(Seen { frame_moved: true, frameless_ms: 9_000, ..Seen::default() }, Steps { ended: true, ..Steps::default() });
        let (said, steps) = told.take().expect("told");
        assert_eq!(said.frameless_ms, 9_000);
        assert_eq!(steps, Steps { capped: true, ended: true, ..Steps::default() });
        assert_eq!(told.take(), None);
    }

    #[test]
    fn each_lease_tick_stores_the_lease_and_counts_frameless_time_from_the_last_frame() {
        let (lease_word, told) = (AtomicU64::new(0), Told::new());
        let mut lease = Lease::new(7, 1_000, &lease_word, &told);
        let steps = lease.tick(4_000, 7, (2, 2_500), Pressure::None, 2_500);
        assert_eq!(steps.feed_until, 5_000);
        assert_eq!(lease_word.load(Relaxed), 5_000);
        assert!(told.take().expect("began").1.began);
        lease.tick(4_100, 7, (2, 2_600), Pressure::PastTarget, 0);
        assert_eq!(lease_word.load(Relaxed), 5_100);
        lease.tick(4_200, 7, (2, 2_700), Pressure::None, 0);
        assert_eq!(lease_word.load(Relaxed), 0);
        let moved = lease.tick(4_300, 8, (0, 0), Pressure::None, 0);
        assert!(moved.ended);
        assert_eq!(told.take().expect("ended").0.frameless_ms, 3_300);
        lease.tick(6_400, 8, (1, 2_100), Pressure::QueryStuck, 0);
        assert_eq!(lease_word.load(Relaxed), 7_400);
        assert_eq!(told.take().expect("began").0.frameless_ms, 2_100);
    }

    #[test]
    fn the_lease_thread_runs_with_the_report_off_and_feeds_a_stuck_submission() {
        const CHILD: &str = "LARP_TEST_STALL_LEASE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "stall::submission_stall_tests::the_lease_thread_runs_with_the_report_off_and_feeds_a_stuck_submission";
            let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .env("LARP_STALL_S", "0")
                .output()
                .expect("run the lease thread's child test");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{}\n{stdout}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let until = |what: &str, done: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !done() {
                assert!(std::time::Instant::now() < deadline, "{what}");
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        assert_eq!(after_s(), 0);
        start();
        let coarse_at_start = COARSE.load(Relaxed);
        crate::host::submitting_for_test(2);
        let waiting = doing(Doing::CardWait, 0);
        until("a wait for the card past two seconds is fed", &feeds_title_watchdog);
        assert!(COARSE.load(Relaxed) > coarse_at_start);
        drop(waiting);
        crate::host::submitting_for_test(0);
        until("the lease lapses between submissions", &|| !feeds_title_watchdog());
        crate::cardmem::card_for_test(Some([16_048 << 20, 15 << 30, (15 << 30) + (256 << 20)]));
        crate::host::submitting_for_test(1);
        until("a submission prepared under memory pressure is fed", &feeds_title_watchdog);
        crate::host::submitting_for_test(0);
        crate::cardmem::card_for_test(None);
    }
}
