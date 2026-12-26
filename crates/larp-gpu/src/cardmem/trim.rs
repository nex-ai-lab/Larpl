//! Proactive age-tiered background VRAM trimmer (`LARP_VRAM_TRIM`).
//!
//! Runs on a dedicated low-priority `larp-vram-trim` thread (raised to normal
//! priority only across brief `try_lock` candidate scans/evictions) so cold
//! re-creatable textures, card buffer shadows, and kept mip textures are
//! shed smoothly before WDDM budget overrun forces visible streaming band drops
//! or paging stalls.
//!
//! Adapted from Kelvaroq's `card_budget/trim.rs` (GPL-3.0-or-later) against
//! LMB's `cardmem`, `host::retire`, `resource`, `shadow`, `mips`, `texheap`,
//! and `heaps` internals.

pub(crate) mod calm;
pub(crate) mod rules;
#[cfg(test)]
mod tests;

use std::any::Any;
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) use rules::{Candidate, Kind, Load, Tier};

pub(crate) fn parse_trim_enabled(value: Option<&OsStr>) -> bool {
    !matches!(
        larp_core::switch::word_in(
            "LARP_VRAM_TRIM",
            value,
            &["0", "off", "false", "no", "1", "on", "true", "yes"],
        ),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether the proactive age-tiered VRAM trimmer is enabled (`LARP_VRAM_TRIM`,
/// default ON; `0|off|false|no` disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_trim_enabled(std::env::var_os("LARP_VRAM_TRIM").as_deref());
        tracing::info!(
            on,
            "card memory: proactive age-tiered VRAM trim {} (LARP_VRAM_TRIM: calm 300s [goal=0 below target], \
             >=70% 60s, >=80% 20s, >=88% 5s, >=100% 2s)",
            if on { "on" } else { "off" }
        );
        on
    })
}

/// Objects removed by one trim source during [`Sources::let_go`].
///
/// `retired` holds COM/Arc payloads to be retired through `crate::host::retire`
/// strictly *outside* all source table locks.
pub(crate) struct Gone {
    pub(crate) objects: u64,
    pub(crate) bytes: u64,
    pub(crate) retired: Vec<(usize, Box<dyn Any + Send>)>,
}

impl Gone {
    pub(crate) fn none() -> Self {
        Self {
            objects: 0,
            bytes: 0,
            retired: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, bytes: u64, object: impl Any + Send + 'static) {
        self.objects += 1;
        self.bytes = self.bytes.saturating_add(bytes);
        self.retired.push((bytes.min(usize::MAX as u64) as usize, Box::new(object)));
    }
}

/// Abstraction over the three live VRAM trim sources, allowing deterministic
/// unit, concurrency, and mutation tests without D3D12 hardware.
/// Base cooldown ticks (`4 * 250 ms = 1 s`) after a speculative empty-heap check,
/// backing off exponentially on no-op sweeps up to `120` ticks (`30 s`).
const EMPTY_HEAP_BASE_COOLDOWN_TICKS: u64 = 4;
const EMPTY_HEAP_MAX_COOLDOWN_TICKS: u64 = 120;

pub(crate) trait Sources {
    fn now(&self) -> u64;
    fn offer(&mut self, ms: u64, frames: u64, out: &mut Vec<Candidate>);
    fn let_go(&mut self, kind: Kind, chosen: &[Candidate]) -> Gone;
    /// Releases empty spare heaps/slabs and returns total bytes reclaimed (`0` when no-op).
    fn release_empty_heaps(&mut self, _tier: Tier, _freed_bytes: u64) -> u64 {
        0
    }
}

/// State machine owned by the background trimmer (or driven directly in tests).
pub(crate) struct State {
    tier: Tier,
    ticks: u64,
    stretch: u64,
    second: [u64; 2],
    window: VecDeque<[u64; 2]>,
    quiet_s: u64,
    empty_heap_next_tick: u64,
    empty_heap_noop_streak: u32,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    pub(crate) fn new() -> Self {
        Self {
            tier: Tier::Calm,
            ticks: 0,
            stretch: 1,
            second: [0; 2],
            window: VecDeque::new(),
            quiet_s: 0,
            empty_heap_next_tick: 0,
            empty_heap_noop_streak: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn tier(&self) -> Tier {
        self.tier
    }

    pub(crate) fn stretch(&self) -> u64 {
        self.stretch
    }
}

/// Outcome of a single [`step`] invocation.
#[derive(Debug, Default)]
pub(crate) struct Tick {
    pub(crate) tier: Option<Tier>,
    pub(crate) was: Option<Tier>,
    pub(crate) passed: bool,
    pub(crate) goal: u64,
    pub(crate) gone: [[u64; 2]; 3],
    pub(crate) order: Vec<Candidate>,
}

impl Tick {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.gone.iter().map(|g| g[1]).fold(0u64, u64::saturating_add)
    }

    pub(crate) fn total_objects(&self) -> u64 {
        self.gone.iter().map(|g| g[0]).fold(0u64, u64::saturating_add)
    }
}

/// Advances the proactive trim state machine by one tick (250 ms nominal).
///
/// In `Tier::Calm` below target, `rules::goal()` returns `0`, so this function
/// returns early without invoking `sources.offer()` or touching any source lock.
pub(crate) fn step(
    state: &mut State,
    load: Option<Load>,
    sources: &mut impl Sources,
    at_once: bool,
    back: u64,
) -> Tick {
    state.ticks = state.ticks.saturating_add(1);
    state.second[1] = state.second[1].saturating_add(back);
    if state.ticks.is_multiple_of(1000 / rules::TICK_MS) {
        state.window.push_back(state.second);
        if state.window.len() > rules::WINDOW_S {
            state.window.pop_front();
        }
        state.quiet_s = if state.second[1] > 0 {
            0
        } else {
            state.quiet_s.saturating_add(1)
        };
        let [let_go, back_soon] = state
            .window
            .iter()
            .fold([0u64, 0u64], |s, w| [s[0].saturating_add(w[0]), s[1].saturating_add(w[1])]);
        let (next_stretch, eased) = rules::stretch(state.stretch, let_go, back_soon, state.quiet_s);
        state.stretch = next_stretch;
        if eased {
            state.quiet_s = 0;
        }
        state.second = [0; 2];
    }

    let was = state.tier;
    let tier = load.map_or(Tier::Calm, |l| rules::tier(&l, was));
    state.tier = tier;
    if tier < Tier::Critical {
        state.empty_heap_noop_streak = 0;
        state.empty_heap_next_tick = 0;
    }
    let mut out = Tick {
        tier: Some(tier),
        was: Some(was),
        ..Tick::default()
    };
    let Some(load) = load else { return out };

    let regular = state.ticks.is_multiple_of(u64::from(tier.pass().every));
    let due = at_once || tier > was || regular;
    if !due {
        return out;
    }

    let goal = rules::goal(&load, tier);
    out.goal = goal;
    if goal == 0 {
        return out;
    }

    out.passed = true;
    let pass = tier.pass();
    let stretch = rules::effective_stretch(tier, state.stretch);
    let mut offered = Vec::new();
    sources.offer(
        pass.idle_ms.saturating_mul(stretch),
        pass.idle_frames.saturating_mul(stretch),
        &mut offered,
    );
    let chosen = rules::choose(&offered, sources.now(), tier, state.stretch, goal);
    let mut freed_bytes = 0u64;
    for kind in Kind::ALL {
        let of_kind: Vec<Candidate> = chosen.iter().copied().filter(|c| c.kind == kind).collect();
        if of_kind.is_empty() {
            continue;
        }
        let gone = sources.let_go(kind, &of_kind);
        out.gone[kind as usize] = [gone.objects, gone.bytes];
        freed_bytes = freed_bytes.saturating_add(gone.bytes);
        state.second[0] = state.second[0].saturating_add(gone.objects);
        if !gone.retired.is_empty() {
            crate::host::retire_release_many(gone.retired);
        }
    }
    let escalated = tier > was && tier >= Tier::Critical;
    let should_release = if freed_bytes > 0 || escalated {
        true
    } else if tier >= Tier::Critical {
        state.ticks >= state.empty_heap_next_tick
    } else {
        false
    };
    if should_release {
        let reclaimed = sources.release_empty_heaps(tier, freed_bytes);
        if freed_bytes > 0 || reclaimed > 0 {
            state.empty_heap_noop_streak = 0;
            state.empty_heap_next_tick = state.ticks.saturating_add(EMPTY_HEAP_BASE_COOLDOWN_TICKS);
        } else {
            state.empty_heap_noop_streak = state.empty_heap_noop_streak.saturating_add(1).min(5);
            let backoff = (EMPTY_HEAP_BASE_COOLDOWN_TICKS << state.empty_heap_noop_streak)
                .min(EMPTY_HEAP_MAX_COOLDOWN_TICKS);
            state.empty_heap_next_tick = state.ticks.saturating_add(backoff);
        }
    }
    out.order = chosen;
    out
}

static TIER: AtomicU8 = AtomicU8::new(Tier::Calm as u8);
static STRETCH_NOW: AtomicU64 = AtomicU64::new(1);
static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::new()));
static AT_ONCE: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static THREAD: OnceLock<std::thread::Thread> = OnceLock::new();

const LET_GO: usize = 0;
const LET_GO_BYTES: usize = 1;
const MADE_AGAIN: usize = 2;
const BACK_SOON: usize = 3;
static TOTAL: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];
static BACK_PENDING: AtomicU64 = AtomicU64::new(0);
/// `[total_passes, immediate_wakes, max_pass_us]`.
static PASSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Snapshot of proactive VRAM trimmer counters for diagnostics & tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrimStats {
    pub(crate) tier: Tier,
    pub(crate) stretch: u64,
    pub(crate) passes: u64,
    pub(crate) wakes: u64,
    pub(crate) max_pass_us: u64,
    pub(crate) trimmed_objects: [u64; 3],
    pub(crate) trimmed_bytes: [u64; 3],
    pub(crate) made_again: [u64; 3],
    pub(crate) back_soon: [u64; 3],
}

pub(crate) fn tier() -> Tier {
    Tier::of(TIER.load(Ordering::Relaxed))
}

pub(crate) fn stats() -> TrimStats {
    TrimStats {
        tier: tier(),
        stretch: STRETCH_NOW.load(Ordering::Relaxed),
        passes: PASSES[0].load(Ordering::Relaxed),
        wakes: PASSES[1].load(Ordering::Relaxed),
        max_pass_us: PASSES[2].load(Ordering::Relaxed),
        trimmed_objects: std::array::from_fn(|i| TOTAL[i][LET_GO].load(Ordering::Relaxed)),
        trimmed_bytes: std::array::from_fn(|i| TOTAL[i][LET_GO_BYTES].load(Ordering::Relaxed)),
        made_again: std::array::from_fn(|i| TOTAL[i][MADE_AGAIN].load(Ordering::Relaxed)),
        back_soon: std::array::from_fn(|i| TOTAL[i][BACK_SOON].load(Ordering::Relaxed)),
    }
}

/// Starts the dedicated `larp-vram-trim` background thread once when
/// `LARP_VRAM_TRIM` is enabled.
pub(crate) fn start() {
    if !on() || THREAD.get().is_some() {
        return;
    }
    STOP.store(false, Ordering::Release);
    let made = std::thread::Builder::new()
        .name("larp-vram-trim".to_owned())
        .spawn(|| {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            // SAFETY: setting our own background worker thread priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            let mut said = Said::default();
            while !STOP.load(Ordering::Acquire) {
                std::thread::park_timeout(Duration::from_millis(rules::TICK_MS));
                if STOP.load(Ordering::Acquire) {
                    break;
                }
                live_tick(AT_ONCE.swap(false, Ordering::AcqRel), &mut said);
            }
        });
    match made {
        Ok(handle) => {
            let _ = THREAD.set(handle.thread().clone());
        }
        Err(e) => {
            tracing::warn!(error = %e, "card memory: could not spawn larp-vram-trim worker");
        }
    }
}

/// Signals the background trimmer thread to exit cleanly.
#[allow(dead_code)]
pub(crate) fn stop() {
    STOP.store(true, Ordering::Release);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// Unparks `larp-vram-trim` immediately on WDDM budget drop, tier jump,
/// `Pressure` step-up, or allocation refusal.
pub(crate) fn wake() {
    if !on() {
        return;
    }
    AT_ONCE.store(true, Ordering::Release);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

/// Alias for [`wake`] called when WDDM reports a budget change.
pub(crate) fn budget_moved() {
    wake();
}

/// Records that an object previously evicted at packed timestamp `trimmed`
/// had to be re-created. If within [`rules::SOON_MS`], feeds the thrash-backoff
/// `stretch` controller.
pub(crate) fn made_again(kind: Kind, trimmed: u64) {
    made_again_at(kind, trimmed, crate::host::moment());
}

pub(crate) fn made_again_at(kind: Kind, trimmed: u64, now: u64) {
    let t = &TOTAL[kind as usize];
    t[MADE_AGAIN].fetch_add(1, Ordering::Relaxed);
    if !rules::idle(now, trimmed, rules::SOON_MS, 0) {
        t[BACK_SOON].fetch_add(1, Ordering::Relaxed);
        BACK_PENDING.fetch_add(1, Ordering::Relaxed);
    }
}

/// RAII thread-priority bump during brief `try_lock` candidate scans/evictions
/// so the background worker never suffers priority inversion while holding a lock.
struct Raised;

impl Raised {
    fn enter() -> Self {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
        };
        // SAFETY: plain call on the current thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
        Self
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: restoring background worker priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
}

struct Live {
    raise_priority: bool,
}

impl Sources for Live {
    fn now(&self) -> u64 {
        crate::host::moment()
    }

    fn offer(&mut self, ms: u64, frames: u64, out: &mut Vec<Candidate>) {
        let _raised = self.raise_priority.then(Raised::enter);
        crate::resource::trim_offer(ms, frames, out);
        crate::shadow::trim_offer(ms, frames, out);
        crate::mips::trim_offer(ms, frames, out);
    }

    fn let_go(&mut self, kind: Kind, chosen: &[Candidate]) -> Gone {
        let _raised = self.raise_priority.then(Raised::enter);
        match kind {
            Kind::Texture => crate::resource::trim_let_go(chosen),
            Kind::Shadow => crate::shadow::trim_let_go(chosen),
            Kind::Mips => crate::mips::trim_let_go(chosen),
        }
    }

    fn release_empty_heaps(&mut self, tier: Tier, freed_bytes: u64) -> u64 {
        let texheap_keep = if tier >= Tier::Warm { 0 } else { super::spare_least() };
        let mut reclaimed = crate::texheap::drain_spare(texheap_keep);
        if tier >= Tier::Warm || freed_bytes > 0 {
            let card_keep = if tier >= Tier::Warm { 0 } else { 1 };
            reclaimed = reclaimed.saturating_add(crate::heaps::drain_empty_card_heaps(card_keep));
            reclaimed = reclaimed.saturating_add(crate::directslab::reclaim());
            crate::rt::trim_spare_slabs();
        }
        if tier >= Tier::Critical {
            crate::card_pool::trim(0);
        }
        reclaimed
    }
}

#[derive(Default)]
struct Said {
    kept_mips: calm::KeptMips,
    ticks: u64,
    totals: [[u64; 2]; 3],
    made: [u64; 2],
}

fn record_tick(tick: &Tick, stretch: u64, at_once: bool, elapsed_us: u64) {
    let tier = tick.tier.unwrap_or(Tier::Calm);
    TIER.store(tier as u8, Ordering::Relaxed);
    STRETCH_NOW.store(stretch, Ordering::Relaxed);
    if tick.passed {
        PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASSES[2].fetch_max(elapsed_us, Ordering::Relaxed);
    }
    if at_once {
        PASSES[1].fetch_add(1, Ordering::Relaxed);
    }
    for kind in Kind::ALL {
        let [n, bytes] = tick.gone[kind as usize];
        if n != 0 {
            TOTAL[kind as usize][LET_GO].fetch_add(n, Ordering::Relaxed);
            TOTAL[kind as usize][LET_GO_BYTES].fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

fn emulated_dedicated() -> Option<u64> {
    Some(super::effective_dedicated_vram(u64::MAX)).filter(|&bytes| bytes != u64::MAX && bytes != 0)
}

fn governed_budget(budget: u64, emulated: Option<u64>) -> u64 {
    emulated.map_or(budget, |cap| if budget == 0 { cap } else { budget.min(cap) })
}

fn live_tick(at_once: bool, said: &mut Said) {
    if !on() {
        return;
    }
    let figures = super::figures_readonly(at_once);
    let kept = crate::mips::kept_bytes_approx();
    let emulated = emulated_dedicated();
    let load = figures.map(|f| Load {
        used: f.used,
        kept: kept.min(f.used),
        budget: governed_budget(f.budget, emulated),
    });
    let back = BACK_PENDING.swap(0, Ordering::Relaxed);
    let began = Instant::now();
    let (tick, stretch) = {
        let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut sources = Live { raise_priority: true };
        let mut tick = step(&mut state, load, &mut sources, at_once, back);
        if state.tier == Tier::Calm && load.is_some_and(|l| l.budget != 0 && rules::goal(&l, Tier::Calm) == 0) {
            said.kept_mips.sweep(&mut tick, &mut sources, began);
            state.second[0] = state.second[0].saturating_add(tick.total_objects());
        }
        (tick, state.stretch())
    };
    record_tick(&tick, stretch, at_once, began.elapsed().as_micros() as u64);

    said.ticks += 1;
    let tier = tick.tier.unwrap_or(Tier::Calm);
    let was = tick.was.unwrap_or(Tier::Calm);
    let changed = tick.was != tick.tier;
    let anything = Kind::ALL
        .iter()
        .any(|&k| TOTAL[k as usize][LET_GO].load(Ordering::Relaxed) != said.totals[k as usize][0]);
    if changed || (said.ticks >= 30_000 / rules::TICK_MS && (anything || tier != Tier::Calm)) {
        said.ticks = 0;
        log_periodic(tier, was, load, stretch, said);
    }
}

/// Runs one synchronous urgent (`at_once`, `Tier::Over`) trim pass for
/// OS/D3D12 commit-refusal recovery. Returns total bytes evicted.
pub(crate) fn trim_urgent() -> u64 {
    if !on() {
        return 0;
    }
    let figures = super::figures_readonly(true);
    let kept = crate::mips::kept_bytes_approx();
    let emulated = emulated_dedicated();
    let load = match figures.map(|f| (f.used, governed_budget(f.budget, emulated))) {
        Some((used, budget)) if budget > 0 => Load {
            used: used.max(budget),
            kept: kept.min(used.max(budget)),
            budget,
        },
        _ => Load {
            used: 1 << 30,
            kept: 0,
            budget: 1 << 30,
        },
    };
    let back = BACK_PENDING.swap(0, Ordering::Relaxed);
    let began = Instant::now();
    let Ok(mut state) = STATE.try_lock() else {
        // Background worker is already mid-step; wake it and return.
        wake();
        return 0;
    };
    let mut sources = Live { raise_priority: false };
    let tick = step(&mut state, Some(load), &mut sources, true, back);
    let stretch = state.stretch();
    drop(state);
    record_tick(&tick, stretch, true, began.elapsed().as_micros() as u64);
    tick.total_bytes()
}

fn log_periodic(tier: Tier, was: Tier, load: Option<Load>, stretch: u64, said: &mut Said) {
    let mb = |b: u64| b >> 20;
    let pass = tier.pass();
    let eff_stretch = rules::effective_stretch(tier, stretch);
    let mut since = Vec::with_capacity(Kind::ALL.len());
    for kind in Kind::ALL {
        let t = &TOTAL[kind as usize];
        let now = [
            t[LET_GO].load(Ordering::Relaxed),
            t[LET_GO_BYTES].load(Ordering::Relaxed),
        ];
        let before = said.totals[kind as usize];
        since.push(format!(
            "{} {} ({} MB)",
            kind.name(),
            now[0].saturating_sub(before[0]),
            mb(now[1].saturating_sub(before[1]))
        ));
        said.totals[kind as usize] = now;
    }
    let made = [MADE_AGAIN, BACK_SOON].map(|i| {
        Kind::ALL
            .iter()
            .map(|&k| TOTAL[k as usize][i].load(Ordering::Relaxed))
            .sum::<u64>()
    });
    let l = load.unwrap_or(Load {
        used: 0,
        kept: 0,
        budget: 0,
    });
    tracing::info!(
        "vram trim: tier {}{}; use {}% ({} / {} MB); idle {} s / {} f (stretch x{}); \
         evicted: {}; remade {} ({} soon) [total {} / {} soon]",
        tier.name(),
        if tier != was {
            format!(" (was {})", was.name())
        } else {
            String::new()
        },
        l.used_pct(),
        mb(l.used),
        mb(l.budget),
        pass.idle_ms.saturating_mul(eff_stretch) / 1000,
        pass.idle_frames.saturating_mul(eff_stretch),
        stretch,
        since.join(", "),
        made[0].saturating_sub(said.made[0]),
        made[1].saturating_sub(said.made[1]),
        made[0],
        made[1],
    );
    said.made = made;
}

/// Compact summary appended to `cardmem::line()`.
pub(crate) fn summary_line() -> String {
    if !on() {
        return "; vram trim (LARP_VRAM_TRIM): off".to_owned();
    }
    let s = stats();
    let kinds = Kind::ALL
        .iter()
        .map(|&k| {
            let i = k as usize;
            format!(
                "{} {} ({} MB, remade {} / {} soon)",
                k.name(),
                s.trimmed_objects[i],
                s.trimmed_bytes[i] >> 20,
                s.made_again[i],
                s.back_soon[i],
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "; vram trim (LARP_VRAM_TRIM): tier {}, stretch x{}, {} passes ({} wakes, max {} us), evicted: {kinds}",
        s.tier.name(),
        s.stretch,
        s.passes,
        s.wakes,
        s.max_pass_us,
    )
}

#[cfg(test)]
mod governed_budget_tests {
    use super::governed_budget;

    #[test]
    fn an_emulated_dedicated_size_caps_the_governor_budget() {
        let real = 31 << 30;
        assert_eq!(governed_budget(real, None), real);
        assert_eq!(governed_budget(real, Some(6144 << 20)), 6144 << 20);
        assert_eq!(governed_budget(4 << 30, Some(6144 << 20)), 4 << 30);
        assert_eq!(governed_budget(0, Some(6144 << 20)), 6144 << 20);
        assert_eq!(governed_budget(0, None), 0);
    }
}
