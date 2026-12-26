//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod settings_facts;

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// Spin tail after a high-resolution waitable timer wakes: Windows high-res
/// waitable timers still exhibit ~0.3–0.6 ms wake jitter, so waking ~1.2 ms
/// early and spinning to the exact `Instant` achieves sub-50 us frame pacing
/// while sleeping ~93% of a 16.67 ms interval.
const SPIN_TAIL: Duration = Duration::from_micros(1_200);

/// Thread-local high-resolution waitable timer handle (`CreateWaitableTimerExW`
/// with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`, Windows 10 1803+). Falls back
/// to `None` on environments that refuse it so `sleep_precise` degrades cleanly
/// to `std::thread::sleep`.
struct HighResTimer(windows_sys::Win32::Foundation::HANDLE);

impl HighResTimer {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, TIMER_ALL_ACCESS,
        };
        // SAFETY: creating an unnamed, auto-reset high-resolution waitable timer.
        let handle = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        if handle.is_null() { None } else { Some(Self(handle)) }
    }

    fn wait(&self, dur: Duration) -> bool {
        use windows_sys::Win32::System::Threading::{INFINITE, SetWaitableTimer, WaitForSingleObject};
        // Relative waitable timer due time is negative in 100-nanosecond units.
        let ticks_100ns = dur.as_nanos() / 100;
        let Ok(ticks) = i64::try_from(ticks_100ns) else {
            return false;
        };
        if ticks <= 0 {
            return true;
        }
        let due = -ticks;
        // SAFETY: `self.0` is a valid waitable timer handle owned by this thread.
        unsafe {
            if SetWaitableTimer(self.0, &due, 0, None, std::ptr::null(), 0) == 0 {
                return false;
            }
            WaitForSingleObject(self.0, INFINITE) == 0
        }
    }
}

impl Drop for HighResTimer {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `CreateWaitableTimerExW` and is non-null.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

thread_local! {
    static WAIT_TIMER: RefCell<Option<Option<HighResTimer>>> = const { RefCell::new(None) };
}

/// Sleeps for `dur` with sub-50 us precision on Windows 10 1803+ using a
/// cached thread-local high-resolution waitable timer plus a short spin tail.
/// Returns immediately without yielding on `Duration::ZERO` (zero-timeout
/// origin polls and already-late frames).
fn sleep_precise(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    let deadline = Instant::now() + dur;
    if dur > SPIN_TAIL {
        let coarse = dur - SPIN_TAIL;
        let waited = WAIT_TIMER.with(|cell| {
            let mut slot = cell.borrow_mut();
            let timer = slot.get_or_insert_with(HighResTimer::open);
            timer.as_ref().is_some_and(|t| t.wait(coarse))
        });
        if !waited {
            // Fallback for environments without high-resolution waitable timers:
            // coarse `std::thread::sleep` only when there is enough slack to avoid
            // overshooting the spin tail on a 1 ms tick.
            if coarse > Duration::from_millis(2) {
                std::thread::sleep(coarse - Duration::from_millis(1));
            } else {
                std::thread::sleep(dur);
                return;
            }
        }
    }
    // Cap the spin loop to `2 * SPIN_TAIL` in case a fallback sleep returned
    // unexpectedly early, so we never burn CPU indefinitely.
    let mut now = Instant::now();
    if deadline.saturating_duration_since(now) <= SPIN_TAIL * 2 {
        while now < deadline {
            std::hint::spin_loop();
            now = Instant::now();
        }
    } else if now < deadline {
        std::thread::sleep(deadline - now);
    }
}

/// Waits out a background, loading, or input-hold cap without a busy spin tail.
fn sleep_unfocused(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    let waited = WAIT_TIMER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let timer = slot.get_or_insert_with(HighResTimer::open);
        timer.as_ref().is_some_and(|t| t.wait(dur))
    });
    if !waited {
        std::thread::sleep(dur);
    }
}

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
    generation: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Persistent user FPS cap from startup (`LARP_FRAME_RATE` / settings file) or a live
/// settings menu change, in microseconds (`0` = inactive). Persists across subsequent
/// title `SetFrameIntervalX` calls until cleared via `apply_live_fps(None)` or `apply_startup_fps(None)`.
static STARTUP_OVERRIDE_US: AtomicU64 = AtomicU64::new(0);
static STARTUP_OVERRIDE_INIT: std::sync::Once = std::sync::Once::new();
static AUTO_VRR: AtomicBool = AtomicBool::new(false);
const UNLIMITED_US: u64 = 1_000;
/// Foreground focus state of the presentation window (`true` by default so
/// headless / automated runs never throttle unless `LARP_UNFOCUSED_FPS > 0`).
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
/// Optional FPS cap in microseconds while unfocused (`LARP_UNFOCUSED_FPS`;
/// `0` = disabled by default).
static UNFOCUSED_CAP_US: AtomicU64 = AtomicU64::new(0);
static UNFOCUSED_CAP_INIT: std::sync::Once = std::sync::Once::new();
static PACING_OVERRIDE_NS: AtomicU64 = AtomicU64::new(0);
static VBLANK_HOLD_NS: AtomicU64 = AtomicU64::new(0);
static INPUT_HELD: AtomicBool = AtomicBool::new(false);
const INPUT_HOLD_CAP: Duration = Duration::from_micros(33_333);
const LOADING_SCREEN_CAP: Duration = Duration::from_micros(16_667);
static LOADING_CAP_US: AtomicU64 = AtomicU64::new(0);

/// Frame pacing mode (`LARP_FRAME_PACING`, #72):
/// - `Cap` (default): preserve existing fixed-tick frame cap behavior.
/// - `Smooth`: EMA-smoothed dynamic frame interval with bounded slew so
///   oscillating scenes stay even while respecting active frame & focus caps.
/// - `Static`: steady phase-locked interval (`LARP_FRAME_PACING_FPS` or active cap),
///   re-anchoring on late frames to prevent catch-up bursts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PacingMode {
    Cap = 0,
    Smooth = 1,
    Static = 2,
}

impl PacingMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Smooth,
            2 => Self::Static,
            _ => Self::Cap,
        }
    }
}

static PACING_MODE: AtomicU8 = AtomicU8::new(PacingMode::Cap as u8);
/// Explicit target interval in microseconds from `LARP_FRAME_PACING_FPS` (`0` = `auto`).
static PACING_TARGET_US: AtomicU64 = AtomicU64::new(0);
static PACING_INIT: std::sync::Once = std::sync::Once::new();

fn parse_pacing_mode(raw: Option<&str>) -> PacingMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("smooth") => PacingMode::Smooth,
        Some("static") => PacingMode::Static,
        _ => PacingMode::Cap,
    }
}

/// Parses `LARP_FRAME_PACING_FPS`: `"auto"` / unset / `"0"` / invalid -> `None`;
/// finite positive FPS in `1.0..=1000.0` -> `Some(interval_us)`.
fn parse_pacing_fps_us(raw: Option<&str>) -> Option<u64> {
    let s = raw?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") || s == "0" {
        return None;
    }
    let fps = s.parse::<f64>().ok()?;
    if !fps.is_finite() || !(1.0..=1000.0).contains(&fps) {
        return None;
    }
    Some((1_000_000.0 / fps).round().max(1_000.0) as u64)
}

fn ensure_pacing_initialized() {
    PACING_INIT.call_once(|| {
        let mode = parse_pacing_mode(std::env::var("LARP_FRAME_PACING").ok().as_deref());
        let target_us = parse_pacing_fps_us(std::env::var("LARP_FRAME_PACING_FPS").ok().as_deref()).unwrap_or(0);
        PACING_MODE.store(mode as u8, Ordering::Release);
        PACING_TARGET_US.store(target_us, Ordering::Release);
        if mode != PacingMode::Cap || target_us != 0 {
            tracing::info!(
                ?mode,
                target_us,
                "frame pacing: configured (LARP_FRAME_PACING / LARP_FRAME_PACING_FPS)"
            );
        }
    });
}

/// Returns the active frame pacing mode (`Cap`, `Smooth`, or `Static`).
pub fn pacing_mode() -> PacingMode {
    ensure_pacing_initialized();
    PacingMode::from_u8(PACING_MODE.load(Ordering::Acquire))
}

/// Updates the active frame pacing mode and optional target FPS live at runtime (#72).
pub fn set_pacing(mode: PacingMode, fps: Option<f64>) {
    ensure_pacing_initialized();
    let target_us = fps
        .filter(|f| f.is_finite() && (1.0..=1000.0).contains(f))
        .map_or(0, |f| (1_000_000.0 / f).round().max(1_000.0) as u64);
    PACING_MODE.store(mode as u8, Ordering::Release);
    PACING_TARGET_US.store(target_us, Ordering::Release);
    PACER.lock().unwrap_or_else(|e| e.into_inner()).reset();
    tracing::info!(?mode, target_us, "frame pacing: updated live");
}

fn auto_vrr_request() -> crate::pacing::CapRequest {
    ensure_startup_override_initialized();
    if AUTO_VRR.load(Ordering::Acquire) && STARTUP_OVERRIDE_US.load(Ordering::Acquire) <= UNLIMITED_US {
        crate::pacing::CapRequest::Auto
    } else {
        crate::pacing::CapRequest::Off
    }
}

fn follow_auto_vrr() {
    if AUTO_VRR.load(Ordering::Acquire) {
        crate::pacing::set_request(auto_vrr_request());
    }
}

/// Starts the run on automatic VRR pacing unless `LARP_FRAME_CAP` already sets a shown cap.
pub fn start_auto_vrr() {
    if std::env::var_os(crate::pacing::ENV).is_none() {
        AUTO_VRR.store(true, Ordering::Release);
        follow_auto_vrr();
    }
}

/// Applies a frame pacing choice live. Automatic pacing yields to an explicit frame rate cap.
pub fn set_pacing_token(token: &str) {
    let token = token.trim().to_ascii_lowercase();
    AUTO_VRR.store(matches!(token.as_str(), "auto" | "auto_vrr"), Ordering::Release);
    crate::pacing::set_request(auto_vrr_request());
    set_pacing(parse_pacing_mode(Some(&token)), None);
}

#[derive(Default)]
struct PacerState {
    /// Phase-locked next deadline for `PacingMode::Static`.
    static_deadline: Option<Instant>,
    /// Previous frame release instant for `PacingMode::Smooth`.
    smooth_last: Option<Instant>,
    /// Current EMA-smoothed frame interval in microseconds for `PacingMode::Smooth`.
    smooth_target_us: f64,
    generation: u64,
}

fn pacer_floor(cap: Duration, explicit: Option<Duration>) -> Duration {
    explicit.map_or(cap, |e| e.max(cap)).max(Duration::from_millis(1))
}

impl PacerState {
    fn reset(&mut self) {
        self.static_deadline = None;
        self.smooth_last = None;
        self.smooth_target_us = 0.0;
    }

    fn follow(&mut self, generation: u64) {
        if self.generation != generation {
            self.reset();
            self.generation = generation;
        }
    }

    /// Computes wait duration for `PacingMode::Static` at timestamp `now`.
    fn pace_static(&mut self, now: Instant, cap: Duration, explicit: Option<Duration>) -> Duration {
        let interval = pacer_floor(cap, explicit);
        match self.static_deadline {
            None => {
                self.static_deadline = Some(now + interval);
                Duration::ZERO
            }
            Some(deadline) => {
                if now < deadline {
                    let wait = deadline - now;
                    self.static_deadline = Some(deadline + interval);
                    wait
                } else {
                    // Re-anchor on late frames so a hitch never causes catch-up bursts.
                    self.static_deadline = Some(now + interval);
                    Duration::ZERO
                }
            }
        }
    }

    /// Computes wait duration for `PacingMode::Smooth` at timestamp `now`.
    /// Tracks real frame times with asymmetric EMA (faster rise on heavy frames,
    /// gentler decay on lighter frames) and bounded per-frame slew, rejecting
    /// >250 ms loading hitches and always honoring active frame & focus caps.
    fn pace_smooth(&mut self, now: Instant, cap: Duration, explicit: Option<Duration>) -> Duration {
        const HITCH: Duration = Duration::from_millis(250);
        const ALPHA_UP: f64 = 0.25;
        const ALPHA_DOWN: f64 = 0.08;
        const MAX_UP_US: f64 = 2_000.0;
        const MAX_DOWN_US: f64 = 500.0;

        let min_f = pacer_floor(cap, explicit).as_nanos() as f64 / 1_000.0;
        let max_f = 100_000f64.max(min_f);

        let Some(prev) = self.smooth_last else {
            self.smooth_target_us = min_f;
            self.smooth_last = Some(now);
            return Duration::ZERO;
        };

        let work = now.saturating_duration_since(prev);
        if work > HITCH {
            // Loading screen / pause hitch: keep prior smoothed target clamped, reset anchor.
            self.smooth_target_us = self.smooth_target_us.clamp(min_f, max_f);
            self.smooth_last = Some(now);
            return Duration::ZERO;
        }
        let work_us = work.as_nanos() as f64 / 1_000.0;

        if self.smooth_target_us < min_f {
            self.smooth_target_us = min_f;
        }
        let sample = work_us.clamp(min_f, max_f);
        let delta = if sample > self.smooth_target_us {
            ((sample - self.smooth_target_us) * ALPHA_UP).min(MAX_UP_US)
        } else {
            -((self.smooth_target_us - sample) * ALPHA_DOWN).min(MAX_DOWN_US)
        };
        self.smooth_target_us = (self.smooth_target_us + delta).clamp(min_f, max_f);

        let sleep_ns = ((self.smooth_target_us - work_us).max(0.0) * 1_000.0).round() as u64;
        let sleep = Duration::from_nanos(sleep_ns);
        self.smooth_last = Some(now + sleep);
        sleep
    }

    /// Runs the active pacer and clamps the wait to `limit` so a blocking wait
    /// never returns `TIMEOUT` after advancing the pacer's deadline, keeping the
    /// internal phase anchor aligned with `now + clamped`.
    fn pace_clamped(
        &mut self,
        mode: PacingMode,
        now: Instant,
        cap: Duration,
        explicit: Option<Duration>,
        limit: Duration,
    ) -> Duration {
        let raw = match mode {
            PacingMode::Static => self.pace_static(now, cap, explicit),
            PacingMode::Smooth => self.pace_smooth(now, cap, explicit),
            PacingMode::Cap => Duration::ZERO,
        };
        if raw <= limit {
            return raw;
        }
        let clamped = limit;
        match mode {
            PacingMode::Static => {
                self.static_deadline = Some(now + clamped + pacer_floor(cap, explicit));
            }
            PacingMode::Smooth => {
                self.smooth_last = Some(now + clamped);
            }
            PacingMode::Cap => {}
        }
        clamped
    }
}

static PACER: Mutex<PacerState> = Mutex::new(PacerState {
    static_deadline: None,
    smooth_last: None,
    smooth_target_us: 0.0,
    generation: 0,
});

#[inline]
fn fps_to_interval_us(fps: u32) -> u64 {
    let clamped = fps.clamp(1, 1000);
    (1_000_000u64 + u64::from(clamped) / 2) / u64::from(clamped)
}

/// Parses `LARP_FRAME_RATE` from an env string: `"0"` / `"unlimited"` -> `1000` fps,
/// `1..=1000` -> `Some(v)`, out-of-range (`> 1000`) / unset / invalid -> `None`
/// (matching `larp_game::settings` / `larp_hle::settings` validation).
fn parse_env_fps(raw: Option<&str>) -> Option<u32> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if s == "0" || s.eq_ignore_ascii_case("unlimited") {
        return Some(1000);
    }
    s.parse::<u32>().ok().filter(|&v| (1..=1000).contains(&v))
}

/// The variable that caps the frame rate while the window is in the background.
pub const UNFOCUSED_FPS_VAR: &str = "LARP_UNFOCUSED_FPS";

/// Parses `LARP_UNFOCUSED_FPS`: unset / `"0"` / `"off"` / `"false"` / `"no"` -> `None`
/// (cap disabled by default so unfocused benchmarks never throttle); `1..=1000` -> `Some(fps)`.
pub fn parse_unfocused_fps(raw: Option<&str>) -> Option<u32> {
    let s = raw?.trim();
    if s.is_empty()
        || s == "0"
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("no")
    {
        return None;
    }
    s.parse::<u32>().ok().filter(|&v| (1..=1000).contains(&v))
}

fn ensure_unfocused_cap_initialized() {
    UNFOCUSED_CAP_INIT.call_once(|| {
        if let Some(fps) = parse_unfocused_fps(std::env::var(UNFOCUSED_FPS_VAR).ok().as_deref()) {
            let us = fps_to_interval_us(fps);
            UNFOCUSED_CAP_US.store(us, Ordering::Release);
            let interval = Duration::from_micros(us);
            tracing::info!(
                fps,
                ?interval,
                "frame interval: unfocused FPS cap armed (LARP_UNFOCUSED_FPS)"
            );
        }
    });
}

#[inline]
fn unfocused_cap_us() -> u64 {
    ensure_unfocused_cap_initialized();
    UNFOCUSED_CAP_US.load(Ordering::Acquire)
}

#[inline]
fn interval_for_focus(base: Duration, focused: bool, unfocused_cap_us: u64) -> Duration {
    if focused || unfocused_cap_us == 0 {
        base
    } else {
        base.max(Duration::from_micros(unfocused_cap_us))
    }
}

#[inline]
fn interval_for_input_hold(interval: Duration, held: bool) -> Duration {
    if held { interval.max(INPUT_HOLD_CAP) } else { interval }
}

#[inline]
fn sleeps_without_spin(unfocused_throttled: bool, input_held: bool, loading_cap: Duration) -> bool {
    unfocused_throttled || input_held || !loading_cap.is_zero()
}

fn parse_loading_cap(raw: Option<&str>) -> Duration {
    match raw.and_then(|s| s.trim().parse::<u32>().ok()) {
        Some(0) => Duration::ZERO,
        Some(fps @ 1..=1000) => Duration::from_micros(fps_to_interval_us(fps)),
        _ => LOADING_SCREEN_CAP,
    }
}

fn loading_cap() -> Duration {
    Duration::from_micros(LOADING_CAP_US.load(Ordering::Relaxed))
}

fn set_loading_cap(loading: bool, configured_cap: impl FnOnce() -> Duration) {
    let us = if loading { configured_cap().as_micros() as u64 } else { 0 };
    if LOADING_CAP_US.load(Ordering::Relaxed) != us {
        commit(|| LOADING_CAP_US.swap(us, Ordering::Relaxed) != us);
    }
}

fn follow_loading_screen() {
    // Frame tests drive the cap independently of the overlay's global state.
    if !cfg!(test) {
        use crate::overlay::ingame;
        static CAP: OnceLock<Duration> = OnceLock::new();
        set_loading_cap(ingame::on_loading_screen(), || {
            *CAP.get_or_init(|| {
                if ingame::bench_mode(std::env::vars()) {
                    Duration::ZERO
                } else {
                    parse_loading_cap(std::env::var("LARP_LOADING_FPS").ok().as_deref())
                }
            })
        });
    }
}

#[cfg(not(test))]
fn pipeline_holds_input() -> bool {
    crate::pipeline::holding_input()
}

#[cfg(test)]
fn pipeline_holds_input() -> bool {
    false
}

fn follow_input_hold() {
    let held = pipeline_holds_input();
    if INPUT_HELD.load(Ordering::Acquire) != held && commit(|| INPUT_HELD.swap(held, Ordering::AcqRel) != held) {
        tracing::info!(
            held,
            cap_us = INPUT_HOLD_CAP.as_micros() as u64,
            "frame interval: pipeline input hold caps the menu at 30 FPS without a spin"
        );
    }
}

#[inline]
fn with_override(interval: Duration) -> Duration {
    match PACING_OVERRIDE_NS.load(Ordering::Acquire) {
        0 => interval,
        ns => interval.max(Duration::from_nanos(ns)),
    }
}

#[inline]
fn title_with_focus(title: Duration) -> Duration {
    interval_for_focus(
        title,
        WINDOW_FOCUSED.load(Ordering::Acquire),
        UNFOCUSED_CAP_US.load(Ordering::Acquire),
    )
}

const MOST_HOLD_SHORTENING_PER_CENT: u128 = 1;

#[inline]
fn held_to_vblanks(interval: Duration) -> Duration {
    match VBLANK_HOLD_NS.load(Ordering::Acquire) {
        0 => interval,
        ns if u128::from(ns) * 100 < interval.as_nanos() * (100 - MOST_HOLD_SHORTENING_PER_CENT) => interval,
        ns => interval.min(Duration::from_nanos(ns)),
    }
}

#[inline]
fn paced(title: Duration) -> Duration {
    with_override(interval_for_input_hold(title_with_focus(title), INPUT_HELD.load(Ordering::Acquire)))
        .max(loading_cap())
}

#[inline]
fn schedule_for(title: Duration) -> Duration {
    held_to_vblanks(paced(title)).max(loading_cap())
}

fn fallback_title() -> Duration {
    match STARTUP_OVERRIDE_US.load(Ordering::Acquire) {
        0 => SIXTIETH,
        us => Duration::from_micros(us),
    }
}

fn ensure_inputs_initialized() {
    ensure_startup_override_initialized();
    ensure_unfocused_cap_initialized();
}

fn last_handed_out() -> u64 {
    LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tick {
    tick: u64,
    wait: Duration,
    interval: Duration,
    generation: u64,
}

impl Clock {
    fn new(now: Instant, interval: Duration, first: u64, generation: u64) -> Self {
        Self {
            start: now,
            interval,
            first,
            generation,
        }
    }

    fn rebase(&mut self, now: Instant, first: u64) {
        self.start = now;
        self.first = first;
        self.generation = self.generation.wrapping_add(1);
    }

    fn next(&self, now: Instant, interval: Duration, last: u64) -> Tick {
        let elapsed = now.saturating_duration_since(self.start).as_nanos();
        let step = interval.as_nanos().max(1);
        let tick = (self.first + (elapsed / step + 1) as u64).max(last + 1);
        let at = u128::from(tick - self.first) * step;
        Tick {
            tick,
            wait: Duration::from_nanos(u64::try_from(at.saturating_sub(elapsed)).unwrap_or(u64::MAX)),
            interval,
            generation: self.generation,
        }
    }
}

fn commit(change: impl FnOnce() -> bool) -> bool {
    ensure_inputs_initialized();
    let mut guard = clock();
    let before = guard.as_ref().map(|c| schedule_for(c.interval));
    let changed = change();
    if let Some(c) = guard.as_mut()
        && before != Some(schedule_for(c.interval))
    {
        c.rebase(Instant::now(), last_handed_out());
    }
    changed
}

pub(crate) fn set_pacing_override(interval: Option<Duration>) {
    let ns = interval.map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX).max(1));
    if commit(|| PACING_OVERRIDE_NS.swap(ns, Ordering::AcqRel) != ns) {
        tracing::info!(override_ns = ns, "frame interval: shown-frame cap clock override");
    }
}

pub(crate) fn hold_to_vblanks(period: Option<Duration>) {
    let ns = period.map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX).max(1));
    if VBLANK_HOLD_NS.load(Ordering::Acquire) != ns && commit(|| VBLANK_HOLD_NS.swap(ns, Ordering::AcqRel) != ns) {
        tracing::info!(hold_ns = ns, "frame interval: held just under the display's vblanks");
    }
}

pub(crate) fn paced_interval() -> Duration {
    ensure_inputs_initialized();
    follow_loading_screen();
    let guard = clock();
    paced(guard.as_ref().map_or_else(fallback_title, |c| c.interval))
}

#[cfg(test)]
pub(crate) fn title_interval() -> Duration {
    ensure_inputs_initialized();
    clock().as_ref().map_or_else(fallback_title, |c| c.interval)
}

pub(crate) fn title_schedule() -> Duration {
    ensure_inputs_initialized();
    let guard = clock();
    title_with_focus(guard.as_ref().map_or_else(fallback_title, |c| c.interval))
}

#[inline]
pub(crate) fn unfocused_throttled() -> bool {
    !WINDOW_FOCUSED.load(Ordering::Relaxed) && unfocused_cap_us() != 0
}

/// Applies an unfocused FPS cap at runtime (`None` or `Some(0)` disables it).
pub fn apply_unfocused_fps(fps: Option<u32>) {
    ensure_unfocused_cap_initialized();
    let us = fps.filter(|&f| f > 0).map_or(0, fps_to_interval_us);
    commit(|| UNFOCUSED_CAP_US.swap(us, Ordering::AcqRel) != us);
}

/// Updates foreground focus of the presentation window (`host.rs` `WM_ACTIVATE`).
pub(crate) fn set_window_focused(focused: bool) {
    commit(|| WINDOW_FOCUSED.swap(focused, Ordering::AcqRel) != focused);
}

/// Whether the presentation window currently has foreground focus.
#[inline]
pub fn window_focused() -> bool {
    WINDOW_FOCUSED.load(Ordering::Acquire)
}

/// Recovers foreground focus state from Win32 when startup `WM_ACTIVATE` was missed.
pub fn heal_window_focus() {
    crate::host::heal_window_focus();
}

fn ensure_startup_override_initialized() {
    STARTUP_OVERRIDE_INIT.call_once(|| {
        if let Some(fps) = parse_env_fps(std::env::var("LARP_FRAME_RATE").ok().as_deref()) {
            let us = fps_to_interval_us(fps);
            STARTUP_OVERRIDE_US.store(us, Ordering::Release);
            let interval = Duration::from_micros(us);
            tracing::info!(
                fps,
                ?interval,
                "frame interval: armed startup LARP_FRAME_RATE env override"
            );
        }
    });
}

/// Applies a saved or environment-supplied startup cap immediately and keeps it
/// across subsequent title `SetFrameIntervalX` calls until changed in F10.
pub fn apply_startup_fps(fps: Option<u32>) {
    ensure_startup_override_initialized();
    let mut clock = clock();
    let Some(fps) = fps.filter(|&f| f > 0) else {
        STARTUP_OVERRIDE_US.store(0, Ordering::Release);
        drop(clock);
        follow_auto_vrr();
        return;
    };
    let us = fps_to_interval_us(fps);
    STARTUP_OVERRIDE_US.store(us, Ordering::Release);
    let interval = Duration::from_micros(us);
    set_clock_interval(&mut clock, interval);
    drop(clock);
    follow_auto_vrr();
    tracing::info!(
        fps,
        ?interval,
        "frame interval: applied startup LARP_FRAME_RATE setting"
    );
}

/// Applies a live `frame_rate` cap from settings immediately and persists it
/// across subsequent title `SetFrameIntervalX` calls until cleared (`None`).
pub fn apply_live_fps(fps: Option<u32>) {
    ensure_startup_override_initialized();
    let mut clock = clock();
    let Some(fps) = fps.filter(|&f| f > 0) else {
        STARTUP_OVERRIDE_US.store(0, Ordering::Release);
        drop(clock);
        follow_auto_vrr();
        return;
    };
    let us = fps_to_interval_us(fps);
    STARTUP_OVERRIDE_US.store(us, Ordering::Release);
    let interval = Duration::from_micros(us);
    set_clock_interval(&mut clock, interval);
    drop(clock);
    follow_auto_vrr();
    tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
}

fn set_clock_interval(clock: &mut Option<Clock>, interval: Duration) {
    let now = Instant::now();
    let first = last_handed_out();
    match clock.as_mut() {
        Some(c) => {
            c.interval = interval;
            c.rebase(now, first);
        }
        None => *clock = Some(Clock::new(now, interval, first, 1)),
    }
}

fn effective_interval_us(asked_us: u32) -> Duration {
    let override_us = STARTUP_OVERRIDE_US.load(Ordering::Acquire);
    if override_us != 0 {
        return Duration::from_micros(override_us);
    }
    match asked_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    }
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    ensure_startup_override_initialized();
    let mut clock = clock();
    let interval = effective_interval_us(length);
    set_clock_interval(&mut clock, interval);
    drop(clock);
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    S_OK
}

/// The clock's interval now (startup `LARP_FRAME_RATE` override or a sixtieth before the title set one).
#[cfg(test)]
pub(crate) fn clock_interval() -> Duration {
    ensure_inputs_initialized();
    let guard = clock();
    schedule_for(guard.as_ref().map_or_else(fallback_title, |c| c.interval))
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn begin_next() -> u64 {
    FRAME.fetch_add(1, Ordering::Relaxed) + 1
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), the wait, and the interval used for both.
fn next_tick(kind: u32) -> Tick {
    ensure_inputs_initialized();
    follow_input_hold();
    follow_loading_screen();
    let mut guard = clock();
    let now = Instant::now();
    let c = guard.get_or_insert_with(|| Clock::new(now, fallback_title(), 0, 1));
    c.next(now, schedule_for(c.interval), last(kind).load(Ordering::Relaxed))
}

fn publish(kind: u32, tick: &Tick) -> bool {
    let guard = clock();
    let current = guard.as_ref().is_some_and(|c| c.generation == tick.generation);
    if current {
        last(kind).fetch_max(tick.tick, Ordering::Relaxed);
    }
    current
}

#[cfg(test)]
thread_local! {
    static SLEPT: RefCell<Vec<(Duration, bool)>> = const { RefCell::new(Vec::new()) };
}

fn sleep_for(dur: Duration, unfocused: bool) {
    #[cfg(test)]
    SLEPT.with(|s| s.borrow_mut().push((dur, unfocused)));
    if unfocused {
        sleep_unfocused(dur);
    } else {
        sleep_precise(dur);
    }
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    wait_for(kind, timeout_ms, flags, |frame| {
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    })
}

fn wait_for(kind: u32, timeout_ms: u32, flags: u32, begin: impl FnOnce(u64)) -> HRESULT {
    let origin = kind == ORIGIN;
    let mut next = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let is_blocking_wait = limit >= next.interval;
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if !is_blocking_wait {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    let mode = pacing_mode();
    if !origin && is_blocking_wait && mode != PacingMode::Cap {
        let explicit = match PACING_TARGET_US.load(Ordering::Acquire) {
            0 => None,
            us => Some(Duration::from_micros(us)),
        };
        let now = Instant::now();
        let mut pacer = PACER.lock().unwrap_or_else(|e| e.into_inner());
        pacer.follow(next.generation);
        next.wait = pacer.pace_clamped(mode, now, next.interval, explicit, limit);
    } else if limit >= next.wait
        && next.tick > last(kind).load(Ordering::Relaxed) + 1
    {
        // A blocking wait for an event that has happened since the last wait
        // for it ended (a frame took longer than a tick) ends at once, on the
        // tick that passed: sleeping on to the next one cost 17 ms of every
        // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
        // time-out shorter than a tick) answer as before.
        next.tick -= 1;
        next.wait = Duration::ZERO;
    }
    crate::framewaits::slept(next.wait.min(limit).as_micros() as u64);
    crate::host::heal_window_focus();
    let calm = sleeps_without_spin(unfocused_throttled(), INPUT_HELD.load(Ordering::Acquire), loading_cap());
    let hr = if next.wait > limit {
        sleep_for(limit, calm);
        TIMEOUT
    } else {
        sleep_for(next.wait, calm);
        publish(kind, &next);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, next.wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        begin(frame);
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick = next.tick,
        wait_us = next.wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no frame records are kept. Report their unavailability to the caller.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_FALSE
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn missing_frame_statistics_are_unavailable_and_leave_output_untouched() {
        let mut count = 1;
        let mut out = [0xa5; 64];
        let status = statistics(std::ptr::null(), 1, 0x11100, &mut count, out.as_mut_ptr());
        assert_eq!(status, S_FALSE);
        assert_eq!(count, 0);
        assert_eq!(out, [0xa5; 64]);
        let status = statistics(std::ptr::null(), 1, 0, std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(status, S_FALSE);
    }

    #[test]
    fn sleep_precise_zero_returns_immediately() {
        let t = Instant::now();
        for _ in 0..1000 {
            sleep_precise(Duration::ZERO);
        }
        assert!(t.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn sleep_precise_reaches_deadline() {
        let target = Duration::from_millis(5);
        let t = Instant::now();
        sleep_precise(target);
        let elapsed = t.elapsed();
        assert!(elapsed >= target, "woke early: {elapsed:?} < {target:?}");
    }

    pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn live_fps_override_persists_across_later_title_set_interval_calls() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_frame = FRAME.load(Ordering::Relaxed);
        FRAME.store(100, Ordering::Relaxed);

        apply_live_fps(Some(1000));
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(1_000));
        FRAME.store(205, Ordering::Relaxed);
        assert_eq!(
            effective_interval_us(16_667),
            Duration::from_micros(1_000),
            "live FPS override must remain active 100+ frames after a title SetFrameIntervalX"
        );
        apply_live_fps(Some(240));
        FRAME.store(500, Ordering::Relaxed);
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(4_167));

        apply_live_fps(None);
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(16_667));
        FRAME.store(saved_frame, Ordering::Relaxed);
    }

    #[test]
    fn auto_vrr_paces_live_until_an_explicit_frame_rate_and_manual_turns_it_off() {
        use crate::pacing::CapRequest;
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _pacing = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::pacing::testing::force(None);
        apply_live_fps(None);

        set_pacing_token("auto_vrr");
        assert_eq!(crate::pacing::request(), CapRequest::Auto);
        apply_live_fps(Some(90));
        assert_eq!(crate::pacing::request(), CapRequest::Off);
        apply_live_fps(None);
        assert_eq!(crate::pacing::request(), CapRequest::Auto);
        set_pacing_token("manual");
        assert_eq!(crate::pacing::request(), CapRequest::Off);
        apply_live_fps(None);
        assert_eq!(crate::pacing::request(), CapRequest::Off);

        apply_live_fps(Some(90));
        set_pacing_token("auto_vrr");
        assert_eq!(crate::pacing::request(), CapRequest::Off);
        apply_live_fps(None);
        assert_eq!(crate::pacing::request(), CapRequest::Auto);
        set_pacing_token("manual");
    }

    #[test]
    fn startup_fps_override_persists_across_title_set_interval_until_cleared() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_frame = FRAME.load(Ordering::Relaxed);
        assert_eq!(parse_env_fps(None), None);
        assert_eq!(parse_env_fps(Some("")), None);
        assert_eq!(parse_env_fps(Some("bad")), None);
        assert_eq!(parse_env_fps(Some("0")), Some(1000));
        assert_eq!(parse_env_fps(Some("unlimited")), Some(1000));
        assert_eq!(parse_env_fps(Some(" 240 ")), Some(240));
        assert_eq!(parse_env_fps(Some("9999")), None);

        FRAME.store(0, Ordering::Relaxed);
        apply_startup_fps(Some(240));
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(4_167));
        assert_eq!(effective_interval_us(33_333), Duration::from_micros(4_167));
        FRAME.store(500, Ordering::Relaxed);
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(4_167));

        apply_live_fps(Some(60));
        assert_eq!(effective_interval_us(33_333), Duration::from_micros(16_667));
        FRAME.store(510, Ordering::Relaxed);
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(16_667));

        apply_live_fps(None);
        apply_startup_fps(None);
        FRAME.store(saved_frame, Ordering::Relaxed);
    }

    #[test]
    fn first_wait_uses_the_startup_cap_before_the_title_sets_an_interval() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ensure_startup_override_initialized();
        // The environment path arms the override before a Clock exists.
        let old_clock = clock().take();
        let old_startup = STARTUP_OVERRIDE_US.swap(25_000, Ordering::Relaxed);
        let interval = next_tick(ORIGIN).interval;
        let stored = clock().as_ref().unwrap().interval;
        *clock() = old_clock;
        STARTUP_OVERRIDE_US.store(old_startup, Ordering::Relaxed);
        assert_eq!(stored, Duration::from_millis(25));
        let focused = WINDOW_FOCUSED.load(Ordering::Relaxed);
        assert_eq!(interval, interval_for_focus(stored, focused, unfocused_cap_us()));
    }

    #[test]
    fn the_pipeline_input_hold_caps_pacing_at_30_fps_and_sleeps_without_a_spin() {
        let cap = Duration::from_micros(33_333);
        assert_eq!(interval_for_input_hold(Duration::from_micros(16_667), true), cap);
        assert_eq!(interval_for_input_hold(Duration::from_micros(6_944), true), cap);
        assert_eq!(interval_for_input_hold(Duration::from_micros(50_000), true), Duration::from_micros(50_000));
        assert_eq!(interval_for_input_hold(Duration::from_micros(16_667), false), Duration::from_micros(16_667));
        assert!(sleeps_without_spin(false, true, Duration::ZERO));
        assert!(sleeps_without_spin(true, false, Duration::ZERO));
        assert!(!sleeps_without_spin(false, false, Duration::ZERO));

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old_clock = clock().replace(Clock::new(Instant::now(), Duration::from_micros(16_667), 0, 1));
        let old_override = PACING_OVERRIDE_NS.swap(0, Ordering::AcqRel);
        let focused = WINDOW_FOCUSED.swap(true, Ordering::AcqRel);
        let held = INPUT_HELD.swap(true, Ordering::AcqRel);
        let during = paced_interval();
        INPUT_HELD.store(false, Ordering::Release);
        let after = paced_interval();
        *clock() = old_clock;
        PACING_OVERRIDE_NS.store(old_override, Ordering::Release);
        WINDOW_FOCUSED.store(focused, Ordering::Release);
        INPUT_HELD.store(held, Ordering::Release);
        assert_eq!(during, cap);
        assert_eq!(after, Duration::from_micros(16_667));
    }

    #[test]
    fn loading_screen_fps_defaults_to_sixty_and_accepts_zero_or_valid_overrides() {
        for raw in [None, Some("bogus"), Some("1001")] {
            assert_eq!(parse_loading_cap(raw), Duration::from_micros(16_667));
        }
        assert_eq!(parse_loading_cap(Some("0")), Duration::ZERO);
        assert_eq!(parse_loading_cap(Some(" 120 ")), Duration::from_micros(8_333));
        assert_eq!(parse_loading_cap(Some("1")), Duration::from_secs(1));
        assert_eq!(parse_loading_cap(Some("1000")), Duration::from_millis(1));
    }

    #[test]
    fn loading_screen_cap_uses_calm_sleep_and_gameplay_resumes_at_the_title_rate() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gameplay = Duration::from_micros(4_167);
        let old_clock = clock().replace(Clock::new(Instant::now() - Duration::from_secs(10), gameplay, 0, 1));
        let old_override = PACING_OVERRIDE_NS.swap(0, Ordering::Relaxed);
        let old_hold = VBLANK_HOLD_NS.swap(16_600_000, Ordering::Relaxed);
        let focused = WINDOW_FOCUSED.swap(true, Ordering::Relaxed);
        let old_input = INPUT_HELD.swap(false, Ordering::Relaxed);

        set_loading_cap(true, || parse_loading_cap(None));
        let loading = next_tick(ORIGIN);
        let loading_calm = sleeps_without_spin(false, false, loading_cap());

        INPUT_HELD.store(true, Ordering::Relaxed);
        let held = paced_interval();
        INPUT_HELD.store(false, Ordering::Relaxed);

        set_loading_cap(true, || parse_loading_cap(Some("0")));
        let disabled = next_tick(ORIGIN);
        set_loading_cap(true, || parse_loading_cap(None));
        set_loading_cap(false, || parse_loading_cap(None));
        let resumed = next_tick(ORIGIN);
        let gameplay_calm = sleeps_without_spin(false, false, loading_cap());

        *clock() = old_clock;
        PACING_OVERRIDE_NS.store(old_override, Ordering::Relaxed);
        VBLANK_HOLD_NS.store(old_hold, Ordering::Relaxed);
        WINDOW_FOCUSED.store(focused, Ordering::Relaxed);
        INPUT_HELD.store(old_input, Ordering::Relaxed);

        assert_eq!(loading.interval, Duration::from_micros(16_667));
        assert_eq!(loading.generation, 2);
        assert!(loading.wait <= loading.interval);
        assert!(loading_calm);
        assert_eq!(held, INPUT_HOLD_CAP);
        assert_eq!(disabled.interval, gameplay);
        assert_eq!(resumed.interval, gameplay);
        assert_eq!(resumed.generation, 5);
        assert!(!gameplay_calm);
    }

    #[test]
    fn a_vblank_hold_only_shortens_the_schedule_and_leaves_the_paced_interval_alone() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old_clock = clock().replace(Clock::new(Instant::now(), Duration::from_micros(33_333), 0, 1));
        let old_override = PACING_OVERRIDE_NS.swap(0, Ordering::AcqRel);
        let focused = WINDOW_FOCUSED.swap(true, Ordering::AcqRel);
        let generation = clock().as_ref().unwrap().generation;

        hold_to_vblanks(Some(Duration::from_micros(33_300)));
        let held = (clock_interval(), paced_interval(), next_tick(ORIGIN).interval, clock().as_ref().unwrap().generation);
        hold_to_vblanks(Some(Duration::from_micros(40_000)));
        let longer = (clock_interval(), paced_interval());
        hold_to_vblanks(None);
        let released = (clock_interval(), paced_interval());

        *clock() = old_clock;
        PACING_OVERRIDE_NS.store(old_override, Ordering::Release);
        WINDOW_FOCUSED.store(focused, Ordering::Release);
        assert_eq!(held, (Duration::from_micros(33_300), Duration::from_micros(33_333), Duration::from_micros(33_300), generation + 1));
        assert_eq!(longer, (Duration::from_micros(33_333), Duration::from_micros(33_333)));
        assert_eq!(released, (Duration::from_micros(33_333), Duration::from_micros(33_333)));
    }

    #[test]
    fn a_vblank_hold_far_shorter_than_the_paced_interval_never_speeds_the_schedule_up() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old_override = PACING_OVERRIDE_NS.swap(0, Ordering::AcqRel);
        let focused = WINDOW_FOCUSED.swap(true, Ordering::AcqRel);
        let old_clock = clock().take();
        let schedule = |title: Duration, hold: Option<Duration>| {
            *clock() = Some(Clock::new(Instant::now(), title, 0, 1));
            hold_to_vblanks(hold);
            let scheduled = clock_interval();
            hold_to_vblanks(None);
            scheduled
        };
        let thirty = Duration::from_nanos(33_333_333);
        let two_at_240 = Duration::from_nanos(8_325_000);
        let stale = schedule(thirty, Some(two_at_240));
        let matched = schedule(Duration::from_nanos(8_333_333), Some(two_at_240));
        let at_60 = schedule(thirty, Some(Duration::from_nanos(33_300_000)));
        let unlimited = schedule(Duration::from_millis(1), None);

        *clock() = old_clock;
        PACING_OVERRIDE_NS.store(old_override, Ordering::Release);
        WINDOW_FOCUSED.store(focused, Ordering::Release);
        assert_eq!(stale, thirty);
        assert_eq!(matched, two_at_240);
        assert_eq!(at_60, Duration::from_nanos(33_300_000));
        assert_eq!(unlimited, Duration::from_millis(1));
    }

    #[test]
    fn unfocused_fps_defaults_off_and_caps_interval_only_when_unfocused_and_explicitly_set() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(parse_unfocused_fps(None), None);
        assert_eq!(parse_unfocused_fps(Some("")), None);
        assert_eq!(parse_unfocused_fps(Some("0")), None);
        assert_eq!(parse_unfocused_fps(Some("off")), None);
        assert_eq!(parse_unfocused_fps(Some("false")), None);
        assert_eq!(parse_unfocused_fps(Some("no")), None);
        assert_eq!(parse_unfocused_fps(Some("bad")), None);
        assert_eq!(parse_unfocused_fps(Some("9999")), None);
        assert_eq!(parse_unfocused_fps(Some(" 20 ")), Some(20));
        assert_eq!(parse_unfocused_fps(Some("15")), Some(15));
        assert_eq!(parse_unfocused_fps(Some("60")), Some(60));

        let fps60 = Duration::from_micros(16_667);
        let fps10 = Duration::from_micros(100_000);
        let cap20 = fps_to_interval_us(20);
        assert_eq!(cap20, 50_000);

        // Default cap == 0 never throttles when unfocused (protects unfocused benchmarks).
        assert_eq!(interval_for_focus(fps60, false, 0), fps60);
        // Focused window never throttles even when a cap is armed.
        assert_eq!(interval_for_focus(fps60, true, cap20), fps60);
        // Unfocused with explicit cap slows 60 FPS -> 20 FPS, never speeds up 10 FPS.
        assert_eq!(interval_for_focus(fps60, false, cap20), Duration::from_micros(50_000));
        assert_eq!(interval_for_focus(fps10, false, cap20), fps10);

        // Live focus transitions update the tick interval cleanly and restore on refocus.
        apply_live_fps(Some(60));
        apply_unfocused_fps(None);
        set_window_focused(false);
        assert_eq!(next_tick(ORIGIN).interval, Duration::from_micros(16_667));
        assert!(!unfocused_throttled());

        apply_unfocused_fps(Some(20));
        assert_eq!(next_tick(ORIGIN).interval, Duration::from_micros(50_000));
        assert!(unfocused_throttled());

        set_window_focused(true);
        assert_eq!(next_tick(ORIGIN).interval, Duration::from_micros(16_667));
        assert!(!unfocused_throttled());

        apply_unfocused_fps(None);
        apply_live_fps(None);
    }

    #[test]
    fn pacing_override_floors_the_clock_and_feeds_the_title_pacers_as_their_one_sleep() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        apply_unfocused_fps(None);
        set_window_focused(true);
        apply_live_fps(Some(240));
        let title = Duration::from_micros(4_167);
        assert_eq!((clock_interval(), title_interval()), (title, title));

        let cap = Duration::from_nanos(14_545_455);
        set_pacing_override(Some(cap));
        assert_eq!((clock_interval(), title_interval()), (cap, title));
        let next = next_tick(ORIGIN);
        assert_eq!(next.interval, cap);
        assert!(next.wait <= cap);

        set_pacing_override(Some(Duration::from_micros(1_000)));
        assert_eq!(clock_interval(), title);

        set_pacing_override(Some(cap));
        let now = Instant::now();
        let mut steady = PacerState::default();
        assert_eq!(steady.pace_static(now, clock_interval(), None), Duration::ZERO);
        assert_eq!(steady.pace_static(now, clock_interval(), None), cap);
        let mut smooth = PacerState::default();
        assert_eq!(smooth.pace_smooth(now, clock_interval(), None), Duration::ZERO);
        assert_eq!(smooth.pace_smooth(now, clock_interval(), None), cap);

        set_pacing_override(None);
        assert_eq!((clock_interval(), title_interval()), (title, title));
        apply_live_fps(None);
    }

    #[test]
    fn pacing_env_parsers_handle_cap_smooth_static_and_fps() {
        assert_eq!(parse_pacing_mode(None), PacingMode::Cap);
        assert_eq!(parse_pacing_mode(Some("")), PacingMode::Cap);
        assert_eq!(parse_pacing_mode(Some("cap")), PacingMode::Cap);
        assert_eq!(parse_pacing_mode(Some(" SMOOTH ")), PacingMode::Smooth);
        assert_eq!(parse_pacing_mode(Some("Static")), PacingMode::Static);
        assert_eq!(parse_pacing_mode(Some("invalid")), PacingMode::Cap);

        assert_eq!(parse_pacing_fps_us(None), None);
        assert_eq!(parse_pacing_fps_us(Some("auto")), None);
        assert_eq!(parse_pacing_fps_us(Some("0")), None);
        assert_eq!(parse_pacing_fps_us(Some("-5")), None);
        assert_eq!(parse_pacing_fps_us(Some("9999")), None);
        assert_eq!(parse_pacing_fps_us(Some("40")), Some(25_000));
        assert_eq!(parse_pacing_fps_us(Some("59.94")), Some(16_683));
        assert_eq!(parse_pacing_fps_us(Some("60")), Some(16_667));
    }

    #[test]
    fn static_pacer_maintains_steady_interval_and_reanchors_after_late_frame() {
        let mut pacer = PacerState::default();
        let t0 = Instant::now();
        let cap_60 = Duration::from_micros(16_667);
        let explicit_40 = Some(Duration::from_micros(25_000));

        assert_eq!(pacer.pace_static(t0, cap_60, explicit_40), Duration::ZERO);
        assert_eq!(
            pacer.pace_static(t0 + Duration::from_millis(15), cap_60, explicit_40),
            Duration::from_millis(10)
        );
        assert_eq!(
            pacer.pace_static(t0 + Duration::from_millis(45), cap_60, explicit_40),
            Duration::from_millis(5)
        );
        assert_eq!(
            pacer.pace_static(t0 + Duration::from_millis(120), cap_60, explicit_40),
            Duration::ZERO
        );
        assert_eq!(
            pacer.pace_static(t0 + Duration::from_millis(130), cap_60, explicit_40),
            Duration::from_millis(15)
        );
        pacer.reset();
        assert_eq!(pacer.pace_static(t0, Duration::from_millis(50), explicit_40), Duration::ZERO);
        assert_eq!(
            pacer.pace_static(t0 + Duration::from_millis(10), Duration::from_millis(50), explicit_40),
            Duration::from_millis(40)
        );
    }

    #[test]
    fn smooth_pacer_tracks_oscillating_load_with_bounded_slew_and_rejects_hitches() {
        let mut pacer = PacerState::default();
        let mut now = Instant::now();
        let cap_60 = Duration::from_micros(16_667);

        assert_eq!(pacer.pace_smooth(now, cap_60, None), Duration::ZERO);

        let mut padded_valley = false;
        let mut prev_target = pacer.smooth_target_us;
        for i in 0..16 {
            let work_ms = if i % 2 == 0 { 20 } else { 30 };
            now += Duration::from_millis(work_ms);
            let wait = pacer.pace_smooth(now, cap_60, None);
            let step = pacer.smooth_target_us - prev_target;
            assert!(step <= 2_000.01 && step >= -500.01, "step out of bounds: {step}");
            if work_ms == 20 && !wait.is_zero() {
                padded_valley = true;
            }
            now += wait;
            prev_target = pacer.smooth_target_us;
        }
        assert!(padded_valley, "smooth pacer should pad fast valleys in oscillating load");
        let settled = pacer.smooth_target_us;
        assert!((21_000.0..=30_000.0).contains(&settled), "unexpected settled target: {settled}");

        now += Duration::from_millis(500);
        assert_eq!(pacer.pace_smooth(now, cap_60, None), Duration::ZERO);
        assert!((pacer.smooth_target_us - settled).abs() < 1.0);

        for _ in 0..60 {
            now += Duration::from_millis(8);
            let wait = pacer.pace_smooth(now, cap_60, None);
            now += wait;
        }
        assert!(pacer.smooth_target_us >= 16_667.0 - 0.5);
        assert!(pacer.smooth_target_us <= 16_667.0 + 500.0);
    }

    #[test]
    fn paced_wait_clamps_to_timeout_limit_and_stays_anchored() {
        let mut pacer = PacerState::default();
        let t0 = Instant::now();
        let cap_60 = Duration::from_micros(16_667);
        let explicit_30 = Some(Duration::from_micros(33_333));
        let limit = Duration::from_millis(20);

        // Static mode: raw wait of ~28.3 ms clamps cleanly to 20 ms limit (never > limit).
        assert_eq!(pacer.pace_clamped(PacingMode::Static, t0, cap_60, explicit_30, limit), Duration::ZERO);
        let t1 = t0 + Duration::from_millis(5);
        let waited = pacer.pace_clamped(PacingMode::Static, t1, cap_60, explicit_30, limit);
        assert_eq!(waited, limit);
        // Next frame arriving 10 ms after release (t1 + limit + 10ms) waits ~23.3 ms -> clamped to limit.
        let t2 = t1 + waited + Duration::from_millis(25);
        let next = pacer.pace_clamped(PacingMode::Static, t2, cap_60, explicit_30, limit);
        assert!(next <= limit);
        assert_eq!(next, Duration::from_micros(33_333) - Duration::from_millis(25));

        // Smooth mode: clamped wait never exceeds limit and anchors smooth_last at now + limit.
        pacer.reset();
        assert_eq!(pacer.pace_clamped(PacingMode::Smooth, t0, cap_60, Some(Duration::from_millis(50)), limit), Duration::ZERO);
        let waited_smooth = pacer.pace_clamped(
            PacingMode::Smooth,
            t0 + Duration::from_millis(5),
            cap_60,
            Some(Duration::from_millis(50)),
            limit,
        );
        assert_eq!(waited_smooth, limit);
        assert_eq!(pacer.smooth_last, Some(t0 + Duration::from_millis(5) + limit));
    }

    pub(crate) fn title_wait() -> (Duration, bool) {
        SLEPT.with(|s| s.borrow_mut().clear());
        assert_eq!(wait_for(2, 200, 0, |_| {}), S_OK);
        assert_eq!(wait_for(2, 200, 0, |_| {}), S_OK);
        SLEPT.with(|s| s.borrow_mut().pop()).expect("the title's wait is recorded")
    }

    pub(crate) fn calm_schedule() {
        set_pacing_override(None);
        apply_unfocused_fps(None);
        set_window_focused(true);
        apply_live_fps(None);
        apply_startup_fps(None);
    }

    fn run_at(clock: &Clock, mut now: Instant, interval: Duration, until: Duration, last: &mut u64) -> Instant {
        let end = now + until;
        while now < end {
            let next = clock.next(now, interval, *last);
            assert!(next.wait <= interval, "wait {:?} beyond {interval:?}", next.wait);
            now += next.wait;
            *last = next.tick;
        }
        now
    }

    #[test]
    fn interval_change_after_a_minute_waits_one_interval_not_a_stall() {
        let fast = Duration::from_millis(1);
        let slow = Duration::from_millis(20);
        let minute = Duration::from_secs(61);
        let t0 = Instant::now();

        let mut clock = Clock::new(t0, fast, 0, 1);
        let mut last = 0;
        let now = run_at(&clock, t0, fast, minute, &mut last);
        assert!(last >= 61_000);

        let unrebased = clock.next(now, slow, last);
        assert!(unrebased.wait > Duration::from_secs(1_100), "control: {:?}", unrebased.wait);

        let before = clock.generation;
        clock.rebase(now, last);
        assert_eq!(clock.generation, before + 1);
        let after = clock.next(now, slow, last);
        assert_eq!((after.tick, after.wait, after.generation), (last + 1, slow, before + 1));
        let now = run_at(&clock, now, slow, minute, &mut last);

        let unrebased = clock.next(now, fast, last);
        assert!(unrebased.wait <= fast);
        clock.rebase(now, last);
        let after = clock.next(now, fast, last);
        assert_eq!((after.tick, after.wait), (last + 1, fast));
        run_at(&clock, now, fast, minute, &mut last);
    }

    #[test]
    fn a_wait_from_an_older_generation_never_publishes_its_tick() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        calm_schedule();
        apply_live_fps(Some(1000));
        let stale = next_tick(2);
        set_pacing_override(Some(Duration::from_millis(20)));
        let before = last(2).load(Ordering::Relaxed);
        assert!(!publish(2, &Tick { tick: before + 50_000, ..stale }));
        assert_eq!(last(2).load(Ordering::Relaxed), before);
        let fresh = next_tick(2);
        assert_ne!(fresh.generation, stale.generation);
        assert!(fresh.wait <= Duration::from_millis(20));
        assert!(publish(2, &fresh));
        assert_eq!(last(2).load(Ordering::Relaxed), fresh.tick);
        calm_schedule();
    }

    #[test]
    fn a_new_title_interval_retires_older_waits_and_an_unmoved_schedule_keeps_them() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        calm_schedule();
        apply_live_fps(Some(1000));
        let kept = next_tick(2);
        set_window_focused(false);
        set_window_focused(true);
        assert_eq!(next_tick(2).generation, kept.generation);
        assert!(publish(2, &kept));
        let stale = next_tick(2);
        apply_live_fps(Some(500));
        let fresh = next_tick(2);
        assert_ne!(fresh.generation, stale.generation);
        assert_eq!(fresh.interval, Duration::from_micros(2_000));
        assert!(!publish(2, &stale));
        calm_schedule();
    }

    #[test]
    fn override_flips_during_waits_never_stretch_a_wait_past_the_slow_interval() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        calm_schedule();
        apply_live_fps(Some(1000));
        SLEPT.with(|s| s.borrow_mut().clear());
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let flipper = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut slow = false;
                while !stop.load(Ordering::Relaxed) {
                    slow = !slow;
                    let ms = if slow { 20 } else { 1 };
                    set_pacing_override(Some(Duration::from_millis(ms)));
                    std::thread::sleep(Duration::from_millis(3));
                }
            })
        };
        let begun = Instant::now();
        let mut waits = 0;
        while begun.elapsed() < Duration::from_millis(600) {
            assert_eq!(wait_for(2, 100, 0, |_| {}), S_OK);
            waits += 1;
        }
        stop.store(true, Ordering::Relaxed);
        flipper.join().unwrap();
        let slept = SLEPT.with(|s| std::mem::take(&mut *s.borrow_mut()));
        assert_eq!(slept.len(), waits);
        let longest = slept.iter().map(|(d, _)| *d).max().unwrap_or_default();
        assert!(longest <= Duration::from_millis(20), "longest wait {longest:?}");
        calm_schedule();
    }

    #[test]
    fn recorded_waits_follow_one_schedule_across_focus_pins_timeouts_and_tokens() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        calm_schedule();
        let cap = Duration::from_nanos(14_545_455);
        let unfocused = Duration::from_millis(50);
        apply_live_fps(Some(240));
        apply_unfocused_fps(Some(20));
        set_pacing_override(Some(cap));
        assert_eq!(title_schedule(), Duration::from_micros(4_167));
        SLEPT.with(|s| s.borrow_mut().clear());

        let take = || SLEPT.with(|s| std::mem::take(&mut *s.borrow_mut()));

        assert_eq!(wait_for(2, 100, 0, |_| panic!("flip begins no frame")), S_OK);
        assert_eq!(wait_for(2, 100, 0, |_| {}), S_OK);
        let flips = take();
        assert_eq!(flips.len(), 2);
        assert!(flips.iter().all(|&(d, slow)| d <= cap && !slow));
        assert!(flips[1].0 > Duration::from_micros(4_167));

        let frame = current();
        let mut began = None;
        assert_eq!(wait_for(ORIGIN, 100, 0, |f| began = Some(f)), S_OK);
        let first = began.expect("origin wait begins a frame");
        assert!(first > frame);
        assert!(take().iter().all(|&(d, slow)| d <= cap && !slow));

        let mut began = None;
        assert_eq!(wait_for(ORIGIN, 0, TOKEN_ON_TIMEOUT, |f| began = Some(f)), TIMEOUT);
        assert!(began.expect("token on time-out begins a frame") > first);
        assert_eq!(take(), vec![(Duration::ZERO, false)]);

        let mut began = None;
        assert_eq!(wait_for(ORIGIN, 0, 0, |f| began = Some(f)), TIMEOUT);
        assert_eq!(began, None);
        assert_eq!(take(), vec![(Duration::ZERO, false)]);

        assert_eq!(wait_for(2, 1, 0, |_| {}), TIMEOUT);
        assert_eq!(take(), vec![(Duration::from_millis(1), false)]);

        set_window_focused(false);
        assert_eq!(title_schedule(), unfocused);
        assert_eq!(clock_interval(), unfocused);
        assert_eq!(wait_for(2, 100, 0, |_| {}), S_OK);
        assert_eq!(wait_for(2, 100, 0, |_| {}), S_OK);
        let slow = take();
        assert!(slow.iter().all(|&(d, slow)| d <= unfocused && slow));
        assert!(slow[1].0 > cap);

        set_window_focused(true);
        assert_eq!(clock_interval(), cap);
        assert_eq!(wait_for(2, 100, 0, |_| {}), S_OK);
        assert!(take().iter().all(|&(d, slow)| d <= cap && !slow));
        calm_schedule();
    }
}
