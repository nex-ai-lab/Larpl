use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use larp_ingame_ui::settings::value;
use larp_ingame_ui::input::InputKind;
use larp_ingame_ui::{
    DisplayInfo, FgHealth, FrameSample, GamePauseState, HudCorner, InputEvent, OverlayHost, OverlayShell,
    PerfStats, PerfStatus, PrewarmLook, PrewarmReport, Replays, Routed, SettingId, Settings, SheetState,
};
use larp_ui::primitives::{FramePacket, OutputSpec, Stamp};
use larp_ui::resolve::OutputMode;
use larp_ui::shade::UiParams;
use larp_ui::text::{TextSystem, Weight};
use larp_ui_d3d12::device::{DeviceOwnership, Gpu};
use larp_ui_d3d12::renderer::{ExternalTarget, RenderError, UiRenderer};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::dlssfg::Generator;
use crate::host::Host;
use crate::present_queue::PresentQueue;

const SAMPLES: usize = 128;
const STATUS_EVERY_S: f64 = 0.5;
const MAX_RETIRED_DRAWS: usize = 4;

static HUD_VISIBLE: AtomicBool = AtomicBool::new(false);
static RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
static COMMIT_BYTES: AtomicU64 = AtomicU64::new(0);

fn bytes_to_gib(bytes: u64) -> f32 {
    (bytes as f64 / f64::from(1u32 << 30)) as f32
}

fn start_memory_sampler() {
    static SAMPLER: OnceLock<()> = OnceLock::new();
    SAMPLER.get_or_init(|| {
        if let Err(error) = std::thread::Builder::new().name("larp-hud-memory".into()).spawn(|| {
            loop {
                if HUD_VISIBLE.load(Acquire) && DRAWABLE.load(Relaxed) == YES && !bench() && !classic() {
                    RESIDENT_BYTES.store(crate::host::private_resident(), Relaxed);
                    COMMIT_BYTES.store(crate::host::private_bytes(), Relaxed);
                }
                std::thread::sleep(Duration::from_millis(1750));
            }
        }) {
            tracing::warn!(%error, "HUD memory sampler unavailable");
        }
    });
}

fn pack_present_sample(ms: f32, base_ms: f32) -> u64 {
    u64::from(ms.to_bits()) | (u64::from(base_ms.to_bits()) << 32)
}

fn unpack_present_sample(raw: u64) -> (f32, f32) {
    let ms = f32::from_bits(raw as u32);
    let base_ms = f32::from_bits((raw >> 32) as u32);
    (ms, base_ms)
}

const UNKNOWN: u8 = 0;
const YES: u8 = 1;
const NO: u8 = 2;

static LOADING: AtomicBool = AtomicBool::new(true);
static SHELL_PAUSE: AtomicU8 = AtomicU8::new(u8::MAX);
static WANTED: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static OPEN: AtomicBool = AtomicBool::new(false);
// Settings callbacks may already hold STATE through the F10 input path.
static REQUESTED_HUD: AtomicU8 = AtomicU8::new(u8::MAX);
static REQUESTED_HUD_HIDDEN: AtomicU8 = AtomicU8::new(u8::MAX);
static REQUESTED_HUD_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
static ACHIEVEMENT_PENDING: AtomicBool = AtomicBool::new(false);
static STORAGE_WARNING_PENDING: AtomicBool = AtomicBool::new(false);
static REQUESTED_OPEN_ACHIEVEMENTS: AtomicBool = AtomicBool::new(false);

pub fn queue_storage_warning() {
    STORAGE_WARNING_PENDING.store(true, Release);
}

fn take_storage_warning(pending: &AtomicBool, bench: bool, no_ui: Option<&std::ffi::OsStr>) -> bool {
    pending.swap(false, Acquire) && !bench && no_ui != Some(std::ffi::OsStr::new("1"))
}

pub fn set_hud_mode(mode: u8) {
    REQUESTED_HUD.store(mode, Release);
}

/// Wakes `tick()` so `OverlayShell` drains newly enqueued achievement unlock toasts.
pub fn notify_achievement_pending() {
    if !BENCH.load(Relaxed) {
        ACHIEVEMENT_PENDING.store(true, Release);
    }
}

/// Requests opening the F10 Achievements tab (for example from `XGameUiShowAchievementsAsync`).
pub fn request_open_achievements() {
    if !BENCH.load(Relaxed) {
        REQUESTED_OPEN_ACHIEVEMENTS.store(true, Release);
    }
}

static TICK_ACTIVE: AtomicBool = AtomicBool::new(false);
static BENCH: AtomicBool = AtomicBool::new(false);
static PAD_CHORD: AtomicBool = AtomicBool::new(true);
static CLASSIC: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);
static DRAWABLE: AtomicU8 = AtomicU8::new(UNKNOWN);
static STATE: Mutex<Option<Box<Ingame>>> = Mutex::new(None);

const PREWARM_ACTIVE: u8 = 1;
const PREWARM_LOADING: u8 = 2;
const PREWARM_BANNER: u8 = 4;
pub(crate) const PREWARM_MISSES_BEFORE_FALLBACK: u64 = 240;

static PREWARM_MADE: AtomicU64 = AtomicU64::new(0);
static PREWARM_OF: AtomicU64 = AtomicU64::new(0);
static PREWARM_FLAGS: AtomicU8 = AtomicU8::new(0);
static PREWARM_LIVE: AtomicBool = AtomicBool::new(false);
static PREWARM_MISSES: AtomicU64 = AtomicU64::new(0);
static PREWARM_PRESENTED: AtomicU64 = AtomicU64::new(0);
static LOADING_SCREEN: AtomicBool = AtomicBool::new(true);

// Isolate the counters written by Present from the input-poll flags.
#[repr(align(64))]
struct PresentSamples {
    last: AtomicU64,
    head: AtomicU64,
    ring: [AtomicU64; SAMPLES],
}

static PRESENT: PresentSamples = PresentSamples {
    last: AtomicU64::new(0),
    head: AtomicU64::new(0),
    ring: [const { AtomicU64::new(0) }; SAMPLES],
};

/// The environment variables that put the overlay in bench mode: nothing is
/// drawn, neither menu opens and the pad chord never delays Start.
pub fn bench_mode(vars: impl IntoIterator<Item = (String, String)>) -> bool {
    vars.into_iter().any(|(k, _)| {
        !matches!(
            k.as_str(),
            "LARP_BENCH_ROUTE"
                | "LARP_MV_FLICKER"
                | "LARP_MV_FLICKER_LOG"
                | "LARP_MV_FLICKER_THRESH"
                | "LARP_MV_FLICKER_MIN_PX"
        ) && (k.starts_with("LARP_BENCH_") || k == "LARP_INPUT_SCRIPT")
    })
}

/// Whether `LARP_OVERLAY_HINT=0` or `LARP_BOOT_HINT=0` hides the boot hint for this run.
pub fn hint_disabled(vars: impl IntoIterator<Item = (String, String)>) -> bool {
    vars.into_iter().any(|(k, v)| {
        let t = v.trim();
        (k == "LARP_OVERLAY_HINT" && t == "0")
            || (k == "LARP_BOOT_HINT" && matches!(t.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
    })
}

pub fn legacy_forced() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| legacy_env(std::env::var("LARP_OVERLAY_LEGACY").ok().as_deref()))
}

fn legacy_env(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

/// Whether F10 opens the classic full menu: `LARP_OVERLAY_LEGACY=1` always
/// wins, otherwise the saved `overlay_style` decides.
pub fn classic_style(legacy_env: bool, saved_classic: bool) -> bool {
    legacy_env || saved_classic
}

/// Records the saved `overlay_style`; the quick panel stays dormant while it is classic.
pub fn set_style(classic: bool) {
    CLASSIC.store(classic, Release);
}

/// Whether F10 belongs to the classic full menu.
pub fn classic() -> bool {
    classic_style(legacy_forced(), CLASSIC.load(Acquire))
}

/// Whether this run is a bench run.
pub fn bench() -> bool {
    BENCH.load(Relaxed)
}

/// The boot settings the shell starts from: in bench mode the hint and the
/// perf HUD are forced off for this run without touching what is saved.
pub fn boot_settings(saved: Settings, bench: bool) -> Settings {
    if bench { saved.with(SettingId::BootHint, value::OFF).with(SettingId::PerfHud, value::HUD_OFF) } else { saved }
}

pub(crate) fn prewarm_flags(report: PrewarmReport) -> u8 {
    match report.look {
        None => 0,
        Some(look) => {
            PREWARM_ACTIVE
                | if report.loading_cache { PREWARM_LOADING } else { 0 }
                | if look == PrewarmLook::Banner { PREWARM_BANNER } else { 0 }
        }
    }
}

pub(crate) fn prewarm_from(made: u64, of: u64, flags: u8) -> PrewarmReport {
    if flags & PREWARM_ACTIVE == 0 {
        return PrewarmReport::IDLE;
    }
    let look = if flags & PREWARM_BANNER != 0 { PrewarmLook::Banner } else { PrewarmLook::Boot };
    PrewarmReport::active(made, of, flags & PREWARM_LOADING != 0, look)
}

pub(crate) fn report_prewarm(report: PrewarmReport) {
    let flags = prewarm_flags(report);
    PREWARM_MADE.store(report.made, Relaxed);
    PREWARM_OF.store(report.of, Relaxed);
    if PREWARM_FLAGS.swap(flags, Release) & PREWARM_ACTIVE == 0 && flags & PREWARM_ACTIVE != 0 {
        PREWARM_MISSES.store(0, Relaxed);
    }
}

fn reported_prewarm() -> PrewarmReport {
    let flags = PREWARM_FLAGS.load(Acquire);
    prewarm_from(PREWARM_MADE.load(Relaxed), PREWARM_OF.load(Relaxed), flags)
}

fn prewarm_pending() -> bool {
    PREWARM_FLAGS.load(Acquire) & PREWARM_ACTIVE != 0 || PREWARM_LIVE.load(Acquire)
}

pub(crate) fn prewarm_counts() -> (bool, u32, u32) {
    let active = prewarm_pending();
    let made = PREWARM_MADE.load(Relaxed).min(u64::from(u32::MAX)) as u32;
    let of = PREWARM_OF.load(Relaxed).min(u64::from(u32::MAX)) as u32;
    (active, made, of)
}

pub fn note_screen(pause: GamePauseState) {
    LOADING_SCREEN.store(matches!(pause, GamePauseState::Loading | GamePauseState::Frontend), Relaxed);
    crate::qa_remote::set_pause_state(pause);
}

pub(crate) fn on_loading_screen() -> bool {
    LOADING_SCREEN.load(Relaxed)
}

pub(crate) fn prewarm_drawable(installed: bool, failed: bool, bench: bool, drawable: u8, misses: u64) -> bool {
    installed && !failed && !bench && drawable != NO && misses < PREWARM_MISSES_BEFORE_FALLBACK
}

pub(crate) fn draws_prewarm() -> bool {
    prewarm_drawable(
        INSTALLED.load(Acquire),
        FAILED.load(Relaxed),
        BENCH.load(Relaxed),
        DRAWABLE.load(Relaxed),
        PREWARM_MISSES.load(Relaxed),
    )
}

pub(crate) fn end_prewarm() {
    report_prewarm(PrewarmReport::IDLE);
    PREWARM_MISSES.store(0, Relaxed);
}

#[cfg(test)]
pub(crate) fn prewarm_presented() -> u64 {
    PREWARM_PRESENTED.load(Relaxed)
}

fn heading_drawable(text: &TextSystem, s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| text.has_glyph(Weight::Semibold, c) && text.has_glyph(Weight::Regular, c))
}

fn adopt_headings(shell: &mut OverlayShell) -> Option<TextSystem> {
    if larp_core::i18n::language().starts_with("en") {
        return None;
    }
    let text = TextSystem::new();
    let compiling = larp_core::i18n::text("overlay.compiling_pipelines");
    let loading = larp_core::i18n::text("overlay.loading_pipelines");
    if heading_drawable(&text, compiling) && heading_drawable(&text, loading) {
        shell.set_prewarm_titles(compiling, loading);
    }
    Some(text)
}

/// Seconds on the clock every overlay event and frame is stamped with.
pub fn now() -> f64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Starts the in-game overlay over `host`'s settings. Nothing is drawn and
/// no GPU object exists until the shell has something to show.
pub fn install(host: Box<dyn OverlayHost + Send>, saved: Settings, bench: bool) -> bool {
    let display = host.current_display_info();
    let t = now();
    let mut shell = OverlayShell::new(boot_settings(saved, bench), display, t);
    shell.adopt_timing(&*host);
    shell.set_pause_state(GamePauseState::Loading, t);
    let text = if bench { None } else { adopt_headings(&mut shell) };
    shell.set_prewarm_only(classic());
    shell.set_prewarm(reported_prewarm(), t);
    let mut ingame = Ingame {
        shell,
        host,
        text,
        packet: None,
        revision: 0,
        drained: PRESENT.head.load(Relaxed),
        warmup_until: 0.0,
        status_at: f64::NEG_INFINITY,
        queued: Replays::default(),
        draw: None,
        retired: crate::host::on_wine().then(Vec::new),
        in_flight: false,
        displayed: None,
    };
    let mut state = lock();
    if state.as_ref().is_some_and(|o| {
        o.retired.as_ref().is_some_and(|r| o.draw.is_some() || !r.is_empty())
    }) {
        // Reinstalling must not free heaps that are still bound on Wine.
        return false;
    }
    if take_storage_warning(&STORAGE_WARNING_PENDING, bench, std::env::var_os("LARP_NO_UI").as_deref()) {
        ingame.shell.queue_storage_warning();
    }
    BENCH.store(bench, Relaxed);
    LOADING.store(true, Release);
    SHELL_PAUSE.store(GamePauseState::Loading as u8, Release);
    PRESENT.last.store(0, Relaxed);
    *state = Some(Box::new(ingame));
    if let Some(o) = state.as_mut() {
        let hidden = match REQUESTED_HUD_HIDDEN.swap(u8::MAX, Acquire) {
            u8::MAX => super::perf::classic_owns_corner(),
            v => v != 0,
        };
        o.shell.set_hud_hidden(hidden);
        drain_requested_hud_style(o);
    }
    if !bench {
        start_memory_sampler();
    }
    INSTALLED.store(true, Release);
    publish(state.as_deref());
    true
}

/// Whether the overlay is installed, owns F10 and has drawn on the current
/// swap chain; when not, F10 goes to the previous menu.
pub fn usable() -> bool {
    INSTALLED.load(Acquire)
        && !FAILED.load(Relaxed)
        && !BENCH.load(Relaxed)
        && !classic()
        && DRAWABLE.load(Relaxed) == YES
}

/// Return directly from the full menu once its settings lock is released.
pub fn open_quick(pause: GamePauseState) -> Result<(), &'static str> {
    if legacy_forced() {
        return Err("LARP_OVERLAY_LEGACY forces the classic menu");
    }
    if bench() {
        return Err("overlays are disabled for benchmarks");
    }
    if FAILED.load(Acquire) {
        return Err("the panel renderer failed");
    }
    if !INSTALLED.load(Acquire) {
        return Err("input is not ready");
    }
    if !usable() {
        return Err("no supported display target is ready");
    }
    if !pause.allows_sheet() {
        return Err("the panel is unavailable during a cutscene");
    }
    let mut state = lock();
    let o = state.as_mut().ok_or("input is not ready")?;
    let t = now();
    o.set_pause(pause, t);
    o.shell.open_from_menu(t, &*o.host);
    publish(state.as_deref());
    Ok(())
}

/// Closes the Quick Sheet and hands every held key and button back to the
/// game; the presses it was deferring come back from the next `tick`.
pub fn release_input() {
    let mut state = lock();
    if let Some(o) = state.as_mut() {
        o.release(now());
    }
    publish(state.as_deref());
}

/// Whether the pad chord should run: never in bench mode.
pub fn chord_enabled() -> bool {
    INSTALLED.load(Acquire) && !BENCH.load(Relaxed) && PAD_CHORD.load(Relaxed)
}

/// Whether the Quick Sheet is open.
pub fn is_open() -> bool {
    OPEN.load(Acquire)
}

/// Routes one input event through the shell; `None` when the overlay is not
/// usable and the event belongs to the game and the previous menu.
pub fn route(ev: InputEvent) -> Option<Routed> {
    if !usable() {
        return None;
    }
    let mut state = lock();
    let o = state.as_mut()?;
    let routed = o.shell.handle(ev, &mut *o.host);
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    publish(state.as_deref());
    Some(routed)
}

/// Routes the mouse at `(x, y)` in a client area of `client` pixels, with a
/// button edge when `down` is given; `None` before the overlay has drawn.
pub fn route_pointer(x: f32, y: f32, client: (f32, f32), down: Option<bool>) -> Option<Routed> {
    if !usable() {
        return None;
    }
    let mut state = lock();
    let o = state.as_mut()?;
    let (width, height) = o.draw.as_ref()?.size;
    let x = x * width as f32 / client.0.max(1.0);
    let y = y * height as f32 / client.1.max(1.0);
    let kind = match down {
        None => InputKind::PointerMove { x, y },
        Some(down) => InputKind::PointerButton { x, y, down, displayed: o.displayed.unwrap_or(Stamp { epoch: 0, revision: 0 }) },
    };
    if !o.shell.accepts_pointer(kind) {
        return None;
    }
    let routed = o.shell.handle(InputEvent { t: now(), kind }, &mut *o.host);
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    publish(state.as_deref());
    Some(routed)
}

/// Routes mouse wheel notches to the open Quick Sheet; `None` while it is closed.
pub fn route_wheel(notches: i8) -> Option<Routed> {
    if !usable() || !is_open() {
        return None;
    }
    let mut state = lock();
    let o = state.as_mut()?;
    let routed = o.shell.handle(InputEvent { t: now(), kind: InputKind::Wheel { notches } }, &mut *o.host);
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    publish(state.as_deref());
    Some(routed)
}

/// Ctrl+F12: asks for a bug bundle through the overlay, which toasts it, or
/// straight when there is no overlay; `false` when refused.
pub fn bug_bundle_key() -> bool {
    if INSTALLED.load(Acquire) {
        let mut state = lock();
        if let Some(o) = state.as_mut() {
            let taken = o.shell.request_bug_bundle(now(), &mut *o.host);
            publish(state.as_deref());
            return taken;
        }
    }
    crate::bug_bundle::request()
}

pub(crate) fn bundle_view() -> Option<(Settings, DisplayInfo, PerfStats)> {
    let state = lock();
    let o = state.as_ref()?;
    let display = o.host.current_display_info();
    let running = o
        .shell
        .running_settings(&*o.host)
        .with(SettingId::Hdr, u16::from(display.hdr));
    Some((running, display, o.shell.telemetry().stats()))
}

/// Advances the shell's timers from the input poll and returns the pad
/// presses it hands back to the game.
pub fn tick() -> Replays {
    if !TICK_ACTIVE.load(Acquire)
        && REQUESTED_HUD.load(Acquire) == u8::MAX
        && REQUESTED_HUD_HIDDEN.load(Acquire) == u8::MAX
        && REQUESTED_HUD_STYLE.load(Acquire) == u8::MAX
        && !crate::hdrshot::notice_pending()
        && !ACHIEVEMENT_PENDING.load(Acquire)
        && !REQUESTED_OPEN_ACHIEVEMENTS.load(Acquire)
    {
        return Replays::default();
    }
    let mut state = lock();
    let Some(o) = state.as_mut() else {
        return Replays::default();
    };
    let t = now();
    let mode = REQUESTED_HUD.swap(u8::MAX, Acquire);
    if mode != u8::MAX {
        o.shell.set_hud_mode(u16::from(mode), t);
    }
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    let _ = ACHIEVEMENT_PENDING.swap(false, Acquire);
    if REQUESTED_OPEN_ACHIEVEMENTS.swap(false, Acquire)
        && usable()
        && o.shell.pause_state().allows_sheet()
    {
        o.shell.open_achievements_tab(t, &*o.host);
    }
    let mut replays = o.shell.tick(t, &mut *o.host);
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    if replays.is_empty() {
        replays = std::mem::take(&mut o.queued);
    }
    publish(state.as_deref());
    replays
}

/// Whether presents may tear, which a variable-refresh display follows.
pub fn variable_refresh() -> bool {
    crate::host::tearing_allowed()
}

pub fn shell_follows(pause: GamePauseState) -> bool {
    SHELL_PAUSE.load(Acquire) == pause as u8
}

/// Tells the shell what the game is showing.
pub fn set_pause(pause: GamePauseState) {
    crate::qa_remote::set_pause_state(pause);
    let mut state = lock();
    if let Some(o) = state.as_mut() {
        o.set_pause(pause, now());
    }
    publish(state.as_deref());
}

#[inline(never)]
pub(super) fn cycle_hud() -> bool {
    if !INSTALLED.load(Acquire) || FAILED.load(Relaxed) || classic() || DRAWABLE.load(Relaxed) == NO || bench() {
        return false;
    }
    let mut state = lock();
    let Some(o) = state.as_mut() else { return false };
    let t = now();
    for down in [true, false] {
        let kind = InputKind::Key { key: larp_ingame_ui::input::Key::F9, down };
        o.shell.handle(InputEvent { t, kind }, &mut *o.host);
    }
    drain_requested_hud_hidden(o);
    drain_requested_hud_style(o);
    publish(state.as_deref());
    true
}

fn drain_requested_hud_hidden(o: &mut Ingame) -> bool {
    let hidden = REQUESTED_HUD_HIDDEN.swap(u8::MAX, Acquire);
    if hidden != u8::MAX {
        o.shell.set_hud_hidden(hidden != 0);
        true
    } else {
        false
    }
}

pub(super) fn set_hud_style(style: u8) {
    REQUESTED_HUD_STYLE.store(style, Release);
}

fn drain_requested_hud_style(o: &mut Ingame) -> bool {
    let style = REQUESTED_HUD_STYLE.swap(u8::MAX, Acquire);
    if style == u8::MAX {
        return false;
    }
    o.shell.set_perf_overlay_style(u16::from(style));
    true
}

pub(super) fn hide_hud(hidden: bool) {
    REQUESTED_HUD_HIDDEN.store(u8::from(hidden), Release);
}

#[inline(never)]
pub(crate) fn plain_presented(streamline: bool, xefg: bool) {
    let shown = if streamline {
        crate::slfg::after_present();
        crate::slfg::shown_per_frame()
    } else if xefg {
        crate::xefg::after_present();
        crate::xefg::shown_each()
    } else {
        return frame_presented();
    };
    frame_presented_with(shown);
}

#[inline(never)]
pub(crate) fn frame_presented() {
    frame_presented_with(1);
}

#[inline(never)]
pub(crate) fn frame_presented_with(shown_frames: u32) {
    if !INSTALLED.load(Acquire) || BENCH.load(Relaxed) {
        return;
    }
    if LOADING.load(Relaxed) {
        PRESENT.last.store(0, Relaxed);
        return;
    }
    sample_present(now_nanos(), shown_frames);
}

fn sample_present(t: u64, shown_frames: u32) {
    let last = PRESENT.last.swap(t, Relaxed);
    if last == 0 || t <= last {
        return;
    }
    let dt_ms = (t - last) as f32 / 1.0e6;
    let ms = dt_ms / shown_frames.max(1) as f32;
    let at = PRESENT.head.load(Relaxed);
    PRESENT.ring[(at % SAMPLES as u64) as usize].store(pack_present_sample(ms, dt_ms), Relaxed);
    PRESENT.head.store(at + 1, Release);
}

#[must_use]
pub(crate) struct Pending {
    stamp: Stamp,
    drawn_mask: u32,
    prewarm: bool,
    binding: HeapBinding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HeapBinding {
    None,
    Possible,
    Confirmed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sent {
    Submitted,
    NotSubmitted,
    Unfenced,
}

#[derive(Clone, Copy)]
pub(crate) struct BackBuffer<'a> {
    pub(crate) resource: &'a ID3D12Resource,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) hdr: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) state: D3D12_RESOURCE_STATES,
}

// Staging belongs to graphics. Only a list submitted directly on the
// dedicated queue borrows its present turn for uploads and fence signals.
#[derive(Clone, Copy)]
pub(crate) enum Queue<'a> {
    Graphics,
    Present(&'a Arc<PresentQueue>),
}

impl Queue<'_> {
    fn with<R>(self, host: &Host, f: impl FnOnce(&ID3D12CommandQueue) -> R) -> R {
        match self {
            Self::Graphics => host.with_queue(crate::queues::GRAPHICS, f),
            Self::Present(pq) => {
                let _turn = pq.present();
                f(pq.queue())
            }
        }
    }

    fn matches(self, bound: &Option<Arc<PresentQueue>>) -> bool {
        match (self, bound) {
            (Self::Graphics, None) => true,
            (Self::Present(a), Some(b)) => a.queue() == b.queue(),
            _ => false,
        }
    }
}

pub(crate) fn target_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
        DXGI_FORMAT_B8G8R8A8_UNORM => Some(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
        DXGI_FORMAT_R10G10B10A2_UNORM => Some(format),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        _ => None,
    }
}

fn output_mode(rtv: DXGI_FORMAT, hdr: bool) -> OutputMode {
    match rtv {
        DXGI_FORMAT_R10G10B10A2_UNORM if hdr => OutputMode::Pq { paper_white_nits: crate::hdr::paper_white() },
        DXGI_FORMAT_R16G16B16A16_FLOAT if hdr => OutputMode::Scrgb { paper_white_nits: crate::hdr::paper_white() },
        DXGI_FORMAT_R16G16B16A16_FLOAT => OutputMode::LinearSdr,
        _ => OutputMode::SdrUnorm,
    }
}

#[inline(never)]
pub(crate) fn update_back_buffer(format: DXGI_FORMAT) {
    if !INSTALLED.load(Acquire) || BENCH.load(Relaxed) {
        return;
    }
    let drawable = target_format(format).is_some();
    DRAWABLE.store(if drawable { YES } else { NO }, Relaxed);
}

#[inline(never)]
pub(crate) fn record(host: &Host, list: &ID3D12GraphicsCommandList, back: BackBuffer, queue: Queue) -> Option<Pending> {
    if !INSTALLED.load(Acquire) || BENCH.load(Relaxed) {
        return None;
    }
    let prewarm = prewarm_pending();
    let rtv = target_format(back.format);
    let classic = classic();
    if classic && OPEN.load(Acquire) {
        release_input();
    }
    let Some(rtv) = rtv.filter(|_| !classic || prewarm || WANTED.load(Acquire)) else {
        if OPEN.load(Acquire) {
            release_input();
        }
        missed_prewarm();
        return None;
    };
    if !WANTED.load(Acquire)
        && !prewarm
        && REQUESTED_HUD_HIDDEN.load(Acquire) == u8::MAX
        && REQUESTED_HUD_STYLE.load(Acquire) == u8::MAX
    {
        return None;
    }
    let mut state = lock();
    let Some(o) = state.as_mut() else {
        missed_prewarm();
        return None;
    };
    if o.in_flight || FAILED.load(Relaxed) {
        if FAILED.load(Relaxed) {
            missed_prewarm();
        }
        return None;
    }
    let hidden_changed = drain_requested_hud_hidden(o);
    let style_changed = drain_requested_hud_style(o);
    if hidden_changed || style_changed {
        publish(Some(&*o));
    }
    let target = Target { queue, hdr: back.hdr, back: back.resource, rtv, width: back.width, height: back.height, state: back.state };
    match o.compose(host, list, target) {
        Ok(Some(p)) => {
            o.in_flight = true;
            Some(p)
        }
        Ok(None) => {
            publish(state.as_deref());
            None
        }
        Err(e) => {
            o.fail(host, &e);
            publish(state.as_deref());
            missed_prewarm();
            None
        }
    }
}

fn missed_prewarm() {
    if PREWARM_FLAGS.load(Relaxed) & PREWARM_ACTIVE != 0 {
        PREWARM_MISSES.fetch_add(1, Relaxed);
    }
}

#[inline(never)]
pub(crate) fn finish(host: &Host, pending: Option<Pending>, sent: Sent) {
    let Some(pending) = pending else { return };
    let mut state = lock();
    let Some(o) = state.as_mut() else {
        return;
    };
    o.in_flight = false;
    let Some(d) = o.draw.as_mut() else {
        return;
    };
    // The pending frame pins Draw (and therefore its submitting queue) until finish.
    if sent != Sent::NotSubmitted {
        d.binding = d.binding.max(pending.binding);
    }
    let bound = d.present.clone();
    let done = bound.as_ref().map_or(Queue::Graphics, Queue::Present).with(host, |_| settle(d, sent));
    match done {
        Ok(true) => {
            o.shell.presented(pending.stamp, pending.drawn_mask);
            o.displayed = Some(pending.stamp);
            if pending.prewarm {
                PREWARM_MISSES.store(0, Relaxed);
                PREWARM_PRESENTED.fetch_add(1, Relaxed);
            }
        }
        Ok(false) => {}
        Err(e) => o.fail(host, &Fault::Render(e)),
    }
    publish(state.as_deref());
}

fn settle(d: &mut Draw, sent: Sent) -> Result<bool, RenderError> {
    let fenced = match sent {
        Sent::Submitted => d.gpu.signal_submitted().ok(),
        Sent::NotSubmitted => return d.renderer.abandon().map(|()| false),
        Sent::Unfenced => None,
    };
    match fenced {
        Some(fence) => d.renderer.submitted(fence),
        None => {
            d.renderer.retain_unfenced()?;
            d.renderer.release_after_idle(&mut d.gpu)
        }
    }
    .map(|()| true)
}

fn lock() -> MutexGuard<'static, Option<Box<Ingame>>> {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(o) = state.as_mut() {
        o.shell.set_prewarm_only(classic());
    }
    state
}

fn publish(state: Option<&Ingame>) {
    let failed = FAILED.load(Relaxed);
    let (wanted, open, tick_active, pad_chord) = state.map_or((false, false, false, true), |o| {
        PREWARM_LIVE.store(!failed && o.shell.prewarm_visible(), Release);
        let wanted = !failed && !o.shell.is_idle();
        let open = !failed && o.shell.sheet_state() == SheetState::Open;
        let tick_active = (!failed && o.shell.needs_tick()) || !o.queued.is_empty();
        (wanted, open, tick_active, o.shell.settings().is_on(SettingId::PadChord))
    });
    HUD_VISIBLE.store(!failed && state.is_some_and(|o| o.shell.hud_visible()), Release);
    PAD_CHORD.store(pad_chord, Relaxed);
    TICK_ACTIVE.store(tick_active, Release);
    WANTED.store(wanted, Release);
    OPEN.store(open, Release);
}

fn now_nanos() -> u64 {
    (now() * 1.0e9) as u64
}

enum Fault {
    Device(windows::core::Error),
    Render(RenderError),
    Packet(larp_ui::primitives::PacketError),
    RetiredDrawLimit,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fault::Device(e) => write!(f, "device: {e}"),
            Fault::Render(e) => write!(f, "renderer: {e}"),
            Fault::Packet(e) => write!(f, "packet: {e:?}"),
            Fault::RetiredDrawLimit => f.write_str("Wine overlay renderer retention limit reached"),
        }
    }
}

impl From<windows::core::Error> for Fault {
    fn from(e: windows::core::Error) -> Self {
        Fault::Device(e)
    }
}

impl From<RenderError> for Fault {
    fn from(e: RenderError) -> Self {
        Fault::Render(e)
    }
}

#[derive(Clone, Copy)]
struct Target<'a> {
    queue: Queue<'a>,
    hdr: bool,
    back: &'a ID3D12Resource,
    rtv: DXGI_FORMAT,
    width: u32,
    height: u32,
    state: D3D12_RESOURCE_STATES,
}

struct Draw {
    present: Option<Arc<PresentQueue>>,
    gpu: Gpu,
    renderer: UiRenderer,
    atlas: Option<u64>,
    rtv: DXGI_FORMAT,
    mode: OutputMode,
    size: (u32, u32),
    epoch: u32,
    binding: HeapBinding,
}

unsafe impl Send for Draw {}

enum Generation {
    Streamline { shown: u32, asked: u32, on: bool },
    Xe { shown: u32, asked: u32, on: bool },
    Host(Generator, u32),
    Off,
}

fn generation_status(source: Generation) -> (FgHealth, u8, &'static str) {
    use Generation::*;
    let active = |shown: u32, name| (FgHealth::Active, shown.min(255) as u8, name);
    let paused = |asked: u32, name| (FgHealth::Paused, (asked.min(5) + 1) as u8, name);
    match source {
        Streamline { shown, .. } if shown > 1 => active(shown, "Streamline"),
        Streamline { asked, on: true, .. } if asked > 0 => (FgHealth::Fallback, 1, "Streamline"),
        Streamline { asked, .. } if asked > 0 => paused(asked, "Streamline"),
        Xe { shown, .. } if shown > 1 => active(shown, "XeSS"),
        Xe { asked, on: true, .. } if asked > 0 => paused(asked, "XeSS"),
        Host(Generator::Dlss, each) if each > 0 => active(each.saturating_add(1), "NGX"),
        Host(g, each) if each > 0 => active(each.saturating_add(1), g.name()),
        _ => (FgHealth::Off, 1, ""),
    }
}

struct Ingame {
    shell: OverlayShell,
    host: Box<dyn OverlayHost + Send>,
    text: Option<TextSystem>,
    packet: Option<FramePacket>,
    revision: u64,
    drained: u64,
    warmup_until: f64,
    status_at: f64,
    queued: Replays,
    draw: Option<Draw>,
    // Renderer heaps that may still be bound on Wine. Native Windows uses immediate retirement.
    retired: Option<Vec<Draw>>,
    in_flight: bool,
    displayed: Option<Stamp>,
}

impl Ingame {
    fn compose(&mut self, host: &Host, list: &ID3D12GraphicsCommandList, target: Target) -> Result<Option<Pending>, Fault> {
        let t = now();
        self.drain(t);
        self.shell.set_prewarm_only(classic());
        self.shell.set_prewarm(reported_prewarm(), t);
        if t - self.status_at >= STATUS_EVERY_S {
            self.status_at = t;
            self.refresh_status(host, target);
        }
        let replays = self.shell.tick(t, &mut *self.host);
        if !replays.is_empty() {
            self.queued = replays;
        }
        if self.shell.is_idle() {
            return Ok(None);
        }
        let mode = output_mode(target.rtv, target.hdr);
        self.ready(host, target, mode)?;
        let Some(d) = self.draw.as_mut() else {
            return Ok(None);
        };
        let spec = OutputSpec::new(target.width, target.height, d.epoch);
        self.revision += 1;
        let text = self.text.get_or_insert_with(TextSystem::new);
        let packet = self.packet.get_or_insert_with(FramePacket::with_capacity);
        let mask = self.shell.build(packet, text, spec, self.revision).map_err(Fault::Packet)?;
        if mask == 0 {
            return Ok(None);
        }
        let revision = text.atlas().revision();
        if d.atlas != Some(revision) {
            let atlas = text.atlas();
            target.queue.with(host, |_| d.renderer.upload_atlas(&mut d.gpu, atlas))?;
            d.atlas = Some(revision);
        }
        d.renderer.gate().publish(mask);
        let desc = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: target.rtv,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let rtv = if target.rtv == DXGI_FORMAT_R10G10B10A2_UNORM {
            D3D12_CPU_DESCRIPTOR_HANDLE::default()
        } else {
            host.rtv(0, Some(target.back), Some(&desc))
        };
        let completed = d.gpu.completed()?;
        let external = ExternalTarget {
            resource: target.back,
            rtv,
            rtv_format: target.rtv,
            width: target.width,
            height: target.height,
            initial_state: target.state,
            final_state: target.state,
            supports_srv: false,
        };
        let prewarm = self.shell.prewarm_visible();
        let recorded = d.renderer.record_into_target(&d.gpu, list, packet, &external, completed)?;
        let binding = if recorded.draws > 0 {
            HeapBinding::Confirmed
        } else if recorded.commands > 0 {
            // A compute pass can bind a heap without emitting a draw.
            HeapBinding::Possible
        } else {
            HeapBinding::None
        };
        Ok(recorded.stamp.map(|stamp| Pending { stamp, drawn_mask: recorded.drawn_mask, prewarm, binding }))
    }

    fn ready(&mut self, host: &Host, target: Target, mode: OutputMode) -> Result<(), Fault> {
        let size = (target.width, target.height);
        let preserve_heaps = self.retired.is_some();
        if self.draw.as_ref().is_some_and(|d| {
            !target.queue.matches(&d.present)
                || (preserve_heaps && (d.size != size || d.rtv != target.rtv))
        }) {
            // Resizing or changing formats can also replace the packed HDR resolve heap.
            self.retire_draw(host)?;
            self.shell.resized();
            self.displayed = None;
        }
        // Reserve room for the active renderer to retire even if its binding is uncertain.
        if self.draw.is_none() && self.retired.as_ref().is_some_and(|r| r.len() >= MAX_RETIRED_DRAWS) {
            return Err(Fault::RetiredDrawLimit);
        }
        let shell = &mut self.shell;
        target.queue.with(host, |queue| -> Result<(), Fault> {
            let d = match self.draw.as_mut() {
                Some(d) => d,
                None => {
                    let mut gpu = Gpu::from_queue(&host.device, queue, DeviceOwnership::SharedEngine)?;
                    let spec = OutputSpec::new(size.0, size.1, 1);
                    let mut renderer = UiRenderer::new(&mut gpu, spec, UiParams::default(), mode)?;
                    renderer.prepare_target(&mut gpu, target.rtv)?;
                    let present = match target.queue {
                        Queue::Graphics => None,
                        Queue::Present(pq) => Some(Arc::clone(pq)),
                    };
                    self.draw.insert(Draw {
                        present,
                        gpu,
                        renderer,
                        atlas: None,
                        rtv: target.rtv,
                        mode,
                        size,
                        epoch: 1,
                        binding: HeapBinding::None,
                    })
                }
            };
            if d.size != size {
                d.renderer.resize(&mut d.gpu, size.0, size.1)?;
                d.size = size;
                d.epoch = d.epoch.wrapping_add(1).max(1);
                shell.resized();
            }
            if d.rtv != target.rtv {
                d.renderer.prepare_target(&mut d.gpu, target.rtv)?;
                d.rtv = target.rtv;
            }
            if d.mode != mode {
                d.renderer.set_output_mode(mode);
                d.mode = mode;
            }
            Ok(())
        })
    }

    fn retire_draw(&mut self, host: &Host) -> Result<(), RenderError> {
        let Some(mut d) = self.draw.take() else { return Ok(()) };
        let bound = d.present.clone();
        bound.as_ref().map_or(Queue::Graphics, Queue::Present).with(host, |_| {
            let result = d.renderer.release_after_idle(&mut d.gpu);
            if let Some(retired) = self.retired.as_mut() {
                if result.is_err() {
                    // An unproven idle leaves both the current and older heaps pinned.
                    self.draw = Some(d);
                } else if d.binding != HeapBinding::None {
                    if d.binding == HeapBinding::Confirmed {
                        // A draw on this exact queue replaced its last bound overlay heap.
                        // The idle above also covers a draw whose original signal failed.
                        retired.retain(|old| old.gpu.queue != d.gpu.queue);
                    }
                    // vkd3d-proton can hit Xid 31 if the last bound heap is released here.
                    // Keep it until a known replacement has drained on the same queue.
                    retired.push(d);
                }
            } else {
                drop(d);
            }
            result
        })
    }

    fn set_pause(&mut self, pause: GamePauseState, t: f64) {
        let loading = pause == GamePauseState::Loading;
        if loading || self.shell.pause_state() == GamePauseState::Loading {
            PRESENT.last.store(0, Relaxed);
            self.drained = PRESENT.head.load(Acquire);
            self.shell.clear_telemetry();
            self.warmup_until = t + 2.0;
        }
        LOADING.store(loading, Release);
        SHELL_PAUSE.store(pause as u8, Release);
        self.shell.set_pause_state(pause, t);
    }

    #[inline(never)]
    fn drain(&mut self, t: f64) {
        if self.warmup_until > 0.0 && t >= self.warmup_until {
            self.warmup_until = 0.0;
            self.shell.clear_telemetry();
            self.drained = PRESENT.head.load(Acquire);
            PRESENT.last.store(0, Relaxed);
        }
        let head = PRESENT.head.load(Acquire);
        let from = self.drained.max(head.saturating_sub(SAMPLES as u64));
        let busy = crate::overlay::perf::busy_share();
        for at in from..head {
            let (ms, base_ms) = unpack_present_sample(PRESENT.ring[(at % SAMPLES as u64) as usize].load(Relaxed));
            if ms.is_finite() && ms > 0.0 {
                let gpu_interval_ms = if base_ms.is_finite() && base_ms > 0.0 { base_ms } else { ms };
                self.shell.push_frame_sample(FrameSample {
                    frame_ms: ms,
                    gpu_ms: busy.map(|b| gpu_interval_ms * b),
                    cpu_ms: larp_core::flight::last_cpu_ms(),
                });
            }
        }
        self.drained = head;
    }

    #[inline(never)]
    fn refresh_status(&mut self, host: &Host, target: Target) {
        let source = if crate::slfg::live() {
            Generation::Streamline {
                shown: crate::slfg::shown_per_frame(),
                asked: crate::dlssfg::asked_count(),
                on: crate::slfg::is_on(),
            }
        } else if crate::xefg::presents() {
            Generation::Xe {
                shown: crate::xefg::shown_each(),
                asked: crate::xefg::requested_generated(),
                on: crate::xefg::on(),
            }
        } else {
            match crate::dlssfg::running() {
                Some(g) => Generation::Host(g, crate::dlssfg::generated_each()),
                None => Generation::Off,
            }
        };
        let (fg, fg_factor, fg_name) = generation_status(source);
        let upscaler = crate::dlss::active_upscaler_label();
        let (vram_used_gb, vram_total_gb) = host
            .video_memory()
            .map_or((0.0, 0.0), |[budget, used, ..]| (bytes_to_gib(used), bytes_to_gib(budget)));
        let hdr = crate::hdr::hdr_active();
        let specs = if hud_specs_enabled() {
            let (gpu_name, driver) = detected_gpu_specs().unwrap_or_else(|| host.adapter_specs());
            format_specs_strip(
                &gpu_name,
                driver.as_deref(),
                env!("CARGO_PKG_VERSION"),
                target.width,
                target.height,
                upscaler,
                fg,
                fg_factor,
                fg_name,
            )
        } else {
            larp_ingame_ui::line::Line::new()
        };
        let hud_corner = match crate::overlay::panels::corner() {
            crate::overlay::panels::Corner::TopLeft => HudCorner::TopLeft,
            crate::overlay::panels::Corner::TopRight => HudCorner::TopRight,
            crate::overlay::panels::Corner::TopCenter => HudCorner::TopCenter,
            crate::overlay::panels::Corner::BottomLeft => HudCorner::BottomLeft,
            crate::overlay::panels::Corner::BottomRight => HudCorner::BottomRight,
        };
        self.shell.set_perf_status(PerfStatus {
            fg,
            fg_factor,
            fg_name,
            upscaler,
            rt: crate::bvh::hooked(),
            hdr,
            reflex_cap_fps: crate::pacing::last_reflex_cap_fps(),
            vram_used_gb,
            vram_total_gb,
            ram_used_gb: bytes_to_gib(RESIDENT_BYTES.load(Relaxed)),
            commit_gb: bytes_to_gib(COMMIT_BYTES.load(Relaxed)),
            specs,
            hud_corner,
        });
        let base = self.host.current_display_info();
        self.shell.set_display_info(DisplayInfo { width: target.width, height: target.height, hdr, ..base });
    }

    fn release(&mut self, t: f64) {
        self.shell.close(t);
        let replays = self.shell.release_input();
        if !replays.is_empty() {
            self.queued = replays;
        }
    }

    fn fail(&mut self, host: &Host, fault: &Fault) {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Relaxed) {
            tracing::warn!(%fault, "in-game overlay: falling back to the previous menu");
        }
        FAILED.store(true, Relaxed);
        self.release(now());
        self.in_flight = false;
        if self.retired.is_none() {
            let _ = self.retire_draw(host);
        }
    }
}

static DETECTED_GPU_SPECS: OnceLock<(String, Option<String>)> = OnceLock::new();

/// Records the detected GPU adapter name and driver version (e.g. from `advisor.rs`)
/// for the optional 1-line F9 Hardware/Build Specs Strip (`LARP_HUD_SPECS=1`).
pub fn set_detected_gpu_specs(name: String, driver: Option<String>) {
    if !name.trim().is_empty() {
        let _ = DETECTED_GPU_SPECS.set((name, driver));
    }
}

fn detected_gpu_specs() -> Option<(String, Option<String>)> {
    DETECTED_GPU_SPECS.get().cloned()
}

static HUD_SPECS_INIT: std::sync::Once = std::sync::Once::new();
static HUD_SPECS: AtomicBool = AtomicBool::new(false);

fn ensure_hud_specs_init() {
    HUD_SPECS_INIT.call_once(|| {
        let on = std::env::var("LARP_HUD_SPECS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        HUD_SPECS.store(on, std::sync::atomic::Ordering::Release);
    });
}

pub fn set_hud_specs_enabled(on: bool) {
    ensure_hud_specs_init();
    HUD_SPECS.store(on, std::sync::atomic::Ordering::Release);
}

pub fn hud_specs_enabled() -> bool {
    ensure_hud_specs_init();
    HUD_SPECS.load(std::sync::atomic::Ordering::Acquire)
}

#[allow(clippy::too_many_arguments)]
pub fn format_specs_strip(
    gpu: &str,
    driver: Option<&str>,
    build: &str,
    width: u32,
    height: u32,
    upscaler: &str,
    fg: FgHealth,
    fg_factor: u8,
    fg_name: &str,
) -> larp_ingame_ui::line::Line<128> {
    use core::fmt::Write;
    let mut line = larp_ingame_ui::line::Line::new();
    let gpu = gpu.trim();
    if !gpu.is_empty() {
        let _ = write!(line, "{gpu}");
    } else {
        let _ = write!(line, "GPU");
    }
    if let Some(drv) = driver.filter(|d| !d.trim().is_empty()) {
        let _ = write!(line, " | drv {drv}");
    }
    if !build.trim().is_empty() {
        let _ = write!(line, " | v{build}");
    }
    let _ = write!(line, " | {width}x{height}");
    let up = if upscaler.is_empty() { "Native" } else { upscaler };
    if fg == FgHealth::Active && fg_factor > 1 {
        let name = if fg_name.is_empty() { "FG" } else { fg_name };
        let _ = write!(line, " | {up} + {name} {fg_factor}x");
    } else {
        let _ = write!(line, " | {up}");
    }
    line
}

#[cfg(test)]
pub(crate) mod tests;
