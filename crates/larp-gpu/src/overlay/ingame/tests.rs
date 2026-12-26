use std::time::{Duration, Instant};

use larp_ingame_ui::input::{InputKind, Key, PadButton, PadFamily};
use larp_ingame_ui::settings::value;
use larp_ingame_ui::showcase::RecordingHost;
use larp_ingame_ui::{GamePauseState, InputEvent, OverlayShell, PrewarmLook, PrewarmReport, SettingId, Settings};
use larp_ui::primitives::{FramePacket, OutputSpec};
use larp_ui::raster::{Image, render};
use larp_ui::shade::UiParams;
use larp_ui::text::{ATLAS_SIZE, TextSystem};
use larp_ui_d3d12::device::{DeviceOwnership, Gpu};
use larp_ui_d3d12::probe::{Offscreen, OffscreenFormat};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{
    BackBuffer, NO, PREWARM_MISSES_BEFORE_FALLBACK, Queue, Sent, TICK_ACTIVE, UNKNOWN, WANTED, YES, bench_mode, boot_settings,
    chord_enabled, classic, classic_style, draws_prewarm, end_prewarm, finish, frame_presented, hint_disabled, install, is_open,
    lock, note_screen, on_loading_screen, prewarm_drawable, prewarm_flags, prewarm_from, prewarm_presented, record,
    report_prewarm, route, set_pause, set_style, tick, update_back_buffer, usable,
};
use crate::host::Host;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const CHILD: &str = "LARP_TEST_INGAME_CHILD";

fn vars(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn loud_saved() -> Settings {
    Settings::defaults().with(SettingId::BootHint, value::ON).with(SettingId::PerfHud, value::HUD_EXPANDED)
}

fn quiet_saved() -> Settings {
    Settings::defaults().with(SettingId::BootHint, value::OFF).with(SettingId::PerfHud, value::HUD_OFF)
}

#[test]
fn bench_mode_is_set_by_bench_runs_only_and_the_hint_switch_only_hides_the_hint() {
    for bench in [
        vars(&[("LARP_BENCH_PROFILE", "default_profile")]),
        vars(&[("PATH", "/bin"), ("LARP_BENCH_EVENT_PATH", "x.jsonl")]),
        vars(&[("LARP_INPUT_SCRIPT", "walk.json")]),
    ] {
        assert!(bench_mode(bench.clone()), "{bench:?}");
    }
    for play in [
        vars(&[]),
        vars(&[("LARP_OVERLAY_HINT", "0")]),
        vars(&[("LARP_OVERLAY_HINT", "1")]),
        vars(&[("LARP_INPUT_SCRIPT_ANCHOR", "a"), ("LARP_UPSCALER", "dlss")]),
        vars(&[("LARP_BENCHMARK", "1")]),
        vars(&[("LARP_SETTINGS_INBOX", r"C:\larp\inbox.txt")]),
        vars(&[("LARP_QA_REMOTE", "1")]),
        vars(&[("LARP_BENCH_ROUTE", "route.txt")]),
        vars(&[("LARP_QA_REMOTE", "1"), ("LARP_BENCH_ROUTE", "route.txt")]),
        vars(&[("LARP_SETTINGS_INBOX", r"C:\larp\inbox.txt"), ("LARP_QA_REMOTE", "1"), ("LARP_BENCH_ROUTE", "route.txt")]),
        vars(&[("LARP_ENFORCE_PIPELINE", "1")]),
        vars(&[
            ("LARP_MV_FLICKER", "1"),
            ("LARP_MV_FLICKER_LOG", r"C:\larp\mv_flicker.jsonl"),
            ("LARP_MV_FLICKER_THRESH", "0.08"),
            ("LARP_MV_FLICKER_MIN_PX", "16"),
        ]),
    ] {
        assert!(!bench_mode(play.clone()), "{play:?}");
    }
    assert!(hint_disabled(vars(&[("LARP_OVERLAY_HINT", " 0 ")])));
    for keep in [vars(&[]), vars(&[("LARP_OVERLAY_HINT", "1")]), vars(&[("LARP_BENCH_PROFILE", "x")])] {
        assert!(!hint_disabled(keep.clone()), "{keep:?}");
    }
}

#[test]
fn the_legacy_switch_beats_the_saved_style_and_quick_is_the_default() {
    assert!(!classic_style(false, false));
    assert!(classic_style(false, true));
    assert!(classic_style(true, false));
    assert!(classic_style(true, true));
}

#[test]
fn only_supported_color_targets_are_drawable() {
    assert_eq!(super::target_format(DXGI_FORMAT_R10G10B10A2_UNORM), Some(DXGI_FORMAT_R10G10B10A2_UNORM));
    assert!(super::target_format(DXGI_FORMAT_UNKNOWN).is_none());
    assert!(Queue::Graphics.matches(&None));
}

fn first_frame_mask(saved: Settings, bench: bool) -> (bool, u32) {
    let mut host = RecordingHost::default();
    let mut shell = OverlayShell::new(boot_settings(saved, bench), larp_ingame_ui::showcase::display_4k(), 0.0);
    shell.set_pause_state(GamePauseState::Loading, 0.0);
    shell.set_pause_state(GamePauseState::Playing, 0.5);
    let _ = shell.tick(0.6, &mut host);
    let mut packet = FramePacket::with_capacity();
    let mut text = TextSystem::new();
    let mask = shell.build(&mut packet, &mut text, OutputSpec::new(1920, 1080, 1), 1).expect("build");
    (shell.is_idle(), mask)
}

#[test]
fn a_bench_run_boots_with_nothing_to_draw_even_when_the_saved_hint_and_hud_are_on() {
    assert_eq!(first_frame_mask(loud_saved(), true), (true, 0));
    let (idle, mask) = first_frame_mask(loud_saved(), false);
    assert!(!idle && mask != 0, "the same saved settings draw outside a bench run");
}

fn run_in_child(test: &str) -> bool {
    if std::env::var(CHILD).as_deref() == Ok(test) {
        return false;
    }
    let name = format!("overlay::ingame::tests::{test}");
    let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", &name, "--test-threads=1", "--nocapture"])
        .env(CHILD, test)
        .status()
        .expect("ingame test child");
    assert!(status.success(), "ingame test child: {test}: {status}");
    true
}

#[test]
fn generation_uses_reported_frames_and_never_invents_an_active_single_frame() {
    use super::{Generation::*, Generator, generation_status as status};
    use larp_ingame_ui::FgHealth;
    let off = (FgHealth::Off, 1, "");
    assert_eq!(status(Off), off);
    assert_eq!(status(Streamline { shown: 3, asked: 5, on: true }), (FgHealth::Active, 3, "Streamline"));
    assert_eq!(status(Streamline { shown: 1, asked: 2, on: true }), (FgHealth::Fallback, 1, "Streamline"));
    assert_eq!(status(Streamline { shown: 1, asked: 9, on: false }), (FgHealth::Paused, 6, "Streamline"));
    assert_eq!(status(Streamline { shown: 1, asked: 0, on: false }), off);
    assert_eq!(status(Xe { shown: 3, asked: 2, on: true }), (FgHealth::Active, 3, "XeSS"));
    assert_eq!(status(Xe { shown: 0, asked: 1, on: true }), (FgHealth::Paused, 2, "XeSS"));
    assert_eq!(status(Xe { shown: 0, asked: 3, on: true }), (FgHealth::Paused, 4, "XeSS"));
    assert_eq!(status(Xe { shown: 0, asked: 0, on: true }), off);
    assert_eq!(status(Xe { shown: 0, asked: 1, on: false }), off);
    for g in [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
        assert_eq!(status(Host(g, 0)), off);
        assert_eq!(status(Host(g, 2)), (FgHealth::Active, 3, if g == Generator::Dlss { "NGX" } else { g.name() }));
        assert_eq!(status(Host(g, u32::MAX)).1, 255);
    }
}

#[test]
fn loading_and_warmup_stalls_leave_output_pacing_clean() {
    if run_in_child("loading_and_warmup_stalls_leave_output_pacing_clean") {
        return;
    }
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    use larp_core::flight;
    flight::on_present_end(flight::qpc_now(), 0, 0, 0, 0);
    std::thread::sleep(Duration::from_millis(2));
    flight::note_present_call();
    flight::on_present_end(flight::qpc_now(), 0, 0, 0, 0);
    assert!(flight::last_cpu_ms() > 0.0);
    let mut state = lock();
    let o = state.as_mut().unwrap();
    for pause in [GamePauseState::Playing, GamePauseState::Frontend] {
        o.set_pause(GamePauseState::Loading, 0.0);
        let head = o.drained;
        frame_presented();
        frame_presented();
        assert_eq!(super::PRESENT.head.load(super::Acquire), head);
        o.set_pause(pause, 1.0);
        assert!(o.shell.telemetry().is_empty());
        super::sample_present(1_000_000_000, 1);
        super::sample_present(1_330_000_000, 1);
        o.drain(1.4);
        o.drain(3.0);
        for i in 0..=60 {
            super::sample_present(3_100_000_000 + i * 43_700_000, 3);
        }
        o.drain(6.0);
        let stats = o.shell.telemetry().stats();
        assert_eq!(stats.samples, 60);
        assert_eq!(stats.cpu_ms, flight::last_cpu_ms());
        assert_eq!(stats.gpu_ms, None);
        assert!((stats.frame_ms - 14.6).abs() < 0.05);
        assert!((stats.fps - 68.6).abs() < 0.1);
        assert_eq!(stats.jitter_ms, 0.0);
        assert_eq!(stats.low1_fps, stats.fps);
    }
}

#[test]
fn f9_edges_and_classic_pin_are_independent_of_f10_and_disabled_in_bench() {
    if run_in_child("f9_edges_and_classic_pin_are_independent_of_f10_and_disabled_in_bench") {
        return;
    }
    use crate::overlay::perf::{Size, key, size};
    let mode = || lock().as_ref().unwrap().shell.settings().get(SettingId::PerfHud);
    let tap = |shift| {
        key(true, shift);
        key(true, false);
        key(false, false);
    };
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    update_back_buffer(DXGI_FORMAT_R8G8B8A8_UNORM);
    for value in [value::HUD_COMPACT, value::HUD_EXPANDED, value::HUD_OFF] {
        super::set_hud_mode(value as u8);
        super::tick();
        assert_eq!(mode(), value);
    }
    for (pause, expected) in [
        (GamePauseState::Loading, value::HUD_COMPACT),
        (GamePauseState::Frontend, value::HUD_EXPANDED),
        (GamePauseState::Playing, value::HUD_OFF),
    ] {
        set_pause(pause);
        tap(false);
        assert_eq!(mode(), expected);
        tap(true);
        assert_eq!(size(), Size::Medium);
        assert!(!crate::overlay::perf::ingame_owns_corner());
        assert!(usable());
        let hud_vis = lock().as_ref().unwrap().shell.view().hud_vis;
        assert!(hud_vis.abs() < 1e-4, "the HUD has faded out: {hud_vis}");
        tap(true);
        assert_eq!(size(), Size::Off);
        assert!(crate::overlay::perf::ingame_owns_corner());
        assert_eq!(mode(), expected);
    }
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), true));
    tap(false);
    tap(true);
    assert_eq!((size(), mode()), (Size::Off, value::HUD_OFF));
}

#[test]
fn an_idle_tick_skips_the_lock_and_a_deferred_select_wakes_it() {
    if run_in_child("an_idle_tick_skips_the_lock_and_a_deferred_select_wakes_it") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;

    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    update_back_buffer(DXGI_FORMAT_R8G8B8A8_UNORM);
    set_pause(GamePauseState::Playing);
    assert!(!TICK_ACTIVE.load(Acquire));
    {
        let _guard = lock();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(tick()).unwrap());
        assert!(receiver.recv_timeout(Duration::from_secs(2)).expect("tick must not acquire STATE").is_empty());
    }

    // Zero-lag Start passes straight through without deferring or waking tick.
    let start_press = InputEvent {
        t: super::now() - 2.0,
        kind: InputKind::Pad { button: PadButton::Start, down: true, family: PadFamily::Xbox },
    };
    assert_eq!(route(start_press).unwrap().verdict, larp_ingame_ui::Verdict::Pass);
    assert!(!TICK_ACTIVE.load(Acquire));
    let _ = route(InputEvent {
        t: super::now() - 1.5,
        kind: InputKind::Pad { button: PadButton::Start, down: false, family: PadFamily::Xbox },
    });

    // Solo Select defers for the 80 ms chord window and wakes tick until replayed.
    let press = InputEvent {
        t: super::now() - 1.0,
        kind: InputKind::Pad { button: PadButton::Select, down: true, family: PadFamily::Xbox },
    };
    assert_eq!(route(press).unwrap().verdict, larp_ingame_ui::Verdict::Defer);
    assert!(!WANTED.load(Acquire));
    assert!(TICK_ACTIVE.load(Acquire));
    assert_eq!(tick().as_slice()[0].button, PadButton::Select);
    assert!(!TICK_ACTIVE.load(Acquire));

    let release = InputEvent {
        t: super::now(),
        kind: InputKind::Pad { button: PadButton::Select, down: false, family: PadFamily::Xbox },
    };
    let _ = route(release);
    let _ = route(press);
    super::release_input();
    assert!(TICK_ACTIVE.load(Acquire), "release queues a replay while the sheet is closed");
    assert_eq!(tick().as_slice()[0].button, PadButton::Select);
    assert!(!TICK_ACTIVE.load(Acquire));
}

fn flip_pad_chord() {
    let home = SettingId::PadChord.spec().home;
    let shell = || lock().as_ref().map(|o| (o.shell.tab(), o.shell.focused())).expect("installed");
    for _ in 0..8 {
        if shell().0 == home {
            break;
        }
        press(Key::Tab);
    }
    for _ in 0..24 {
        if shell().1 == Some(SettingId::PadChord) {
            break;
        }
        press(Key::Down);
    }
    assert_eq!(shell(), (home, Some(SettingId::PadChord)), "the chord row is reachable from the keyboard");
    press(Key::Enter);
}

#[test]
fn the_pad_chord_is_on_by_default_follows_the_controls_toggle_live_and_never_runs_in_bench() {
    if run_in_child("the_pad_chord_is_on_by_default_follows_the_controls_toggle_live_and_never_runs_in_bench") {
        return;
    }
    assert!(!chord_enabled(), "no chord before the overlay is installed");
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    update_back_buffer(DXGI_FORMAT_R8G8B8A8_UNORM);
    set_pause(GamePauseState::Playing);
    assert!(chord_enabled(), "the quick panel chord is enabled by default");

    press(Key::F10);
    assert!(is_open());
    flip_pad_chord();
    assert!(!chord_enabled(), "the opt-out takes effect at once");
    flip_pad_chord();
    assert!(chord_enabled(), "turning it back on takes effect at once");
    press(Key::Escape);
    assert!(!is_open());
    assert!(chord_enabled());

    let saved_on = quiet_saved().with(SettingId::PadChord, value::ON);
    assert!(install(Box::new(RecordingHost::default()), saved_on, false));
    assert!(chord_enabled(), "a saved on enables the chord at boot");
    assert!(install(Box::new(RecordingHost::default()), saved_on, true));
    assert!(!chord_enabled(), "a bench run never holds back Start, whatever is saved");
}

struct Rig {
    host: &'static Host,
    gpu: Gpu,
    target: Offscreen,
    backdrop: Image,
}

impl Rig {
    fn new(host: &'static Host) -> Self {
        let queue = host.with_queue(crate::queues::GRAPHICS, |q| q.clone());
        let mut gpu = Gpu::from_queue(&host.device, &queue, DeviceOwnership::SharedEngine).expect("probe gpu");
        let mut target = Offscreen::new(&gpu, WIDTH, HEIGHT, OffscreenFormat::Srgb8).expect("offscreen");
        let rgba = (0..WIDTH * HEIGHT).flat_map(|i| [(i % 251) as u8, (i % 241) as u8, (i % 239) as u8, 255]).collect();
        let backdrop = Image { width: WIDTH, height: HEIGHT, rgba };
        target.set_backdrop(&mut gpu, &backdrop, 0).expect("backdrop");
        Self { host, gpu, target, backdrop }
    }

    fn present(&mut self) -> (bool, Image) {
        self.present_in(D3D12_RESOURCE_STATE_COPY_DEST, true, Sent::Submitted)
    }

    fn present_in(&mut self, state: D3D12_RESOURCE_STATES, admitted: bool, sent: Sent) -> (bool, Image) {
        let list = self.host.new_list().expect("Host::new_list");
        let back = self.target.keep_alive().0;
        self.target.restore(list.list(), D3D12_RESOURCE_STATE_COMMON);
        let to = |from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| {
            if from != to {
                unsafe { list.list().ResourceBarrier(&[crate::host::transition(&back, from, to)]) };
            }
        };
        to(D3D12_RESOURCE_STATE_COMMON, state);
        let format = if admitted { DXGI_FORMAT_R8G8B8A8_UNORM } else { DXGI_FORMAT_UNKNOWN };
        let buffer = BackBuffer { resource: &back, hdr: false, format, width: WIDTH, height: HEIGHT, state };
        update_back_buffer(buffer.format);
        let pending = record(self.host, list.list(), buffer, Queue::Graphics);
        to(state, D3D12_RESOURCE_STATE_COMMON);
        list.close();
        self.host.execute(&[&list]);
        let drew = pending.is_some();
        finish(self.host, pending, sent);
        let shown = self.target.read(&mut self.gpu, D3D12_RESOURCE_STATE_COMMON).expect("read back");
        (drew, shown)
    }

    fn changed(&self, shown: &Image) -> usize {
        shown.rgba.chunks_exact(4).zip(self.backdrop.rgba.chunks_exact(4)).filter(|(a, b)| a != b).count()
    }

    fn glyphs_drawn(&self, shown: &Image) -> (usize, usize) {
        self.drawn_against(shown, &vec![0u8; (ATLAS_SIZE * ATLAS_SIZE) as usize])
    }

    fn drawn_against(&self, shown: &Image, other_atlas: &[u8]) -> (usize, usize) {
        let state = lock();
        let o = state.as_ref().expect("installed");
        let packet = o.packet.as_ref().expect("a drawn frame has a packet");
        let text = o.text.as_ref().expect("a drawn frame has text");
        let uploaded = o.draw.as_ref().and_then(|d| d.atlas);
        assert_eq!(uploaded, Some(text.atlas().revision()), "the drawn atlas revision is the one on the GPU");
        let with = render(packet, &self.backdrop, text.atlas().pixels(), ATLAS_SIZE, UiParams::default());
        let without = render(packet, &self.backdrop, other_atlas, ATLAS_SIZE, UiParams::default());
        let far = |a: &[u8], b: &[u8]| (0..3).map(|c| a[c].abs_diff(b[c]) as u32).sum::<u32>();
        let mut ink = 0;
        let mut matched = 0;
        for ((g, w), n) in shown.rgba.chunks_exact(4).zip(with.rgba.chunks_exact(4)).zip(without.rgba.chunks_exact(4)) {
            if far(w, n) <= 3 * 64 {
                continue;
            }
            ink += 1;
            if far(g, w) < far(g, n) {
                matched += 1;
            }
        }
        (ink, matched)
    }

    fn assert_glyphs(&self, shown: &Image, step: &str) {
        let (ink, matched) = self.glyphs_drawn(shown);
        assert!(ink > 2000, "{step}: only {ink} glyph pixels in the reference");
        assert!(matched * 100 >= ink * 95, "{step}: {matched} of {ink} glyph pixels drawn");
    }

    fn assert_new_glyphs(&self, shown: &Image, before: &[u8], step: &str) {
        let (ink, matched) = self.drawn_against(shown, before);
        assert!(ink >= 20, "{step}: only {ink} pixels use glyphs added since the last frame");
        assert!(matched * 100 >= ink * 95, "{step}: {matched} of {ink} new glyph pixels drawn");
    }
}

fn atlas_revision() -> u64 {
    lock().as_ref().and_then(|o| o.text.as_ref()).map_or(0, |t| t.atlas().revision())
}

fn atlas_pixels() -> Vec<u8> {
    lock().as_ref().and_then(|o| o.text.as_ref()).map(|t| t.atlas().pixels().to_vec()).expect("a drawn frame has text")
}

fn feed_frames(n: usize, gap: Duration) {
    for _ in 0..n {
        frame_presented();
        std::thread::sleep(gap);
    }
}

fn open_settled(rig: &mut Rig) {
    let (drew, _) = rig.present();
    assert!(!drew);
    press(Key::F10);
    assert!(is_open());
    std::thread::sleep(Duration::from_millis(700));
}

#[test]
fn glyphs_reach_the_screen_on_first_open_after_new_digits_and_on_another_tab() {
    if run_in_child("glyphs_reach_the_screen_on_first_open_after_new_digits_and_on_another_tab") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the glyph proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    open_settled(&mut rig);

    let (drew, shown) = rig.present();
    assert!(drew);
    rig.assert_glyphs(&shown, "first open");
    let first = atlas_revision();
    let before = atlas_pixels();

    press(Key::F9);
    press(Key::F9);
    feed_frames(40, Duration::from_millis(7));
    std::thread::sleep(Duration::from_millis(500));
    let (drew, shown) = rig.present();
    assert!(drew);
    rig.assert_glyphs(&shown, "new digits");
    let digits = atlas_revision();
    assert!(digits > first, "the expanded HUD's large frame rate digits were never drawn before");
    rig.assert_new_glyphs(&shown, &before, "new digits");
    let before = atlas_pixels();

    press(Key::Tab);
    press(Key::Tab);
    std::thread::sleep(Duration::from_millis(500));
    let (drew, shown) = rig.present();
    assert!(drew);
    assert!(atlas_revision() > digits, "the new tab adds glyphs the first one never drew");
    rig.assert_glyphs(&shown, "tab switch");
    rig.assert_new_glyphs(&shown, &before, "tab switch");
}

#[test]
fn the_overlay_hands_the_buffer_back_in_the_state_it_found_it_in() {
    if run_in_child("the_overlay_hands_the_buffer_back_in_the_state_it_found_it_in") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the barrier proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    open_settled(&mut rig);
    for state in [D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT] {
        let (drew, shown) = rig.present_in(state, true, Sent::Submitted);
        assert!(drew, "{state:?}");
        rig.assert_glyphs(&shown, &format!("{state:?}"));
    }
}

#[test]
fn unfenced_frames_never_wedge_the_overlay() {
    if run_in_child("unfenced_frames_never_wedge_the_overlay") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the ring proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    open_settled(&mut rig);
    for i in 0..6 {
        feed_frames(3, Duration::from_millis(5));
        let (drew, shown) = rig.present_in(D3D12_RESOURCE_STATE_COPY_DEST, true, Sent::Unfenced);
        assert!(drew, "unfenced frame {i} was not recorded");
        assert!(rig.changed(&shown) > 1000, "unfenced frame {i} drew nothing");
        let shown_stamp = lock().as_ref().and_then(|o| o.displayed);
        assert!(shown_stamp.is_some(), "unfenced frame {i} was never marked on screen");
    }
    assert!(usable());
    let (drew, shown) = rig.present();
    assert!(drew);
    rig.assert_glyphs(&shown, "after unfenced frames");
}

#[test]
fn losing_drawable_support_closes_the_sheet_and_gives_input_back() {
    if run_in_child("losing_drawable_support_closes_the_sheet_and_gives_input_back") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the support proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    assert!(!usable(), "nothing is known about the swap chain before the first frame");
    assert!(route(key(Key::F10, true)).is_none(), "F10 goes to the previous menu until the overlay can draw");
    open_settled(&mut rig);
    let held = route(key(Key::Down, true)).expect("routed");
    assert_eq!(held.verdict, larp_ingame_ui::Verdict::Consume);

    let (drew, shown) = rig.present_in(D3D12_RESOURCE_STATE_COPY_DEST, false, Sent::Submitted);
    assert!(!drew);
    assert_eq!(rig.changed(&shown), 0);
    assert!(!is_open(), "the sheet closed the moment it could not be drawn");
    assert!(!usable());
    assert!(route(key(Key::Down, false)).is_none());

    let (drew, _) = rig.present();
    assert!(!drew || !is_open());
    assert!(usable());
    let released = route(key(Key::Down, false)).expect("routed");
    assert_eq!(released.verdict, larp_ingame_ui::Verdict::Pass, "the held key belongs to the game again");
}

#[test]
fn the_classic_style_and_bench_runs_leave_f10_to_the_full_menu() {
    if run_in_child("the_classic_style_and_bench_runs_leave_f10_to_the_full_menu") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the style proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    open_settled(&mut rig);
    set_style(true);
    assert!(classic());
    let (drew, shown) = rig.present();
    assert!(!drew);
    assert_eq!(rig.changed(&shown), 0, "the quick panel draws nothing while the classic menu owns F10");
    assert!(!is_open());
    assert!(!usable());
    assert!(route(key(Key::F10, true)).is_none());
    set_style(false);
    super::open_quick(GamePauseState::Playing).unwrap();
    assert!(is_open());
    let _ = rig.present();
    assert!(usable());
}

#[test]
fn the_classic_style_raises_the_storage_warning_once_play_begins() {
    if run_in_child("the_classic_style_raises_the_storage_warning_once_play_begins") {
        return;
    }
    use larp_ingame_ui::host::ToastKind;
    assert!(!super::shell_follows(GamePauseState::Loading));
    set_style(true);
    super::queue_storage_warning();
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), false));
    assert!(super::shell_follows(GamePauseState::Loading));
    let notice = || lock().as_ref().map(|o| (o.shell.view().notice_kind, o.shell.is_idle()));
    let _ = tick();
    assert_eq!(notice(), Some((ToastKind::BootHint, true)));
    set_pause(GamePauseState::Playing);
    assert!(super::shell_follows(GamePauseState::Playing) && !super::shell_follows(GamePauseState::Loading));
    let _ = tick();
    assert_eq!(notice(), Some((ToastKind::StorageWarning, false)));
}

// A bench boot needs its own process. On Wine a previous draw deliberately
// prevents reinstallation until the last bound heaps can be retired.
#[test]
fn bench_boot_leaves_f10_to_the_full_menu() {
    if run_in_child("bench_boot_leaves_f10_to_the_full_menu") {
        return;
    }
    let mut rig = Rig::new(crate::host::host().expect("bench boot device"));
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), true));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    let (drew, shown) = rig.present();
    assert!(!drew);
    assert_eq!(rig.changed(&shown), 0);
    assert!(!usable());
    assert!(super::open_quick(GamePauseState::Playing).is_err());
    assert!(route(key(Key::F10, true)).is_none());
    assert!(lock().as_ref().is_some_and(|o| o.text.is_none() && o.packet.is_none()), "a bench run allocates no text or packet");
}

#[test]
fn returning_from_the_classic_style_draws_the_quick_sheet_on_its_first_open_frame() {
    if run_in_child("returning_from_the_classic_style_draws_the_quick_sheet_on_its_first_open_frame") {
        return;
    }
    check_style_return(false);
}

#[test]
fn returning_from_the_classic_style_by_f10_draws_on_its_first_open_frame() {
    if run_in_child("returning_from_the_classic_style_by_f10_draws_on_its_first_open_frame") {
        return;
    }
    check_style_return(true);
}

fn check_style_return(by_f10: bool) {
    let mut rig = Rig::new(crate::host::host().expect("style return device"));
    let how = if by_f10 { "F10 after the style changed" } else { "opened from the full menu" };
    set_style(true);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0, "{how}: the classic style draws nothing at rest");
    assert!(!WANTED.load(std::sync::atomic::Ordering::Acquire), "{how}: no notice, prewarm or HUD is pending");

    set_style(false);
    if by_f10 {
        press(Key::F10);
    } else {
        super::open_quick(GamePauseState::Playing).unwrap();
    }
    assert!(is_open(), "{how}: the sheet holds the input");
    assert!(WANTED.load(std::sync::atomic::Ordering::Acquire), "{how}: the open sheet asks to be drawn");
    std::thread::sleep(Duration::from_millis(700));
    let (drew, shown) = rig.present();
    assert!(drew, "{how}: the first open frame was not recorded");
    assert!(rig.changed(&shown) > 1000, "{how}: the first open frame changed {} pixels", rig.changed(&shown));

    press(Key::F10);
    assert!(!is_open(), "{how}: closing gives the input back");
    settle_closed();
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0, "{how}: the closed sheet still draws");
}

#[test]
fn wine_overlay_retains_heaps_until_its_own_queue_draws_a_replacement_and_caps_growth() {
    if run_in_child("wine_overlay_retains_heaps_until_its_own_queue_draws_a_replacement_and_caps_growth") {
        return;
    }
    use super::{Fault, HeapBinding, MAX_RETIRED_DRAWS, Target};
    use larp_ui::resolve::OutputMode;

    let host = crate::host::host().expect("device");
    let pq = crate::present_queue::create(&host.device, 8 << 30, true, false).expect("dedicated queue");
    let graphics = host.with_queue(crate::queues::GRAPHICS, |q| q.clone());
    let gpu = Gpu::from_queue(&host.device, &graphics, DeviceOwnership::SharedEngine).unwrap();
    let back = Offscreen::new(&gpu, 96, 96, OffscreenFormat::Srgb8).unwrap().keep_alive().0;
    let target = |queue, width| Target {
        queue,
        hdr: false,
        back: &back,
        rtv: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        width,
        height: 96,
        state: D3D12_RESOURCE_STATE_PRESENT,
    };
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    let mut state = lock();
    let o = state.as_mut().unwrap();
    // Exercise the retention policy on both native Windows and Wine.
    o.retired = Some(Vec::new());
    let ready = |o: &mut super::Ingame, queue, width| {
        o.ready(host, target(queue, width), OutputMode::SdrUnorm).unwrap_or_else(|e| panic!("{e}"));
        o.draw.as_ref().unwrap().gpu.fence.clone()
    };
    let first = ready(o, Queue::Graphics, 96);
    o.draw.as_mut().unwrap().binding = HeapBinding::Confirmed;

    let present = ready(o, Queue::Present(&pq), 96);
    o.draw.as_mut().unwrap().binding = HeapBinding::Confirmed;
    assert!(o.retired.as_ref().unwrap()[0].gpu.fence == first);

    ready(o, Queue::Graphics, 96);
    // This renderer never submitted. Its retirement proves nothing about the first graphics heap.
    let replacement = ready(o, Queue::Graphics, 97);
    assert_eq!(o.retired.as_ref().unwrap().len(), 2);
    o.draw.as_mut().unwrap().binding = HeapBinding::Confirmed;
    ready(o, Queue::Graphics, 98);
    let retired = o.retired.as_ref().unwrap();
    assert_eq!(retired.len(), 2);
    assert!(retired.iter().any(|d| d.gpu.fence == present));
    assert!(retired.iter().any(|d| d.gpu.fence == replacement));
    assert!(retired.iter().all(|d| d.gpu.fence != first));

    // Compute-only submissions without a proven binding may accumulate up to the fixed limit.
    for retired_count in 2..MAX_RETIRED_DRAWS - 1 {
        o.draw.as_mut().unwrap().binding = HeapBinding::Possible;
        ready(o, Queue::Graphics, 99 + retired_count as u32);
    }
    o.draw.as_mut().unwrap().binding = HeapBinding::Possible;
    assert!(matches!(
        o.ready(host, target(Queue::Graphics, 110), OutputMode::SdrUnorm),
        Err(Fault::RetiredDrawLimit)
    ));
    assert_eq!(o.retired.as_ref().unwrap().len(), MAX_RETIRED_DRAWS);
    assert!(o.draw.is_none());
}

#[test]
fn frontend_hud_and_sheet_survive_staging_and_direct_queue_changes() {
    if run_in_child("frontend_hud_and_sheet_survive_staging_and_direct_queue_changes") {
        return;
    }
    use crate::present_queue::{DrainOutcome, create};
    use larp_ui_d3d12::renderer::OneShot;
    let host = crate::host::host().expect("device");
    let pq = create(&host.device, 8 << 30, true, false).expect("dedicated queue");
    let graphics = host.with_queue(crate::queues::GRAPHICS, |q| q.clone());
    assert_ne!(graphics, *pq.queue());
    assert_eq!(unsafe { pq.queue().GetDesc().Type }, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let saved = quiet_saved().with(SettingId::PerfCorner, value::CORNER_TOP_RIGHT);
    assert!(install(Box::new(RecordingHost::default()), saved, false));
    set_pause(GamePauseState::Frontend);
    crate::hdr::set_paper_white(203.0);
    let rest = D3D12_RESOURCE_STATE_PRESENT;
    let mut reader = Gpu::from_queue(&host.device, &graphics, DeviceOwnership::SharedEngine).unwrap();
    for (format, offscreen, hdr) in [
        (DXGI_FORMAT_R8G8B8A8_UNORM, OffscreenFormat::Srgb8, false),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, OffscreenFormat::Fp16 { scale: 1.0 }, false),
        (DXGI_FORMAT_R10G10B10A2_UNORM, OffscreenFormat::Rgb10, true),
        (DXGI_FORMAT_R10G10B10A2_UNORM, OffscreenFormat::Rgb10, false),
    ] {
        update_back_buffer(format);
        assert!(usable());
        let name = match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => "DLSS",
            DXGI_FORMAT_R16G16B16A16_FLOAT => "Skodar",
            _ => "XeSS",
        };
        let mut target = Offscreen::new(&reader, WIDTH, HEIGHT, offscreen).unwrap();
        let black = Image { width: WIDTH, height: HEIGHT, rgba: [0, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize) };
        target.set_backdrop(&mut reader, &black, 0).unwrap();
        let back = target.keep_alive().0;
        let staging = pq.staging(&host.device, &back).unwrap();
        let mut show = |direct: bool| {
            let (queue, resource) = if direct {
                (Queue::Present(&pq), &back)
            } else {
                assert!(pq.before_copy(&graphics));
                (Queue::Graphics, &staging)
            };
            let shot = OneShot::new(&host.device).unwrap();
            target.restore(&shot.list, rest);
            if !direct {
                unsafe {
                    shot.list.ResourceBarrier(&[
                        crate::host::transition(&back, rest, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        crate::host::transition(&staging, rest, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                    shot.list.CopyResource(&staging, &back);
                    shot.list.ResourceBarrier(&[
                        crate::host::transition(&back, D3D12_RESOURCE_STATE_COPY_SOURCE, rest),
                        crate::host::transition(&staging, D3D12_RESOURCE_STATE_COPY_DEST, rest),
                    ]);
                }
            }
            let tracked = BackBuffer { resource, hdr, format, width: WIDTH, height: HEIGHT, state: rest };
            {
                let mut state = lock();
                let o = state.as_mut().unwrap();
                o.status_at = super::now();
                o.shell.set_perf_status(super::PerfStatus {
                    fg: super::FgHealth::Active,
                    fg_name: name,
                    fg_factor: 3,
                    ..Default::default()
                });
            }
            let pending = record(host, &shot.list, tracked, queue).expect("overlay recorded");
            unsafe { shot.list.Close().unwrap() };
            queue.with(host, |q| unsafe {
                use windows::core::Interface;
                q.ExecuteCommandLists(&[Some(shot.list.cast().unwrap())]);
            });
            finish(host, Some(pending), Sent::Submitted);
            {
                let guard = lock();
                let draw = guard.as_ref().unwrap().draw.as_ref().unwrap();
                assert!(queue.matches(&draw.present));
                assert_eq!(&draw.gpu.queue, if direct { pq.queue() } else { &graphics });
                assert_eq!(draw.mode, super::output_mode(draw.rtv, hdr));
                draw.gpu.wait(draw.renderer.frame().last_fence()).unwrap();
            }
            if !direct {
                let turn = pq.present();
                assert!(turn.copy_to_back(&host.device, &graphics, &back, &staging));
                turn.presented();
            }
            assert_eq!(pq.idle(), DrainOutcome::Drained);
            let img = target.read(&mut reader, rest).unwrap();
            let lit = img.rgba.chunks_exact(4).filter(|px| px[..3] != [0; 3]).count();
            eprintln!("{} format={} hdr={hdr} direct={direct} sheet={} fg={name} lit={lit}", reader.adapter, format.0, is_open());
            assert!(lit > 100);
            if !is_open() {
                let corner = img.rgba.chunks_exact(4).enumerate().filter(|(i, px)| {
                    *i % (WIDTH as usize) >= WIDTH as usize / 2 && *i / (WIDTH as usize) < HEIGHT as usize / 4 && px[..3] != [0; 3]
                }).count();
                assert_eq!(corner, lit, "HUD pixels must be in the top right corner the fixture picks");
            }
            lit
        };
        press(Key::F9);
        std::thread::sleep(Duration::from_millis(350));
        let hud = show(false);
        show(true);
        for down in [true, false] {
            for button in [PadButton::Start, PadButton::Select] {
                route(InputEvent { t: super::now(), kind: InputKind::Pad { button, down, family: PadFamily::Xbox } }).unwrap();
            }
        }
        assert!(is_open());
        std::thread::sleep(Duration::from_millis(450));
        assert!(show(true) > hud);
        assert!(show(false) > hud);
        if offscreen == OffscreenFormat::Rgb10 {
            // Exercise the live renderer's output selection with a known
            // half-white sample over black, independent of font coverage.
            use larp_ui::primitives::{Rect, SLOT_CORNER};
            use larp_ui::resolve::{OutputMode, resolve_pixel};
            use larp_ui::theme::Rgba;
            use larp_ui::views::Painter;
            use larp_ui_d3d12::upload::{f16_to_f32, f32_to_f16};
            let mut guard = lock();
            let overlay = guard.as_mut().unwrap();
            let d = overlay.draw.as_mut().unwrap();
            let text = overlay.text.as_mut().unwrap();
            let mut sample = FramePacket::with_capacity();
            overlay.revision += 1;
            sample.reset(d.renderer.spec(), overlay.revision);
            let mut painter = Painter::new(&mut sample, text);
            painter.begin_slot(SLOT_CORNER);
            painter.rect(Rect::new(0.0, 0.0, 128.0, 128.0), Rgba::hex(0xffffff).with_alpha(128), 0.0);
            sample.finish();
            sample.set_atlas_generation(text.atlas().generation());
            d.renderer.gate().publish(SLOT_CORNER);
            let shot = OneShot::new(&host.device).unwrap();
            target.restore(&shot.list, rest);
            let external = target.target(rest, false);
            let recorded = d.renderer.record_into_target(&d.gpu, &shot.list, &sample, &external, d.gpu.completed().unwrap()).unwrap();
            assert_eq!(recorded.draws, 1);
            unsafe { shot.list.Close().unwrap() };
            let fence = d.gpu.execute(&shot.list).unwrap();
            d.renderer.submitted(fence).unwrap();
            d.gpu.wait(fence).unwrap();
            let word = target.read_rgb10(&mut reader, rest).unwrap()[(WIDTH * 8 + 8) as usize];
            let actual = [0, 10, 20].map(|shift| (word >> shift) & 1023);
            let mode = if hdr { OutputMode::Pq { paper_white_nits: 203.0 } } else { OutputMode::SdrUnorm };
            let alpha = f16_to_f32(f32_to_f16(128.0 / 255.0));
            let expected = resolve_pixel(mode, [alpha; 4], [0.0; 3]).map(|v| (v * 1023.0).round() as u32);
            eprintln!("live {mode:?} actual={actual:?} reference={expected:?}");
            assert_eq!(actual, expected);
        }
        press(Key::F10);
        assert!(!is_open());
        press(Key::F9);
        press(Key::F9);
        assert_eq!(lock().as_ref().unwrap().shell.settings().get(SettingId::PerfHud), value::HUD_OFF);
    }
    let debug = reader.debug_report();
    eprintln!("info_queue={} {debug:?}", reader.info.is_some());
    assert_eq!(debug.errors, 0);
    unsafe { host.device.GetDeviceRemovedReason().unwrap() };
}

fn key(key: Key, down: bool) -> InputEvent {
    InputEvent { t: super::now(), kind: InputKind::Key { key, down } }
}

fn press(k: Key) {
    route(key(k, true)).expect("overlay routes keys");
    route(key(k, false)).expect("overlay routes keys");
}

#[test]
fn prewarm_progress_survives_the_trip_through_the_atomics() {
    for report in [
        PrewarmReport::IDLE,
        PrewarmReport::active(58_565, 60_620, false, PrewarmLook::Boot),
        PrewarmReport::active(25_460, 60_620, true, PrewarmLook::Boot),
        PrewarmReport::active(0, 0, false, PrewarmLook::Boot),
        PrewarmReport::active(812, 4_096, true, PrewarmLook::Banner),
    ] {
        let back = prewarm_from(report.made, report.of, prewarm_flags(report));
        assert_eq!(back.look, report.look);
        if report.look.is_some() {
            assert_eq!(back, report);
        }
    }
}

#[test]
fn the_overlay_draws_prewarm_only_when_it_can_and_falls_back_after_repeated_misses() {
    assert!(prewarm_drawable(true, false, false, YES, 0));
    assert!(prewarm_drawable(true, false, false, UNKNOWN, 0));
    assert!(!prewarm_drawable(false, false, false, YES, 0), "before install the top panel shows the progress");
    assert!(!prewarm_drawable(true, true, false, YES, 0), "a failed overlay hands the progress back");
    assert!(!prewarm_drawable(true, false, true, YES, 0), "bench runs keep the previous panel");
    assert!(!prewarm_drawable(true, false, false, NO, 0), "an unsupported back buffer hands the progress back");
    assert!(prewarm_drawable(true, false, false, YES, PREWARM_MISSES_BEFORE_FALLBACK - 1));
    assert!(!prewarm_drawable(true, false, false, YES, PREWARM_MISSES_BEFORE_FALLBACK));
}

fn changed_outside_middle(rig: &Rig, shown: &Image) -> usize {
    let (top, bottom) = (HEIGHT as usize * 35 / 100, HEIGHT as usize * 65 / 100);
    shown
        .rgba
        .chunks_exact(4)
        .zip(rig.backdrop.rgba.chunks_exact(4))
        .enumerate()
        .filter(|(i, (a, b))| {
            let y = i / WIDTH as usize;
            (y < top || y >= bottom) && a != b
        })
        .count()
}

fn present_faded_in(rig: &mut Rig) -> (bool, Image) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let (drew, _) = rig.present();
        if drew {
            std::thread::sleep(Duration::from_millis(300));
            return rig.present();
        }
        assert!(Instant::now() < deadline, "the prewarm screen never drew");
        std::thread::sleep(Duration::from_millis(16));
    }
}

fn present_until_idle(rig: &mut Rig) -> usize {
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut faded = 0;
    loop {
        assert!(Instant::now() < deadline, "the prewarm screen never faded out");
        let (drew, shown) = rig.present();
        if !drew && rig.changed(&shown) == 0 && !WANTED.load(std::sync::atomic::Ordering::Acquire) {
            return faded;
        }
        faded += usize::from(drew);
        std::thread::sleep(Duration::from_millis(16));
    }
}

#[test]
fn a_second_boot_prewarm_after_the_hold_draws_the_boot_screen_with_the_hud_off_and_a_progress_file() {
    if run_in_child("a_second_boot_prewarm_after_the_hold_draws_the_boot_screen_with_the_hud_off_and_a_progress_file") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the prewarm proof needs one");
    };
    let file = std::env::temp_dir().join(format!("larp-prewarm-progress-{}.json", std::process::id()));
    crate::progress::set_path(Some(file.clone()));
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Loading);
    note_screen(GamePauseState::Loading);
    let _ = tick();
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0, "the HUD is off and nothing compiles yet");
    assert!(!WANTED.load(std::sync::atomic::Ordering::Acquire));

    let (hold, waiting, made, of) = (false, 10_316, 12_550, 22_866);
    crate::progress::emit("prewarm", made, of, "Warming shaders (12550 / 22866)...");
    let look = crate::pipeline::make::prewarm_look(hold, waiting, of, on_loading_screen(), false);
    assert_eq!(look, Some(PrewarmLook::Boot));
    assert!(draws_prewarm(), "the overlay owns the progress, the top panel stays hidden");
    report_prewarm(PrewarmReport::active(made, of, false, PrewarmLook::Boot));
    let (drew, shown) = present_faded_in(&mut rig);
    assert!(drew, "the boot screen was not recorded");
    assert!(WANTED.load(std::sync::atomic::Ordering::Acquire), "the prewarm screen keeps the overlay awake");
    assert!(rig.changed(&shown) > 1000, "the boot screen changed {} pixels", rig.changed(&shown));
    assert_eq!(changed_outside_middle(&rig, &shown), 0, "the boot screen stays centered");
    assert!(prewarm_presented() >= 1);
    let progress = std::fs::read_to_string(&file).expect("progress file");
    assert!(progress.contains("\"phase\":\"prewarm\"") && progress.contains("\"done\":12550"), "{progress}");
    let _ = std::fs::remove_file(&file);

    for step in 1..=5u64 {
        report_prewarm(PrewarmReport::active(made + step * 1_000, of, false, PrewarmLook::Boot));
        let (drew, shown) = rig.present();
        assert!(drew, "step {step}: progress stopped drawing");
        assert_eq!(changed_outside_middle(&rig, &shown), 0);
        std::thread::sleep(Duration::from_millis(16));
    }

    note_screen(GamePauseState::Playing);
    assert_eq!(crate::pipeline::make::prewarm_look(false, waiting, of, on_loading_screen(), false), None);
    end_prewarm();
    let faded = present_until_idle(&mut rig);
    assert!(faded >= 1, "the boot screen vanished without a fade");
    assert!(!WANTED.load(std::sync::atomic::Ordering::Acquire), "the overlay sleeps once the fade is over");
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0);
}

#[test]
fn the_classic_style_still_draws_the_prewarm_screen_and_nothing_else() {
    if run_in_child("the_classic_style_still_draws_the_prewarm_screen_and_nothing_else") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the prewarm proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), false));
    set_style(true);
    set_pause(GamePauseState::Loading);
    let _ = tick();
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0, "the classic style keeps the quick HUD and hint away");
    report_prewarm(PrewarmReport::active(58_565, 60_620, false, PrewarmLook::Boot));
    let (drew, shown) = present_faded_in(&mut rig);
    assert!(drew, "the classic style hid the prewarm screen");
    assert!(rig.changed(&shown) > 1000);
    assert_eq!(changed_outside_middle(&rig, &shown), 0, "only the centered screen draws, no HUD or hint");
    assert!(!usable(), "F10 still belongs to the full menu");
    end_prewarm();
    present_until_idle(&mut rig);
    assert!(!WANTED.load(std::sync::atomic::Ordering::Acquire));
}

#[test]
fn an_undrawable_back_buffer_hands_the_progress_back_to_the_top_panel() {
    if run_in_child("an_undrawable_back_buffer_hands_the_progress_back_to_the_top_panel") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the prewarm proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(!draws_prewarm(), "nothing is installed yet");
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    assert!(draws_prewarm());
    report_prewarm(PrewarmReport::active(10, 400, false, PrewarmLook::Boot));
    let (drew, shown) = rig.present_in(D3D12_RESOURCE_STATE_COPY_DEST, false, Sent::Submitted);
    assert!(!drew && rig.changed(&shown) == 0);
    assert!(!draws_prewarm(), "an unsupported back buffer gives the progress back");
    let (drew, _) = present_faded_in(&mut rig);
    assert!(drew, "a supported back buffer takes the progress again");
    assert!(draws_prewarm());
}

#[test]
fn bench_boot_keeps_the_previous_prewarm_panel() {
    if run_in_child("bench_boot_keeps_the_previous_prewarm_panel") {
        return;
    }
    let mut rig = Rig::new(crate::host::host().expect("bench prewarm device"));
    report_prewarm(PrewarmReport::active(10, 400, false, PrewarmLook::Boot));
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), true));
    assert!(!draws_prewarm(), "a bench run keeps the previous panel");
    let (drew, shown) = rig.present();
    assert!(!drew && rig.changed(&shown) == 0, "a bench run draws nothing in game");
}

fn gpu_objects() -> bool {
    lock().as_ref().is_some_and(|o| o.draw.is_some())
}

fn settle_closed() {
    let deadline = Instant::now() + Duration::from_secs(5);
    while WANTED.load(std::sync::atomic::Ordering::Acquire) {
        assert!(Instant::now() < deadline, "the overlay never went idle after closing");
        std::thread::sleep(Duration::from_millis(50));
        let _ = tick();
    }
}

#[test]
fn a_closed_overlay_changes_no_pixel_and_makes_no_gpu_object_on_real_d3d12() {
    if run_in_child("a_closed_overlay_changes_no_pixel_and_makes_no_gpu_object_on_real_d3d12") {
        return;
    }
    let Some(host) = crate::host::host() else {
        panic!("no D3D12 device: the closed-overlay proof needs one");
    };
    let mut rig = Rig::new(host);
    assert!(install(Box::new(RecordingHost::default()), quiet_saved(), false));
    set_pause(GamePauseState::Playing);
    let _ = tick();

    let (drew, shown) = rig.present();
    assert!(!drew, "a closed overlay recorded a frame");
    assert_eq!(rig.changed(&shown), 0, "a closed overlay changed pixels");
    assert!(!gpu_objects(), "a closed overlay made GPU objects");

    press(Key::F10);
    std::thread::sleep(Duration::from_millis(700));
    let (drew, shown) = rig.present();
    assert!(drew, "the open Quick Sheet was not recorded");
    assert!(rig.changed(&shown) > 1000, "the open Quick Sheet changed {} pixels", rig.changed(&shown));

    press(Key::F10);
    settle_closed();
    let (drew, shown) = rig.present();
    assert!(!drew, "the overlay still records after closing");
    assert_eq!(rig.changed(&shown), 0, "the overlay still changes pixels after closing");
}

#[test]
fn process_memory_samples_only_with_a_visible_hud() {
    if run_in_child("process_memory_samples_only_with_a_visible_hud") {
        return;
    }
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), true));
    assert!(!super::HUD_VISIBLE.load(super::Acquire));

    super::hide_hud(true);
    assert!(install(Box::new(RecordingHost::default()), loud_saved(), false));
    update_back_buffer(DXGI_FORMAT_R8G8B8A8_UNORM);
    assert!(!super::HUD_VISIBLE.load(super::Acquire));
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(super::RESIDENT_BYTES.load(super::Relaxed), 0);
    assert_eq!(super::COMMIT_BYTES.load(super::Relaxed), 0);

    super::hide_hud(false);
    tick();
    assert!(super::HUD_VISIBLE.load(super::Acquire));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let resident = super::RESIDENT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let commit = super::COMMIT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        if commit > 0 {
            assert!(super::bytes_to_gib(resident) < 4096.0);
            assert!(super::bytes_to_gib(commit) < 4096.0);
            break;
        }
        assert!(std::time::Instant::now() < deadline, "the memory sampler produced no reading");
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn specs_strip_formats_gpu_driver_version_resolution_and_fg() {
    use larp_ingame_ui::telemetry::FgHealth;
    let strip = super::format_specs_strip(
        "NVIDIA GeForce RTX 5090",
        Some("621.01"),
        "0.7.0",
        3840,
        2160,
        "DLSS",
        FgHealth::Active,
        4,
        "Skodar",
    );
    assert_eq!(
        strip.as_str(),
        "NVIDIA GeForce RTX 5090 | drv 621.01 | v0.7.0 | 3840x2160 | DLSS + Skodar 4x"
    );
    let plain = super::format_specs_strip(
        "RTX 4090",
        None,
        "0.7.0",
        2560,
        1080,
        "DLSS RR",
        FgHealth::Off,
        1,
        "",
    );
    assert_eq!(plain.as_str(), "RTX 4090 | v0.7.0 | 2560x1080 | DLSS RR");
}

#[test]
fn achievement_wakeup_stays_dormant_in_bench_mode() {
    if run_in_child("achievement_wakeup_stays_dormant_in_bench_mode") {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let was_bench = super::BENCH.swap(true, Relaxed);
    super::ACHIEVEMENT_PENDING.store(false, Relaxed);
    super::REQUESTED_OPEN_ACHIEVEMENTS.store(false, Relaxed);

    super::notify_achievement_pending();
    super::request_open_achievements();
    assert!(!super::ACHIEVEMENT_PENDING.load(Relaxed));
    assert!(!super::REQUESTED_OPEN_ACHIEVEMENTS.load(Relaxed));

    super::BENCH.store(false, Relaxed);
    super::notify_achievement_pending();
    assert!(super::ACHIEVEMENT_PENDING.swap(false, Relaxed));
    super::request_open_achievements();
    assert!(super::REQUESTED_OPEN_ACHIEVEMENTS.swap(false, Relaxed));

    super::BENCH.store(was_bench, Relaxed);
}

#[test]
fn perf_size_aliases_and_gib_and_fg_gpu_sample_packing_are_accurate() {
    if run_in_child("perf_size_aliases_and_gib_and_fg_gpu_sample_packing_are_accurate") {
        return;
    }
    use crate::overlay::perf::Size;

    for s in ["", "0", "off", " OFF "] {
        assert_eq!(Size::from_setting(s), Size::Off, "{s:?}");
    }
    for s in ["mini", "small", "compact", " Compact "] {
        assert_eq!(Size::from_setting(s), Size::Small, "{s:?}");
    }
    for s in ["medium", "expanded", "detail", "detailed", "full", "1", " DETAILED "] {
        assert_eq!(Size::from_setting(s), Size::Medium, "{s:?}");
    }

    // 32 GiB binary == 34_359_738_368 bytes (not 34.36 decimal GB).
    let gib32 = 32u64 << 30;
    assert!((super::bytes_to_gib(gib32) - 32.0).abs() < 1e-5);
    let rtx5090_budget = 33_400_000_000u64;
    let gib = super::bytes_to_gib(rtx5090_budget);
    assert!(gib > 31.0 && gib < 31.2, "expected ~31.1 GiB, got {gib}");

    // Under 4x FG, dt_ms=16.0 ms gives output frame_ms=4.0 ms and base_ms=16.0 ms for gpu_ms = base_ms * busy.
    let packed = super::pack_present_sample(4.0, 16.0);
    let (ms, base_ms) = super::unpack_present_sample(packed);
    assert_eq!(ms, 4.0);
    assert_eq!(base_ms, 16.0);
    let busy = 0.75f32;
    assert!((base_ms * busy - 12.0).abs() < 1e-5);

    // Sample ring stores both output and base interval when shown_frames > 1.
    let prev_head = super::PRESENT.head.load(std::sync::atomic::Ordering::Relaxed);
    super::PRESENT.last.store(1_000_000_000, std::sync::atomic::Ordering::Relaxed);
    super::sample_present(1_016_000_000, 4);
    let raw = super::PRESENT.ring[(prev_head % super::SAMPLES as u64) as usize].load(std::sync::atomic::Ordering::Relaxed);
    let (ring_ms, ring_base_ms) = super::unpack_present_sample(raw);
    assert!((ring_ms - 4.0).abs() < 1e-4, "got {ring_ms}");
    assert!((ring_base_ms - 16.0).abs() < 1e-4, "got {ring_base_ms}");
}

#[test]
fn perf_set_style_while_holding_ingame_state_never_deadlocks_and_updates_hud_hidden() {
    if run_in_child("perf_set_style_while_holding_ingame_state_never_deadlocks_and_updates_hud_hidden") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;
    use larp_ingame_ui::{HostError, Tab, ToastKind, When};
    use crate::overlay::perf::{self, Style};

    struct StyleApplyingHost;
    impl larp_ingame_ui::OverlayHost for StyleApplyingHost {
        fn current_display_info(&self) -> larp_ingame_ui::DisplayInfo {
            RecordingHost::default().current_display_info()
        }
        fn apply_live_setting(
            &mut self,
            id: SettingId,
            value: u16,
            _when: When,
        ) -> Result<When, HostError> {
            if id == SettingId::PerfOverlayStyle {
                perf::set_style(Style::from_choice(value as u8));
            }
            Ok(When::Now)
        }
        fn persist_setting(&mut self, _id: SettingId, _value: u16) -> Result<(), HostError> {
            Ok(())
        }
        fn undo_last(&mut self, _restored: &[(SettingId, u16)]) {}
        fn trigger_toast(&mut self, _kind: ToastKind) {}
    }

    assert!(install(Box::new(StyleApplyingHost), loud_saved(), false));
    super::DRAWABLE.store(YES, std::sync::atomic::Ordering::Relaxed);
    set_pause(GamePauseState::Playing);

    // 1. Direct re-entrant call while STATE mutex is held (mirrors F10 shell.handle -> apply_live_setting).
    {
        let mut guard = lock();
        perf::set_style(Style::Classic);
        assert!(!perf::classic_owns_corner());
        assert_eq!(super::REQUESTED_HUD_HIDDEN.load(Acquire), 0);
        assert_eq!(super::REQUESTED_HUD_STYLE.load(Acquire), 1);
        let o = guard.as_mut().expect("installed");
        assert!(super::drain_requested_hud_hidden(o));
        assert!(super::drain_requested_hud_style(o));
        assert_eq!(
            o.shell.settings().get(SettingId::PerfOverlayStyle),
            value::PERF_STYLE_CLASSIC
        );
        assert!(!o.shell.is_idle());
    }

    for expected in [value::HUD_OFF, value::HUD_COMPACT, value::HUD_EXPANDED] {
        perf::key(true, false);
        perf::key(false, false);
        assert_eq!(
            lock()
                .as_ref()
                .unwrap()
                .shell
                .settings()
                .get(SettingId::PerfHud),
            expected
        );
    }

    perf::toggle_classic_pinned();
    assert!(perf::classic_owns_corner());
    let _ = tick();
    assert_eq!(lock().as_ref().unwrap().shell.view().hud_vis, 0.0);

    // An external style change restores the in-game HUD on tick.
    perf::set_style(Style::Modern);
    assert_eq!(super::REQUESTED_HUD_HIDDEN.load(Acquire), 0);
    let _ = tick();
    assert_eq!(super::REQUESTED_HUD_HIDDEN.load(Acquire), u8::MAX);
    assert!(WANTED.load(Acquire), "restoring Modern style must unhide the modern HUD pill");
    assert!(!perf::classic_owns_corner());
    assert_eq!(super::REQUESTED_HUD_STYLE.load(Acquire), u8::MAX);

    // 3. Full route() path invoking StyleApplyingHost::apply_live_setting while STATE is locked.
    let mut now_t = 1.0;
    let mut tap = |key: Key| {
        let _ = route(InputEvent { t: now_t, kind: InputKind::Key { key, down: true } });
        now_t += 0.01;
        let _ = route(InputEvent { t: now_t, kind: InputKind::Key { key, down: false } });
        now_t += 0.01;
    };
    tap(Key::F10);
    let home = SettingId::PerfOverlayStyle.spec().home;
    for _ in 0..Tab::ALL.len() {
        let on_home = {
            let guard = lock();
            guard.as_ref().is_some_and(|o| o.shell.tab() == home)
        };
        if on_home {
            break;
        }
        tap(Key::Tab);
    }
    let mut focused_style = false;
    for _ in 0..32 {
        let is_target = {
            let guard = lock();
            guard.as_ref().is_some_and(|o| o.shell.focused() == Some(SettingId::PerfOverlayStyle))
        };
        if is_target {
            focused_style = true;
            break;
        }
        tap(Key::Down);
    }
    assert!(focused_style, "could not navigate to SettingId::PerfOverlayStyle on {home:?}");
    tap(Key::Right);
    assert_eq!(perf::style(), Style::Classic);
    assert_eq!(super::REQUESTED_HUD_HIDDEN.load(Acquire), u8::MAX);
    tap(Key::Left);
    assert_eq!(perf::style(), Style::Modern);
    assert_eq!(super::REQUESTED_HUD_HIDDEN.load(Acquire), u8::MAX);
}

#[test]
fn storage_warning_is_discarded_in_headless_runs() {
    use std::ffi::OsStr;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use super::take_storage_warning;

    let pending = AtomicBool::new(true);
    assert!(!take_storage_warning(&pending, false, Some(OsStr::new("1"))));
    assert!(!take_storage_warning(&pending, false, None));
    pending.store(true, Relaxed);
    assert!(!take_storage_warning(&pending, true, None));
    assert!(!take_storage_warning(&pending, false, None));
    pending.store(true, Relaxed);
    assert!(take_storage_warning(&pending, false, Some(OsStr::new("0"))));
    assert!(!take_storage_warning(&pending, false, None));
}
