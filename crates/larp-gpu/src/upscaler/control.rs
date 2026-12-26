use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::mask_combine;
pub use super::hosted_shim::{create_context, destroy_context, dispatch, query};
pub(crate) use super::ngx::*;
use crate::object::This;

/// This run started with an upscaler in place of the title's own, which
/// `LARP_UPSCALER=off` (or `0`, its number) keeps until one is picked live.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_for(std::env::var("LARP_UPSCALER").ok().as_deref()))
}

/// [`wanted`] for the variable's value: every value but `off` or `0`, the
/// settings' off by its text or its number (`larp_hle::settings`).
pub(crate) fn wanted_for(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("off") || v == "0")
    })
}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_for;

    #[test]
    fn a_run_started_with_the_upscaler_off_answers_nothing_until_one_is_picked() {
        use super::{ASKED_UPSCALER, DLSS_RR, OWN, Relaxed, answers, ask_upscaler, external_active, live};
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::a_run_started_with_the_upscaler_off_answers_nothing_until_one_is_picked"),
            None,
            &[("LARP_UPSCALER", Some("off"))],
            || {
                let request = Box::leak(Box::new(0u8));
                super::reset_hooked(std::ptr::from_mut(request) as usize);
                super::render_thread_hooked();
                crate::slfg::ready_for_test();
                super::keep_own_until_asked();
                super::resetting();
                assert!(live(), "the hooks take a live pick");
                assert!(!answers() && !external_active(), "the title's own upscaler runs");
                super::render_frame_begins(1);
                assert_eq!(*request, 0, "nothing asks for a frame reset");

                ask_upscaler(Some(DLSS_RR));
                super::keep_own_until_asked();
                assert_eq!(ASKED_UPSCALER.load(Relaxed), DLSS_RR);
                super::render_frame_begins(2);
                assert_eq!(*request, 1, "the pick asks for the title's frame reset");
                assert!(!answers(), "and waits for it");
                super::resetting();
                assert!(answers() && external_active());
                assert_eq!(super::upscaler(), DLSS_RR);

                ask_upscaler(Some(OWN));
                super::resetting();
                assert!(!answers());
            },
        );
    }

    #[test]
    fn upscaler_off_by_text_or_number_starts_on_the_title_s_own() {
        assert!(wanted_for(None));
        for off in ["off", " OFF ", "0", " 0 "] {
            assert!(!wanted_for(Some(off)), "{off:?}");
        }
        for on in ["dlss", "fsr", "dittosr", "1", "2", "3", ""] {
            assert!(wanted_for(Some(on)), "{on:?}");
        }
    }
}

/// Keeps the title's own upscaler for a run started with `LARP_UPSCALER=off`
/// until the settings ask for another.
pub fn keep_own_until_asked() {
    if !wanted() {
        let _ = ASKED_UPSCALER.compare_exchange(DEFAULT, OWN, Relaxed, Relaxed);
    }
}

/// The upscalers: the title's own (TAA2), DLSS, FSR, DittoSR, Intel XeSS, DLSS Ray Reconstruction.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
pub const XESS: u32 = 4;
pub const DLSS_RR: u32 = 5;
/// Asked for: the default ([`ask_upscaler`]).
pub(crate) const DEFAULT: u32 = u32::MAX;
pub(crate) const RR_PRESET_LAUNCH: u32 = u32::MAX;

/// What is asked for: the upscaler, render scale (`f32` bits), independent RR render scale
/// (`0` = follow `ASKED_SCALE`), and RR preset (`RR_PRESET_LAUNCH` = launch env).
pub(crate) static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
pub(crate) static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);
pub(crate) static ASKED_RR_SCALE: AtomicU32 = AtomicU32::new(0);
pub(crate) static ASKED_RR_PRESET: AtomicU32 = AtomicU32::new(RR_PRESET_LAUNCH);
pub(crate) static TAKEN_RR_PRESET: AtomicU32 = AtomicU32::new(RR_PRESET_LAUNCH);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
pub(crate) static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
pub(crate) const NOT_TAKEN: u64 = u64::MAX;
pub(crate) const UPSCALER_SHIFT: u32 = 32;

/// Effective render scale for sampler bias while the lighting cap is active.
pub(crate) const SCALE_NOT_TAKEN: u32 = u32::MAX;
pub(crate) static EFFECTIVE_SCALE: AtomicU32 = AtomicU32::new(SCALE_NOT_TAKEN);

/// One-shot boot frame-reset sync when the title's initial mode or context dimensions
/// were established before the configured upscaler/scale (e.g. DLAA 1.0x or Off) took effect.
pub(crate) static BOOT_RESET_PENDING: AtomicBool = AtomicBool::new(false);
pub(crate) static BOOT_MISMATCH_SYNCED: AtomicU64 = AtomicU64::new(NOT_TAKEN);

pub(crate) fn note_boot_mismatch(asked: u64) {
    if BOOT_MISMATCH_SYNCED.swap(asked, Relaxed) != asked {
        BOOT_RESET_PENDING.store(true, Relaxed);
    }
}

pub(crate) fn expected_render_for_asked(asked: u64, output: [u32; 2]) -> Option<[u32; 2]> {
    if upscaler_of(asked) == OWN || output[0] == 0 || output[1] == 0 {
        return None;
    }
    let scale = f64::from(f32::from_bits(asked as u32));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let (w, h) = size_for_mode(
        upscaler_of(asked),
        output[0] as i32,
        output[1] as i32,
        lit_scale(output[0] as i32, output[1] as i32, scale),
    );
    Some([w as u32, h as u32])
}

/// Why DLSS, FSR, DittoSR, XeSS, and DLSS-RR, by their number less one, cannot answer in this run.
pub(crate) static MISSING: [OnceLock<String>; 5] = [const { OnceLock::new() }; 5];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
pub(crate) static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
pub(crate) static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Monotonic generation counters for forced upscaler temporal-history resets ([`request_reset`]).
/// When `LARP_HOT_SWAP_FILE` is unset, `RESET_REQ_GEN` stays 0 (single relaxed load on dispatch, zero RMW).
pub(crate) static RESET_REQ_GEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static RESET_DONE_GEN: AtomicU64 = AtomicU64::new(0);

/// Why neither DLSS nor FSR answers in this run, where neither can.
pub(crate) static NOT_USED: OnceLock<String> = OnceLock::new();

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
pub(crate) const GRID: i32 = 16;

/// The most tiles of [`GRID`] pixels a side of the render size has. The
/// title's tiled lighting lists a tile as `y << 8 | x`, with nothing of `x`
/// masked (`shaders/replace/b8f3f7979d6bbc50.compute.hlsl`, its stores at
/// 0x1060): tile 256 of a row is listed as tile 0 of another, so past pixel
/// 4096 no tile is lit.
pub(crate) const MAX_TILES: i32 = 256;

/// Whether `upscaler` can answer in this run.
pub(crate) fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => crate::slfg::super_resolution_ready(),
        DLSS_RR => crate::slfg::ray_reconstruction_ready(),
        FSR => crate::fsr::ready(crate::ffx::Library::Amd),
        DITTO => crate::fsr::ready(crate::ffx::Library::Ditto),
        XESS => crate::xess::ready(),
        _ => true,
    }
}

pub(crate) fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        DLSS_RR => "DLSS Ray Reconstruction",
        FSR => "FSR",
        DITTO => "DittoSR",
        XESS => "XeSS",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
pub(crate) fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

pub(crate) fn resolve_upscaler(asked: u32, ready: impl Fn(u32) -> bool) -> u32 {
    match asked {
        OWN => OWN,
        DEFAULT => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        DLSS_RR if !ready(DLSS_RR) => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
    }
}

fn frame_generation_asked() -> bool {
    if crate::xefg::presents() {
        crate::xefg::requested_generated() > 0
    } else {
        crate::dlssfg::asked_count() > 0
    }
}

pub(crate) fn own_yields_to_frame_generation() -> bool {
    ASKED_UPSCALER.load(Relaxed) == OWN && frame_generation_asked()
}

pub(crate) fn resolve_choice(
    asked: u32,
    frame_generation: bool,
    ready: impl Fn(u32) -> bool,
    scale_bits: impl Fn(u32) -> u32,
) -> (u32, u32) {
    if asked == OWN && frame_generation {
        let native_aa = resolve_upscaler(DEFAULT, ready);
        let scale = if native_aa == OWN { scale_bits(OWN) } else { 1.0_f32.to_bits() };
        return (native_aa, scale);
    }
    let resolved = resolve_upscaler(asked, ready);
    (resolved, scale_bits(resolved))
}

fn asked_choice() -> (u32, u32) {
    let asked = ASKED_UPSCALER.load(Relaxed);
    let (resolved, scale) = resolve_choice(asked, asked == OWN && frame_generation_asked(), ready, asked_scale_bits);
    if !matches!(asked, DEFAULT | OWN) && resolved != asked && resolved != OWN {
        static SAID_FALLBACK: AtomicU32 = AtomicU32::new(u32::MAX);
        let key = (asked << 8) | resolved;
        if SAID_FALLBACK.swap(key, Relaxed) != key {
            let why = if asked == DLSS_RR { crate::slfg::ray_reconstruction_refused() } else { String::new() };
            tracing::warn!(
                requested = name(asked),
                fallback = name(resolved),
                why,
                "upscaler: requested backend is not ready; falling back to keep upscaling and frame generation inputs active"
            );
        }
    }
    (resolved, scale)
}

pub(crate) fn asked_upscaler() -> u32 {
    asked_choice().0
}

/// The upscaler this run uses for what is asked now, after falling back from one that cannot answer.
pub fn effective_upscaler() -> u32 {
    asked_upscaler()
}

/// The selected backend before runtime availability is taken into account.
pub fn requested_upscaler() -> u32 {
    ASKED_UPSCALER.load(Relaxed)
}

/// The active upscaler for the HUD and diagnostics. A pending frame reset
/// leaves the active label in place until the new backend takes effect.
pub fn active_upscaler_label() -> &'static str {
    let active = upscaler();
    upscaler_label(active, requested_upscaler(), effective_upscaler())
}

fn upscaler_label(active: u32, requested: u32, resolved: u32) -> &'static str {
    let fallback = !matches!(requested, DEFAULT | OWN) && active == resolved && active != requested;
    match (active, fallback) {
        (DLSS, false) => "DLSS",
        (DLSS, true) => "DLSS (fallback)",
        (DLSS_RR, false) => "DLSS RR",
        (DLSS_RR, true) => "DLSS RR (fallback)",
        (FSR, false) => "FSR",
        (FSR, true) => "FSR (fallback)",
        (DITTO, false) => "DittoSR",
        (DITTO, true) => "DittoSR (fallback)",
        (XESS, false) => "XeSS",
        (XESS, true) => "XeSS (fallback)",
        (_, false) => "Native",
        (_, true) => "Native (fallback)",
    }
}

pub(crate) fn asked_scale_bits(upscaler: u32) -> u32 {
    if upscaler == DLSS_RR {
        let rr = ASKED_RR_SCALE.load(Relaxed);
        if rr != 0 {
            return rr;
        }
    }
    ASKED_SCALE.load(Relaxed)
}

pub(crate) fn asked_for() -> u64 {
    let (upscaler, scale) = asked_choice();
    u64::from(scale) | u64::from(upscaler) << UPSCALER_SHIFT
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO | XESS | DLSS_RR)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// Independent render scale when DLSS Ray Reconstruction is active (`None` follows `upscaler_mode`).
pub fn ask_rr_scale(scale: Option<f64>) {
    let bits = scale.map_or(0, |s| (s as f32).to_bits());
    ASKED_RR_SCALE.store(bits, Relaxed);
}

/// DLSS Ray Reconstruction preset (`None` = launch env, `Some(0)` = auto, `4` = D, `5` = E, `6` = F).
pub fn ask_rr_preset(preset: Option<u32>) {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    stage_preset(&ASKED_RR_PRESET, &TAKEN_RR_PRESET, preset.unwrap_or(RR_PRESET_LAUNCH), told);
}

pub(crate) fn dispatch_rr_preset(told: bool) -> u32 {
    let asked = ASKED_RR_PRESET.load(Relaxed);
    if !told {
        return asked;
    }
    let taken = TAKEN_RR_PRESET.load(Relaxed);
    if asked == taken || title_reset_pending() {
        return taken;
    }
    TAKEN_RR_PRESET.store(asked, Relaxed);
    asked
}

static PT_RESET_PENDING: AtomicBool = AtomicBool::new(false);

pub fn request_pt_reset() {
    PT_RESET_PENDING.store(true, Ordering::Release);
}

pub(crate) fn title_reset_pending() -> bool {
    let taken = TAKEN.load(Relaxed);
    taken != NOT_TAKEN
        && (taken != asked_for()
            || BOOT_RESET_PENDING.load(Relaxed)
            || PT_RESET_PENDING.load(Ordering::Acquire))
}

pub(crate) fn stage_preset(asked: &AtomicU32, taken: &AtomicU32, preset: u32, defer: bool) {
    asked.store(preset, Relaxed);
    if !defer {
        taken.store(preset, Relaxed);
    }
}

pub(crate) fn take_preset(asked: &AtomicU32, taken: &AtomicU32) -> bool {
    let preset = asked.load(Relaxed);
    taken.swap(preset, Ordering::Release) != preset
}

pub(crate) fn live_preset(asked: &AtomicU32, taken: &AtomicU32, told: bool) -> u32 {
    if told { taken.load(Relaxed) } else { asked.load(Relaxed) }
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    let bits = (scale as f32).to_bits();
    ASKED_SCALE.store(bits, Relaxed);
}

/// The effective render scale, including the lighting cap.
#[cfg(test)]
pub(crate) fn render_scale() -> f32 {
    f32::from_bits(match EFFECTIVE_SCALE.load(Relaxed) {
        SCALE_NOT_TAKEN => asked_choice().1,
        bits => bits,
    })
}

/// Side-effect-free render dimensions corresponding to `(output_w, output_h)` at the current scale.
pub(crate) fn current_render_dims(output_w: u32, output_h: u32) -> (u32, u32) {
    if output_w == 0 || output_h == 0 {
        return (0, 0);
    }
    if !on() {
        return (output_w, output_h);
    }
    let scale = f64::from(current_render_scale());
    if !scale.is_finite() || scale <= 0.0 || scale >= 1.0 {
        return (output_w, output_h);
    }
    let (rw, rh) = size_for_mode(upscaler(), output_w as i32, output_h as i32, scale);
    (rw.max(1) as u32, rh.max(1) as u32)
}

/// Public readback of the effective render scale (for hot-swap ACK & telemetry).
///
/// Returns the lighting-capped effective scale when active, otherwise the scale actually
/// taken at the title's last frame reset (`TAKEN`), falling back to the asked scale
/// before the title's first take.
pub fn current_render_scale() -> f32 {
    let eff = EFFECTIVE_SCALE.load(Relaxed);
    if eff != SCALE_NOT_TAKEN {
        return f32::from_bits(eff);
    }
    let taken = TAKEN.load(Ordering::Acquire);
    if taken != NOT_TAKEN {
        return f32::from_bits(taken as u32);
    }
    f32::from_bits(asked_choice().1)
}

#[cfg(test)]
pub(crate) fn asked_scale_for_upscaler(upscaler: u32) -> f32 {
    f32::from_bits(asked_scale_bits(upscaler))
}

#[cfg(test)]
pub(crate) fn set_taken_for_test(upscaler: Option<u32>, scale: Option<f32>) {
    match (upscaler, scale) {
        (Some(u), Some(s)) => {
            TAKEN.store(u64::from(s.to_bits()) | (u64::from(u) << UPSCALER_SHIFT), Ordering::Release);
        }
        _ => {
            TAKEN.store(NOT_TAKEN, Ordering::Release);
        }
    }
}

/// Requests a forced temporal-history reset on the next successful upscaler evaluation
/// (DLSS / DLSS-RR / XeSS / FSR). Returns the requested reset generation.
pub fn request_reset() -> u64 {
    RESET_REQ_GEN.fetch_add(1, Ordering::AcqRel) + 1
}

/// Current requested reset generation (`0` when no hot-swap reset has been requested).
pub(crate) fn reset_req_gen() -> u64 {
    RESET_REQ_GEN.load(Ordering::Acquire)
}

/// Highest requested reset generation confirmed executed by a successful upscaler evaluation.
pub(crate) fn reset_done_gen() -> u64 {
    RESET_DONE_GEN.load(Ordering::Acquire)
}

/// Total upscaler evaluations executed with `Reset=1` so far.
pub fn reset_count() -> u64 {
    RESETS.load(Relaxed)
}

pub(crate) fn note_reset_done(req_gen: u64) {
    if req_gen != 0 {
        RESET_DONE_GEN.fetch_max(req_gen, Ordering::Release);
    }
}

pub(crate) fn evaluated_count() -> u64 {
    EVALUATED.load(Relaxed)
}

pub(crate) fn has_pending_reset() -> bool {
    let taken = TAKEN.load(Ordering::Acquire);
    taken != NOT_TAKEN && taken != asked_for()
}

/// Public readback of the active upscaler mode ([`OWN`], [`DLSS`], [`FSR`], [`DITTO`], [`XESS`], [`DLSS_RR`]).
pub fn upscaler_mode() -> u32 {
    upscaler()
}

/// Canonical snake_case upscaler mode name used by hot-swap ACK & diagnostics.
pub fn upscaler_mode_name(upscaler: u32) -> &'static str {
    match upscaler {
        OWN => "native",
        DLSS => "dlss_sr",
        FSR => "fsr",
        DITTO => "ditto",
        XESS => "xess",
        DLSS_RR => "dlss_rr",
        _ => "unknown",
    }
}

/// Effective DLSS Ray Reconstruction preset name (`"default"`, `"d"`, `"e"`, `"f"`),
/// accounting for live overrides, startup env, and driver version gating.
pub fn effective_rr_preset() -> &'static str {
    let raw = match ASKED_RR_PRESET.load(Relaxed) {
        RR_PRESET_LAUNCH => NGX.get().map(|n| n.rr_preset).unwrap_or_else(launch_rr_preset),
        asked => asked,
    };
    rr_preset_name_for_host(raw)
}

pub(crate) fn rr_preset_name_for_host(raw: u32) -> &'static str {
    let drv = crate::host::host_if_initialized().and_then(|h| h.nvidia_driver_version());
    let (effective, _) = rr_render_preset_for_driver(raw, drv);
    match effective {
        RR_PRESET_D => "d",
        RR_PRESET_E => "e",
        RR_PRESET_F => "f",
        _ => "default",
    }
}

/// Whether DLSS Ray Reconstruction is requested for this run or actively watching the G-buffer.
pub fn rr_requested() -> bool {
    ASKED_UPSCALER.load(Relaxed) == DLSS_RR || crate::gbuffer::watching()
}

pub(crate) fn selected_for_sampler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        DEFAULT => upscaler_of(TAKEN.load(Relaxed)),
        OWN => asked_upscaler(),
        asked => asked,
    }
}

/// Whether this host can run DLSS Ray Reconstruction either now or after a live SR->RR toggle.
/// Used by `poolheap` so full-res RGBA8 RT targets stay unpooled (`pooled == false`) even when
/// booted in SR and switched to RR mid-session without restart.
pub(crate) fn rr_capable() -> bool {
    rr_requested() || crate::slfg::ray_reconstruction_ready()
}

/// Whether DLSS Ray Reconstruction is actively denoising this run (G-buffer watched and not broken).
pub fn rr_active() -> bool {
    crate::gbuffer::watching() && !RR_BROKEN.load(Relaxed)
}

/// Whether Ray Reconstruction is denoising the frames right now: [`rr_active`], and not held in a
/// sustained Super Resolution fallback, so the title's own reflection denoisers can stand in.
pub fn rr_denoising() -> bool {
    rr_active() && RR_DENOISING.load(Relaxed)
}

pub(crate) const RR_STOCK_AFTER_FALLBACKS: u32 = 4;
pub(crate) const RR_RAW_AFTER_RECONSTRUCTIONS: u32 = 16;

pub(crate) static RR_DENOISING: AtomicBool = AtomicBool::new(true);
pub(crate) static RR_FALLBACK_TOTAL: AtomicU32 = AtomicU32::new(0);
pub(crate) static RR_DENOISE_RUNS: Mutex<RrDenoiseRuns> = Mutex::new(RrDenoiseRuns::new());

/// Cumulative count of Ray Reconstruction evaluations that fell back to Super Resolution.
pub(crate) fn rr_fallback_total() -> u32 {
    RR_FALLBACK_TOTAL.load(Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RrDenoiseRuns {
    pub(crate) denoising: bool,
    pub(crate) fallbacks: u32,
    pub(crate) reconstructions: u32,
}

impl RrDenoiseRuns {
    pub(crate) const fn new() -> Self {
        Self { denoising: true, fallbacks: 0, reconstructions: 0 }
    }

    pub(crate) fn evaluated(&mut self, reconstructed: bool) -> bool {
        if reconstructed {
            self.fallbacks = 0;
            self.reconstructions = self.reconstructions.saturating_add(1);
            if !self.denoising && self.reconstructions >= RR_RAW_AFTER_RECONSTRUCTIONS {
                self.denoising = true;
            }
        } else {
            self.reconstructions = 0;
            self.fallbacks = self.fallbacks.saturating_add(1);
            if self.denoising && self.fallbacks > RR_STOCK_AFTER_FALLBACKS {
                self.denoising = false;
            }
        }
        self.denoising
    }
}

pub(crate) fn note_rr_evaluated(reconstructed: bool) {
    if !reconstructed {
        RR_FALLBACK_TOTAL.fetch_add(1, Relaxed);
    }
    let mut runs = RR_DENOISE_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let was = runs.denoising;
    let now = runs.evaluated(reconstructed);
    RR_DENOISING.store(now, Relaxed);
    if was != now {
        if now {
            tracing::info!(frames = runs.reconstructions, "DLSS Ray Reconstruction: denoising again; title reflection denoisers bypassed");
        } else {
            tracing::info!(frames = runs.fallbacks, "DLSS Ray Reconstruction: sustained Super Resolution fallback; title reflection denoisers restored");
        }
    }
}

pub(crate) fn reset_rr_denoising() {
    *RR_DENOISE_RUNS.lock().unwrap_or_else(|e| e.into_inner()) = RrDenoiseRuns::new();
    RR_DENOISING.store(true, Relaxed);
}

/// Whether an external upscaler (DLSS, DLSS-RR, FSR, DittoSR, XeSS) is active instead of the title's own.
pub fn external_active() -> bool {
    NOT_USED.get().is_none() && upscaler_of(asked_for()) != OWN
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | DITTO | XESS | DLSS_RR) && !ready(asked) {
        let why = MISSING[asked as usize - 1]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| larp_core::i18n::text("status.not_readied"));
        said.push(larp_core::i18n::format("status.upscaler_missing", &[&name(asked), &why]));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            let key = if live() { "status.waits_frame_reset" } else { "status.taken_next_start" };
            said.push(larp_core::i18n::text(key).to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push(larp_core::i18n::text("status.dlss_answers").to_owned()),
            DLSS_RR => {
                if let Some(why) = *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()) {
                    said.push(format!("DLSS Ray Reconstruction fell back to DLSS ({why})."));
                } else {
                    said.push("DLSS Ray Reconstruction answers.".to_owned());
                }
            }
            DITTO => said.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
                Some(v) => larp_core::i18n::format("status.ditto_version_answers", &[&v]),
                None => larp_core::i18n::text("status.ditto_answers").to_owned(),
            }),
            FSR => said.push(match crate::fsr::version(crate::ffx::Library::Amd) {
                Some(v) => larp_core::i18n::format("status.fsr_version_answers", &[&v]),
                None => larp_core::i18n::text("status.fsr_answers").to_owned(),
            }),
            XESS => said.push(crate::xess::version().map_or("XeSS answers.".to_owned(), |v| format!("XeSS {v} answers."))),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
pub(crate) fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins(token: u64) {
    crate::slfg::render_frame_begins(token);
    crate::rr_sun::frame_posted(token);
    crate::rrdecode::frontdoor::follow_rr_pt_targets();
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    let boot_pending = BOOT_RESET_PENDING.load(Relaxed);
    let pt_pending = PT_RESET_PENDING.load(Ordering::Acquire);
    if request != 0 && ((taken != NOT_TAKEN && taken != asked_for()) || boot_pending || pt_pending) {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    })
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

pub(crate) fn teardown_rr_globals() {
    crate::gbuffer::watch(false);
    clear_rr_camera();
    crate::rrdecode::clear();
    mask_combine::clear();
    *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    reset_rr_denoising();
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::slotfree::frame_reset();
    crate::rt::staging_replaced_by_frame_reset();
    clear_rr_camera();
    BOOT_RESET_PENDING.store(false, Relaxed);
    let asked = asked_for();
    let next_upscaler = upscaler_of(asked);
    if next_upscaler == DLSS_RR {
        RR_BROKEN.store(false, Relaxed);
        reset_rr_denoising();
        crate::gbuffer::watch(true);
        crate::rrdecode::prepare();
        set_live_contexts_rr(true);
    } else {
        set_live_contexts_rr(false);
        teardown_rr_globals();
    }
    let sr_changed = take_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET);
    let rr_changed = take_preset(&ASKED_RR_PRESET, &TAKEN_RR_PRESET);
    let prev_taken = TAKEN.load(Relaxed);
    if (prev_taken != asked || sr_changed || rr_changed) && crate::hot_swap::enabled() {
        RESET_REQ_GEN.fetch_add(1, Ordering::AcqRel);
    }
    let pt_pending = PT_RESET_PENDING.swap(false, Ordering::AcqRel);
    crate::pt::on_frame_reset(next_upscaler == DLSS_RR);
    if pt_pending {
        RESET_REQ_GEN.fetch_add(1, Ordering::AcqRel);
    }
    let was = TAKEN.swap(asked, Ordering::Release);
    if was != asked {
        tracing::info!(
            upscaler = name(next_upscaler),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
/// Does not prematurely latch [`TAKEN`] during early pre-world mode queries.
pub fn answers() -> bool {
    NOT_USED.get().is_none() && upscaler() != OWN
}

/// The render size on the path DLSS or FSR answers for an output of `width` x
/// `height`: the scale taken of it ([`scaled_size`]).
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let choice = taken();
    let asked = f64::from(f32::from_bits(choice as u32));
    let scale = lit_scale(width, height, asked);
    let size = size_for_mode(upscaler_of(choice), width, height, scale);
    let next_effective = if scale < asked { (scale as f32).to_bits() } else { SCALE_NOT_TAKEN };
    EFFECTIVE_SCALE.store(next_effective, Relaxed);
    if scale < asked {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                asked,
                scale,
                output = format_args!("{width}x{height}"),
                render = format_args!("{}x{}", size.0, size.1),
                "upscaler: the render size is held to 4096 pixels a side, the most the title's tiled lighting reaches \
                 (said once)"
            );
        }
    }
    size
}

/// `scale`, or the largest one that keeps both sides of the render size
/// within [`MAX_TILES`]: one scale for the two, so the picture keeps its
/// shape.
pub(crate) fn lit_scale(width: i32, height: i32, scale: f64) -> f64 {
    let longest = f64::from(width.max(height).max(1));
    scale.min(f64::from(MAX_TILES * GRID) / longest)
}

/// Ultra Performance has a fixed DLSS input extent. Snapping it to the tile
/// grid turns 640x360 into 640x368 at 1080p and NGX rejects the dispatch.
fn size_for_mode(mode: u32, width: i32, height: i32, scale: f64) -> (i32, i32) {
    if matches!(mode, DLSS | DLSS_RR) && scale as f32 == 1.0 / 3.0 {
        let third = |side: i32| ((side + 1) / 3).max(1);
        return (third(width), third(height));
    }
    scaled_size(width, height, scale)
}

/// Each side `scale` of the output's, to the nearest line of the title's
/// grid ([`GRID`]) that is not past the output's. Native 1.0x DLAA preserves
/// exact output dimensions (e.g. `1920x1080` instead of truncating to `1920x1072`, Vodka `b419376`).
pub(crate) fn scaled_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    let unit = if scale == 1.0 { 1 } else { GRID };
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(unit) + 0.5).floor() as i32;
        lines.min(output / unit).max(1) * unit
    };
    (side(width), side(height))
}
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_Default`: split defaults (K for DLAA..Balanced, M for Performance, L for UltraPerformance).
#[doc(hidden)]
pub const PRESET_DEFAULT: u32 = 0;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_F`: the only preset that reads `DLSS.Input.Bias.Current.Color.Mask`.
#[doc(hidden)]
pub const PRESET_F: u32 = 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: default for DLAA, UltraQuality, Quality, and Balanced.
#[doc(hidden)]
pub const PRESET_K: u32 = 11;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_L`: default for UltraPerformance.
#[doc(hidden)]
pub const PRESET_L: u32 = 12;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: default for Performance.
#[doc(hidden)]
pub const PRESET_M: u32 = 13;

/// The primary model folder (`LARP_DLSS_PATH`), or `dlss\` beside `larp.exe` if present,
/// falling back to `streamline\` beside `larp.exe` when DLLs are deduplicated.
pub(crate) fn model_folder() -> Option<String> {
    model_folders().into_iter().next()
}

/// Ordered NGX model search directories: `LARP_DLSS_PATH` / `<exe>\dlss` first (so user
/// overrides win), followed by `<exe>\streamline` (so releases can deduplicate `nvngx_dlss.dll`
/// and `nvngx_dlssg.dll` without duplicating 66 MB across folders).
pub(crate) fn model_folders() -> Vec<String> {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(std::path::Path::to_path_buf));
    model_folders_from(folder_of(std::env::var("LARP_DLSS_PATH").ok()), exe_dir.as_deref())
}

pub(crate) fn model_folders_from(env_dir: Option<String>, exe_dir: Option<&std::path::Path>) -> Vec<String> {
    let mut dirs = Vec::new();
    let mut push_unique = |path: String| {
        if !dirs.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&path)) {
            dirs.push(path);
        }
    };
    if let Some(dir) = env_dir {
        if !std::path::Path::new(&dir).is_dir() {
            tracing::warn!(path = %dir, "NGX: LARP_DLSS_PATH does not name an existing directory");
        }
        push_unique(dir);
    } else if let Some(base) = exe_dir {
        let dlss = base.join("dlss");
        if dlss.is_dir() {
            push_unique(dlss.display().to_string());
        }
    }
    if let Some(base) = exe_dir {
        let sl = base.join("streamline");
        if sl.is_dir() {
            push_unique(sl.display().to_string());
        }
    }
    dirs
}

/// The folder a variable of the value `value` names: none where it is not
/// set, empty or blank.
pub(crate) fn folder_of(value: Option<String>) -> Option<String> {
    value.filter(|folder| !folder.trim().is_empty())
}

#[cfg(test)]
#[test]
pub(crate) fn a_variable_that_is_unset_empty_or_blank_names_no_folder() {
    for value in [None, Some(""), Some("  "), Some("\t")] {
        assert_eq!(folder_of(value.map(str::to_owned)), None, "{value:?}");
    }
    let named = Some(r"C:\Larp\bin\dlss".to_owned());
    assert_eq!(folder_of(named.clone()), named);
}

/// Parses `LARP_DLSS_PRESET` (`default`|`auto`|`0`|empty -> 0 split K/M/L default, letter `A..=O` or numeric).
#[doc(hidden)]
pub fn parse_sr_preset(raw: Option<&str>) -> u32 {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return PRESET_DEFAULT;
    };
    if v.eq_ignore_ascii_case("default") || v.eq_ignore_ascii_case("auto") {
        return PRESET_DEFAULT;
    }
    match v.parse::<u32>() {
        Ok(n) => n,
        Err(_) => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => u32::from(c - b'A') + 1,
            _ => PRESET_DEFAULT,
        },
    }
}

/// The preset asked (`LARP_DLSS_PRESET`: a letter or number), else `0` (K through Balanced, M for Performance, L for UltraPerformance).
pub(crate) fn preset() -> u32 {
    parse_sr_preset(std::env::var("LARP_DLSS_PRESET").ok().as_deref())
}

/// Maps `LARP_DLSS_PRESET` to the 6 NGX Super Resolution render preset hints.
/// When unset/default (`0`), uses Preset K (`11`) for DLAA/UltraQuality/Quality/Balanced
/// (avoiding Preset M over-sharpening/greasy skin at DLAA, #46), Preset M (`13`)
/// for Performance, and Preset L (`12`) for UltraPerformance.
#[doc(hidden)]
pub fn sr_preset_hints(preset: u32) -> [(&'static std::ffi::CStr, u32); 6] {
    let (hi, perf, ultra_perf) = if preset == PRESET_DEFAULT {
        (PRESET_K, PRESET_M, PRESET_L)
    } else {
        (preset, preset, preset)
    };
    [
        (c"DLSS.Hint.Render.Preset.DLAA", hi),
        (c"DLSS.Hint.Render.Preset.UltraQuality", hi),
        (c"DLSS.Hint.Render.Preset.Quality", hi),
        (c"DLSS.Hint.Render.Preset.Balanced", hi),
        (c"DLSS.Hint.Render.Preset.Performance", perf),
        (c"DLSS.Hint.Render.Preset.UltraPerformance", ultra_perf),
    ]
}

/// The SR preset NGX runs for `preset` at a `perf_quality` value, per [`sr_preset_hints`].
#[doc(hidden)]
pub fn effective_sr_preset(preset: u32, quality: i32) -> u32 {
    let hint = match quality {
        5 => 0,
        4 => 1,
        2 => 2,
        1 => 3,
        0 => 4,
        _ => 5,
    };
    sr_preset_hints(preset)[hint].1
}

/// Parses `LARP_DLSS_RR_PRESET` (`default`|`auto`|`0` -> 0, `d`|`4` -> 4, `e`|`5` -> 5, `f`|`6` -> 6).
#[doc(hidden)]
pub fn parse_rr_preset(name: &str) -> Option<u32> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "auto" | "0" => 0,
        "d" | "4" => 4,
        "e" | "5" => 5,
        "f" | "6" => 6,
        _ => return None,
    })
}

pub(crate) static ASKED_SR_PRESET: AtomicU32 = AtomicU32::new(u32::MAX);
pub(crate) static TAKEN_SR_PRESET: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn stage_sr_preset(name: &str) {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    stage_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET, parse_sr_preset(Some(name)), told);
}

pub fn set_sr_preset(name: &str) {
    stage_sr_preset(name);
    BOOT_RESET_PENDING.store(true, Relaxed);
}

pub(crate) fn dispatch_preset(rr: bool) -> u32 {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    if rr {
        dispatch_rr_preset(told)
    } else {
        live_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET, told)
    }
}

#[doc(hidden)]
pub const RR_PRESET_DEFAULT: u32 = 0;
#[doc(hidden)]
pub const RR_PRESET_D: u32 = 4;
#[doc(hidden)]
pub const RR_PRESET_E: u32 = 5;
#[doc(hidden)]
pub const RR_PRESET_F: u32 = 6;
/// Minimum NVIDIA driver version (`580.00` = `58000`) required for RR2 `Preset_F` (`nvngx_dlssd.dll` 310.9.16).
#[doc(hidden)]
pub const RR_PRESET_F_MIN_DRIVER: u32 = 580_00;

pub(crate) fn rr_render_preset(preset: u32) -> u32 {
    if preset == 0 { RR_PRESET_DEFAULT } else { preset }
}

/// Driver-gates RR2 `Preset_F` (`6`): requires NVIDIA driver `>= 580.00` (`58000`).
#[doc(hidden)]
pub fn rr_render_preset_for_driver(preset: u32, driver_version: Option<u32>) -> (u32, bool) {
    let wanted = rr_render_preset(preset);
    match wanted {
        RR_PRESET_DEFAULT => (RR_PRESET_E, false),
        RR_PRESET_F if driver_version.is_some_and(|v| v > 0 && v < RR_PRESET_F_MIN_DRIVER) => {
            (RR_PRESET_E, true)
        }
        _ => (wanted, false),
    }
}

/// Maps `LARP_DLSS_RR_PRESET` (`0` = `NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default`,
/// or explicit `4`=D / `5`=E / `6`=F) to the 6 NGX Ray Reconstruction render preset hints.
#[doc(hidden)]
pub fn rr_preset_hints(preset: u32) -> [(&'static std::ffi::CStr, u32); 6] {
    let hint = rr_render_preset(preset);
    [
        (c"RayReconstruction.Hint.Render.Preset.DLAA", hint),
        (c"RayReconstruction.Hint.Render.Preset.UltraQuality", hint),
        (c"RayReconstruction.Hint.Render.Preset.Quality", hint),
        (c"RayReconstruction.Hint.Render.Preset.Balanced", hint),
        (c"RayReconstruction.Hint.Render.Preset.Performance", hint),
        (c"RayReconstruction.Hint.Render.Preset.UltraPerformance", hint),
    ]
}

pub(crate) fn preset_name(preset: u32) -> String {
    match preset {
        0 => "default".to_owned(),
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let ngx = prepare_ngx();
    if !crate::slfg::super_resolution_ready() {
        return Err(crate::slfg::upscaling_refused());
    }
    let reconstruction = if crate::slfg::ray_reconstruction_ready() { "with" } else { "without" };
    Ok(match ngx {
        Ok(line) => format!("Streamline, {reconstruction} Ray Reconstruction; {line}"),
        Err(why) => format!("Streamline, {reconstruction} Ray Reconstruction; NGX's own features are off ({why})"),
    })
}

pub(crate) fn parse_negate_jitter(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "negate")
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    const TAA2_MODE: u32 = 6;
    const FIDELITYFX_MODE: u32 = 7;
    if answered != FIDELITYFX_MODE {
        EFFECTIVE_SCALE.store(SCALE_NOT_TAKEN, Relaxed);
    }
    if RESET_REQUEST.load(Relaxed) != 0 {
        let wants_ext = answers();
        if (wants_ext && picked == TAA2_MODE && answered != FIDELITYFX_MODE)
            || (!wants_ext && answered == FIDELITYFX_MODE)
        {
            note_boot_mismatch(asked_for());
        }
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
pub(crate) static EVALUATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static FAILED: AtomicU64 = AtomicU64::new(0);
pub(crate) static RESETS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
pub(crate) static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
pub(crate) static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// The jitter passed since the last report: x and y, least and most.
#[cfg(feature = "diagnostics")]
pub(crate) static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
pub(crate) static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

pub(crate) static LIVE_CONTEXTS: Mutex<Vec<(usize, [u32; 2], [u32; 2], bool)>> = Mutex::new(Vec::new());
pub(crate) static LIVE_MAX_RENDER_DIMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LIVE_MAX_OUTPUT_DIMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_DISPATCH_RENDER_DIMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_DISPATCH_OUTPUT_DIMS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pack_dims(dims: [u32; 2]) -> u64 {
    (u64::from(dims[0]) << 32) | u64::from(dims[1])
}

pub(crate) fn unpack_dims(packed: u64) -> [u32; 2] {
    [(packed >> 32) as u32, packed as u32]
}

pub(crate) fn sync_live_max_sizes(contexts: &[(usize, [u32; 2], [u32; 2], bool)]) {
    let mut mr = [0u32; 2];
    let mut mo = [0u32; 2];
    for &(_, r, o, _) in contexts {
        mr[0] = mr[0].max(r[0]);
        mr[1] = mr[1].max(r[1]);
        mo[0] = mo[0].max(o[0]);
        mo[1] = mo[1].max(o[1]);
    }
    LIVE_MAX_RENDER_DIMS.store(pack_dims(mr), std::sync::atomic::Ordering::Release);
    LIVE_MAX_OUTPUT_DIMS.store(pack_dims(mo), std::sync::atomic::Ordering::Release);
    if contexts.is_empty() {
        LAST_DISPATCH_OUTPUT_DIMS.store(0, std::sync::atomic::Ordering::Release);
        LAST_DISPATCH_RENDER_DIMS.store(0, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn record_dispatched_sizes(render: [u32; 2], upscale: [u32; 2]) {
    if render[0] == 0 || render[1] == 0 || upscale[0] == 0 || upscale[1] == 0 {
        return;
    }
    LAST_DISPATCH_OUTPUT_DIMS.store(pack_dims(upscale), std::sync::atomic::Ordering::Release);
    LAST_DISPATCH_RENDER_DIMS.store(pack_dims(render), std::sync::atomic::Ordering::Release);
}

pub(crate) static LIVE_RR_CONTEXTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub(crate) fn rr_context_registered(live_rr: &mut Vec<usize>, ptr: usize, rr: bool) -> bool {
    live_rr.retain(|&p| p != ptr);
    if rr {
        live_rr.push(ptr);
    }
    !live_rr.is_empty()
}

pub(crate) fn last_rr_context_unregistered(live_rr: &mut Vec<usize>, ptr: usize) -> bool {
    let before = live_rr.len();
    live_rr.retain(|&p| p != ptr);
    live_rr.len() != before && live_rr.is_empty()
}

pub(crate) fn set_live_contexts_rr(rr: bool) {
    let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    live_rr.clear();
    for entry in guard.iter_mut() {
        entry.3 = rr;
        if rr {
            live_rr.push(entry.0);
        }
    }
}

pub(crate) fn register_live_context(ptr: usize, render: [u32; 2], output: [u32; 2], rr: bool) {
    let (had_rr, watching) = {
        let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let had_rr = !live_rr.is_empty();
        guard.retain(|&(p, _, _, _)| p != ptr);
        guard.push((ptr, render, output, rr));
        let watching = rr_context_registered(&mut live_rr, ptr, rr);
        sync_live_max_sizes(&guard);
        (had_rr, watching)
    };
    crate::gbuffer::watch(watching);
    if had_rr && !watching {
        teardown_rr_globals();
    }
}

pub(crate) fn unregister_live_context(ptr: usize) {
    let (any_rr, rr_ended, empty) = {
        let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|&(p, _, _, _)| p != ptr);
        sync_live_max_sizes(&guard);
        let rr_ended = last_rr_context_unregistered(&mut live_rr, ptr);
        (!live_rr.is_empty(), rr_ended, guard.is_empty())
    };
    if !any_rr || rr_ended || empty {
        teardown_rr_globals();
    }
    if empty {
        crate::nr::clear();
    }
}

/// Returns the actively dispatched `(render, upscale)` dimensions (clamped up
/// to live context maxima) only when a live upscaler context has dispatched.
pub(crate) fn live_sizes() -> Option<([u32; 2], [u32; 2])> {
    let lr = LIVE_MAX_RENDER_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let lo = LIVE_MAX_OUTPUT_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let dr = LAST_DISPATCH_RENDER_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let do_ = LAST_DISPATCH_OUTPUT_DIMS.load(std::sync::atomic::Ordering::Acquire);
    if lr == 0 || lo == 0 || dr == 0 || do_ == 0 {
        return None;
    }
    let l_render = unpack_dims(lr);
    let d_render = unpack_dims(dr);
    let output = unpack_dims(do_);
    let render = [l_render[0].max(d_render[0]), l_render[1].max(d_render[1])];
    (render[0] > 0 && render[1] > 0 && output[0] > 0 && output[1] > 0).then_some((render, output))
}

#[doc(hidden)]
pub fn jitter_phase_count(render: u32, display: u32, dlss_active: bool) -> i32 {
    jitter_phase_count_for(render, display, dlss_active, false)
}

/// DLSS takes `ceil(8 * area ratio)` phases with a floor of 16 (32 while Ray
/// Reconstruction runs, DLSS-RR guide 3.6); `LARP_DLSS_JITTER_32=0|1` pins the
/// 32-phase floor off or on. Other upscalers keep the truncated count.
#[doc(hidden)]
pub fn jitter_phase_count_for(render: u32, display: u32, dlss_active: bool, rr: bool) -> i32 {
    jitter_phase_count_with(render, display, dlss_active, jitter_32_override().unwrap_or(rr))
}

pub(crate) const SR_MIN_PHASES: i32 = 16;
pub(crate) const RR_MIN_PHASES: i32 = 32;

pub(crate) fn jitter_phase_count_with(render: u32, display: u32, dlss: bool, floor_32: bool) -> i32 {
    let ratio = display as f32 / render.max(1) as f32;
    let area = 8.0f32 * ratio * ratio;
    if !dlss {
        return (area as i32).max(8);
    }
    (area.ceil() as i32).max(if floor_32 { RR_MIN_PHASES } else { SR_MIN_PHASES })
}

pub(crate) fn jitter_32_override() -> Option<bool> {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    *ASKED.get_or_init(|| parse_jitter_32(std::env::var("LARP_DLSS_JITTER_32").ok().as_deref()))
}

pub(crate) fn parse_jitter_32(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Some(true),
        "0" | "off" | "false" => Some(false),
        _ => None,
    }
}

pub(crate) fn jitter_seq_r2() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let r2 = parse_jitter_seq_r2(std::env::var("LARP_DLSS_JITTER_SEQ").ok().as_deref());
        tracing::info!(sequence = if r2 { "r2" } else { "halton" }, "DLSS jitter sequence (LARP_DLSS_JITTER_SEQ)");
        r2
    })
}

pub(crate) fn parse_jitter_seq_r2(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("r2"))
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
pub(crate) fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `NVSDK_NGX_PerfQuality_Value_MaxQuality`: highest upscaling quality mode (non-1:1).
pub(crate) const DLSS_PERF_QUALITY_MAX_QUALITY: i32 = 2;
/// `NVSDK_NGX_PerfQuality_Value_DLAA`: strictly 1:1 native anti-aliasing (`render == output`).
pub(crate) const DLSS_PERF_QUALITY_DLAA: i32 = 5;

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`GRID`]) lies a little to either side of its mode's
/// ratio.
pub(crate) fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => DLSS_PERF_QUALITY_DLAA,         // DLAA
        r if r >= 0.65 => DLSS_PERF_QUALITY_MAX_QUALITY,  // MaxQuality (0.667)
        r if r >= 0.57 => 1,                              // Balanced (0.58)
        r if r >= 0.49 => 0,                              // MaxPerf (0.5)
        _ => 3,                                           // UltraPerformance (0.333)
    }
}

/// Resolves the NGX `PerfQualityValue` for `(render, output)`.
///
/// `DLAA` (`5`) is strictly 1:1 in NGX (`InWidth == OutWidth && InHeight == OutHeight`):
/// choosing `DLAA` when either axis is smaller than `output` (e.g. `1920x1072 -> 1920x1080`,
/// `3840x2144 -> 3840x2160`, or a DRS subrect under a Native context) leaves an unwritten
/// black band along the bottom/right edge. Only exact 1:1 dispatches select `DLAA`; any
/// smaller subrect uses both axes (`min(rx, ry)`) and caps at `MaxQuality` (`2`) so NGX
/// scales the full render subrect across `OutWidth x OutHeight`.
pub(crate) fn sr_quality(render: [u32; 2], output: [u32; 2]) -> i32 {
    if output[0] > 0 && output[1] > 0 && render == output {
        return DLSS_PERF_QUALITY_DLAA;
    }
    let rx = render[0] as f32 / output[0].max(1) as f32;
    let ry = render[1] as f32 / output[1].max(1) as f32;
    let q = perf_quality(rx.min(ry));
    if q == DLSS_PERF_QUALITY_DLAA { DLSS_PERF_QUALITY_MAX_QUALITY } else { q }
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    resolved_input(list, resource, crate::resource::alias_of(resource))
}

pub(crate) fn resolved_input<'a>(
    list: &crate::host::HostList,
    resource: This,
    source: Option<This>,
) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    let aliased = source.is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

/// What the card's time in the feature's making and evaluation goes under
/// (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: DLSS upscaling";

/// When the title's reactive/transparency masks reach `DLSS.Input.Bias.Current.Color.Mask`
/// (DLSS Programming Guide §3.15: Preset F only, not for the latest models).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactiveMode {
    Off,
    PresetF,
    Force,
}

impl ReactiveMode {
    /// Whether the bias mask is bound on an SR (`rr == false`) or RR evaluation whose SR preset is `sr_preset`.
    #[doc(hidden)]
    pub fn binds(self, rr: bool, sr_preset: u32) -> bool {
        match self {
            Self::Off => false,
            Self::PresetF => !rr && sr_preset == PRESET_F,
            Self::Force => true,
        }
    }
}

/// `LARP_DLSS_REACTIVE`: unset/empty/`0`/`off`/`false` -> [`ReactiveMode::Off`], `1`/`on`/`true`/`yes`
/// -> [`ReactiveMode::PresetF`], `force`/`all` -> [`ReactiveMode::Force`] on any preset for A/B tests.
#[doc(hidden)]
pub fn parse_reactive_env(value: Option<&str>) -> ReactiveMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => ReactiveMode::PresetF,
        Some("force" | "all") => ReactiveMode::Force,
        _ => ReactiveMode::Off,
    }
}

/// DLSS Ray Reconstruction current-color bias / responsivity mask mode (`LARP_DLSS_RR_MASK`).
/// Decoupled from SR's `LARP_DLSS_REACTIVE` (which remains default `Off` per DLSS SR §3.15).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RrMaskMode {
    /// Default: continuous `[0, 1]` `R8_UNORM` mask (`max(title_mask, firefly)`) -> `DLSS.Input.Bias.Current.Color.Mask`.
    Bias,
    /// Continuous `[-1, 1]` `R16_FLOAT` mask -> `DLSSD.ResponsivityMask` (NVIDIA `nvsdk_ngx_helpers_dlssd_d3d.h`).
    Responsivity,
    /// Disabled (`NULL` for both RR mask parameters).
    Off,
}

#[doc(hidden)]
pub fn parse_rr_mask_env(value: Option<&str>) -> RrMaskMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "none") => RrMaskMode::Off,
        Some("responsivity" | "resp" | "r16f") => RrMaskMode::Responsivity,
        _ => RrMaskMode::Bias,
    }
}

pub(crate) static RR_MASK_MODE: AtomicU8 = AtomicU8::new(0);
pub(crate) static RR_MASK_INIT: Once = Once::new();

pub(crate) fn rr_mask_to_u8(mode: RrMaskMode) -> u8 {
    match mode {
        RrMaskMode::Bias => 0,
        RrMaskMode::Responsivity => 1,
        RrMaskMode::Off => 2,
    }
}

pub(crate) fn rr_mask_from_u8(raw: u8) -> RrMaskMode {
    match raw {
        1 => RrMaskMode::Responsivity,
        2 => RrMaskMode::Off,
        _ => RrMaskMode::Bias,
    }
}

pub(crate) fn ensure_rr_mask_init() {
    RR_MASK_INIT.call_once(|| {
        let raw = std::env::var("LARP_DLSS_RR_MASK").ok();
        let mode = parse_rr_mask_env(raw.as_deref());
        tracing::info!(?mode, "DLSS Ray Reconstruction: bias/responsivity mask mode (LARP_DLSS_RR_MASK)");
        RR_MASK_MODE.store(rr_mask_to_u8(mode), Relaxed);
    });
}

/// Returns the live DLSS Ray Reconstruction mask mode (`LARP_DLSS_RR_MASK`, default `Bias`).
pub fn rr_mask_mode() -> RrMaskMode {
    ensure_rr_mask_init();
    rr_mask_from_u8(RR_MASK_MODE.load(Relaxed))
}

/// Live-updates the DLSS Ray Reconstruction mask mode.
pub fn set_rr_mask_mode(mode: RrMaskMode) {
    ensure_rr_mask_init();
    RR_MASK_MODE.store(rr_mask_to_u8(mode), Relaxed);
}

/// Canonical string representation of [`RrMaskMode`].
pub fn rr_mask_mode_name(mode: RrMaskMode) -> &'static str {
    match mode {
        RrMaskMode::Bias => "bias",
        RrMaskMode::Responsivity => "responsivity",
        RrMaskMode::Off => "off",
    }
}

/// Parses `LARP_DLSS_RR_EXPOSURE` (default on, explicit zero or off disables).
#[doc(hidden)]
pub fn parse_rr_exposure_env(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        None | Some("" | "1" | "on" | "true" | "yes" | "title")
    )
}

static RR_EXPOSURE: AtomicBool = AtomicBool::new(false);
static RR_EXPOSURE_INIT: Once = Once::new();

fn ensure_rr_exposure_init() {
    RR_EXPOSURE_INIT.call_once(|| {
        let on = parse_rr_exposure_env(std::env::var("LARP_DLSS_RR_EXPOSURE").ok().as_deref());
        if on {
            tracing::info!("DLSS Ray Reconstruction: the title's exposure texture is asked for (LARP_DLSS_RR_EXPOSURE)");
        }
        RR_EXPOSURE.store(on, Relaxed);
    });
}

/// Whether Ray Reconstruction is handed the title's exposure texture (`LARP_DLSS_RR_EXPOSURE`, default on).
pub fn rr_exposure() -> bool {
    ensure_rr_exposure_init();
    RR_EXPOSURE.load(Relaxed)
}

/// Live-updates whether Ray Reconstruction is handed the title's exposure texture.
pub fn set_rr_exposure(on: bool) {
    ensure_rr_exposure_init();
    RR_EXPOSURE.store(on, Relaxed);
}

/// `LARP_RR_SANITIZE_COLOR` (default `1` / ON): sanitizes `InColor` (`!isfinite(c) || c < 0 -> 0`, `min(c, 65000.0)`)
/// before DLSS-RR evaluation so NaN/Inf/negative HDR values cannot poison denoiser history.
#[doc(hidden)]
pub fn parse_rr_sanitize_color_env(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn rr_sanitize_color() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_rr_sanitize_color_env(std::env::var("LARP_RR_SANITIZE_COLOR").ok().as_deref());
        if !on {
            tracing::info!("DLSS Ray Reconstruction: InColor NaN/Inf sanitization disabled (LARP_RR_SANITIZE_COLOR=0)");
        }
        on
    })
}

/// Routes the RR mask pointer to `(DLSS.Input.Bias.Current.Color.Mask, DLSSD.ResponsivityMask)`
/// according to `mode` (mutually exclusive: `Bias` uses `R8_UNORM`, `Responsivity` uses `R16_FLOAT`).
#[doc(hidden)]
pub fn rr_mask_binding(mode: RrMaskMode, mask_ptr: *mut c_void) -> (*mut c_void, *mut c_void) {
    match mode {
        RrMaskMode::Bias => (mask_ptr, std::ptr::null_mut()),
        RrMaskMode::Responsivity => (std::ptr::null_mut(), mask_ptr),
        RrMaskMode::Off => (std::ptr::null_mut(), std::ptr::null_mut()),
    }
}

#[doc(hidden)]
pub const REACTIVE_MASK_OFFSET: usize = 0xD8;
pub(crate) const MASK_OFFSET: usize = REACTIVE_MASK_OFFSET;
pub(crate) const MASK_STATE: usize = MASK_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(MASK_STATE == 0x100);

#[doc(hidden)]
pub const TRANSPARENCY_AND_COMPOSITION_OFFSET: usize = 0x108;
pub(crate) const TRANSPARENCY_MASK_STATE: usize =
    TRANSPARENCY_AND_COMPOSITION_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(TRANSPARENCY_MASK_STATE == 0x130);

pub(crate) const RR_NO_CAMERA: &str = "no matching camera record (camera hook)";

pub(crate) static RR_FELL_BACK: Mutex<Option<&'static str>> = Mutex::new(None);
pub(crate) static RR_BROKEN: AtomicBool = AtomicBool::new(false);
pub(crate) static RECONSTRUCTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn rr_fell_back(why: Option<&'static str>) {
    let was = std::mem::replace(&mut *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()), why);
    if was.is_some() != why.is_some() {
        match why {
            Some(why) => tracing::info!("DLSS Ray Reconstruction: Super Resolution fallback ({why})"),
            None => tracing::info!("DLSS Ray Reconstruction: active"),
        }
    }
}

pub(crate) fn rr_broke_message(why: &'static str) -> String {
    format!("DLSS Ray Reconstruction failed ({why}); falling back to DLSS Super Resolution")
}

pub(crate) fn rr_broke(why: &'static str) {
    if !RR_BROKEN.swap(true, Relaxed) {
        tracing::warn!("{}", rr_broke_message(why));
    }
}

pub(crate) type RrCameraMatrices = [[[f32; 4]; 4]; 2];

#[derive(Default)]
pub(crate) struct RrCameraCarry(pub(crate) Option<([[u32; 2]; 2], crate::dlssfg::View)>);

impl RrCameraCarry {
    pub(crate) fn resolve(
        &mut self,
        sizes: [[u32; 2]; 2],
        fresh: Option<crate::dlssfg::View>,
    ) -> Option<(crate::dlssfg::View, bool)> {
        if let Some(view) = fresh {
            self.0 = Some((sizes, view));
            return Some((view, false));
        }
        // Taking the slot limits carry to one miss, even if the size changed.
        self.0.take().filter(|&(previous, _)| previous == sizes).map(|(_, view)| (view, true))
    }
}

pub(crate) static LAST_VALID_RR_CAMERA: Mutex<RrCameraCarry> = Mutex::new(RrCameraCarry(None));

/// Clears the cached last-valid RR camera (called on camera-cut `reset`, teardown, and frame reset).
#[doc(hidden)]
pub fn clear_rr_camera() {
    crate::rrhit::clear_camera();
    LAST_VALID_RR_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).0 = None;
}

/// Official Streamline `dlss_dEntry.cpp:385-410,942` & `ProgrammingGuideDLSS_RR.md` §5.0 exposure contract:
/// returns `(set_dlss_auto_exposure_flag, bind_exposure_texture)`.
/// For DLSS-RR (`rr == true`), never sets `DLSS_AUTO_EXPOSURE`; binds `ExposureTexture` when provided
/// and passes `NULL` when absent so RR2 internal auto-exposure operates without conflicting flags.
#[doc(hidden)]
pub fn resolve_exposure_contract(
    rr: bool,
    ctx_auto_exposure: bool,
    exposure_given: bool,
    sr_auto_exposure: bool,
) -> (bool, bool) {
    if rr {
        (false, exposure_given)
    } else {
        let auto_exp = ctx_auto_exposure || !exposure_given || sr_auto_exposure;
        let bind_tex = exposure_given && !sr_auto_exposure;
        (auto_exp, bind_tex)
    }
}

/// `LARP_RR_CAMERA_RH=1`: opt-in right-handed (`-Z` forward) view/clip matrix sanity check for 5090 A/B.
#[doc(hidden)]
pub fn parse_rr_camera_rh(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes" | "rh")
    )
}

pub(crate) fn rr_camera_rh() -> bool {
    static RH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RH.get_or_init(|| {
        let on = parse_rr_camera_rh(std::env::var("LARP_RR_CAMERA_RH").ok().as_deref());
        if on {
            tracing::info!("DLSS Ray Reconstruction: using right-handed camera convention (LARP_RR_CAMERA_RH=1)");
        }
        on
    })
}

/// Converts a left-handed row-vector `[WorldToView, ViewToClip]` pair into an algebraically
/// equivalent right-handed pair (`WTV_rh * VTC_rh == WTV_lh * VTC_lh`) by multiplying by `diag(1, 1, -1, 1)`.
#[doc(hidden)]
pub fn apply_rr_camera_rh([mut to_view, mut to_clip]: [[[f32; 4]; 4]; 2]) -> [[[f32; 4]; 4]; 2] {
    for row in &mut to_view {
        row[2] = -row[2];
    }
    for col in &mut to_clip[2] {
        *col = -*col;
    }
    [to_view, to_clip]
}

#[doc(hidden)]
pub fn rr_camera_matrices(
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Result<[[[f32; 4]; 4]; 2], &'static str> {
    rr_camera_view([render, render], planes, fov, depth_inverted, None).map(|(view, _)| matrices_of(&view))
}

pub(crate) fn matrices_of(view: &crate::dlssfg::View) -> RrCameraMatrices {
    [crate::dlssfg::single(&view.from_world), crate::dlssfg::single(&view.to_clip)]
}

// The resolve offset has already been decoded to a world eye. Rebuild
// translation in f64 and remove projection jitter for Streamline and the guides.
pub(crate) fn resolve_view(
    cam: crate::rrhit::GpuCamera,
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    inverted: bool,
) -> Option<crate::dlssfg::View> {
    let [sx, sy] = cam.scale.map(f64::from);
    let aspect = if sx > 0.0 && sy > 0.0 { sy / sx } else { f64::from(render[0]) / f64::from(render[1]) };
    let near = f64::from(planes[0].min(planes[1]));
    let far = f64::from(planes[0].max(planes[1]));
    let (to_clip, from_clip, far) = crate::dlssfg::perspective_lh(near, far, f64::from(fov), aspect, inverted)?;
    let eye = cam.eye.map(f64::from);
    let mut from_world = cam.world_to_view_lh.map(|row| row.map(f64::from));
    let mut to_world = crate::dlssfg::FG_IDENTITY.map(|row| row.map(f64::from));
    for c in 0..3 {
        to_world[3][c] = eye[c];
        for r in 0..3 {
            to_world[c][r] = from_world[r][c];
        }
        from_world[3][c] = -(0..3).map(|r| eye[r] * from_world[r][c]).sum::<f64>();
    }
    Some(crate::dlssfg::View { to_world, from_world, to_clip, from_clip, near: near as f32, far, fov, aspect: aspect as f32 })
}

pub(crate) fn rr_camera_view(
    sizes: [[u32; 2]; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    frame_jitter: Option<(u64, [f32; 2])>,
) -> Result<(crate::dlssfg::View, bool), &'static str> {
    let found = if planes.iter().any(|p| p.is_nan()) || sizes.iter().flatten().any(|&extent| extent == 0) {
        clear_rr_camera();
        None
    } else {
        let viewport = crate::dlssfg::title_view(planes, fov, depth_inverted);
        let fresh = frame_jitter.and_then(|(frame, jitter)| {
            let (cam, _) = crate::rrhit::take_camera_with_jitter(frame, Some((sizes[0], jitter)), || {
                viewport.map(|view| crate::dlssfg::single(&view.from_world))
            })?;
            resolve_view(cam, sizes[0], planes, fov, depth_inverted)
        }).or(viewport);
        LAST_VALID_RR_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).resolve(sizes, fresh)
    };
    let [record, carry, none] = &RR_CAMERAS;
    match found {
        Some((_, false)) => record,
        Some((_, true)) => carry,
        None => none,
    }
    .fetch_add(1, Relaxed);
    found.ok_or(RR_NO_CAMERA)
}

static RR_CAMERAS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn rr_camera_summary() -> String {
    let [record, carry, none] = RR_CAMERAS.each_ref().map(|count| count.load(Relaxed));
    format!("RR camera record={record} carry={carry} none={none}")
}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready(crate::ffx::Library::Amd) && !crate::fsr::ready(crate::ffx::Library::Ditto) {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s: Vec<u32> = SIZES.iter().map(|v| v.load(Relaxed)).collect();
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    let xess = crate::xess::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; {xess}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        FORCED.load(Relaxed),
    );
}

pub(crate) const RR_RECOVERY_FRAMES: u8 = 6;

#[derive(Default)]
pub(crate) struct RrRecovery {
    pub(crate) recovering: bool,
    pub(crate) good: u8,
    pub(crate) last_good: Option<u64>,
}

impl RrRecovery {
    pub(crate) fn fallback(&mut self) {
        *self = Self { recovering: true, ..Self::default() };
    }

    // Some(reset) permits an RR attempt. Count actual frames, even when the
    // title dispatches more than one evaluation per frame.
    pub(crate) fn eligible(&mut self, frame: u64, valid: bool) -> Option<bool> {
        if !valid {
            self.fallback();
            return None;
        }
        if !self.recovering {
            return Some(false);
        }
        if self.last_good != Some(frame) {
            self.good = if self.last_good == frame.checked_sub(1) {
                self.good.saturating_add(1)
            } else {
                1
            };
            self.last_good = Some(frame);
        }
        (self.good >= RR_RECOVERY_FRAMES).then_some(true)
    }

    pub(crate) fn evaluated(&mut self, reconstructed: bool) {
        if reconstructed {
            *self = Self::default();
        } else {
            self.fallback();
        }
    }
}

pub(crate) const PAUSE_US: u64 = 1_000_000;

pub(crate) static PAUSES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pause(last: &AtomicU64, now_us: u64) -> Option<u64> {
    let now_us = now_us.max(1);
    let before = last.swap(now_us, Relaxed);
    let gap = now_us.saturating_sub(before);
    (before != 0 && gap > PAUSE_US).then_some(gap)
}

pub(crate) fn sr_preset_for(quality: i32) -> u32 {
    static LAUNCH: OnceLock<u32> = OnceLock::new();
    let asked = match dispatch_preset(false) {
        u32::MAX => *LAUNCH.get_or_init(preset),
        asked => asked,
    };
    effective_sr_preset(asked, quality)
}

pub(crate) fn rr_preset_for(driver: Option<u32>) -> u32 {
    static LAUNCH: OnceLock<u32> = OnceLock::new();
    let asked = match dispatch_preset(true) {
        RR_PRESET_LAUNCH => *LAUNCH.get_or_init(launch_rr_preset),
        asked => asked,
    };
    rr_render_preset_for_driver(asked, driver).0
}

fn launch_rr_preset() -> u32 {
    std::env::var("LARP_DLSS_RR_PRESET")
        .or_else(|_| std::env::var("LARP_RR_PRESET"))
        .ok()
        .and_then(|v| parse_rr_preset(&v))
        .unwrap_or(0)
}

pub(crate) fn negates_jitter() -> bool {
    static NEGATED: OnceLock<bool> = OnceLock::new();
    *NEGATED.get_or_init(|| parse_negate_jitter(std::env::var("LARP_DLSS_JITTER").ok().as_deref()))
}

pub(crate) fn answering() -> u32 {
    match upscaler_of(taken()) {
        OWN => [DLSS, FSR, DITTO, XESS].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        chosen => chosen,
    }
}

pub fn render_hook_ready() -> bool {
    RENDER_THREAD.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_label_distinguishes_a_fallback_from_a_pending_selection() {
        use super::{DEFAULT, DLSS, DLSS_RR, FSR, upscaler_label};

        assert_eq!(upscaler_label(FSR, DLSS_RR, FSR), "FSR (fallback)");
        assert_eq!(upscaler_label(DLSS, DLSS_RR, DLSS), "DLSS (fallback)");
        assert_eq!(upscaler_label(FSR, DLSS_RR, DLSS_RR), "FSR");
        assert_eq!(upscaler_label(FSR, DEFAULT, FSR), "FSR");
        assert_eq!(upscaler_label(DLSS_RR, DLSS_RR, DLSS_RR), "DLSS RR");
    }

    #[test]
    fn a_dispatch_over_a_second_after_the_last_restarts_history_once() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(super::pause(&last, 0), None);
        assert_eq!(super::pause(&last, 16_000), None);
        assert_eq!(super::pause(&last, 1_016_000), None);
        assert_eq!(super::pause(&last, 2_016_001), Some(1_000_001));
        assert_eq!(super::pause(&last, 2_032_001), None);
        let other = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(super::pause(&other, 9_000_000), None);
        assert_eq!(super::pause(&other, 9_016_000), None);
        assert_eq!(super::pause(&last, 2_000_000), None);
    }

    #[test]
    fn dlss_jitter_phases_round_up_with_a_16_floor_and_32_under_rr() {
        let modes = [
            ("dlaa", 3840, 16, 32),
            ("ultra_quality", 2960, 16, 32),
            ("quality", 2560, 18, 32),
            ("balanced", 2224, 24, 32),
            ("performance", 1920, 32, 32),
            ("ultra_performance", 1280, 72, 72),
            ("supersampled", 7680, 16, 32),
        ];
        for (mode, render, sr, rr) in modes {
            assert_eq!(jitter_phase_count_with(render, 3840, true, false), sr, "{mode} SR");
            assert_eq!(jitter_phase_count_with(render, 3840, true, true), rr, "{mode} RR");
        }
        assert_eq!(jitter_phase_count_with(2227, 3840, true, false), 24);
        assert_eq!(jitter_phase_count_with(1281, 3840, true, false), 72);
    }

    #[test]
    fn other_upscalers_keep_the_truncated_area_ratio_with_an_8_floor() {
        for (render, phases) in [(7680, 8), (3840, 8), (2960, 13), (2560, 18), (2224, 23), (1920, 32), (1280, 72)] {
            assert_eq!(jitter_phase_count_with(render, 3840, false, false), phases, "render={render}");
            assert_eq!(jitter_phase_count_with(render, 3840, false, true), phases, "render={render}");
        }
    }

    #[test]
    fn jitter_32_env_pins_the_floor_on_or_off_and_is_otherwise_automatic() {
        for auto in [None, Some(""), Some("32"), Some("auto")] {
            assert_eq!(parse_jitter_32(auto), None, "{auto:?}");
        }
        for off in [Some("0"), Some(" off "), Some("FALSE")] {
            assert_eq!(parse_jitter_32(off), Some(false), "{off:?}");
        }
        for on in [Some("1"), Some(" ON "), Some("true")] {
            assert_eq!(parse_jitter_32(on), Some(true), "{on:?}");
        }
    }

    #[test]
    fn the_jitter_sequence_stays_halton_unless_r2_is_named() {
        for halton in [None, Some(""), Some("halton"), Some("1"), Some("r3")] {
            assert!(!parse_jitter_seq_r2(halton), "{halton:?}");
        }
        for r2 in [Some("r2"), Some(" R2 \r\n")] {
            assert!(parse_jitter_seq_r2(r2), "{r2:?}");
        }
    }

    #[test]
    fn negate_jitter_flag_trims_environment_whitespace() {
        assert!(parse_negate_jitter(Some("negate")));
        assert!(parse_negate_jitter(Some(" negate \r\n")));
        assert!(!parse_negate_jitter(None));
        assert!(!parse_negate_jitter(Some("")));
        assert!(!parse_negate_jitter(Some("on")));
        assert!(!parse_negate_jitter(Some("NEGATE")));
    }

    fn rendered(width: i32, height: i32, scale: f64) -> (i32, i32) {
        scaled_size(width, height, lit_scale(width, height, scale))
    }

    #[test]
    fn native_render_sizes_cap_the_long_side_at_4096() {
        // Issue #6093 (PR #6127): tile columns beyond 255 overlapped the row bits.
        for (width, height, expected) in [
            (5120, 1440, (4096, 1152)),
            (5120, 2160, (4096, 1728)),
            (5120, 2880, (4096, 2304)),
            (1440, 5120, (1152, 4096)),
            (2160, 5120, (1728, 4096)),
            (5120, 5120, (4096, 4096)),
            (4096, 1440, (4096, 1440)),
            (4097, 1440, (4096, 1440)),
        ] {
            assert_eq!(rendered(width, height, 1.0), expected, "{width}x{height}");
        }
        assert_eq!(rendered(7680, 2160, 2.0 / 3.0), (4096, 1152));
    }

    #[test]
    fn render_scale_reports_the_lighting_cap_to_samplers() {
        use super::{
            ASKED_SCALE, EFFECTIVE_SCALE, NOT_TAKEN, Relaxed, SCALE_NOT_TAKEN, TAKEN, ask_scale, mode_picked,
            render_scale, render_size,
        };

        const CHILD: &str = "LARP_TEST_RENDER_SCALE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        ASKED_SCALE.store(1.0_f32.to_bits(), Relaxed);
        assert_eq!(render_scale(), 1.0);
        for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(render_size(width, height), rendered(width, height, 1.0));
            assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        }
        assert_eq!((render_size(5120, 1440), render_scale()), ((4096, 1152), 0.8));
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), 0.8_f32.to_bits());
        assert_eq!((render_size(4096, 1440), render_scale()), ((4096, 1440), 1.0));
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);

        let quality = 0.77_f32;
        ask_scale(f64::from(quality));
        TAKEN.store(u64::from(quality.to_bits()), Relaxed);
        assert_eq!(render_size(3840, 2160), rendered(3840, 2160, f64::from(quality)));
        assert_eq!(render_scale(), quality);
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        ask_scale(1.0);
        assert_eq!(render_scale(), 1.0);
        TAKEN.store(NOT_TAKEN, Relaxed);

        assert_eq!((render_size(5120, 1440), render_scale()), ((4096, 1152), 0.8));
        mode_picked(7, 7);
        assert_eq!(render_scale(), 0.8);
        mode_picked(7, 6);
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        assert_eq!(render_scale(), 1.0);
    }

    #[test]
    fn the_last_lighting_tile_round_trips_through_the_packed_index() {
        for (width, height) in [(5120, 1440), (5120, 2160), (7680, 2160), (7680, 4320), (2160, 5120), (2160, 7680)] {
            for scale in [1.0, 0.95, 0.81, 0.8, 0.77, 0.58, 1.0 / 3.0] {
                let (w, h) = rendered(width, height, scale);
                assert_eq!((w % GRID, h % GRID), (0, 0));
                let tile = [(w - 1) / GRID, (h - 1) / GRID];
                assert!(tile.iter().all(|&t| t < MAX_TILES), "{width}x{height} at {scale}: {w}x{h}");
                let listed = tile[1] << 8 | tile[0];
                assert_eq!([listed & 0xff, listed >> 8], tile);
            }
        }
    }

    #[test]
    fn render_sizes_within_the_lighting_limit_keep_the_original_grid_rounding() {
        for (width, height, native) in [
            (1920, 1080, (1920, 1080)),
            (2560, 1440, (2560, 1440)),
            (3440, 1440, (3440, 1440)),
            (3840, 2160, (3840, 2160)),
        ] {
            assert_eq!(rendered(width, height, 1.0), native);
            for scale in [1.0, 0.77, 2.0 / 3.0, 0.58, 0.5, 1.0 / 3.0] {
                assert_eq!(rendered(width, height, scale), scaled_size(width, height, scale));
            }
        }
        assert_eq!(rendered(5120, 1440, f64::from(0.77f32)), (3936, 1104));
        assert_eq!(rendered(5120, 1440, f64::from(2.0f32 / 3.0)), (3408, 960));
        assert_eq!(rendered(5120, 1440, f64::from(0.58f32)), (2976, 832));
        assert_eq!(rendered(5120, 1440, 0.5), (2560, 720));
    }

    #[test]
    fn reactive_mask_defaults_off_binds_preset_f_only_and_force_binds_every_preset() {
        use super::{
            PRESET_DEFAULT, PRESET_F, PRESET_K, PRESET_L, PRESET_M, ReactiveMode, effective_sr_preset, parse_reactive_env,
        };
        for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
            assert_eq!(parse_reactive_env(off), ReactiveMode::Off, "{off:?}");
        }
        for on in ["1", "on", "true", "yes", " 1 ", "ON"] {
            assert_eq!(parse_reactive_env(Some(on)), ReactiveMode::PresetF, "{on:?}");
        }
        for force in ["force", "all", " FORCE "] {
            assert_eq!(parse_reactive_env(Some(force)), ReactiveMode::Force, "{force:?}");
        }
        for preset in [PRESET_K, PRESET_L, PRESET_M, PRESET_F] {
            assert!(!ReactiveMode::Off.binds(false, preset));
            assert!(!ReactiveMode::Off.binds(true, preset));
            assert!(ReactiveMode::Force.binds(false, preset));
            assert!(ReactiveMode::Force.binds(true, preset));
            assert!(!ReactiveMode::PresetF.binds(true, preset), "RR never takes the mask without force");
            assert_eq!(ReactiveMode::PresetF.binds(false, preset), preset == PRESET_F);
        }
        for quality in [5, 4, 2, 1, 0, 3] {
            assert_eq!(effective_sr_preset(PRESET_F, quality), PRESET_F);
            assert_ne!(effective_sr_preset(PRESET_DEFAULT, quality), PRESET_F);
        }
    }

    #[test]
    fn a_live_sr_preset_selects_the_new_hint_and_requests_a_renderer_reset() {
        use super::{ASKED_SR_PRESET, BOOT_RESET_PENDING, PRESET_DEFAULT, PRESET_K, PRESET_M, Relaxed, TAKEN_SR_PRESET, set_sr_preset};
        let before = ASKED_SR_PRESET.load(Relaxed);
        let taken_before = TAKEN_SR_PRESET.load(Relaxed);
        let pending = BOOT_RESET_PENDING.load(Relaxed);
        for (choice, preset) in [("k", PRESET_K), ("m", PRESET_M), ("", PRESET_DEFAULT)] {
            BOOT_RESET_PENDING.store(false, Relaxed);
            super::stage_sr_preset(choice);
            assert_eq!(ASKED_SR_PRESET.load(Relaxed), preset);
            assert!(!BOOT_RESET_PENDING.load(Relaxed));
            set_sr_preset(choice);
            assert_eq!(ASKED_SR_PRESET.load(Relaxed), preset);
            assert!(BOOT_RESET_PENDING.load(Relaxed));
        }
        ASKED_SR_PRESET.store(before, Relaxed);
        TAKEN_SR_PRESET.store(taken_before, Relaxed);
        BOOT_RESET_PENDING.store(pending, Relaxed);
    }

    #[test]
    fn a_preset_asked_once_the_title_is_told_waits_for_its_frame_reset_and_restarts_history() {
        use super::{
            DLSS, PRESET_K, PRESET_M, RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, ask_rr_preset, ask_scale, ask_upscaler,
            dispatch_preset, reset_req_gen, resetting, set_sr_preset,
        };

        const CHILD: &str = "LARP_TEST_PRESET_LATCH_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        crate::hot_swap::set_inbox_enabled(true);
        ask_upscaler(Some(DLSS));
        ask_scale(0.5);
        set_sr_preset("k");
        ask_rr_preset(Some(RR_PRESET_D));
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_K, RR_PRESET_D));
        resetting();
        let told = reset_req_gen();

        ask_rr_preset(Some(RR_PRESET_E));
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        set_sr_preset("m");
        ask_rr_preset(Some(RR_PRESET_F));
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_K, RR_PRESET_E));
        assert_eq!(reset_req_gen(), told);
        resetting();
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_M, RR_PRESET_F));
        assert_eq!(reset_req_gen(), told + 1);
        resetting();
        assert_eq!(reset_req_gen(), told + 1);
    }

    #[test]
    fn an_rr_preset_asked_before_a_scale_change_waits_for_the_frame_reset() {
        use super::{DLSS, RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, ask_rr_preset, ask_scale, ask_upscaler, dispatch_preset, reset_req_gen, resetting};

        const CHILD: &str = "LARP_TEST_RR_PRESET_ORDER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        crate::hot_swap::set_inbox_enabled(true);
        ask_upscaler(Some(DLSS));
        ask_scale(0.5);
        ask_rr_preset(Some(RR_PRESET_D));
        resetting();
        let told = reset_req_gen();

        ask_rr_preset(Some(RR_PRESET_E));
        ask_scale(0.75);
        assert_eq!(dispatch_preset(true), RR_PRESET_D, "the pre-reset frame keeps the active RR preset");
        resetting();
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        assert_eq!(reset_req_gen(), told + 1);

        ask_scale(0.5);
        ask_rr_preset(Some(RR_PRESET_F));
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        resetting();
        assert_eq!(dispatch_preset(true), RR_PRESET_F);
        assert_eq!(reset_req_gen(), told + 2);

        ask_rr_preset(Some(RR_PRESET_D));
        assert_eq!(dispatch_preset(true), RR_PRESET_D, "with no frame reset pending the RR preset applies live");
        resetting();
        assert_eq!(reset_req_gen(), told + 2, "a preset applied live asks no second reset");
    }

    #[test]
    fn a_live_preset_reaches_dispatch_only_at_the_frame_reset_once_the_title_is_told() {
        use super::{PRESET_K, PRESET_M, RR_PRESET_D, RR_PRESET_F, Relaxed, live_preset, parse_sr_preset, stage_preset, take_preset};
        use std::sync::atomic::AtomicU32;

        let (asked, taken) = (AtomicU32::new(PRESET_M), AtomicU32::new(PRESET_M));
        stage_preset(&asked, &taken, parse_sr_preset(Some("k")), true);
        assert_eq!(asked.load(Relaxed), PRESET_K);
        assert_eq!(live_preset(&asked, &taken, true), PRESET_M, "the in-flight pre-reset frame keeps the active preset");
        assert!(take_preset(&asked, &taken), "the frame reset takes the changed preset");
        assert_eq!(live_preset(&asked, &taken, true), PRESET_K);
        assert!(!take_preset(&asked, &taken), "a second reset with nothing asked changes nothing");

        let (asked, taken) = (AtomicU32::new(u32::MAX), AtomicU32::new(u32::MAX));
        stage_preset(&asked, &taken, PRESET_K, false);
        assert_eq!(live_preset(&asked, &taken, false), PRESET_K);
        assert_eq!(taken.load(Relaxed), PRESET_K, "before the title is told the preset is taken at once");

        let (asked, taken) = (AtomicU32::new(RR_PRESET_F), AtomicU32::new(RR_PRESET_F));
        stage_preset(&asked, &taken, RR_PRESET_D, false);
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_D, "an RR preset with no frame reset pending applies live");
        stage_preset(&asked, &taken, RR_PRESET_F, true);
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_D, "an RR preset asked while a reset is pending waits for it");
        assert!(take_preset(&asked, &taken));
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_F);
    }

    #[test]
    fn effective_sr_preset_resolves_the_split_default_per_quality_mode() {
        use super::{PRESET_DEFAULT, PRESET_K, PRESET_L, PRESET_M, effective_sr_preset, perf_quality};
        for (ratio, want) in [
            (1.0_f32, PRESET_K),
            (0.667, PRESET_K),
            (0.58, PRESET_K),
            (0.5, PRESET_M),
            (0.333, PRESET_L),
        ] {
            assert_eq!(effective_sr_preset(PRESET_DEFAULT, perf_quality(ratio)), want, "ratio={ratio}");
        }
        assert_eq!(effective_sr_preset(PRESET_L, perf_quality(1.0)), PRESET_L);
        assert_eq!(effective_sr_preset(PRESET_K, perf_quality(0.333)), PRESET_K);
    }

    #[test]
    fn a_super_resolution_context_that_replaces_ray_reconstruction_stops_the_guide_watch() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x2000, false), "the RR context is still alive");
        assert!(last_rr_context_unregistered(&mut live_rr, 0x1000));
        assert!(live_rr.is_empty());
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x2000), "a plain context ends no RR watch");
    }

    #[test]
    fn the_guide_watch_lasts_until_the_last_ray_reconstruction_context_goes() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x2000, true));
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x1000));
        assert_eq!(live_rr, [0x2000]);
        assert!(last_rr_context_unregistered(&mut live_rr, 0x2000));
    }

    #[test]
    fn a_plain_context_alone_never_starts_the_guide_watch() {
        let mut live_rr = Vec::new();
        assert!(!rr_context_registered(&mut live_rr, 0x1000, false));
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x1000));
    }

    #[test]
    fn a_context_address_reused_without_ray_reconstruction_drops_the_stale_entry() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(!rr_context_registered(&mut live_rr, 0x1000, false));
        assert!(live_rr.is_empty());
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert_eq!(live_rr, [0x1000]);
    }

    #[test]
    fn rr_preset_parsing_and_fallback_when_ngx_unavailable() {
        assert_eq!(parse_rr_preset("default"), Some(0));
        assert_eq!(parse_rr_preset("auto"), Some(0));
        assert_eq!(parse_rr_preset("D"), Some(4));
        assert_eq!(parse_rr_preset("e"), Some(5));
        assert_eq!(parse_rr_preset("F"), Some(6));
        assert_eq!(parse_rr_preset("invalid"), None);

        assert!(!ready(DLSS_RR));

        let broke = rr_broke_message("DLSSD evaluation failed");
        assert!(!broke.contains("bypass"));
        assert!(!broke.contains("  "));

        ask_upscaler(Some(DLSS_RR));
        assert_ne!(asked_upscaler(), DLSS_RR);
        assert!(!rr_denoising());
        ask_upscaler(None);

        for _ in 0..120 {
            rr_fell_back(Some(RR_NO_CAMERA));
        }
        assert!(!RR_BROKEN.load(Relaxed));
        rr_fell_back(None);
        assert_eq!(*RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()), None);
        assert!(!RR_BROKEN.load(Relaxed));
    }

    #[test]
    fn default_sr_preset_uses_k_through_balanced_m_for_performance_and_l_for_ultra_performance() {
        assert_eq!(parse_sr_preset(Some("m")), PRESET_M, "an explicit lowercase m keeps every mode on M");
        assert_eq!(parse_sr_preset(None), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("default")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("auto")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("0")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("k")), PRESET_K);
        assert_eq!(parse_sr_preset(Some("M")), PRESET_M);
        assert_eq!(parse_sr_preset(Some("13")), PRESET_M);

        let default_hints = sr_preset_hints(PRESET_DEFAULT);
        assert_eq!(default_hints[0].1, PRESET_K, "DLAA");
        assert_eq!(default_hints[1].1, PRESET_K, "UltraQuality");
        assert_eq!(default_hints[2].1, PRESET_K, "Quality");
        assert_eq!(default_hints[3].1, PRESET_K, "Balanced");
        assert_eq!(default_hints[4].1, PRESET_M, "Performance");
        assert_eq!(default_hints[5].1, 12, "UltraPerformance");

        let forced_m = sr_preset_hints(PRESET_M);
        assert!(forced_m.iter().all(|&(_, p)| p == PRESET_M));
    }

    #[test]
    fn rr_recovery_falls_back_immediately_and_resets_once_on_reentry() {
        let mut recovery = RrRecovery::default();
        assert_eq!(recovery.eligible(10, true), Some(false));
        assert_eq!(recovery.eligible(11, false), None);
        for frame in 12..17 {
            assert_eq!(recovery.eligible(frame, true), None);
            assert_eq!(recovery.eligible(frame, true), None, "duplicate evaluates do not count twice");
        }
        assert_eq!(recovery.eligible(17, true), Some(true));
        recovery.evaluated(true);
        assert_eq!(recovery.eligible(18, true), Some(false));
    }

    #[test]
    fn rr_recovery_holds_sr_on_alternating_frames_and_after_missing_frames() {
        let mut recovery = RrRecovery::default();
        recovery.evaluated(false);
        for frame in 100..130 {
            assert_eq!(recovery.eligible(frame, frame % 2 == 0), None);
        }
        for frame in 130..135 {
            assert_eq!(recovery.eligible(frame, true), None);
        }
        assert_eq!(recovery.eligible(136, true), None);
    }

    #[test]
    fn rr_preset_hints_default_to_zero_and_honor_explicit_override() {
        let default_hints = rr_preset_hints(0);
        assert_eq!(
            default_hints,
            [
                (c"RayReconstruction.Hint.Render.Preset.DLAA", 0),
                (c"RayReconstruction.Hint.Render.Preset.UltraQuality", 0),
                (c"RayReconstruction.Hint.Render.Preset.Quality", 0),
                (c"RayReconstruction.Hint.Render.Preset.Balanced", 0),
                (c"RayReconstruction.Hint.Render.Preset.Performance", 0),
                (c"RayReconstruction.Hint.Render.Preset.UltraPerformance", 0),
            ]
        );

        // Explicit LARP_DLSS_RR_PRESET overrides (d=4, e=5, f=6) apply uniformly to all 6 modes.
        for explicit in [4u32, 5, 6] {
            let hints = rr_preset_hints(explicit);
            assert!(hints.iter().all(|&(_, v)| v == explicit));
            assert_eq!(hints.len(), 6);
        }
    }

    #[test]
    fn rr_on_to_rr_off_teardown_clears_gbuffer_watching_even_with_coexisting_sr_context() {
        let _watch = crate::gbuffer::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rr_ptr = 0x7001_0000usize;
        let sr_ptr = 0x7002_0000usize;
        register_live_context(rr_ptr, [2560, 1440], [3840, 2160], true);
        assert!(crate::gbuffer::watching());
        // Title creates new SR context before destroying old RR context:
        register_live_context(sr_ptr, [2560, 1440], [3840, 2160], false);
        unregister_live_context(rr_ptr);
        assert!(
            !crate::gbuffer::watching(),
            "destroying the last RR context must disarm G-buffer watching even when an SR context remains live"
        );
        unregister_live_context(sr_ptr);
        assert!(!crate::gbuffer::watching());
    }

    #[test]
    fn rr_denoising_hands_back_to_stock_only_after_a_sustained_sr_fallback() {
        let mut runs = RrDenoiseRuns::new();
        for _ in 0..RR_STOCK_AFTER_FALLBACKS {
            assert!(runs.evaluated(false));
        }
        assert!(!runs.evaluated(false), "the fifth consecutive fallback restores the stock denoisers");
        for _ in 1..RR_RAW_AFTER_RECONSTRUCTIONS {
            assert!(!runs.evaluated(true));
        }
        assert!(runs.evaluated(true), "sixteen reconstructed frames bypass the stock denoisers again");

        let mut flicker = RrDenoiseRuns::new();
        for _ in 0..40 {
            for _ in 0..RR_STOCK_AFTER_FALLBACKS {
                assert!(flicker.evaluated(false));
            }
            assert!(flicker.evaluated(true), "a single RR frame resets the fallback run");
        }
    }

    #[test]
    fn the_reflection_gate_leaves_rr_active_during_a_fallback_and_comes_back_with_the_reconstruction() {
        let _watch = crate::gbuffer::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::gbuffer::watch(true);
        reset_rr_denoising();
        assert!(rr_active() && rr_denoising());
        for _ in 0..RR_STOCK_AFTER_FALLBACKS {
            note_rr_evaluated(false);
            assert!(rr_denoising());
        }
        note_rr_evaluated(false);
        assert!(rr_active() && !rr_denoising());
        for _ in 1..RR_RAW_AFTER_RECONSTRUCTIONS {
            note_rr_evaluated(true);
            assert!(rr_active() && !rr_denoising());
        }
        note_rr_evaluated(true);
        assert!(rr_denoising());
        crate::gbuffer::watch(false);
        assert!(!rr_denoising());
        reset_rr_denoising();
    }

    #[test]
    fn rr_mask_mode_defaults_to_bias_supports_responsivity_and_keeps_sr_default_off() {
        use super::{
            ReactiveMode, RrMaskMode, parse_reactive_env, parse_rr_mask_env, parse_rr_sanitize_color_env,
            rr_mask_binding,
        };
        // SR default stays Off (DLSS §3.15).
        assert_eq!(parse_reactive_env(None), ReactiveMode::Off);
        // RR mask defaults to Bias, supports Responsivity (R16_FLOAT) and Off.
        assert_eq!(parse_rr_mask_env(None), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("")), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("bias")), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("responsivity")), RrMaskMode::Responsivity);
        assert_eq!(parse_rr_mask_env(Some("R16F")), RrMaskMode::Responsivity);
        assert_eq!(parse_rr_mask_env(Some("off")), RrMaskMode::Off);
        assert_eq!(parse_rr_mask_env(Some("0")), RrMaskMode::Off);

        // RR InColor sanitization defaults ON, disables cleanly with 0/off/false.
        assert!(parse_rr_sanitize_color_env(None));
        assert!(parse_rr_sanitize_color_env(Some("1")));
        assert!(!parse_rr_sanitize_color_env(Some("0")));
        assert!(!parse_rr_sanitize_color_env(Some("off")));

        // Binding contract: Bias -> DLSS.Input.Bias.Current.Color.Mask only; Responsivity -> DLSSD.ResponsivityMask only.
        let dummy = 0x1234usize as *mut std::ffi::c_void;
        assert_eq!(rr_mask_binding(RrMaskMode::Bias, dummy), (dummy, std::ptr::null_mut()));
        assert_eq!(rr_mask_binding(RrMaskMode::Responsivity, dummy), (std::ptr::null_mut(), dummy));
        assert_eq!(rr_mask_binding(RrMaskMode::Off, dummy), (std::ptr::null_mut(), std::ptr::null_mut()));
        assert_eq!(
            super::mask_combine::RrMaskFormat::BiasR8Unorm.dxgi(),
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM
        );
        assert_eq!(
            super::mask_combine::RrMaskFormat::ResponsivityR16Float.dxgi(),
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_FLOAT
        );
    }

    #[test]
    fn rr_preset_f_driver_gate_downgrades_below_580_and_keeps_at_or_above_580() {
        use super::{RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, rr_render_preset_for_driver};
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(580_00)), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(621_47)), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(579_99)), (RR_PRESET_E, true));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(566_36)), (RR_PRESET_E, true));
        // Explicit D / E are untouched on older drivers; unknown driver (None / 0) stays safe.
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_D, Some(566_36)), (RR_PRESET_D, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_E, Some(566_36)), (RR_PRESET_E, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, None), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(0)), (RR_PRESET_F, false));
    }

    #[test]
    fn the_default_rr_preset_is_e_on_every_driver_and_an_asked_one_is_kept() {
        use super::{RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, parse_rr_preset, rr_render_preset_for_driver};
        for driver in [None, Some(0), Some(566_36), Some(579_99), Some(580_00), Some(621_47)] {
            for unset in ["", "default", "auto", "0"] {
                let asked = parse_rr_preset(unset).unwrap();
                assert_eq!(rr_render_preset_for_driver(asked, driver), (RR_PRESET_E, false), "{unset:?} on {driver:?}");
            }
        }
        for (name, preset) in [("d", RR_PRESET_D), ("e", RR_PRESET_E), ("f", RR_PRESET_F)] {
            let asked = parse_rr_preset(name).unwrap();
            assert_eq!(rr_render_preset_for_driver(asked, Some(621_47)), (preset, false), "{name}");
        }
    }

    #[test]
    fn rr_exposure_defaults_on_and_can_be_disabled() {
        use super::parse_rr_exposure_env;
        for on in ["1", "on", "TRUE", " yes ", "title"] {
            assert!(parse_rr_exposure_env(Some(on)), "{on}");
        }
        assert!(parse_rr_exposure_env(None));
        assert!(parse_rr_exposure_env(Some("")));
        for off in [Some("0"), Some("off"), Some("false"), Some("auto"), Some("2")] {
            assert!(!parse_rr_exposure_env(off), "{off:?}");
        }
    }

    #[test]
    fn rr_exposure_contract_aligns_with_streamline_dlss_d_entry() {
        use super::resolve_exposure_contract;
        // RR never sets DLSS_AUTO_EXPOSURE; binds ExposureTexture when present and NULL when absent.
        assert_eq!(resolve_exposure_contract(true, true, true, false), (false, true));
        assert_eq!(resolve_exposure_contract(true, true, false, false), (false, false));
        assert_eq!(resolve_exposure_contract(true, false, true, false), (false, true));
        assert_eq!(resolve_exposure_contract(true, false, false, false), (false, false));
        // SR preserves FFX_AUTO_EXPOSURE and Preset L auto-exposure behavior.
        assert_eq!(resolve_exposure_contract(false, true, true, false), (true, true));
        assert_eq!(resolve_exposure_contract(false, false, false, false), (true, false));
        assert_eq!(resolve_exposure_contract(false, false, true, true), (true, false));
        assert_eq!(resolve_exposure_contract(false, false, true, false), (false, true));
    }

    #[test]
    fn dlss_ultra_performance_keeps_the_fixed_input_extent_at_reset_and_boot() {
        use super::{DLSS, DLSS_RR, FSR, UPSCALER_SHIFT, expected_render_for_asked, size_for_mode};
        let scale = 1.0f32 / 3.0;
        for mode in [DLSS, DLSS_RR] {
            let asked = (u64::from(mode) << UPSCALER_SHIFT) | u64::from(scale.to_bits());
            assert_eq!(expected_render_for_asked(asked, [1920, 1080]), Some([640, 360]));
            assert_eq!(size_for_mode(mode, 1920, 1080, f64::from(scale)), (640, 360));
            assert_eq!(size_for_mode(mode, 3840, 2160, f64::from(scale)), (1280, 720));
            assert_eq!(size_for_mode(mode, 2560, 1440, f64::from(scale)), (853, 480));
            assert_eq!(size_for_mode(mode, 3440, 1440, f64::from(scale)), (1147, 480));
            assert_eq!(size_for_mode(mode, 5120, 1440, f64::from(scale)), (1707, 480));
            assert_eq!(size_for_mode(mode, 1920, 1080, 2.0 / 3.0), (1280, 720));
        }
        assert_eq!(size_for_mode(FSR, 1920, 1080, f64::from(scale)), (640, 368));
    }

    #[test]
    fn dlaa_1080p_preserves_exact_1920x1080_without_1072_truncation() {
        use super::{GRID, lit_scale, scaled_size};
        assert_eq!(scaled_size(1920, 1080, lit_scale(1920, 1080, 1.0)), (1920, 1080));
        // Scaled modes remain aligned to the 16-pixel reflection/lighting grid.
        for scale in [0.77, 2.0 / 3.0, 0.58, 0.5, 1.0 / 3.0] {
            let (w, h) = scaled_size(1920, 1080, lit_scale(1920, 1080, scale));
            assert_eq!((w % GRID, h % GRID), (0, 0), "scale={scale} -> ({w},{h})");
        }
        // Oversized >4096 displays still cap via lit_scale (< 1.0) on GRID.
        assert_eq!(scaled_size(5120, 2880, lit_scale(5120, 2880, 1.0)), (4096, 2304));
        // Non-16-aligned and ultrawide Native 1.0x modes preserve full height without bottom cropping.
        for (w, h) in [(2560, 1080), (1664, 936), (2560, 1440), (3440, 1440), (3840, 1600), (3840, 2160)] {
            assert_eq!(scaled_size(w, h, lit_scale(w, h, 1.0)), (w, h), "native {w}x{h}");
        }
        assert_eq!(scaled_size(5120, 1440, lit_scale(5120, 1440, 1.0)), (4096, 1152));
        assert_eq!(scaled_size(5120, 2160, lit_scale(5120, 2160, 1.0)), (4096, 1728));
    }

    #[test]
    fn resolve_upscaler_falls_back_from_unready_dlss_to_ready_fsr_keeping_fg_inputs_alive() {
        use super::{DEFAULT, DITTO, DLSS, DLSS_RR, FSR, OWN, XESS, resolve_upscaler};
        // Explicit Off always stays OWN even when FSR is ready.
        assert_eq!(resolve_upscaler(OWN, |u| u == FSR), OWN);
        // When DLSS fails NGX init (e.g. RTX 30-series external MFG Unlocker 0xBAD00004),
        // falling back to ready FSR/XeSS keeps ffxDispatch + MV/depth inputs alive for FG.
        assert_eq!(resolve_upscaler(DLSS, |u| u == FSR), FSR);
        assert_eq!(resolve_upscaler(DLSS_RR, |u| u == FSR), FSR);
        assert_eq!(resolve_upscaler(DLSS, |u| u == XESS), XESS);
        assert_eq!(resolve_upscaler(DLSS, |u| u == DITTO), DITTO);
        assert_eq!(resolve_upscaler(DEFAULT, |u| u == XESS), XESS);
        // Ready requested upscaler is always honored.
        assert_eq!(resolve_upscaler(DLSS, |u| matches!(u, DLSS | FSR)), DLSS);
        assert_eq!(resolve_upscaler(XESS, |u| matches!(u, DLSS | FSR | XESS)), XESS);
        // If no external upscaler is ready, fall back cleanly to OWN.
        assert_eq!(resolve_upscaler(DLSS, |_| false), OWN);
    }

    #[test]
    fn the_title_s_own_upscaler_yields_to_native_aa_only_while_frames_are_generated() {
        use super::{DITTO, DLSS, DLSS_RR, FSR, OWN, XESS, resolve_choice};
        const HALF: u32 = 0.5_f32.to_bits();
        const FSR_QUALITY: u32 = 0.67_f32.to_bits();
        const NATIVE: u32 = 1.0_f32.to_bits();
        assert_eq!(resolve_choice(OWN, false, |_| true, |_| HALF), (OWN, HALF));
        assert_eq!(resolve_choice(OWN, true, |_| true, |_| HALF), (DLSS, NATIVE));
        assert_eq!(resolve_choice(OWN, true, |u| u == FSR, |_| FSR_QUALITY), (FSR, NATIVE));
        assert_eq!(resolve_choice(OWN, true, |u| u == XESS, |_| HALF), (XESS, NATIVE));
        assert_eq!(resolve_choice(OWN, true, |u| u == DITTO, |_| HALF), (DITTO, NATIVE));
        assert_eq!(resolve_choice(OWN, true, |u| u == DLSS_RR, |_| HALF), (OWN, HALF));
        assert_eq!(resolve_choice(OWN, true, |_| false, |_| HALF), (OWN, HALF));
        for upscaler in [DLSS, DLSS_RR, FSR, DITTO, XESS] {
            assert_eq!(resolve_choice(upscaler, true, |_| true, |_| HALF), (upscaler, HALF));
        }
    }

    #[test]
    fn toggling_frame_generation_with_the_upscaler_off_resets_the_frame_into_dlaa_and_back() {
        use super::{
            ASKED_UPSCALER, DLSS, FSR, OWN, Relaxed, answers, ask_scale, ask_upscaler, asked_for, current_render_scale,
            has_pending_reset, keep_own_until_asked, own_yields_to_frame_generation, render_frame_begins, render_size, resetting,
            selected_for_sampler, sr_quality, upscaler, upscaler_of,
        };
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::toggling_frame_generation_with_the_upscaler_off_resets_the_frame_into_dlaa_and_back"),
            None,
            &[("LARP_UPSCALER", Some("off")), ("LARP_FRAME_GENERATION", None), ("LARP_XESS_FG", None)],
            || {
                let request = Box::leak(Box::new(0u8));
                super::reset_hooked(std::ptr::from_mut(request) as usize);
                super::render_thread_hooked();
                crate::slfg::ready_for_test();
                keep_own_until_asked();
                assert_eq!(ASKED_UPSCALER.load(Relaxed), OWN);
                ask_scale(0.5);
                resetting();
                let own = asked_for();
                assert_eq!(upscaler_of(own), OWN);
                assert!(!answers() && !own_yields_to_frame_generation());

                crate::dlssfg::ask(1);
                assert_eq!(asked_for(), u64::from(1.0_f32.to_bits()) | u64::from(DLSS) << super::UPSCALER_SHIFT);
                assert!(!answers() && has_pending_reset());
                render_frame_begins(1);
                assert_eq!(std::mem::take(request), 1);
                resetting();
                assert!(answers() && !has_pending_reset());
                assert_eq!((upscaler(), selected_for_sampler()), (DLSS, DLSS));
                assert_eq!(current_render_scale(), 1.0);
                assert_eq!(render_size(3840, 2160), (3840, 2160));
                assert_eq!(sr_quality([3840, 2160], [3840, 2160]), 5);
                assert_eq!(ASKED_UPSCALER.load(Relaxed), OWN);

                let native_aa = asked_for();
                ask_scale(0.67);
                crate::dlssfg::ask(3);
                assert_eq!(asked_for(), native_aa);
                render_frame_begins(2);
                assert_eq!(*request, 0);
                ask_scale(0.5);

                crate::dlssfg::ask(0);
                assert_eq!(asked_for(), own);
                render_frame_begins(3);
                assert_eq!(std::mem::take(request), 1);
                resetting();
                assert!(!answers() && !has_pending_reset());
                assert_eq!((upscaler(), ASKED_UPSCALER.load(Relaxed)), (OWN, OWN));
                ask_upscaler(Some(FSR));
                keep_own_until_asked();
                assert_eq!(ASKED_UPSCALER.load(Relaxed), FSR);
            },
        );
    }

    fn view(x: f64) -> crate::dlssfg::View {
        let identity: [[f64; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| f64::from(u8::from(r == c))));
        let mut from_world = identity;
        from_world[3][0] = x;
        crate::dlssfg::View {
            to_world: identity,
            from_world,
            to_clip: identity,
            from_clip: identity,
            near: 0.1,
            far: 5000.0,
            fov: 0.9,
            aspect: 1.0,
        }
    }

    #[test]
    fn a_camera_carries_over_one_missing_frame_and_never_over_a_resize() {
        let sizes = [[1280, 720], [2560, 1440]];
        let kept = |found: Option<(crate::dlssfg::View, bool)>| found.map(|(view, carried)| (view.from_world[3][0], carried));
        let mut carry = RrCameraCarry::default();
        assert_eq!(kept(carry.resolve(sizes, Some(view(3.0)))), Some((3.0, false)));
        assert_eq!(kept(carry.resolve(sizes, None)), Some((3.0, true)));
        assert_eq!(kept(carry.resolve(sizes, None)), None);
        for resized in [[[1920, 1080], sizes[1]], [sizes[0], [3840, 2160]]] {
            assert_eq!(kept(carry.resolve(sizes, Some(view(4.0)))), Some((4.0, false)));
            assert_eq!(kept(carry.resolve(resized, None)), None);
            assert_eq!(kept(carry.resolve(sizes, None)), None);
        }
    }

    #[test]
    fn a_right_handed_camera_keeps_the_product_of_both_matrices() {
        assert!(!parse_rr_camera_rh(None));
        assert!(parse_rr_camera_rh(Some("1")));
        let lh: RrCameraMatrices = [
            [[0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [10.0, -20.0, 30.0, 1.0]],
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.75, 0.0, 0.0], [0.0, 0.0, -0.0001, 1.0], [0.0, 0.0, 0.1, 0.0]],
        ];
        let rh = apply_rr_camera_rh(lh);
        let product = |[a, b]: RrCameraMatrices, i: usize, j: usize| (0..4).map(|k| a[i][k] * b[k][j]).sum::<f32>();
        for i in 0..4 {
            for j in 0..4 {
                assert!((product(lh, i, j) - product(rh, i, j)).abs() < 1e-4, "({i},{j})");
            }
        }
    }
}
