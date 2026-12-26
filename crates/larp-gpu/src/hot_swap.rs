//! Opt-in fail-closed live hot-swap (`LARP_HOT_SWAP_FILE`).
//!
//! When `LARP_HOT_SWAP_FILE` is unset or empty, [`poll_present`] exits after a single
//! `OnceLock` check with zero filesystem I/O, zero locking, and zero overhead.
//!
//! When configured to a path `<p>`, [`poll_present`] polls `<p>` at most once every 50 ms
//! while idle (harnesses must update `<p>` via atomic replace), validates every requested
//! knob fail-closed, applies updates and requests a DLSS/FSR/XeSS temporal history reset
//! ([`crate::dlss::request_reset`]), waits at least 2 rendered presents and confirms the
//! requested upscaler/reset/FG transitions actually settled, updates [`current_seq`], logs
//! `LARP_HOT_SWAP_APPLIED`, and atomically writes `<p>.ack.json` (`<p>.ack.tmp` -> replace)
//! with retry on transient Windows sharing violations.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::dlss::{self, RrMaskMode};
use crate::rrdecode::{self, HitFilter};
use crate::rrhit;
use crate::sampler;

const POLL_INTERVAL: Duration = Duration::from_millis(50);
const MIN_SETTLE_PRESENTS: u64 = 2;
const MAX_LIVE_WAIT_PRESENTS: u64 = 60;
const MAX_REQUEST_BYTES: u64 = 64 * 1024;

static HOT_SWAP_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static INBOX_ENABLED: AtomicBool = AtomicBool::new(false);
static APPLIED_SEQ: AtomicU64 = AtomicU64::new(0);
static CONTROLLER: OnceLock<Mutex<Controller>> = OnceLock::new();

fn hot_swap_path() -> Option<&'static Path> {
    HOT_SWAP_PATH
        .get_or_init(|| {
            std::env::var_os("LARP_HOT_SWAP_FILE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

/// Marks `LARP_SETTINGS_INBOX` active so `dlss::resetting()` bumps `RESET_REQ_GEN`
/// on upscaler/scale switches even when `LARP_HOT_SWAP_FILE` is unset.
pub fn set_inbox_enabled(on: bool) {
    INBOX_ENABLED.store(on, Ordering::Release);
}

/// Returns true iff `LARP_HOT_SWAP_FILE` or `LARP_SETTINGS_INBOX` is active for this process.
pub(crate) fn enabled() -> bool {
    hot_swap_path().is_some() || INBOX_ENABLED.load(Ordering::Relaxed)
}

/// Last hot-swap sequence number settled and ACKed in this process (`0` if none, transitioning, or failed).
pub fn current_seq() -> u64 {
    APPLIED_SEQ.load(Ordering::Relaxed)
}

/// Returns `<path>.ack.json` for a hot-swap request path `<path>`.
pub fn ack_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".ack.json");
    PathBuf::from(os)
}

fn ack_tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".ack.tmp");
    PathBuf::from(os)
}

/// Called once per present on the present thread.
/// Zero-cost no-op when `LARP_HOT_SWAP_FILE` is unset.
pub(crate) fn poll_present(present_seq: u64) {
    let Some(path) = hot_swap_path() else {
        return;
    };
    let ctrl = CONTROLLER.get_or_init(|| Mutex::new(Controller::new()));
    let mut guard = ctrl.lock().unwrap_or_else(|e| e.into_inner());
    guard.poll_present_at(path, present_seq, Instant::now());
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BiasRequest {
    Auto,
    Nvidia,
    Fixed(f32),
}

#[derive(Clone, Debug, PartialEq)]
struct HotSwapRequest {
    seq: u64,
    arm: String,
    upscaler: Option<u32>,
    upscaler_scale: Option<f32>,
    rr_preset: Option<u32>,
    rr_mask: Option<RrMaskMode>,
    rr_hit_distance: Option<bool>,
    rr_hit_filter: Option<HitFilter>,
    rr_exposure: Option<bool>,
    texture_bias: Option<BiasRequest>,
    fg: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
struct ParseError {
    seq: u64,
    arm: String,
    message: String,
}

#[derive(Clone, Debug, PartialEq)]
struct EffectiveState {
    upscaler: &'static str,
    upscaler_scale: f32,
    rr_active: bool,
    rr_preset: &'static str,
    rr_mask: &'static str,
    rr_hit_distance: bool,
    rr_hit_filter: &'static str,
    rr_exposure: bool,
    rr_exposure_tagged: bool,
    texture_bias: String,
    fg: String,
}

const SCALE_VERIFY_TOL: f32 = 0.025;

/// Effective generated frames per title frame across Streamline, XeFG, and native FG
/// (mirrors `crate::flicker::Generation::from_sources`).
fn effective_fg_generated_from(
    streamline_live: bool,
    streamline_on: bool,
    streamline_shown: u32,
    xefg_presents: bool,
    xefg_shown: u32,
    native_running: bool,
    native_generated: u32,
) -> u32 {
    if streamline_live && streamline_on {
        streamline_shown.saturating_sub(1)
    } else if xefg_presents && xefg_shown > 1 {
        xefg_shown - 1
    } else if native_running {
        native_generated
    } else {
        0
    }
}

fn effective_fg_generated() -> u32 {
    effective_fg_generated_from(
        crate::slfg::live(),
        crate::slfg::is_on(),
        crate::slfg::shown_per_frame(),
        crate::xefg::presents(),
        crate::xefg::shown_each(),
        crate::dlssfg::running().is_some(),
        crate::dlssfg::generated_each(),
    )
}

fn format_fg_label(generated: u32) -> String {
    match generated {
        0 => "off".to_owned(),
        n => format!("{}x", n + 1),
    }
}

impl EffectiveState {
    fn snapshot() -> Self {
        let fg_count = if crate::host::host_if_initialized().is_some() || crate::slfg::live() {
            effective_fg_generated()
        } else {
            crate::dlssfg::asked_count()
        };
        Self::snapshot_with(dlss::upscaler_mode(), dlss::current_render_scale(), fg_count)
    }

    fn snapshot_for_probe(probe: LiveProbe) -> Self {
        if probe.live_gpu {
            Self::snapshot_with(probe.upscaler_mode, probe.render_scale, probe.fg_generated)
        } else {
            Self::snapshot()
        }
    }

    fn snapshot_with(upscaler_mode: u32, upscaler_scale: f32, fg_count: u32) -> Self {
        Self {
            upscaler: dlss::upscaler_mode_name(upscaler_mode),
            upscaler_scale,
            rr_active: dlss::rr_active(),
            rr_preset: dlss::effective_rr_preset(),
            rr_mask: dlss::rr_mask_mode_name(dlss::rr_mask_mode()),
            rr_hit_distance: rrhit::hit_distance_enabled(),
            rr_hit_filter: rrdecode::hit_filter_name(rrdecode::hit_filter()),
            rr_exposure: dlss::rr_exposure(),
            rr_exposure_tagged: crate::upscaler::rr_exposure_tagged(),
            texture_bias: sampler::effective_bias_label(),
            fg: format_fg_label(fg_count),
        }
    }
}

struct PendingAck {
    req: HotSwapRequest,
    ready_present_seq: Option<u64>,
    required_reset_gen: u64,
    expect_upscaler_reset: bool,
    expect_dlss_reset: bool,
    upscaler_switch_observed: bool,
}

/// Live GPU/upscaler/FG settle snapshot shared by `hot_swap` and `LARP_SETTINGS_INBOX`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveProbe {
    pub live_gpu: bool,
    pub world_live: bool,
    pub dlss_live: bool,
    pub has_pending_reset: bool,
    pub upscaler_mode: u32,
    pub render_scale: f32,
    pub evaluated_count: u64,
    pub reset_req_gen: u64,
    pub reset_done_gen: u64,
    pub fg_generated: u32,
}

impl LiveProbe {
    pub fn now() -> Self {
        let live_gpu = crate::host::host_if_initialized().is_some();
        let evaluated_count = dlss::evaluated_count();
        Self {
            live_gpu,
            world_live: !live_gpu || crate::host::world_entered() || evaluated_count > 0,
            dlss_live: dlss::live(),
            has_pending_reset: dlss::has_pending_reset(),
            upscaler_mode: dlss::upscaler_mode(),
            render_scale: dlss::current_render_scale(),
            evaluated_count,
            reset_req_gen: dlss::reset_req_gen(),
            reset_done_gen: dlss::reset_done_gen(),
            fg_generated: effective_fg_generated(),
        }
    }
}

struct Controller {
    last_poll: Option<Instant>,
    last_seen_seq: u64,
    last_error_bytes: Option<Vec<u8>>,
    pending: Option<PendingAck>,
    unwritten_ack: Option<String>,
}

impl Controller {
    fn new() -> Self {
        Self {
            last_poll: None,
            last_seen_seq: 0,
            last_error_bytes: None,
            pending: None,
            unwritten_ack: None,
        }
    }

    fn poll_present_at(&mut self, path: &Path, present_seq: u64, now: Instant) {
        self.poll_present_with_probe(path, present_seq, now, LiveProbe::now());
    }

    fn poll_present_with_probe(&mut self, path: &Path, present_seq: u64, now: Instant, probe: LiveProbe) {
        if self.unwritten_ack.is_some() {
            if self
                .last_poll
                .is_some_and(|prev| now.saturating_duration_since(prev) < POLL_INTERVAL)
            {
                return;
            }
            self.last_poll = Some(now);
            let pending_json = self.unwritten_ack.as_deref().unwrap();
            match write_ack_atomic(path, pending_json) {
                Ok(()) => {
                    self.unwritten_ack = None;
                }
                Err(err) => {
                    tracing::warn!(error = %err, "LARP_HOT_SWAP_ACK_RETRY_FAILED");
                    return;
                }
            }
        }

        if self.pending.is_some() {
            self.advance_pending(path, present_seq, probe);
            return;
        }
        if self
            .last_poll
            .is_some_and(|prev| now.saturating_duration_since(prev) < POLL_INTERVAL)
        {
            return;
        }
        self.last_poll = Some(now);

        let raw = match read_capped(path, MAX_REQUEST_BYTES) {
            Ok(bytes) => bytes,
            Err(ReadCappedError::Io(err)) if is_transient_read_err(&err) => return,
            Err(ReadCappedError::TooLarge) => {
                let marker = b"__too_large__".to_vec();
                if self.last_error_bytes.as_deref() != Some(marker.as_slice()) {
                    self.last_error_bytes = Some(marker);
                    self.emit_error_ack(path, 0, "", "hot_swap request exceeds 64 KiB limit");
                }
                return;
            }
            Err(ReadCappedError::Io(err)) => {
                tracing::debug!(path = %path.display(), error = %err, "hot_swap: unreadable request file");
                return;
            }
        };
        if raw.is_empty() {
            return;
        }

        let text = match std::str::from_utf8(&raw) {
            Ok(s) => s,
            Err(err) => {
                if self.last_error_bytes.as_deref() != Some(raw.as_slice()) {
                    self.last_error_bytes = Some(raw);
                    self.emit_error_ack(path, 0, "", &format!("invalid UTF-8: {err}"));
                }
                return;
            }
        };

        let req = match parse_request(text) {
            Ok(req) => req,
            Err(err) => {
                if self.last_error_bytes.as_deref() != Some(raw.as_slice()) {
                    self.last_error_bytes = Some(raw);
                    self.emit_error_ack(path, err.seq, &err.arm, &err.message);
                }
                return;
            }
        };

        if req.seq <= self.last_seen_seq {
            return;
        }
        self.last_seen_seq = req.seq;
        self.last_error_bytes = None;
        let required_reset_gen = apply_request(&req);
        // Clear settled seq while the new arm is transitioning or if it fails to settle.
        APPLIED_SEQ.store(0, Ordering::Relaxed);
        let expect_upscaler_reset =
            req.upscaler.is_some() || req.upscaler_scale.is_some() || req.rr_preset.is_some();
        let expect_dlss_reset = req.upscaler.unwrap_or(probe.upscaler_mode) != dlss::OWN;
        self.pending = Some(PendingAck {
            req,
            ready_present_seq: probe.world_live.then_some(present_seq),
            required_reset_gen,
            expect_upscaler_reset,
            expect_dlss_reset,
            upscaler_switch_observed: !expect_upscaler_reset,
        });
    }

    fn advance_pending(&mut self, path: &Path, present_seq: u64, probe: LiveProbe) {
        let mut settle_error: Option<String> = None;
        let ready_to_ack = {
            let Some(pending) = self.pending.as_mut() else {
                return;
            };
            if pending.ready_present_seq.is_none() {
                if probe.world_live {
                    pending.ready_present_seq = Some(present_seq);
                } else {
                    return;
                }
            }
            let base = pending.ready_present_seq.unwrap();
            let waited = present_seq.saturating_sub(base);
            if waited < MIN_SETTLE_PRESENTS {
                return;
            }
            if !probe.live_gpu {
                true
            } else {
                let upscaler_settled =
                    !pending.expect_upscaler_reset || !probe.dlss_live || !probe.has_pending_reset;
                if upscaler_settled && !pending.upscaler_switch_observed {
                    pending.upscaler_switch_observed = true;
                    // `dlss::resetting()` bumps `RESET_REQ_GEN` when `was != asked`.
                    // Capture the post-switch generation so we confirm the *new* feature
                    // actually executed at least one reset evaluation before ACKing.
                    pending.required_reset_gen = pending.required_reset_gen.max(probe.reset_req_gen);
                }
                let target_own = pending.req.upscaler.unwrap_or(probe.upscaler_mode) == dlss::OWN
                    || dlss::own_yields_to_frame_generation();
                let scale_settled = pending.req.upscaler_scale.is_none_or(|want| {
                    target_own || (probe.render_scale - want).abs() <= SCALE_VERIFY_TOL
                });
                let reset_settled = !pending.expect_dlss_reset
                    || probe.upscaler_mode == dlss::OWN
                    || probe.evaluated_count == 0
                    || (pending.upscaler_switch_observed && probe.reset_done_gen >= pending.required_reset_gen);
                let fg_settled = pending
                    .req
                    .fg
                    .is_none_or(|want| probe.fg_generated == want);
                if upscaler_settled && scale_settled && reset_settled && fg_settled {
                    true
                } else if waited >= MAX_LIVE_WAIT_PRESENTS {
                    settle_error = Some(format!(
                        "settle timeout after {waited} presents (upscaler_settled={upscaler_settled}, scale_settled={scale_settled}, reset_settled={reset_settled}, fg_settled={fg_settled})"
                    ));
                    true
                } else {
                    false
                }
            }
        };

        if !ready_to_ack {
            return;
        }
        let Some(pending) = self.pending.take() else {
            return;
        };
        let applied_unix_ms = now_unix_ms();
        let reset_count = dlss::reset_count();
        let effective = EffectiveState::snapshot_for_probe(probe);

        let verify_error = settle_error.or_else(|| verify_effective(&pending.req, &effective, probe.live_gpu));
        let ok = verify_error.is_none();
        if ok {
            APPLIED_SEQ.store(pending.req.seq, Ordering::Relaxed);
            tracing::info!(
                seq = pending.req.seq,
                arm = %pending.req.arm,
                applied_unix_ms,
                reset_count,
                upscaler = effective.upscaler,
                upscaler_scale = effective.upscaler_scale,
                rr_active = effective.rr_active,
                rr_preset = effective.rr_preset,
                rr_mask = effective.rr_mask,
                rr_hit_distance = effective.rr_hit_distance,
                rr_hit_filter = effective.rr_hit_filter,
                rr_exposure = effective.rr_exposure,
                rr_exposure_tagged = effective.rr_exposure_tagged,
                texture_bias = %effective.texture_bias,
                fg = %effective.fg,
                "LARP_HOT_SWAP_APPLIED"
            );
        } else {
            tracing::warn!(
                seq = pending.req.seq,
                arm = %pending.req.arm,
                error = verify_error.as_deref().unwrap_or("unknown"),
                "LARP_HOT_SWAP_FAILED"
            );
        }
        let json = format_ack_json(
            pending.req.seq,
            &pending.req.arm,
            ok,
            verify_error.as_deref(),
            applied_unix_ms,
            reset_count,
            &effective,
        );
        self.write_or_queue_ack(path, json);
    }

    fn emit_error_ack(&mut self, path: &Path, seq: u64, arm: &str, error: &str) {
        let applied_unix_ms = now_unix_ms();
        let reset_count = dlss::reset_count();
        let effective = EffectiveState::snapshot();
        tracing::warn!(seq, arm, error, "LARP_HOT_SWAP_REJECTED");
        let json = format_ack_json(
            seq,
            arm,
            false,
            Some(error),
            applied_unix_ms,
            reset_count,
            &effective,
        );
        self.write_or_queue_ack(path, json);
    }

    fn write_or_queue_ack(&mut self, path: &Path, json: String) {
        if let Err(err) = write_ack_atomic(path, &json) {
            tracing::warn!(error = %err, "LARP_HOT_SWAP_ACK_WRITE_FAILED_QUEUED_FOR_RETRY");
            self.unwritten_ack = Some(json);
        }
    }
}

fn verify_effective(req: &HotSwapRequest, eff: &EffectiveState, live_gpu: bool) -> Option<String> {
    if let Some(u) = req.upscaler {
        let native_aa = u == dlss::OWN && dlss::own_yields_to_frame_generation();
        let want = dlss::upscaler_mode_name(if native_aa { dlss::effective_upscaler() } else { u });
        if live_gpu && eff.upscaler != want {
            return Some(format!("upscaler mismatch: requested {want}, effective {}", eff.upscaler));
        }
    }
    if let Some(want_scale) = req.upscaler_scale
        && live_gpu
        && eff.upscaler != "native"
        && !dlss::own_yields_to_frame_generation()
        && (!eff.upscaler_scale.is_finite() || (eff.upscaler_scale - want_scale).abs() > SCALE_VERIFY_TOL)
    {
        return Some(format!(
            "upscaler_scale mismatch: requested {want_scale:.4}, effective {:.4}",
            eff.upscaler_scale
        ));
    }
    if let Some(mask) = req.rr_mask {
        let want = dlss::rr_mask_mode_name(mask);
        if eff.rr_mask != want {
            return Some(format!("rr_mask mismatch: requested {want}, effective {}", eff.rr_mask));
        }
    }
    if let Some(hit) = req.rr_hit_distance
        && eff.rr_hit_distance != hit
    {
        return Some(format!(
            "rr_hit_distance mismatch: requested {hit}, effective {}",
            eff.rr_hit_distance
        ));
    }
    if let Some(filter) = req.rr_hit_filter {
        let want = rrdecode::hit_filter_name(filter);
        if eff.rr_hit_filter != want {
            return Some(format!(
                "rr_hit_filter mismatch: requested {want}, effective {}",
                eff.rr_hit_filter
            ));
        }
    }
    if let Some(exposure) = req.rr_exposure
        && eff.rr_exposure != exposure
    {
        return Some(format!("rr_exposure mismatch: requested {exposure}, effective {}", eff.rr_exposure));
    }
    if let Some(preset) = req.rr_preset {
        let want = dlss::rr_preset_name_for_host(preset);
        if eff.rr_preset != want {
            return Some(format!("rr_preset mismatch: requested {want}, effective {}", eff.rr_preset));
        }
    }
    if let Some(bias) = req.texture_bias {
        match bias {
            BiasRequest::Auto if eff.texture_bias != "auto" => {
                return Some(format!("texture_bias mismatch: requested auto, effective {}", eff.texture_bias));
            }
            BiasRequest::Nvidia if eff.texture_bias != "nvidia" => {
                return Some(format!("texture_bias mismatch: requested nvidia, effective {}", eff.texture_bias));
            }
            BiasRequest::Fixed(v) => {
                let got = eff.texture_bias.parse::<f32>().ok();
                if got.is_none_or(|g| (g - v).abs() > 0.01) {
                    return Some(format!("texture_bias mismatch: requested {v}, effective {}", eff.texture_bias));
                }
            }
            _ => {}
        }
    }
    if let Some(fg) = req.fg {
        let want = match fg {
            0 => "off".to_owned(),
            n => format!("{}x", n + 1),
        };
        if eff.fg != want {
            return Some(format!("fg mismatch: requested {want}, effective {}", eff.fg));
        }
    }
    None
}

enum ReadCappedError {
    Io(std::io::Error),
    TooLarge,
}

fn read_capped(path: &Path, limit: u64) -> Result<Vec<u8>, ReadCappedError> {
    let file = std::fs::File::open(path).map_err(ReadCappedError::Io)?;
    let mut buf = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut buf)
        .map_err(ReadCappedError::Io)?;
    if buf.len() as u64 > limit {
        return Err(ReadCappedError::TooLarge);
    }
    Ok(buf)
}

fn is_transient_read_err(err: &std::io::Error) -> bool {
    matches!(err.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied)
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

fn apply_request(req: &HotSwapRequest) -> u64 {
    if let Some(mask) = req.rr_mask {
        dlss::set_rr_mask_mode(mask);
    }
    if let Some(hit) = req.rr_hit_distance {
        rrhit::set_hit_distance_enabled(hit);
    }
    if let Some(filter) = req.rr_hit_filter {
        rrdecode::set_hit_filter(filter);
    }
    if let Some(exposure) = req.rr_exposure {
        dlss::set_rr_exposure(exposure);
    }
    if let Some(bias) = req.texture_bias {
        match bias {
            BiasRequest::Auto => {
                sampler::set_nvidia_curve(false);
                sampler::set_upscaler_bias(-1.0);
            }
            BiasRequest::Nvidia => {
                sampler::set_nvidia_curve(true);
                sampler::set_upscaler_bias(-1.0);
            }
            BiasRequest::Fixed(v) => {
                sampler::set_nvidia_curve(false);
                sampler::set_upscaler_bias(v);
            }
        }
    }
    if let Some(upscaler) = req.upscaler {
        dlss::ask_upscaler(Some(upscaler));
    }
    if let Some(scale) = req.upscaler_scale {
        dlss::ask_rr_scale(None);
        dlss::ask_scale(f64::from(scale));
    }
    if let Some(preset) = req.rr_preset {
        dlss::ask_rr_preset(Some(preset));
    }
    if let Some(fg) = req.fg {
        crate::dlssfg::ask(fg);
    }
    dlss::request_reset()
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u128::from(u64::MAX)) as u64)
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_ack_json(
    seq: u64,
    arm: &str,
    ok: bool,
    error: Option<&str>,
    applied_unix_ms: u64,
    reset_count: u64,
    eff: &EffectiveState,
) -> String {
    let mut out = String::with_capacity(384);
    out.push_str("{\n  \"seq\": ");
    let _ = write!(out, "{seq}");
    out.push_str(",\n  \"arm\": ");
    push_json_str(&mut out, arm);
    out.push_str(",\n  \"ok\": ");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\n  \"error\": ");
    match error {
        Some(msg) => push_json_str(&mut out, msg),
        None => out.push_str("null"),
    }
    out.push_str(",\n  \"applied_unix_ms\": ");
    let _ = write!(out, "{applied_unix_ms}");
    out.push_str(",\n  \"reset_count\": ");
    let _ = write!(out, "{reset_count}");
    out.push_str(",\n  \"effective\": {\n    \"upscaler\": ");
    push_json_str(&mut out, eff.upscaler);
    out.push_str(",\n    \"upscaler_scale\": ");
    let scale = if eff.upscaler_scale.is_finite() {
        (eff.upscaler_scale * 10000.0).round() / 10000.0
    } else {
        0.0
    };
    let _ = write!(out, "{scale:.4}");
    out.push_str(",\n    \"rr_active\": ");
    out.push_str(if eff.rr_active { "true" } else { "false" });
    out.push_str(",\n    \"rr_preset\": ");
    push_json_str(&mut out, eff.rr_preset);
    out.push_str(",\n    \"rr_mask\": ");
    push_json_str(&mut out, eff.rr_mask);
    out.push_str(",\n    \"rr_hit_distance\": ");
    out.push_str(if eff.rr_hit_distance { "true" } else { "false" });
    out.push_str(",\n    \"rr_hit_filter\": ");
    push_json_str(&mut out, eff.rr_hit_filter);
    out.push_str(",\n    \"rr_exposure\": ");
    out.push_str(if eff.rr_exposure { "true" } else { "false" });
    out.push_str(",\n    \"rr_exposure_tagged\": ");
    out.push_str(if eff.rr_exposure_tagged { "true" } else { "false" });
    out.push_str(",\n    \"texture_bias\": ");
    push_json_str(&mut out, &eff.texture_bias);
    out.push_str(",\n    \"fg\": ");
    push_json_str(&mut out, &eff.fg);
    out.push_str("\n  }\n}\n");
    out
}

fn write_ack_atomic(req_path: &Path, json: &str) -> std::io::Result<()> {
    let tmp = ack_tmp_path_for(req_path);
    let dst = ack_path_for(req_path);
    std::fs::write(&tmp, json.as_bytes())?;
    replace_file(&tmp, &dst)
}

#[cfg(windows)]
fn replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
    }
    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // Non-blocking replace on the present thread; transient sharing violations (5/32/33)
    // return Err and are retried via Controller::unwritten_ack on subsequent polls.
    // SAFETY: NUL-terminated UTF-16 paths valid for the duration of the Win32 call.
    let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), MOVEFILE_REPLACE_EXISTING) };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(windows))]
fn replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst)
}

// ---------------------------------------------------------------------------
// Minimal strict RFC-8259 JSON object parser (zero external crate deps)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
}

struct JsonParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        let text = src.strip_prefix('\u{FEFF}').unwrap_or(src);
        Self { text, bytes: text.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_object(mut self) -> Result<BTreeMap<String, JsonVal>, String> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err("expected JSON object '{'".to_owned());
        }
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err("unexpected trailing data after JSON object".to_owned());
            }
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key {key:?}"));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON key {key:?}"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in JSON object".to_owned()),
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err("unexpected trailing data after JSON object".to_owned());
        }
        Ok(map)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("invalid token starting with 't'".to_owned())
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("invalid token starting with 'f'".to_owned())
                }
            }
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("invalid token starting with 'n'".to_owned())
                }
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonVal::Num),
            Some(b) => Err(format!("unsupported or invalid JSON value starting with '{}'", b as char)),
            None => Err("unexpected end of JSON input".to_owned()),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected JSON string".to_owned());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| "unterminated string escape".to_owned())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(u32::from(code))
                            .ok_or_else(|| format!("invalid unicode escape \\u{code:04x}"))?;
                        out.push(ch);
                    }
                    other => return Err(format!("invalid escape '\\{}'", other as char)),
                }
                continue;
            }
            if b < 0x20 {
                return Err("unescaped control character in JSON string".to_owned());
            }
            let ch = self.text[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| "unterminated JSON string".to_owned())?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("incomplete \\uXXXX escape".to_owned());
        }
        let hex = &self.text[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex in \\u{hex}"))
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".to_owned()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid fraction in JSON number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid exponent in JSON number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(self.text[start..self.pos].to_owned())
    }
}

fn parse_request(text: &str) -> Result<HotSwapRequest, ParseError> {
    let mut map = JsonParser::new(text).parse_object().map_err(|message| ParseError {
        seq: 0,
        arm: String::new(),
        message,
    })?;

    let best_seq = match map.get("seq") {
        Some(JsonVal::Num(n)) => n.parse::<u64>().unwrap_or(0),
        _ => 0,
    };
    let best_arm = match map.get("arm") {
        Some(JsonVal::Str(s)) => s.clone(),
        _ => String::new(),
    };
    let fail = |message: String| ParseError {
        seq: best_seq,
        arm: best_arm.clone(),
        message,
    };

    let seq = match map.remove("seq") {
        Some(JsonVal::Num(n)) => {
            let parsed = n.parse::<u64>().map_err(|_| fail(format!("invalid seq: {n:?}")))?;
            if parsed == 0 {
                return Err(fail("seq must be >= 1".to_owned()));
            }
            parsed
        }
        Some(other) => return Err(fail(format!("seq must be an integer, got {other:?}"))),
        None => return Err(fail("missing required field 'seq'".to_owned())),
    };

    let arm = match map.remove("arm") {
        Some(JsonVal::Str(s)) if !s.trim().is_empty() => s,
        Some(_) => return Err(fail("arm must be a non-empty string".to_owned())),
        None => return Err(fail("missing required field 'arm'".to_owned())),
    };

    let upscaler = match map.remove("upscaler") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_upscaler(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("upscaler must be a string, got {other:?}"))),
    };

    let upscaler_scale = match map.remove("upscaler_scale") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Num(n)) => Some(parse_scale_num(&n).map_err(&fail)?),
        Some(JsonVal::Str(s)) => Some(parse_scale_str(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("upscaler_scale must be a number or string, got {other:?}"))),
    };

    let rr_preset = match map.remove("rr_preset") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_rr_preset_strict(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("rr_preset must be a string, got {other:?}"))),
    };

    let rr_mask = match map.remove("rr_mask") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_rr_mask_strict(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("rr_mask must be a string, got {other:?}"))),
    };

    let rr_hit_distance = match map.remove("rr_hit_distance") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Bool(b)) => Some(b),
        Some(other) => return Err(fail(format!("rr_hit_distance must be a boolean, got {other:?}"))),
    };

    let rr_hit_filter = match map.remove("rr_hit_filter") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_hit_filter_strict(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("rr_hit_filter must be a string, got {other:?}"))),
    };

    let rr_exposure = match map.remove("rr_exposure") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Bool(b)) => Some(b),
        Some(other) => return Err(fail(format!("rr_exposure must be a boolean, got {other:?}"))),
    };

    let texture_bias = match map.remove("texture_bias") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_texture_bias_str(&s).map_err(&fail)?),
        Some(JsonVal::Num(n)) => Some(parse_texture_bias_num(&n).map_err(&fail)?),
        Some(other) => return Err(fail(format!("texture_bias must be a string or number, got {other:?}"))),
    };

    let fg = match map.remove("fg") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => Some(parse_fg_strict(&s).map_err(&fail)?),
        Some(other) => return Err(fail(format!("fg must be a string, got {other:?}"))),
    };

    if let Some((unknown, _)) = map.into_iter().next() {
        return Err(fail(format!("unknown field {unknown:?}")));
    }

    Ok(HotSwapRequest {
        seq,
        arm,
        upscaler,
        upscaler_scale,
        rr_preset,
        rr_mask,
        rr_hit_distance,
        rr_hit_filter,
        rr_exposure,
        texture_bias,
        fg,
    })
}

fn parse_upscaler(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dlss_rr" | "dlss-rr" => Ok(dlss::DLSS_RR),
        "dlss_sr" | "dlss-sr" | "dlss" => Ok(dlss::DLSS),
        "native" | "off" | "own" => Ok(dlss::OWN),
        "fsr" => Ok(dlss::FSR),
        "xess" => Ok(dlss::XESS),
        _ => Err(format!("invalid upscaler: {raw:?}")),
    }
}

fn parse_scale_num(raw: &str) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid upscaler_scale: {raw:?}"))?;
    if !v.is_finite() || !(0.33..=1.0).contains(&v) {
        return Err(format!("upscaler_scale out of range [0.33, 1.0]: {raw:?}"));
    }
    Ok(v)
}

fn parse_scale_str(raw: &str) -> Result<f32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "quality" => Ok(2.0 / 3.0),
        "balanced" => Ok(0.58),
        "performance" => Ok(0.5),
        "dlaa" | "native" => Ok(1.0),
        "ultra_quality" | "ultra quality" => Ok(0.77),
        "ultra_performance" | "ultra performance" => Ok(1.0 / 3.0),
        _ => parse_scale_num(raw),
    }
}

pub fn parse_rr_preset(raw: &str) -> Result<u32, String> {
    parse_rr_preset_strict(raw)
}

pub fn parse_rr_mask(raw: &str) -> Result<RrMaskMode, String> {
    parse_rr_mask_strict(raw)
}

pub fn parse_hit_filter(raw: &str) -> Result<HitFilter, String> {
    parse_hit_filter_strict(raw)
}

fn parse_rr_preset_strict(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" | "auto" | "0" => Ok(dlss::RR_PRESET_DEFAULT),
        "d" | "4" => Ok(dlss::RR_PRESET_D),
        "e" | "5" => Ok(dlss::RR_PRESET_E),
        "f" | "6" => Ok(dlss::RR_PRESET_F),
        _ => Err(format!("invalid rr_preset: {raw:?}")),
    }
}

fn parse_rr_mask_strict(raw: &str) -> Result<RrMaskMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bias" => Ok(RrMaskMode::Bias),
        "responsivity" => Ok(RrMaskMode::Responsivity),
        "off" => Ok(RrMaskMode::Off),
        _ => Err(format!("invalid rr_mask: {raw:?}")),
    }
}

fn parse_hit_filter_strict(raw: &str) -> Result<HitFilter, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bilateral3" => Ok(HitFilter::Bilateral3),
        "nearest" => Ok(HitFilter::Nearest),
        "legacy" => Ok(HitFilter::Legacy),
        _ => Err(format!("invalid rr_hit_filter: {raw:?}")),
    }
}

fn parse_texture_bias_num(raw: &str) -> Result<BiasRequest, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid texture_bias: {raw:?}"))?;
    if !v.is_finite() || !(0.0..=2.0).contains(&v) {
        return Err(format!("texture_bias out of range [0.0, 2.0]: {raw:?}"));
    }
    // Normalize -0.0 to +0.0 so sign-bit checks and formatting never see negative zero.
    Ok(BiasRequest::Fixed(v + 0.0))
}

fn parse_texture_bias_str(raw: &str) -> Result<BiasRequest, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(BiasRequest::Auto),
        "nvidia" => Ok(BiasRequest::Nvidia),
        _ => parse_texture_bias_num(raw),
    }
}

fn parse_fg_strict(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "1x" => Ok(0),
        "2x" => Ok(1),
        "3x" => Ok(2),
        "4x" => Ok(3),
        _ => Err(format!("invalid fg: {raw:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as TestMutex;

    static TEST_LOCK: TestMutex<()> = TestMutex::new(());

    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            dlss::set_rr_mask_mode(RrMaskMode::Bias);
            rrhit::set_hit_distance_enabled(true);
            rrdecode::set_hit_filter(HitFilter::Bilateral3);
            dlss::set_rr_exposure(false);
            sampler::set_nvidia_curve(false);
            sampler::set_upscaler_bias(-1.0);
            dlss::ask_rr_preset(None);
            dlss::ask_upscaler(None);
            dlss::ask_rr_scale(None);
            dlss::ask_scale(0.5);
            crate::dlssfg::ask(0);
            APPLIED_SEQ.store(0, Ordering::Relaxed);
        }
    }

    fn temp_req_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp_hot_swap_test_{}_{}_{}",
            tag,
            std::process::id(),
            now_unix_ms()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir.join("hot_swap.json")
    }

    #[test]
    fn parse_valid_full_and_partial_requests() {
        let full = r#"{
            "seq": 3,
            "arm": "L4_tex0",
            "upscaler": "dlss_rr",
            "upscaler_scale": "quality",
            "rr_preset": "f",
            "rr_mask": "responsivity",
            "rr_hit_distance": false,
            "rr_hit_filter": "nearest",
            "rr_exposure": true,
            "texture_bias": "0.0",
            "fg": "2x"
        }"#;
        let req = parse_request(full).expect("valid full request");
        assert_eq!(req.seq, 3);
        assert_eq!(req.arm, "L4_tex0");
        assert_eq!(req.upscaler, Some(dlss::DLSS_RR));
        assert!((req.upscaler_scale.unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(req.rr_preset, Some(dlss::RR_PRESET_F));
        assert_eq!(req.rr_mask, Some(RrMaskMode::Responsivity));
        assert_eq!(req.rr_hit_distance, Some(false));
        assert_eq!(req.rr_hit_filter, Some(HitFilter::Nearest));
        assert_eq!(req.rr_exposure, Some(true));
        assert_eq!(req.texture_bias, Some(BiasRequest::Fixed(0.0)));
        assert_eq!(req.fg, Some(1));

        let neg_zero = parse_request(r#"{"seq": 1, "arm": "z", "texture_bias": "-0.0"}"#).unwrap();
        match neg_zero.texture_bias {
            Some(BiasRequest::Fixed(v)) => assert!(v == 0.0 && !v.is_sign_negative()),
            other => panic!("expected +0.0, got {other:?}"),
        }

        let partial = r#"{"seq": 1, "arm": "L0_base", "upscaler_scale": 0.58, "texture_bias": "nvidia", "rr_mask": null}"#;
        let req2 = parse_request(partial).expect("valid partial request");
        assert_eq!(req2.seq, 1);
        assert_eq!(req2.arm, "L0_base");
        assert_eq!(req2.upscaler_scale, Some(0.58));
        assert_eq!(req2.texture_bias, Some(BiasRequest::Nvidia));
        assert_eq!(req2.rr_mask, None);
    }

    #[test]
    fn parse_rejects_invalid_json_and_unknown_or_out_of_range_fields() {
        let bad_cases = [
            "not json",
            r#"{"seq": 1, "arm": "a"} trailing"#,
            r#"{"seq": 0, "arm": "a"}"#,
            r#"{"arm": "a"}"#,
            r#"{"seq": 1, "arm": ""}"#,
            r#"{"seq": 1, "arm": "a", "bogus": true}"#,
            r#"{"seq": 1, "arm": "a", "rr_mask": "bias", "rr_mask": "off"}"#,
            r#"{"seq": 2, "arm": "a", "upscaler": "magic"}"#,
            r#"{"seq": 2, "arm": "a", "upscaler_scale": 0.1}"#,
            r#"{"seq": 2, "arm": "a", "upscaler_scale": 1.5}"#,
            r#"{"seq": 2, "arm": "a", "rr_preset": "z"}"#,
            r#"{"seq": 2, "arm": "a", "rr_mask": "magic"}"#,
            r#"{"seq": 2, "arm": "a", "rr_hit_distance": "yes"}"#,
            r#"{"seq": 2, "arm": "a", "rr_hit_filter": "gaussian"}"#,
            r#"{"seq": 2, "arm": "a", "rr_exposure": "title"}"#,
            r#"{"seq": 2, "arm": "a", "texture_bias": "-0.5"}"#,
            r#"{"seq": 2, "arm": "a", "texture_bias": "3.0"}"#,
            r#"{"seq": 2, "arm": "a", "fg": "8x"}"#,
        ];
        for raw in bad_cases {
            assert!(parse_request(raw).is_err(), "expected error for {raw}");
        }
        let err = parse_request(r#"{"seq": 7, "arm": "bad_arm", "rr_mask": "bogus"}"#).unwrap_err();
        assert_eq!(err.seq, 7);
        assert_eq!(err.arm, "bad_arm");
        assert!(err.message.contains("rr_mask"));
    }

    // These controller tests simulate rendered frames without booting a world.
    // Report the simulated FG count explicitly even if another test made a device.
    fn poll_running_world(ctrl: &mut Controller, path: &Path, present: u64, now: Instant) {
        let probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            fg_generated: crate::dlssfg::asked_count(),
            ..LiveProbe::now()
        };
        ctrl.poll_present_with_probe(path, present, now, probe);
    }

    #[test]
    fn controller_applies_dedups_delays_two_presents_and_writes_atomic_ack() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;

        let req_path = temp_req_path("happy");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();

        std::fs::write(
            &req_path,
            r#"{"seq": 1, "arm": "L1_mask_off", "rr_mask": "off", "rr_hit_distance": false, "rr_hit_filter": "nearest", "texture_bias": "0.0", "fg": "2x"}"#,
        )
        .unwrap();

        // Present 10: reads request, applies immediately, schedules ACK for present 12.
        // APPLIED_SEQ does NOT advance until settled/ACKed (P1-6).
        poll_running_world(&mut ctrl, &req_path, 10, t0);
        assert_eq!(dlss::rr_mask_mode(), RrMaskMode::Off);
        assert!(!rrhit::hit_distance_enabled());
        assert_eq!(rrdecode::hit_filter(), HitFilter::Nearest);
        assert_eq!(sampler::effective_bias_state(), (0.0, false));
        assert_eq!(current_seq(), 0, "APPLIED_SEQ must wait until settle/ACK");
        assert!(!ack_path.exists(), "ACK must wait 2 rendered presents");

        // Present 11: still waiting (only 1 present elapsed); simulate DLSS reset running.
        let before_resets = dlss::reset_count();
        dlss::RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        dlss::note_reset_done(dlss::reset_req_gen());
        poll_running_world(&mut ctrl, &req_path, 11, t0 + Duration::from_millis(5));
        assert!(!ack_path.exists(), "ACK must not fire after only 1 present");

        // Present 12: 2 presents elapsed -> atomic ACK written and APPLIED_SEQ updated!
        poll_running_world(&mut ctrl, &req_path, 12, t0 + Duration::from_millis(10));
        assert_eq!(current_seq(), 1);
        assert!(ack_path.exists(), "ACK should exist after 2 presents");
        let ack_text = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack_text.contains("\"seq\": 1"), "{ack_text}");
        assert!(ack_text.contains("\"arm\": \"L1_mask_off\""), "{ack_text}");
        assert!(ack_text.contains("\"ok\": true"), "{ack_text}");
        assert!(ack_text.contains("\"error\": null"), "{ack_text}");
        assert!(ack_text.contains(&format!("\"reset_count\": {}", before_resets + 1)), "{ack_text}");
        assert!(ack_text.contains("\"rr_mask\": \"off\""), "{ack_text}");
        assert!(ack_text.contains("\"rr_hit_distance\": false"), "{ack_text}");
        assert!(ack_text.contains("\"rr_hit_filter\": \"nearest\""), "{ack_text}");
        assert!(ack_text.contains("\"texture_bias\": \"0.0\""), "{ack_text}");
        assert!(ack_text.contains("\"fg\": \"2x\""), "{ack_text}");

        // Same seq=1 after poll interval is deduplicated (no state overwrite, no re-ACK).
        std::fs::remove_file(&ack_path).unwrap();
        poll_running_world(&mut ctrl, &req_path, 20, t0 + Duration::from_millis(100));
        poll_running_world(&mut ctrl, &req_path, 22, t0 + Duration::from_millis(120));
        assert!(!ack_path.exists(), "duplicate seq must be ignored");

        // Toggle back to true / bilateral3 / nvidia / bias on seq=2, obeying 50ms throttle.
        std::fs::write(
            &req_path,
            r#"{"seq": 2, "arm": "L2_restore", "rr_mask": "bias", "rr_hit_distance": true, "rr_hit_filter": "bilateral3", "texture_bias": "nvidia", "fg": "off"}"#,
        )
        .unwrap();
        poll_running_world(&mut ctrl, &req_path, 25, t0 + Duration::from_millis(130));
        assert_eq!(current_seq(), 1);
        poll_running_world(&mut ctrl, &req_path, 30, t0 + Duration::from_millis(160));
        assert_eq!(dlss::rr_mask_mode(), RrMaskMode::Bias);
        assert!(rrhit::hit_distance_enabled());
        assert_eq!(rrdecode::hit_filter(), HitFilter::Bilateral3);
        assert_eq!(sampler::effective_bias_state(), (-1.0, true));
        poll_running_world(&mut ctrl, &req_path, 32, t0 + Duration::from_millis(170));
        assert_eq!(current_seq(), 2);
        let ack2 = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack2.contains("\"seq\": 2"), "{ack2}");
        assert!(ack2.contains("\"texture_bias\": \"nvidia\""), "{ack2}");
        assert!(ack2.contains("\"rr_hit_distance\": true"), "{ack2}");
        assert!(ack2.contains("\"fg\": \"off\""), "{ack2}");

        // Fail-closed invalid field writes ok:false ACK with exact reason.
        std::fs::write(
            &req_path,
            r#"{"seq": 3, "arm": "L3_bad", "rr_hit_filter": "bogus_filter"}"#,
        )
        .unwrap();
        poll_running_world(&mut ctrl, &req_path, 40, t0 + Duration::from_millis(250));
        let err_ack = std::fs::read_to_string(&ack_path).unwrap();
        assert!(err_ack.contains("\"seq\": 3"), "{err_ack}");
        assert!(err_ack.contains("\"arm\": \"L3_bad\""), "{err_ack}");
        assert!(err_ack.contains("\"ok\": false"), "{err_ack}");
        assert!(err_ack.contains("bogus_filter"), "{err_ack}");
        assert_eq!(current_seq(), 2, "failed request must not advance applied seq");

        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn live_probe_waits_for_post_switch_reset_gen_and_fails_closed_on_timeout() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;

        let req_path = temp_req_path("live_probe");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();

        std::fs::write(&req_path, r#"{"seq": 1, "arm": "L5_sr", "upscaler": "dlss_sr", "fg": "2x"}"#).unwrap();

        let base_probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            dlss_live: true,
            has_pending_reset: true,
            upscaler_mode: dlss::DLSS_RR,
            render_scale: 2.0 / 3.0,
            evaluated_count: 100,
            reset_req_gen: 10,
            reset_done_gen: 9,
            fg_generated: 0,
        };
        ctrl.poll_present_with_probe(&req_path, 100, t0, base_probe);
        // Even 2 presents later, upscaler still pending reset + fg still 0 -> must NOT ACK yet.
        ctrl.poll_present_with_probe(&req_path, 102, t0 + Duration::from_millis(10), base_probe);
        assert!(!ack_path.exists(), "must not ACK while upscaler/reset/fg unsettled");

        // After MAX_LIVE_WAIT_PRESENTS without settling -> fail-closed ok:false timeout ACK!
        ctrl.poll_present_with_probe(
            &req_path,
            100 + MAX_LIVE_WAIT_PRESENTS,
            t0 + Duration::from_millis(100),
            base_probe,
        );
        assert!(ack_path.exists(), "timeout must emit fail-closed error ACK");
        let timeout_ack = std::fs::read_to_string(&ack_path).unwrap();
        assert!(timeout_ack.contains("\"ok\": false"), "{timeout_ack}");
        assert!(timeout_ack.contains("settle timeout"), "{timeout_ack}");
        assert_eq!(current_seq(), 0, "timed-out arm must not advance APPLIED_SEQ");

        // Next seq=2: upscaler switches (bumping reset_req_gen to 20), old reset_done_gen=19
        // must NOT satisfy settle until reset_done_gen >= 20 AND fg_generated == 1.
        std::fs::remove_file(&ack_path).unwrap();
        std::fs::write(&req_path, r#"{"seq": 2, "arm": "L6_ok", "rr_mask": "off", "fg": "2x"}"#).unwrap();
        let apply_probe = LiveProbe {
            has_pending_reset: false,
            upscaler_mode: dlss::DLSS_RR,
            reset_req_gen: 20,
            reset_done_gen: 19,
            fg_generated: 1,
            ..base_probe
        };
        ctrl.poll_present_with_probe(&req_path, 200, t0 + Duration::from_millis(200), apply_probe);
        let req_gen_after_apply = dlss::reset_req_gen();
        let pre_reset_probe = LiveProbe {
            reset_req_gen: req_gen_after_apply,
            reset_done_gen: req_gen_after_apply - 1,
            ..apply_probe
        };
        ctrl.poll_present_with_probe(&req_path, 202, t0 + Duration::from_millis(210), pre_reset_probe);
        assert!(!ack_path.exists(), "must wait until reset_done_gen reaches required_reset_gen");

        let settled_probe = LiveProbe {
            reset_req_gen: req_gen_after_apply,
            reset_done_gen: req_gen_after_apply,
            ..apply_probe
        };
        ctrl.poll_present_with_probe(&req_path, 203, t0 + Duration::from_millis(215), settled_probe);
        assert!(ack_path.exists(), "settled live probe must emit ACK");
        let ok_ack = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ok_ack.contains("\"ok\": true"), "{ok_ack}");
        assert_eq!(current_seq(), 2);

        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn sampler_bias_auto_nvidia_and_zero_round_trip_identically() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;

        sampler::set_nvidia_curve(false);
        sampler::set_upscaler_bias(-1.0);
        assert_eq!(sampler::effective_bias_label(), "auto");

        sampler::set_nvidia_curve(true);
        assert_eq!(sampler::effective_bias_label(), "nvidia");

        sampler::set_nvidia_curve(false);
        sampler::set_upscaler_bias(0.0);
        assert_eq!(sampler::effective_bias_state(), (0.0, false));
        assert_eq!(sampler::effective_bias_label(), "0.0");

        sampler::set_upscaler_bias(0.25);
        assert_eq!(sampler::effective_bias_label(), "0.25");

        sampler::set_upscaler_bias(-1.0);
        assert_eq!(sampler::effective_bias_label(), "auto");
    }

    #[test]
    fn upscaler_scale_clears_rr_scale_and_drives_all_rr_scales() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;
        dlss::set_taken_for_test(None, None);

        // Simulate startup preset `dlss_rr_quality` setting independent LARP_DLSS_RR_SCALE=0.6667.
        dlss::ask_rr_scale(Some(2.0 / 3.0));
        dlss::ask_scale(0.5);
        assert!(
            (dlss::asked_scale_for_upscaler(dlss::DLSS_RR) - (2.0 / 3.0)).abs() < 1e-4,
            "ASKED_RR_SCALE should override ASKED_SCALE until cleared"
        );

        let req_path = temp_req_path("rr_scales");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();

        let scales: [(&str, f32); 5] = [
            ("1.0", 1.0),
            ("0.6667", 0.6667),
            ("0.58", 0.58),
            ("0.50", 0.50),
            ("0.3333", 0.3333),
        ];

        for (i, (raw, expected)) in scales.iter().enumerate() {
            let seq = (i + 1) as u64;
            let body = format!(r#"{{"seq": {seq}, "arm": "scale_{i}", "upscaler_scale": {raw}}}"#);
            std::fs::write(&req_path, body).unwrap();
            let dt = Duration::from_millis((i as u64 + 1) * 100);
            let p_base = (i as u64 + 1) * 10;
            poll_running_world(&mut ctrl, &req_path, p_base, t0 + dt);
            assert!(
                (dlss::asked_scale_for_upscaler(dlss::DLSS_RR) - expected).abs() < 1e-4,
                "seq={seq} must clear ASKED_RR_SCALE so DLSS_RR follows {expected}"
            );
            assert!(
                (dlss::current_render_scale() - expected).abs() < 1e-4,
                "seq={seq} current_render_scale must equal {expected}"
            );
            poll_running_world(&mut ctrl, &req_path, p_base + MIN_SETTLE_PRESENTS, t0 + dt + Duration::from_millis(10));
            let ack = std::fs::read_to_string(&ack_path).unwrap();
            assert!(ack.contains("\"ok\": true"), "{ack}");
            assert!(
                ack.contains(&format!("\"upscaler_scale\": {expected:.4}")),
                "expected upscaler_scale {expected:.4} in {ack}"
            );
        }

        // Verify current_render_scale() reports TAKEN scale (not stale ASKED_SCALE) when TAKEN is set.
        dlss::set_taken_for_test(Some(dlss::DLSS_RR), Some(2.0 / 3.0));
        dlss::ask_scale(0.5);
        assert!(
            (dlss::current_render_scale() - (2.0 / 3.0)).abs() < 1e-4,
            "current_render_scale must return TAKEN scale until title reset takes new ASKED_SCALE"
        );
        dlss::set_taken_for_test(None, None);

        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn a_running_world_takes_and_acknowledges_the_exposure_switch() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;
        dlss::set_rr_exposure(false);
        let req_path = temp_req_path("exposure");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();
        std::fs::write(&req_path, r#"{"seq": 1, "arm": "exposure_on", "rr_exposure": true}"#).unwrap();
        poll_running_world(&mut ctrl, &req_path, 10, t0);
        assert!(dlss::rr_exposure());
        dlss::note_reset_done(dlss::reset_req_gen());
        poll_running_world(&mut ctrl, &req_path, 12, t0 + Duration::from_millis(10));
        let ack = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack.contains("\"ok\": true"), "{ack}");
        assert!(ack.contains("\"rr_exposure\": true"), "{ack}");
        assert!(ack.contains("\"rr_exposure_tagged\": false"), "{ack}");
        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn verify_effective_and_live_probe_fail_closed_on_upscaler_scale_mismatch() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;

        let req = parse_request(r#"{"seq": 1, "arm": "scale_perf", "upscaler_scale": 0.50}"#).unwrap();
        let mut eff = EffectiveState {
            upscaler: "dlss_rr",
            upscaler_scale: 0.6667,
            rr_active: true,
            rr_preset: "f",
            rr_mask: "bias",
            rr_hit_distance: true,
            rr_hit_filter: "bilateral3",
            rr_exposure: false,
            rr_exposure_tagged: false,
            texture_bias: "auto".to_owned(),
            fg: "2x".to_owned(),
        };

        // Live GPU + mismatched scale -> MUST fail closed.
        let err = verify_effective(&req, &eff, true).expect("must fail on scale mismatch");
        assert!(err.contains("upscaler_scale mismatch"), "{err}");

        // Within title-grid rounding tolerance (<= 0.025) -> PASS.
        eff.upscaler_scale = 0.51;
        assert_eq!(verify_effective(&req, &eff, true), None);

        // Native upscaler ignores upscaler_scale check -> PASS.
        eff.upscaler = "native";
        eff.upscaler_scale = 1.0;
        assert_eq!(verify_effective(&req, &eff, true), None);

        // LiveProbe must wait until render_scale actually settles to wanted scale before ACKing.
        let req_path = temp_req_path("scale_settle");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();
        std::fs::write(&req_path, r#"{"seq": 1, "arm": "perf", "upscaler_scale": 0.50}"#).unwrap();

        let stale_scale_probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            dlss_live: true,
            has_pending_reset: false,
            upscaler_mode: dlss::DLSS_RR,
            render_scale: 0.6667,
            evaluated_count: 100,
            reset_req_gen: 10,
            reset_done_gen: 10,
            fg_generated: 1,
        };
        ctrl.poll_present_with_probe(&req_path, 100, t0, stale_scale_probe);
        let req_gen = dlss::reset_req_gen();
        let still_old = LiveProbe {
            reset_req_gen: req_gen,
            reset_done_gen: req_gen,
            ..stale_scale_probe
        };
        ctrl.poll_present_with_probe(&req_path, 102, t0 + Duration::from_millis(10), still_old);
        assert!(!ack_path.exists(), "must not ACK while render_scale is still 0.6667 instead of 0.50");

        let settled = LiveProbe { render_scale: 0.50, ..still_old };
        ctrl.poll_present_with_probe(&req_path, 103, t0 + Duration::from_millis(15), settled);
        assert!(ack_path.exists(), "must ACK once render_scale settles to 0.50");
        let ack_text = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack_text.contains("\"ok\": true"), "{ack_text}");
        assert!(ack_text.contains("\"upscaler_scale\": 0.5000"), "{ack_text}");

        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn a_native_request_with_frame_generation_acknowledges_the_native_aa_that_answers_it() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::a_native_request_with_frame_generation_acknowledges_the_native_aa_that_answers_it"),
            None,
            &[("LARP_UPSCALER", None), ("LARP_FRAME_GENERATION", None), ("LARP_XESS_FG", None)],
            || {
                let answered = |upscaler| EffectiveState {
                    upscaler,
                    upscaler_scale: 1.0,
                    fg: "2x".to_owned(),
                    ..EffectiveState::snapshot()
                };
                crate::slfg::ready_for_test();
                dlss::ask_upscaler(Some(dlss::OWN));
                let native = parse_request(r#"{"seq": 1, "arm": "native", "upscaler_scale": 0.50}"#).unwrap();
                let native = HotSwapRequest { upscaler: Some(dlss::OWN), ..native };
                assert_eq!(verify_effective(&native, &answered("native"), true), None);
                assert!(verify_effective(&native, &answered("dlss_sr"), true).unwrap().contains("upscaler mismatch"));

                crate::dlssfg::ask(1);
                assert_eq!(verify_effective(&native, &answered("dlss_sr"), true), None);
                assert!(verify_effective(&native, &answered("native"), true).unwrap().contains("upscaler mismatch"));

                dlss::ask_upscaler(Some(dlss::DLSS));
                let scaled = HotSwapRequest { upscaler: Some(dlss::DLSS), ..native };
                assert!(verify_effective(&scaled, &answered("dlss_sr"), true).unwrap().contains("upscaler_scale mismatch"));
            },
        );
    }

    #[test]
    fn streamline_fg_reports_effective_2x_and_off_and_gates_live_toggle() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = Guard;

        // Pure precedence check mirroring flicker::Generation::from_sources.
        assert_eq!(effective_fg_generated_from(true, true, 2, false, 1, false, 0), 1);
        assert_eq!(effective_fg_generated_from(true, true, 4, false, 1, false, 0), 3);
        assert_eq!(effective_fg_generated_from(true, false, 2, false, 1, false, 0), 0);
        assert_eq!(effective_fg_generated_from(true, true, 1, false, 1, false, 0), 0);
        assert_eq!(effective_fg_generated_from(false, false, 1, true, 2, false, 0), 1);
        assert_eq!(effective_fg_generated_from(false, false, 1, false, 1, true, 2), 2);
        assert_eq!(effective_fg_generated_from(false, false, 1, false, 1, false, 3), 0);

        // EffectiveState::snapshot() reflects live Streamline FG "2x" and "off" even when native dlssfg::generated_each() == 0.
        crate::slfg::testing::LIVE.set(true);
        crate::slfg::testing::set_fg_state_for_test(true, 2);
        assert_eq!(EffectiveState::snapshot().fg, "2x");
        crate::slfg::testing::set_fg_state_for_test(false, 1);
        assert_eq!(EffectiveState::snapshot().fg, "off");
        crate::slfg::testing::LIVE.set(false);

        // LiveProbe Streamline toggle 2x -> off waits until fg_generated drops to 0 before ACKing.
        let req_path = temp_req_path("slfg_toggle");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();
        std::fs::write(&req_path, r#"{"seq": 1, "arm": "fg_off", "fg": "off"}"#).unwrap();

        let slfg_on_probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            dlss_live: true,
            has_pending_reset: false,
            upscaler_mode: dlss::DLSS_RR,
            render_scale: 2.0 / 3.0,
            evaluated_count: 100,
            reset_req_gen: 1,
            reset_done_gen: 1,
            fg_generated: 1,
        };
        ctrl.poll_present_with_probe(&req_path, 100, t0, slfg_on_probe);
        assert_eq!(crate::dlssfg::asked_count(), 0, "fg=off must call dlssfg::ask(0)");
        let req_gen = dlss::reset_req_gen();
        let still_2x = LiveProbe {
            reset_req_gen: req_gen,
            reset_done_gen: req_gen,
            fg_generated: 1,
            ..slfg_on_probe
        };
        ctrl.poll_present_with_probe(&req_path, 102, t0 + Duration::from_millis(10), still_2x);
        assert!(!ack_path.exists(), "must not ACK fg=off while Streamline FG still generates frames");

        let now_off = LiveProbe { fg_generated: 0, ..still_2x };
        ctrl.poll_present_with_probe(&req_path, 103, t0 + Duration::from_millis(15), now_off);
        assert!(ack_path.exists(), "must ACK once Streamline FG stops generating");
        let ack_off = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack_off.contains("\"ok\": true"), "{ack_off}");
        assert!(ack_off.contains("\"fg\": \"off\""), "{ack_off}");

        // Toggle back off -> 2x waits until fg_generated returns to 1.
        std::fs::remove_file(&ack_path).unwrap();
        std::fs::write(&req_path, r#"{"seq": 2, "arm": "fg_2x", "fg": "2x"}"#).unwrap();
        ctrl.poll_present_with_probe(&req_path, 200, t0 + Duration::from_millis(100), now_off);
        assert_eq!(crate::dlssfg::asked_count(), 1, "fg=2x must call dlssfg::ask(1)");
        let req_gen2 = dlss::reset_req_gen();
        let still_off = LiveProbe {
            reset_req_gen: req_gen2,
            reset_done_gen: req_gen2,
            fg_generated: 0,
            ..now_off
        };
        ctrl.poll_present_with_probe(&req_path, 202, t0 + Duration::from_millis(110), still_off);
        assert!(!ack_path.exists(), "must not ACK fg=2x while Streamline FG is still off");

        let now_2x = LiveProbe { fg_generated: 1, ..still_off };
        ctrl.poll_present_with_probe(&req_path, 203, t0 + Duration::from_millis(115), now_2x);
        assert!(ack_path.exists(), "must ACK once Streamline FG resumes 2x");
        let ack_2x = std::fs::read_to_string(&ack_path).unwrap();
        assert!(ack_2x.contains("\"ok\": true"), "{ack_2x}");
        assert!(ack_2x.contains("\"fg\": \"2x\""), "{ack_2x}");

        let _ = std::fs::remove_dir_all(req_path.parent().unwrap());
    }

    #[test]
    fn a_request_with_an_rr_preset_and_a_new_scale_keeps_the_rr_preset_for_the_frame_reset() {
        const CHILD: &str = "LARP_TEST_HOT_SWAP_RR_PRESET_CHILD";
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

        set_inbox_enabled(true);
        dlss::ask_upscaler(Some(dlss::DLSS));
        dlss::ask_scale(0.5);
        dlss::ask_rr_preset(Some(dlss::RR_PRESET_D));
        dlss::resetting();

        let combined = parse_request(r#"{"seq": 1, "arm": "combined", "rr_preset": "e", "upscaler_scale": 0.75}"#).unwrap();
        apply_request(&combined);
        assert_eq!(dlss::dispatch_preset(true), dlss::RR_PRESET_D, "the pre-reset frame keeps the active RR preset");
        dlss::resetting();
        assert_eq!(dlss::dispatch_preset(true), dlss::RR_PRESET_E);

        let live = parse_request(r#"{"seq": 2, "arm": "live", "rr_preset": "f"}"#).unwrap();
        apply_request(&live);
        assert_eq!(dlss::dispatch_preset(true), dlss::RR_PRESET_F, "with no frame reset pending the RR preset applies live");
    }

    #[test]
    fn rr_preset_requests_acknowledge_the_effective_preset_after_reset() {
        const CHILD: &str = "LARP_TEST_HOT_SWAP_RR_ACK_CHILD";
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

        let req_path = temp_req_path("rr_preset_ack");
        let ack_path = ack_path_for(&req_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();
        let mut probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            dlss_live: true,
            upscaler_mode: dlss::DLSS_RR,
            evaluated_count: 1,
            ..LiveProbe::now()
        };

        for (seq, requested, raw, effective) in [
            (1, "f", dlss::RR_PRESET_F, "f"),
            (2, "default", dlss::RR_PRESET_DEFAULT, "e"),
            (3, "e", dlss::RR_PRESET_E, "e"),
        ] {
            std::fs::write(
                &req_path,
                format!(r#"{{"seq": {seq}, "arm": "rr_preset", "rr_preset": "{requested}"}}"#),
            )
            .unwrap();
            let present = 10 * seq;
            let now = t0 + Duration::from_millis(100 * seq);
            ctrl.poll_present_with_probe(&req_path, present, now, probe);
            assert_eq!(dlss::dispatch_preset(true), raw);
            probe.reset_req_gen = dlss::reset_req_gen();
            ctrl.poll_present_with_probe(&req_path, present + MIN_SETTLE_PRESENTS, now, probe);
            assert!(!ack_path.exists(), "{requested} ACK preceded the reset");

            probe.reset_done_gen = probe.reset_req_gen;
            ctrl.poll_present_with_probe(&req_path, present + MIN_SETTLE_PRESENTS + 1, now, probe);
            let ack = std::fs::read_to_string(&ack_path).unwrap();
            assert!(ack.contains(r#""ok": true"#), "{ack}");
            assert!(ack.contains(&format!(r#""rr_preset": "{effective}""#)), "{ack}");
            std::fs::remove_file(&ack_path).unwrap();
        }

        std::fs::remove_dir_all(req_path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_retired_raw_key_is_refused_by_name() {
        for key in ["rr_raw", "rr_raw_keep", "rr_raw_guides", "rr_raw_specmv"] {
            let error = parse_request(&format!(r#"{{"seq": 7, "arm": "old", "{key}": 1}}"#)).unwrap_err();
            assert_eq!((error.seq, error.message), (7, format!("unknown field {key:?}")));
        }
    }
}
