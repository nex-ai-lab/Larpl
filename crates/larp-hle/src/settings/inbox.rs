//! Opt-in 1-boot live settings cycler (`LARP_SETTINGS_INBOX`).
//!
//! When `LARP_SETTINGS_INBOX` is unset or empty:
//! - [`start`] is a `OnceLock` no-op (zero threads, zero allocations).
//! - [`poll_present`] exits after a single relaxed `AtomicBool` load.
//! - `LARP_SETTINGS_INBOX` intentionally does **not** trigger `bench_mode()`, so live
//!   settings and launcher/guardrail checks execute the real `OverlaySettings` paths.
//!
//! When `LARP_SETTINGS_INBOX=<path>` is non-empty:
//! - A background thread (`larp-settings-inbox`) polls `<path>` every 100 ms, reads its
//!   UTF-8 text, removes `<path>` immediately (retrying transient Windows sharing
//!   violations), parses directives and `key = value` lines, and enqueues the batch onto
//!   an internal mailbox.
//! - On the engine/present thread ([`poll_present`]), each batch is applied safely through
//!   `OverlaySettings` / `State` / `larp_gpu::hot_swap` without writing `lmb.toml` unless
//!   `@persist = true`.
//! - If any key triggered a reset (`When::FrameReset` or reset-bearing `diag.*`),
//!   [`poll_present`] waits across subsequent presents (at least 2 presents, up to
//!   `@settle_timeout_ms`, default 6000 ms) for reset/upscaler/FG/raw settle before
//!   atomically writing `<path>.done.tmp` -> `<path>.done` (`larp.settings_inbox.v1` JSON)
//!   and updating [`last_inbox_seq`].

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use larp_game::settings::When as EngineWhen;
use larp_gpu::dlss;
use larp_gpu::hot_swap::{self, LiveProbe};
use larp_gpu::mv_flicker;
use larp_gpu::rrdecode;
use larp_gpu::rrhit;
use larp_gpu::sampler;
use larp_ingame_ui::SettingId as UiSettingId;
use larp_ingame_ui::settings::value as ui_value;
use larp_settings_core::presets::{BUILTIN_PRESETS, apply_preset};
use larp_settings_core::registry::{BlockKind, Kind, RAW_BLOCK_REGISTRY, REGISTRY, RawBlockDef, SettingDef, SettingId as CoreId, When as CoreWhen};
use larp_settings_core::toml::{LmbValue, parse_tolerant_bool};

use super::overlay;
use super::{State, lmb_config, state, store};
use crate::modules::gameinput::mouse;
use crate::rtultra::ReflectionRate;

pub const SCHEMA: &str = "larp.settings_inbox.v1";
pub const ENV_VAR: &str = "LARP_SETTINGS_INBOX";

const POLL_INTERVAL: Duration = Duration::from_millis(100);
const DEFAULT_SETTLE_TIMEOUT_MS: u64 = 6_000;
const MIN_SETTLE_PRESENTS: u64 = 2;
const MAX_INBOX_BYTES: u64 = 256 * 1024;
const IO_RETRY_ATTEMPTS: usize = 10;
const IO_RETRY_DELAY: Duration = Duration::from_millis(10);

static INBOX_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static STARTED: Once = Once::new();
static LAST_INBOX_SEQ: AtomicU64 = AtomicU64::new(0);
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
static MAILBOX: OnceLock<Mutex<VecDeque<ParsedBatch>>> = OnceLock::new();
static CONTROLLER: OnceLock<Mutex<Controller>> = OnceLock::new();

#[derive(Clone)]
pub struct WarpReadback {
    pub ticks_run: u32,
    pub stage: &'static str,
    pub ped: Option<[u64; 2]>,
    pub ped_exists: Option<bool>,
    pub interior_id: Option<u64>,
    pub interior_ready: Option<bool>,
    pub collision_ready: Option<bool>,
    pub pos_err: Option<f32>,
    pub cam_rendering: Option<bool>,
    pub cam_pos: Option<[f32; 3]>,
    pub cam_rot: Option<[f32; 3]>,
    pub target_rot: Option<[f32; 3]>,
    pub view_err: Option<f32>,
    pub script_placed: bool,
    pub room_key: Option<u32>,
}

impl Default for WarpReadback {
    fn default() -> Self {
        Self {
            ticks_run: 0,
            stage: "waiting_for_script_tick",
            ped: None,
            ped_exists: None,
            interior_id: None,
            interior_ready: None,
            collision_ready: None,
            pos_err: None,
            cam_rendering: None,
            cam_pos: None,
            cam_rot: None,
            target_rot: None,
            view_err: None,
            script_placed: false,
            room_key: None,
        }
    }
}

impl WarpReadback {
    fn failure(&self, reason: &str) -> WarpFailure {
        let detail = serde_json::json!({
            "ticks_run": self.ticks_run, "stage": self.stage, "ped": self.ped,
            "ped_exists": self.ped_exists, "interior_id": self.interior_id,
            "interior_ready": self.interior_ready, "collision_ready": self.collision_ready,
            "pos_err": self.pos_err, "cam_rendering": self.cam_rendering,
            "cam_pos": self.cam_pos, "cam_rot": self.cam_rot, "target_rot": self.target_rot,
            "view_err": self.view_err,
            "script_placed": self.script_placed, "room_key": self.room_key,
        });
        WarpFailure { error: format!("{reason} at {}: {detail}", self.stage), detail }
    }
}

#[derive(Clone)]
struct WarpFailure {
    error: String,
    detail: serde_json::Value,
}

type WarpResult = Result<serde_json::Value, WarpFailure>;

#[derive(Default)]
struct WarpStatus {
    readback: WarpReadback,
    result: Option<WarpResult>,
}

#[derive(Clone)]
pub struct WarpTicket {
    deadline: Instant,
    status: Arc<Mutex<WarpStatus>>,
}

impl WarpTicket {
    pub fn new(deadline: Instant) -> Self {
        Self { deadline, status: Arc::new(Mutex::new(WarpStatus::default())) }
    }

    pub fn expired(&self, now: Instant) -> bool {
        now >= self.deadline
    }

    pub fn publish(
        &self,
        now: Instant,
        readback: &WarpReadback,
        result: Result<Option<serde_json::Value>, String>,
    ) -> Option<bool> {
        let mut status = self.status.lock().unwrap_or_else(|error| error.into_inner());
        if status.result.is_none() {
            status.readback = readback.clone();
            status.result = if self.expired(now) {
                Some(Err(status.readback.failure("warp timed out")))
            } else {
                match result {
                    Ok(detail) => detail.map(Ok),
                    Err(reason) => Some(Err(status.readback.failure(&reason))),
                }
            };
        }
        status.result.as_ref().map(Result::is_ok)
    }

    fn poll(&self, now: Instant) -> Option<WarpResult> {
        let mut status = self.status.lock().unwrap_or_else(|error| error.into_inner());
        if status.result.is_none() && self.expired(now) {
            status.result = Some(Err(status.readback.failure("warp timed out")));
        }
        status.result.clone()
    }
}

type BeginWarp = fn(&str, bool, Duration) -> Result<WarpTicket, String>;
static WARP: OnceLock<BeginWarp> = OnceLock::new();
static REFLECTION_COUNTERS: OnceLock<fn(bool) -> serde_json::Value> = OnceLock::new();

pub fn install_warp(begin: BeginWarp) {
    let _ = WARP.set(begin);
}

pub fn install_reflection_counters(snapshot: fn(bool) -> serde_json::Value) {
    let _ = REFLECTION_COUNTERS.set(snapshot);
}


fn inbox_path() -> Option<&'static Path> {
    INBOX_PATH
        .get_or_init(|| {
            std::env::var_os("LARP_SETTINGS_INBOX")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

fn mailbox() -> &'static Mutex<VecDeque<ParsedBatch>> {
    MAILBOX.get_or_init(|| Mutex::new(VecDeque::new()))
}

fn controller() -> &'static Mutex<Controller> {
    CONTROLLER.get_or_init(|| Mutex::new(Controller::new()))
}

/// Last inbox batch sequence number settled and written to `.done` (`0` if none yet).
pub fn last_inbox_seq() -> u64 {
    LAST_INBOX_SEQ.load(Ordering::Relaxed)
}

/// Returns `<path>.done` for an inbox path `<path>`.
pub fn done_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".done");
    PathBuf::from(os)
}

/// Alias for [`done_path_for`] (keeps `dd205c6` callers compatible).
pub fn done_path(path: &Path) -> PathBuf {
    done_path_for(path)
}

fn done_tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".done.tmp");
    PathBuf::from(os)
}

fn processing_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".processing");
    PathBuf::from(os)
}

/// Starts the background `larp-settings-inbox` polling thread if `LARP_SETTINGS_INBOX`
/// is set and non-empty. Completely zero-cost no-op when unset.
pub fn start() {
    let Some(path) = inbox_path() else {
        return;
    };
    STARTED.call_once(|| {
        STOP.store(false, Ordering::Release);
        ENABLED.store(true, Ordering::Release);
        hot_swap::set_inbox_enabled(true);
        let poll_path = path.to_path_buf();
        if let Err(err) = std::thread::Builder::new()
            .name("larp-settings-inbox".to_owned())
            .spawn(move || poll_loop(poll_path))
        {
            tracing::warn!(error = %err, "settings_inbox: failed to spawn polling thread");
            ENABLED.store(false, Ordering::Release);
            hot_swap::set_inbox_enabled(false);
        } else {
            tracing::info!(path = %path.display(), "settings_inbox: polling thread started");
        }
    });
}

/// Alias for [`start`] called from `settings::load()`. Idempotent via `STARTED: Once`.
pub fn start_if_configured() {
    start();
}

/// Signals the background inbox polling thread to exit cleanly on shutdown.
pub fn stop() {
    STOP.store(true, Ordering::Release);
}

/// Called once per present on the engine/present thread.
/// Zero-overhead single relaxed atomic check when `LARP_SETTINGS_INBOX` is unset.
#[inline]
pub fn poll_present() {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(path) = inbox_path() else {
        return;
    };
    let present_seq = PRESENT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    let audit_dirty = {
        let mut ctrl = controller().lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = state();
        ctrl.poll_present_with(path, present_seq, Instant::now(), LiveProbe::now(), guard.as_mut(), || {
            mailbox().lock().unwrap_or_else(|e| e.into_inner()).pop_front()
        })
    };
    if audit_dirty {
        super::audit::changed();
    }
}

fn poll_loop(path: PathBuf) {
    while !STOP.load(Ordering::Acquire) {
        if let Some(batch) = try_consume_file(&path) {
            mailbox().lock().unwrap_or_else(|e| e.into_inner()).push_back(batch);
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

enum ClaimError {
    NotFound,
    Io(std::io::Error),
}

fn claim_file_with_retry(src: &Path, dst: &Path) -> Result<(), ClaimError> {
    for attempt in 0..IO_RETRY_ATTEMPTS {
        match replace_file(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => return Err(ClaimError::NotFound),
            Err(err) if is_transient_io_err(&err) && attempt + 1 < IO_RETRY_ATTEMPTS => {
                std::thread::sleep(IO_RETRY_DELAY);
            }
            Err(err) => return Err(ClaimError::Io(err)),
        }
    }
    Err(ClaimError::Io(std::io::Error::new(
        ErrorKind::PermissionDenied,
        "sharing violation claiming inbox file",
    )))
}

fn try_consume_file(path: &Path) -> Option<ParsedBatch> {
    let processing = processing_path_for(path);
    match claim_file_with_retry(path, &processing) {
        Ok(()) => {}
        Err(ClaimError::NotFound) => return None,
        Err(ClaimError::Io(err)) => {
            tracing::debug!(path = %path.display(), error = %err, "settings_inbox: transient claim error");
            return None;
        }
    }
    let raw = match read_capped_with_retry(&processing, MAX_INBOX_BYTES) {
        Ok(bytes) => bytes,
        Err(ReadError::NotFound) => return None,
        Err(ReadError::TooLarge) => {
            if let Err(err) = remove_file_with_retry(&processing) {
                tracing::warn!(path = %processing.display(), error = %err, "settings_inbox: failed to remove oversized processing file");
            }
            return Some(ParsedBatch::file_error(format!(
                "inbox file exceeds {MAX_INBOX_BYTES} byte limit"
            )));
        }
        Err(ReadError::Io(err)) => {
            tracing::warn!(path = %processing.display(), error = %err, "settings_inbox: failed to read claimed inbox file");
            if let Err(rm_err) = remove_file_with_retry(&processing) {
                tracing::warn!(path = %processing.display(), error = %rm_err, "settings_inbox: failed to remove unreadable processing file");
            }
            return Some(ParsedBatch::file_error(format!("failed to read inbox file: {err}")));
        }
    };
    if let Err(err) = remove_file_with_retry(&processing) {
        tracing::warn!(path = %processing.display(), error = %err, "settings_inbox: failed to remove processing file");
    }
    match String::from_utf8(raw) {
        Ok(text) => Some(parse_batch(&text)),
        Err(err) => Some(ParsedBatch::file_error(format!("inbox file is not valid UTF-8: {err}"))),
    }
}

enum ReadError {
    NotFound,
    TooLarge,
    Io(std::io::Error),
}

fn is_transient_io_err(err: &std::io::Error) -> bool {
    matches!(err.kind(), ErrorKind::PermissionDenied) || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

fn read_capped_with_retry(path: &Path, limit: u64) -> Result<Vec<u8>, ReadError> {
    for attempt in 0..IO_RETRY_ATTEMPTS {
        match std::fs::File::open(path) {
            Ok(file) => {
                let mut buf = Vec::new();
                match file.take(limit + 1).read_to_end(&mut buf) {
                    Ok(_) => {
                        if buf.len() as u64 > limit {
                            return Err(ReadError::TooLarge);
                        }
                        return Ok(buf);
                    }
                    Err(err) if is_transient_io_err(&err) && attempt + 1 < IO_RETRY_ATTEMPTS => {
                        std::thread::sleep(IO_RETRY_DELAY);
                    }
                    Err(err) => return Err(ReadError::Io(err)),
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => return Err(ReadError::NotFound),
            Err(err) if is_transient_io_err(&err) && attempt + 1 < IO_RETRY_ATTEMPTS => {
                std::thread::sleep(IO_RETRY_DELAY);
            }
            Err(err) => return Err(ReadError::Io(err)),
        }
    }
    Err(ReadError::Io(std::io::Error::new(
        ErrorKind::PermissionDenied,
        "sharing violation reading inbox file",
    )))
}

fn remove_file_with_retry(path: &Path) -> std::io::Result<()> {
    for attempt in 0..IO_RETRY_ATTEMPTS {
        match std::fs::remove_file(path) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
            Err(err) if is_transient_io_err(&err) && attempt + 1 < IO_RETRY_ATTEMPTS => {
                std::thread::sleep(IO_RETRY_DELAY);
            }
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        ErrorKind::PermissionDenied,
        "exhausted retries removing inbox file",
    ))
}

fn write_done_atomic(inbox_path: &Path, json: &str) -> std::io::Result<()> {
    let tmp = done_tmp_path_for(inbox_path);
    let dst = done_path_for(inbox_path);
    std::fs::write(&tmp, json.as_bytes())?;
    for attempt in 0..IO_RETRY_ATTEMPTS {
        match replace_file(&tmp, &dst) {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_io_err(&err) && attempt + 1 < IO_RETRY_ATTEMPTS => {
                std::thread::sleep(IO_RETRY_DELAY);
            }
            Err(err) => return Err(err),
        }
    }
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
    // SAFETY: NUL-terminated UTF-16 paths valid for the duration of MoveFileExW.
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
// Parsing & key resolution
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParsedEntry {
    pub raw_key: String,
    pub requested: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParsedBatch {
    pub seq: Option<u64>,
    pub persist: bool,
    pub settle_timeout_ms: u64,
    pub entries: Vec<ParsedEntry>,
    pub pre_errors: Vec<SettingResult>,
}

impl ParsedBatch {
    fn file_error(msg: String) -> Self {
        Self {
            seq: None,
            persist: false,
            settle_timeout_ms: DEFAULT_SETTLE_TIMEOUT_MS,
            entries: Vec::new(),
            pre_errors: vec![SettingResult::bad("@file", "", msg)],
        }
    }
}

fn strip_matching_quotes(s: &str) -> &str {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

/// Parses an inbox payload into directives (`@seq`, `@persist`, `@settle_timeout_ms`)
/// and `key = value` entries. Blank lines and `#` comment lines are ignored.
pub(crate) fn parse_batch(text: &str) -> ParsedBatch {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut batch = ParsedBatch {
        seq: None,
        persist: false,
        settle_timeout_ms: DEFAULT_SETTLE_TIMEOUT_MS,
        entries: Vec::new(),
        pre_errors: Vec::new(),
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            batch.pre_errors.push(SettingResult::bad(
                line,
                "",
                "invalid syntax: expected 'key = value'",
            ));
            continue;
        };
        let key = lhs.trim();
        let val = strip_matching_quotes(rhs);
        if key.is_empty() {
            batch.pre_errors.push(SettingResult::bad(
                "",
                val,
                "invalid syntax: empty key before '='",
            ));
            continue;
        }
        if let Some(directive) = key.strip_prefix('@') {
            match directive.to_ascii_lowercase().as_str() {
                "seq" => match val.parse::<u64>() {
                    Ok(n) => batch.seq = Some(n),
                    Err(_) => batch.pre_errors.push(SettingResult::bad(
                        "@seq",
                        val,
                        format!("invalid @seq integer: {val:?}"),
                    )),
                },
                "persist" => match parse_tolerant_bool(val) {
                    Some(b) => batch.persist = b,
                    None => batch.pre_errors.push(SettingResult::bad(
                        "@persist",
                        val,
                        format!("invalid @persist boolean: {val:?} (expected true or false)"),
                    )),
                },
                "settle_timeout_ms" => match val.parse::<u64>() {
                    Ok(ms) => batch.settle_timeout_ms = ms,
                    Err(_) => batch.pre_errors.push(SettingResult::bad(
                        "@settle_timeout_ms",
                        val,
                        format!("invalid @settle_timeout_ms integer: {val:?}"),
                    )),
                },
                other => batch.pre_errors.push(SettingResult::bad(
                    format!("@{other}"),
                    val,
                    format!("unknown directive '@{other}'"),
                )),
            }
            continue;
        }
        batch.entries.push(ParsedEntry {
            raw_key: key.to_owned(),
            requested: val.to_owned(),
        });
    }

    batch
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DiagKey {
    ReloadPtShaders,
    Counters,
    Warp,
    WarpJson,
    RrPreset,
    RrMask,
    RrHitDistance,
    RrHitFilter,
    MvFlicker,
    SkipPipelines,
    RrReflectionCut,
    RrFullRate,
    PtRealBounce,
    PtUncappedLights,
    RrSpecularMotion,
    RrGlassCut,
    RrWaterCut,
    RrExposureKnee,
    RtaoHalfRes,
    PtBounceFullEstimator,
    PtRetireProbeResolve,
    PtSunStats,
    PtPlantShadows,
    PtReservoirs,
    PtRadianceCache,
    PtGiOnly,
}

impl DiagKey {
    #[cfg(test)]
    pub const ALL: [Self; 26] = [
        Self::ReloadPtShaders,
        Self::Counters,
        Self::Warp,
        Self::WarpJson,
        Self::RrPreset,
        Self::RrMask,
        Self::RrHitDistance,
        Self::RrHitFilter,
        Self::MvFlicker,
        Self::SkipPipelines,
        Self::RrReflectionCut,
        Self::RrFullRate,
        Self::PtRealBounce,
        Self::PtUncappedLights,
        Self::RrSpecularMotion,
        Self::RrGlassCut,
        Self::RrWaterCut,
        Self::RrExposureKnee,
        Self::RtaoHalfRes,
        Self::PtBounceFullEstimator,
        Self::PtRetireProbeResolve,
        Self::PtSunStats,
        Self::PtPlantShadows,
        Self::PtReservoirs,
        Self::PtRadianceCache,
        Self::PtGiOnly,
    ];

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::ReloadPtShaders => "diag.reload_pt_shaders",
            Self::Counters => "diag.counters",
            Self::Warp => "diag.warp",
            Self::WarpJson => "diag.warp_json",
            Self::RrPreset => "diag.rr_preset",
            Self::RrMask => "diag.rr_mask",
            Self::RrHitDistance => "diag.rr_hit_distance",
            Self::RrHitFilter => "diag.rr_hit_filter",
            Self::MvFlicker => "diag.mv_flicker",
            Self::SkipPipelines => "diag.skip_pipelines",
            Self::RrReflectionCut => "diag.rr_reflection_cut",
            Self::RrFullRate => "diag.rr_full_rate",
            Self::PtRealBounce => "diag.pt_real_bounce",
            Self::PtUncappedLights => "diag.pt_uncapped_lights",
            Self::RrSpecularMotion => "diag.rr_specular_motion",
            Self::RrGlassCut => "diag.rr_glass_cut",
            Self::RrWaterCut => "diag.rr_water_cut",
            Self::RrExposureKnee => "diag.rr_exposure_knee",
            Self::RtaoHalfRes => "diag.rtao_half_res",
            Self::PtBounceFullEstimator => "diag.pt_bounce_full_estimator",
            Self::PtRetireProbeResolve => "diag.pt_retire_probe_resolve",
            Self::PtSunStats => "diag.pt_sun_stats",
            Self::PtPlantShadows => "diag.pt_plant_shadows",
            Self::PtReservoirs => "diag.pt_reservoirs",
            Self::PtRadianceCache => "diag.pt_radiance_cache",
            Self::PtGiOnly => "diag.pt_gi_only",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        let lower = key.trim().to_ascii_lowercase();
        let short = lower.strip_prefix("diag.").unwrap_or(&lower);
        match short {
            "reload_pt_shaders" => Some(Self::ReloadPtShaders),
            "counters" => Some(Self::Counters),
            "warp" => Some(Self::Warp),
            "warp_json" => Some(Self::WarpJson),
            "rr_preset" => Some(Self::RrPreset),
            "rr_mask" => Some(Self::RrMask),
            "rr_hit_distance" => Some(Self::RrHitDistance),
            "rr_hit_filter" => Some(Self::RrHitFilter),
            "mv_flicker" => Some(Self::MvFlicker),
            "skip_pipelines" => Some(Self::SkipPipelines),
            "rr_reflection_cut" => Some(Self::RrReflectionCut),
            "rr_full_rate" => Some(Self::RrFullRate),
            "pt_real_bounce" => Some(Self::PtRealBounce),
            "pt_uncapped_lights" => Some(Self::PtUncappedLights),
            "rr_specular_motion" => Some(Self::RrSpecularMotion),
            "rr_glass_cut" => Some(Self::RrGlassCut),
            "rr_water_cut" => Some(Self::RrWaterCut),
            "rr_exposure_knee" => Some(Self::RrExposureKnee),
            "rtao_half_res" => Some(Self::RtaoHalfRes),
            "pt_bounce_full_estimator" => Some(Self::PtBounceFullEstimator),
            "pt_retire_probe_resolve" => Some(Self::PtRetireProbeResolve),
            "pt_sun_stats" => Some(Self::PtSunStats),
            "pt_plant_shadows" => Some(Self::PtPlantShadows),
            "pt_reservoirs" => Some(Self::PtReservoirs),
            "pt_radiance_cache" => Some(Self::PtRadianceCache),
            "pt_gi_only" => Some(Self::PtGiOnly),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ResolvedKey {
    Registry(&'static SettingDef),
    RawBlock(&'static RawBlockDef),
    Preset,
    Diag(DiagKey),
    Ambiguous,
    Unknown,
}

pub(crate) fn resolve_key(raw: &str) -> ResolvedKey {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("graphics_preset") {
        return ResolvedKey::Preset;
    }
    if let Some((section, key)) = trimmed.split_once('.') {
        if section.eq_ignore_ascii_case("diag") {
            return DiagKey::from_key(trimmed).map_or(ResolvedKey::Unknown, ResolvedKey::Diag);
        }
        if section.eq_ignore_ascii_case("raw_block") {
            return RAW_BLOCK_REGISTRY
                .iter()
                .find(|raw_def| raw_def.key.eq_ignore_ascii_case(key))
                .map_or(ResolvedKey::Unknown, ResolvedKey::RawBlock);
        }
        return REGISTRY
            .iter()
            .find(|def| def.section.eq_ignore_ascii_case(section) && def.key.eq_ignore_ascii_case(key))
            .map_or(ResolvedKey::Unknown, ResolvedKey::Registry);
    }

    let diag = DiagKey::from_key(trimmed);
    let mut found: Option<&'static SettingDef> = None;
    for def in REGISTRY {
        if def.key.eq_ignore_ascii_case(trimmed) {
            if found.is_some() || diag.is_some() {
                return ResolvedKey::Ambiguous;
            }
            found = Some(def);
        }
    }
    if let Some(d) = diag {
        return ResolvedKey::Diag(d);
    }
    found.map_or(ResolvedKey::Unknown, ResolvedKey::Registry)
}

// ---------------------------------------------------------------------------
// Results & JSON serialization (`larp.settings_inbox.v1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ApplyStatus {
    Now,
    Reset,
    Start,
    Bad,
}

impl ApplyStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Now => "now",
            Self::Reset => "reset",
            Self::Start => "start",
            Self::Bad => "bad",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SettingResult {
    pub key: String,
    pub requested: String,
    pub status: ApplyStatus,
    pub effective: Option<String>,
    pub error: Option<String>,
    pub detail: Option<serde_json::Value>,
}

impl SettingResult {
    fn ok(key: impl Into<String>, requested: impl Into<String>, status: ApplyStatus, effective: Option<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status,
            effective,
            error: None,
            detail: None,
        }
    }

    fn start(key: impl Into<String>, requested: impl Into<String>, effective: Option<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status: ApplyStatus::Start,
            effective,
            error: None,
            detail: None,
        }
    }

    fn bad(key: impl Into<String>, requested: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status: ApplyStatus::Bad,
            effective: None,
            error: Some(error.into()),
            detail: None,
        }
    }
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

fn push_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

pub(crate) fn format_done_json(
    seq: u64,
    pid: u32,
    applied_ms: u64,
    reset_count: u64,
    settled: bool,
    results: &[SettingResult],
) -> String {
    let mut out = String::with_capacity(256 + results.len() * 96);
    out.push_str("{\n  \"schema\": ");
    push_json_str(&mut out, SCHEMA);
    let _ = write!(
        out,
        ",\n  \"seq\": {seq},\n  \"pid\": {pid},\n  \"applied_ms\": {applied_ms},\n  \"reset_count\": {reset_count},\n  \"settled\": {},\n  \"results\": [",
        if settled { "true" } else { "false" }
    );
    for (idx, item) in results.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"key\": ");
        push_json_str(&mut out, &item.key);
        out.push_str(", \"requested\": ");
        push_json_str(&mut out, &item.requested);
        out.push_str(", \"status\": ");
        push_json_str(&mut out, item.status.as_str());
        out.push_str(", \"effective\": ");
        push_json_opt_str(&mut out, item.effective.as_deref());
        out.push_str(", \"error\": ");
        push_json_opt_str(&mut out, item.error.as_deref());
        if let Some(detail) = item.detail.as_ref() {
            let _ = write!(out, ", \"detail\": {detail}");
        }
        out.push('}');
    }
    if !results.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

// ---------------------------------------------------------------------------
// Settle state machine & controller
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(super) struct ResetExpectations {
    pub(super) any_reset: bool,
    expect_upscaler_reset: bool,
    expect_dlss_reset: bool,
    target_upscaler: Option<u32>,
    expected_fg: Option<u32>,
    expect_block_reset: bool,
    expect_pt_switch: bool,
    expect_bvh_tier: bool,
    expect_reflection_rate: bool,
    expect_pane_rates: bool,
    warp: Option<WarpTicket>,
    warp_requested: bool,
    warp_timeout: Duration,
}

impl ResetExpectations {
    fn title_reset_taken(&self) -> bool {
        (!self.expect_pt_switch || !larp_gpu::pt::switch_pending())
            && (!self.expect_bvh_tier || super::bvh_tier_settled())
            && (!self.expect_reflection_rate || !crate::rtultra::reflection_rate_pending())
            && (!self.expect_pane_rates || !(0..crate::rtultra::PANES).any(crate::rtultra::pane_rate_pending))
    }
}

struct PendingDone {
    seq: u64,
    started_at: Instant,
    settle_timeout: Duration,
    ready_present_seq: Option<u64>,
    required_reset_gen: u64,
    upscaler_switch_observed: bool,
    warp_succeeded: bool,
    expect: ResetExpectations,
    results: Vec<SettingResult>,
}

struct DeferredBatch {
    batch: ParsedBatch,
    seq: u64,
    queued_at: Instant,
}

fn batch_requires_state(batch: &ParsedBatch) -> bool {
    batch.entries.iter().any(|entry| match resolve_key(&entry.raw_key) {
        ResolvedKey::Registry(def) => {
            if entry.raw_key.trim().eq_ignore_ascii_case("preset") && is_builtin_preset(&entry.requested) {
                return false;
            }
            let norm = normalize_registry_value(def, &entry.requested);
            def.accepts(&norm) && def.when != CoreWhen::Restart
        }
        ResolvedKey::Diag(diag) => diag == DiagKey::PtGiOnly,
        ResolvedKey::RawBlock(_) | ResolvedKey::Preset | ResolvedKey::Unknown | ResolvedKey::Ambiguous => false,
    })
}

struct Controller {
    next_auto_seq: u64,
    deferred: Option<DeferredBatch>,
    pending: Option<PendingDone>,
    unwritten_done: Option<String>,
}

impl Controller {
    fn new() -> Self {
        Self {
            next_auto_seq: 0,
            deferred: None,
            pending: None,
            unwritten_done: None,
        }
    }

    fn poll_present_with<F>(
        &mut self,
        path: &Path,
        present_seq: u64,
        now: Instant,
        probe: LiveProbe,
        mut state: Option<&mut State>,
        mut next_batch: F,
    ) -> bool
    where
        F: FnMut() -> Option<ParsedBatch>,
    {
        if let Some(json) = self.unwritten_done.as_deref() {
            match write_done_atomic(path, json) {
                Ok(()) => self.unwritten_done = None,
                Err(err) => {
                    tracing::debug!(path = %path.display(), error = %err, "settings_inbox: retrying .done write");
                    return false;
                }
            }
        }

        if self.pending.is_some() {
            let had_pending = self.pending.is_some();
            self.advance_pending(path, present_seq, now, probe);
            return had_pending && self.pending.is_none();
        }

        let (batch, seq, queued_at, timed_out_waiting_init) = if let Some(def) = self.deferred.as_ref() {
            if state.is_some() {
                let d = self.deferred.take().unwrap();
                (d.batch, d.seq, d.queued_at, false)
            } else if now.saturating_duration_since(def.queued_at)
                >= Duration::from_millis(def.batch.settle_timeout_ms)
            {
                let d = self.deferred.take().unwrap();
                (d.batch, d.seq, d.queued_at, true)
            } else {
                return false;
            }
        } else {
            let Some(batch) = next_batch() else {
                return false;
            };
            let seq = match batch.seq {
                Some(n) => {
                    self.next_auto_seq = self.next_auto_seq.max(n);
                    n
                }
                None => {
                    self.next_auto_seq = self.next_auto_seq.saturating_add(1);
                    self.next_auto_seq
                }
            };
            let needs_state = state.is_none() && batch_requires_state(&batch);
            if needs_state && batch.settle_timeout_ms > 0 {
                self.deferred = Some(DeferredBatch {
                    batch,
                    seq,
                    queued_at: now,
                });
                return false;
            }
            (batch, seq, now, needs_state)
        };

        let (results, expect) = apply_batch(&batch, state.as_deref_mut());

        if !expect.any_reset && expect.warp.is_none() {
            let applied_ms = now
                .saturating_duration_since(queued_at)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64;
            let reset_count = dlss::reset_count();
            let settled = !timed_out_waiting_init && !expect.warp_requested;
            LAST_INBOX_SEQ.store(seq, Ordering::Release);
            let json = format_done_json(seq, std::process::id(), applied_ms, reset_count, settled, &results);
            self.write_or_queue_done(path, json);
            return true;
        }

        let target_own = expect.target_upscaler.unwrap_or(probe.upscaler_mode) == dlss::OWN;
        let expect_dlss_reset = expect.expect_dlss_reset && !target_own;
        let required_reset_gen = if expect_dlss_reset {
            dlss::request_reset()
        } else {
            0
        };

        self.pending = Some(PendingDone {
            seq,
            started_at: now,
            settle_timeout: Duration::from_millis(batch.settle_timeout_ms),
            ready_present_seq: probe.world_live.then_some(present_seq),
            required_reset_gen,
            upscaler_switch_observed: !expect.expect_upscaler_reset,
            warp_succeeded: !expect.warp_requested,
            expect: ResetExpectations {
                expect_dlss_reset,
                ..expect
            },
            results,
        });
        true
    }

    fn advance_pending(&mut self, path: &Path, present_seq: u64, now: Instant, probe: LiveProbe) {
        let mut finished: Option<bool> = None;
        if let Some(pending) = self.pending.as_mut() {
            let elapsed = now.saturating_duration_since(pending.started_at);
            let timed_out = elapsed >= pending.settle_timeout;

            if let Some(warp) = pending.expect.warp.as_ref() {
                let Some(result) = warp.poll(now) else {
                    return;
                };
                pending.expect.warp = None;
                if let Some(item) = pending.results.iter_mut().find(|item| {
                    item.status == ApplyStatus::Start && matches!(item.key.as_str(), "diag.warp" | "diag.warp_json")
                }) {
                    match result {
                        Ok(detail) => {
                            item.status = ApplyStatus::Now;
                            item.effective = Some("settled".into());
                            item.detail = Some(detail);
                            pending.warp_succeeded = true;
                        }
                        Err(error) => {
                            item.status = ApplyStatus::Bad;
                            item.error = Some(error.error);
                            item.detail = Some(error.detail);
                        }
                    }
                }
            }
            if !pending.expect.any_reset {
                finished = Some(pending.warp_succeeded);
            }

            if finished.is_none() && pending.ready_present_seq.is_none() {
                if probe.world_live {
                    pending.ready_present_seq = Some(present_seq);
                } else if timed_out {
                    finished = Some(false);
                } else {
                    return;
                }
            }

            if finished.is_none() {
                let waited = present_seq.saturating_sub(pending.ready_present_seq.unwrap());
                if waited >= MIN_SETTLE_PRESENTS {
                    let title_reset_taken = pending.expect.title_reset_taken();
                    if !probe.live_gpu {
                        let block_settled =
                            !pending.expect.expect_block_reset || !super::QUEUED.load(Ordering::Acquire);
                        if block_settled && title_reset_taken {
                            finished = Some(true);
                        } else if timed_out {
                            finished = Some(false);
                        }
                    } else {
                        let upscaler_settled = !pending.expect.expect_upscaler_reset
                            || !probe.dlss_live
                            || !probe.has_pending_reset;
                        if upscaler_settled && !pending.upscaler_switch_observed {
                            pending.upscaler_switch_observed = true;
                            pending.required_reset_gen = pending.required_reset_gen.max(probe.reset_req_gen);
                        }
                        let reset_settled = !pending.expect.expect_dlss_reset
                            || probe.upscaler_mode == dlss::OWN
                            || probe.evaluated_count == 0
                            || (pending.upscaler_switch_observed
                                && probe.reset_done_gen >= pending.required_reset_gen);
                        let fg_settled = pending
                            .expect
                            .expected_fg
                            .is_none_or(|want| probe.fg_generated == want);
                        let block_settled =
                            !pending.expect.expect_block_reset || !super::QUEUED.load(Ordering::Acquire);
                        if upscaler_settled
                            && reset_settled
                            && fg_settled
                            && block_settled
                            && title_reset_taken
                        {
                            finished = Some(true);
                        } else if timed_out {
                            finished = Some(false);
                        }
                    }
                } else if timed_out {
                    finished = Some(false);
                }
            }
        }

        let Some(settled) = finished else {
            return;
        };
        let Some(mut pending) = self.pending.take() else {
            return;
        };
        refresh_post_settle_effective(&mut pending.results);
        let applied_ms = now
            .saturating_duration_since(pending.started_at)
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let reset_count = dlss::reset_count();
        LAST_INBOX_SEQ.store(pending.seq, Ordering::Release);
        let json = format_done_json(
            pending.seq,
            std::process::id(),
            applied_ms,
            reset_count,
            settled && pending.warp_succeeded,
            &pending.results,
        );
        self.write_or_queue_done(path, json);
    }

    fn write_or_queue_done(&mut self, path: &Path, json: String) {
        if let Err(err) = write_done_atomic(path, &json) {
            tracing::warn!(path = %path.display(), error = %err, "settings_inbox: deferring .done write");
            self.unwritten_done = Some(json);
        }
    }
}

fn refresh_post_settle_effective(results: &mut [SettingResult]) {
    for item in results {
        if item.status != ApplyStatus::Reset {
            continue;
        }
        match item.key.as_str() {
            "diag.rr_preset" => {
                item.effective = Some(dlss::effective_rr_preset().to_owned());
            }
            "diag.rr_full_rate" => {
                item.effective = Some(crate::rtultra::reflection_rate().as_str().to_owned());
            }
            "diag.rr_glass_cut" => item.effective = Some(bool_str(crate::rtultra::pane_cut_runs(GLASS))),
            "diag.rr_water_cut" => item.effective = Some(bool_str(crate::rtultra::pane_cut_runs(WATER))),
            "graphics.standalone_rtao" => item.effective = Some(bool_str(larp_gpu::pt::rtao_running())),
            "diag.pt_gi_only" => item.effective = Some(bool_str(larp_gpu::pt::gi_only_running())),
            "graphics.path_tracing" => {
                let running = larp_gpu::pt::ProfileMode::from_u8(larp_gpu::pt::runtime_mode());
                item.effective = Some(running.as_str().to_owned());
            }
            "raw_block.bvh_quality" => {
                if let Some(running) = super::running_bvh_tier() {
                    item.effective = Some(bvh_tier_token(running));
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Batch application across all 104 REGISTRY settings + 8 diag.* keys
// ---------------------------------------------------------------------------

pub(super) fn apply_batch(batch: &ParsedBatch, mut state: Option<&mut State>) -> (Vec<SettingResult>, ResetExpectations) {
    let mut results = batch.pre_errors.clone();
    let mut expect = ResetExpectations {
        warp_timeout: Duration::from_millis(batch.settle_timeout_ms),
        ..Default::default()
    };

    for entry in &batch.entries {
        match resolve_key(&entry.raw_key) {
            ResolvedKey::Unknown => {
                results.push(SettingResult::bad(
                    &entry.raw_key,
                    &entry.requested,
                    format!("unknown setting: {}", entry.raw_key),
                ));
            }
            ResolvedKey::Ambiguous => {
                results.push(SettingResult::bad(
                    &entry.raw_key,
                    &entry.requested,
                    format!("ambiguous short setting key: {} (use section.key)", entry.raw_key),
                ));
            }
            ResolvedKey::Diag(diag) => results.push(apply_diag(diag, &entry.requested, state.as_deref_mut(), &mut expect)),
            ResolvedKey::Preset => {
                let res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                results.push(res);
            }
            ResolvedKey::RawBlock(raw_def) => {
                let res = apply_raw_block_setting(raw_def, &entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                results.push(res);
            }
            ResolvedKey::Registry(def) => {
                if entry.raw_key.trim().eq_ignore_ascii_case("preset") && is_builtin_preset(&entry.requested) {
                    let res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                    results.push(res);
                } else if def.id == CoreId::GraphicsPreset && is_builtin_preset(&entry.requested) {
                    let mut res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                    res.key = canonical_key(def);
                    results.push(res);
                } else {
                    let res = apply_registry_setting(def, &entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                    results.push(res);
                }
            }
        }
    }

    if let Some(target) = expect.target_upscaler {
        let pending = crate::rtultra::follow_reflection_rate(target == dlss::DLSS_RR);
        expect.expect_reflection_rate |= pending;
    }

    (results, expect)
}

fn apply_diag(diag: DiagKey, raw: &str, state: Option<&mut State>, expect: &mut ResetExpectations) -> SettingResult {
    let key = diag.canonical_name();
    match diag {
        DiagKey::ReloadPtShaders => {
            use larp_gpu::pt::live_shaders;
            let report = if raw.eq_ignore_ascii_case("clear") {
                live_shaders::clear()
            } else {
                let dir = if raw == "1" {
                    std::env::var_os("LARP_PT_LIVE_SHADERS_DIR")
                        .filter(|dir| !dir.is_empty())
                        .map(PathBuf::from)
                        .unwrap_or_else(|| {
                            std::env::var_os("LARP_GAME_DIR").map(PathBuf::from)
                                .unwrap_or_default().join("pt-live-shaders")
                        })
                } else if raw.is_empty() {
                    return SettingResult::bad(key, raw, "expected 1, clear, or a shader directory");
                } else {
                    PathBuf::from(raw)
                };
                live_shaders::reload_from_dir(&dir)
            };
            let mut result = if report.errors.is_empty() {
                SettingResult::ok(key, raw, ApplyStatus::Now, Some(report.generation.to_string()))
            } else {
                SettingResult::bad(key, raw, "one or more shaders could not be reloaded")
            };
            result.detail = Some(report.json());
            result
        }
        DiagKey::Counters => apply_counters(key, raw),
        DiagKey::Warp | DiagKey::WarpJson => {
            if expect.warp_requested {
                return SettingResult::bad(key, raw, "only one warp can be queued per inbox batch");
            }
            expect.warp_requested = true;
            let Some(begin) = WARP.get() else {
                return SettingResult::bad(key, raw, "native warp is unavailable");
            };
            match begin(raw, diag == DiagKey::WarpJson, expect.warp_timeout) {
                Ok(ticket) => {
                    expect.warp = Some(ticket);
                    SettingResult::start(key, raw, None)
                }
                Err(error) => SettingResult::bad(key, raw, error),
            }
        }
        DiagKey::RrPreset => match hot_swap::parse_rr_preset(raw) {
            Ok(preset) => {
                dlss::ask_rr_preset(Some(preset));
                expect.any_reset = true;
                expect.expect_upscaler_reset = true;
                expect.expect_dlss_reset = true;
                SettingResult::ok(
                    key,
                    raw,
                    ApplyStatus::Reset,
                    Some(dlss::effective_rr_preset().to_owned()),
                )
            }
            Err(err) => SettingResult::bad(key, raw, err),
        },
        DiagKey::RrMask => match hot_swap::parse_rr_mask(raw) {
            Ok(mask) => {
                dlss::set_rr_mask_mode(mask);
                SettingResult::ok(
                    key,
                    raw,
                    ApplyStatus::Now,
                    Some(dlss::rr_mask_mode_name(dlss::rr_mask_mode()).to_owned()),
                )
            }
            Err(err) => SettingResult::bad(key, raw, err),
        },
        DiagKey::RrHitDistance => match parse_tolerant_bool(raw) {
            Some(on) => {
                rrhit::set_hit_distance_enabled(on);
                SettingResult::ok(
                    key,
                    raw,
                    ApplyStatus::Now,
                    Some(if rrhit::hit_distance_enabled() { "on" } else { "off" }.to_owned()),
                )
            }
            None => SettingResult::bad(
                key,
                raw,
                format!("invalid diag.rr_hit_distance: {raw:?} (expected bool)"),
            ),
        },
        DiagKey::RrHitFilter => match hot_swap::parse_hit_filter(raw) {
            Ok(filter) => {
                rrdecode::set_hit_filter(filter);
                SettingResult::ok(
                    key,
                    raw,
                    ApplyStatus::Now,
                    Some(rrdecode::hit_filter_name(rrdecode::hit_filter()).to_owned()),
                )
            }
            Err(err) => SettingResult::bad(key, raw, err),
        },
        DiagKey::MvFlicker => match mv_flicker::parse_mode(raw) {
            Some(mode) => {
                mv_flicker::set_mode(mode);
                SettingResult::ok(
                    key,
                    raw,
                    ApplyStatus::Now,
                    Some(mv_flicker::mode_name(mv_flicker::mode()).to_owned()),
                )
            }
            None => SettingResult::bad(
                key,
                raw,
                format!("invalid diag.mv_flicker: {raw:?} (expected 0/1/2/off/on/verbose)"),
            ),
        },
        DiagKey::SkipPipelines => match larp_gpu::pipeline::set_live_skip_pipelines(raw) {
            Ok(count) => SettingResult::ok(key, raw, ApplyStatus::Now, Some(count.to_string())),
            Err(err) => SettingResult::bad(key, raw, err),
        },
        DiagKey::RrReflectionCut => apply_live_diag(key, raw, rrhit::set_reflection_cut_enabled, rrhit::reflection_cut_runs),
        DiagKey::RrFullRate => {
            let rate = match raw.trim().to_ascii_lowercase().as_str() {
                "auto" | "default" => None,
                _ => match ReflectionRate::parse(raw) {
                    Some(rate) => Some(rate),
                    None => return SettingResult::bad(key, raw, "expected half, grid, full, auto or default"),
                },
            };
            let rate = match crate::rtultra::ask_reflection_rate(rate) {
                Ok(rate) => rate,
                Err(why) => return SettingResult::bad(key, raw, why),
            };
            expect.any_reset = true;
            expect.expect_reflection_rate = true;
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(rate.as_str().to_owned()))
        }
        DiagKey::PtRealBounce => {
            apply_diag_switch(key, raw, larp_gpu::pt::set_real_bounce, larp_gpu::pt::real_bounce_asked)
        }
        DiagKey::PtUncappedLights => {
            apply_diag_switch(key, raw, larp_gpu::pt::set_uncapped_lights, larp_gpu::pt::uncapped_lights_asked)
        }
        DiagKey::RrSpecularMotion => {
            apply_live_diag(key, raw, rrdecode::set_specular_motion_enabled, rrdecode::specular_motion_enabled)
        }
        DiagKey::RrGlassCut => apply_pane_cut(key, raw, GLASS, rrhit::set_glass_cut_enabled, expect),
        DiagKey::RrWaterCut => apply_pane_cut(key, raw, WATER, rrhit::set_water_cut_enabled, expect),
        DiagKey::RrExposureKnee => apply_live_diag(
            key, raw, rrdecode::frontdoor::set_exposure_knee_enabled, rrdecode::frontdoor::exposure_knee_enabled,
        ),
        DiagKey::RtaoHalfRes => {
            apply_live_diag(key, raw, larp_gpu::pt::set_rtao_half_res_enabled, larp_gpu::pt::rtao_half_res_enabled)
        }
        DiagKey::PtBounceFullEstimator => apply_live_diag(
            key,
            raw,
            larp_gpu::pt::set_pt_bounce_full_estimator,
            larp_gpu::pt::pt_bounce_full_estimator_enabled,
        ),
        DiagKey::PtRetireProbeResolve => apply_live_diag(
            key,
            raw,
            larp_gpu::pt::request_retire_probe_resolve,
            larp_gpu::pt::retire_probe_resolve_requested,
        ),
        DiagKey::PtSunStats => {
            apply_live_diag(key, raw, larp_gpu::pt::set_sun_stats_enabled, larp_gpu::pt::sun_stats_enabled)
        }
        DiagKey::PtPlantShadows => apply_live_diag(
            key,
            raw,
            larp_gpu::pt::plants::set_plant_shadows_enabled,
            larp_gpu::pt::plants::plant_shadows_enabled,
        ),
        DiagKey::PtReservoirs => {
            apply_live_diag(key, raw, larp_gpu::pt::set_pt_reservoirs_enabled, larp_gpu::pt::pt_reservoirs_enabled)
        }
        DiagKey::PtRadianceCache => apply_live_diag(
            key,
            raw,
            larp_gpu::pt::set_pt_radiance_cache_enabled,
            larp_gpu::pt::pt_radiance_cache_enabled,
        ),
        DiagKey::PtGiOnly => apply_gi_only(key, raw, state, expect),
    }
}

fn apply_gi_only(key: &str, raw: &str, state: Option<&mut State>, expect: &mut ResetExpectations) -> SettingResult {
    let Some(on) = parse_tolerant_bool(raw) else {
        return SettingResult::bad(key, raw, format!("invalid {key}: {raw:?} (expected bool)"));
    };
    if let Err(why) = overlay::ask_gi_only(state, on) {
        return SettingResult::bad(key, raw, why);
    }
    expect.any_reset = true;
    expect.expect_pt_switch = true;
    SettingResult::ok(key, raw, ApplyStatus::Reset, Some(bool_str(on)))
}

fn apply_counters(key: &str, raw: &str) -> SettingResult {
    use serde_json::{Value, json};
    let mode = raw.to_ascii_lowercase();
    let reset = match mode.as_str() {
        "dump" => false,
        "reset" | "dump_reset" => true,
        _ => return SettingResult::bad(key, raw, "expected dump, reset, or dump_reset"),
    };
    let mut data = larp_gpu::diag_counters::snapshot(reset);
    let mut reflection = REFLECTION_COUNTERS.get().map_or_else(|| json!({
        "layers": [
            {"entered": 0, "resolved": 0, "top_refusals": []},
            {"entered": 0, "resolved": 0, "top_refusals": []},
            {"entered": 0, "resolved": 0, "top_refusals": []}
        ]
    }), |snapshot| snapshot(reset));
    for layer in 0..3 {
        for key in ["gpu_resolves", "guarded_pixels", "hashed_prepass_fallbacks"] {
            reflection["layers"][layer][key] = data["rr_frontdoor"]["layers"][layer][key].clone();
        }
        for key in ["entered", "resolved", "top_refusals"] {
            data["rr_frontdoor"]["layers"][layer][key] = reflection["layers"][layer][key].clone();
        }
    }
    data["reflection_cut"] = reflection;
    let mut result = SettingResult::ok(key, raw, ApplyStatus::Now, Some(mode.clone()));
    result.detail = Some(if mode == "reset" { json!({"reset": true}) } else {
        data["reset"] = Value::Bool(reset);
        data
    });
    result
}

fn apply_diag_switch(
    key: &str,
    raw: &str,
    set: fn(bool) -> Result<(), &'static str>,
    is_on: fn() -> bool,
) -> SettingResult {
    let Some(on) = parse_tolerant_bool(raw) else {
        return SettingResult::bad(key, raw, format!("invalid {key}: {raw:?} (expected bool)"));
    };
    match set(on) {
        Ok(()) => SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(is_on()))),
        Err(why) => SettingResult::bad(key, raw, why),
    }
}

fn apply_live_diag(key: &str, raw: &str, set: fn(bool), runs: fn() -> bool) -> SettingResult {
    let Some(on) = parse_tolerant_bool(raw) else {
        return SettingResult::bad(key, raw, format!("invalid {key}: {raw:?} (expected bool)"));
    };
    set(on);
    SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(runs())))
}

const GLASS: usize = 0;
const WATER: usize = 1;

fn apply_pane_cut(key: &str, raw: &str, pane: usize, set: fn(bool), expect: &mut ResetExpectations) -> SettingResult {
    let applied = apply_live_diag(key, raw, set, || true);
    if applied.status == ApplyStatus::Bad {
        return applied;
    }
    crate::rtultra::follow_pane_rates();
    let pending = crate::rtultra::pane_rate_pending(pane);
    expect.any_reset |= pending;
    expect.expect_pane_rates |= pending;
    SettingResult {
        status: if pending { ApplyStatus::Reset } else { ApplyStatus::Now },
        effective: Some(bool_str(crate::rtultra::pane_cut_runs(pane))),
        ..applied
    }
}

fn bvh_tier_token(tier: u32) -> String {
    RAW_BLOCK_REGISTRY
        .iter()
        .find(|raw| raw.offset == super::BVH_QUALITY_AT)
        .and_then(|raw| raw.choices.iter().find(|choice| choice.value == f64::from(tier)))
        .map_or_else(|| tier.to_string(), |choice| choice.text.to_owned())
}

fn canonical_key(def: &SettingDef) -> String {
    format!("{}.{}", def.section, def.key)
}

/// Normalizes accepted aliases (e.g. `performance` -> `perf`, `compact` -> `mini`,
/// `game` -> `vanilla`, `unlimited` -> `0`, `display` -> `0`) to the canonical
/// `larp-settings-core::REGISTRY` token before calling `def.accepts(...)`.
fn normalize_registry_value(def: &SettingDef, raw: &str) -> String {
    let t = raw.trim();
    match def.id {
        CoreId::UpscalerMode => match t.to_ascii_lowercase().as_str() {
            "performance" => "perf".to_owned(),
            "ultra performance" | "ultra_performance" | "ultra_perf" => "ultra-perf".to_owned(),
            "ultra quality" | "ultra_quality" => "ultra-quality".to_owned(),
            "dlaa" => "native".to_owned(),
            other => other.to_owned(),
        },
        CoreId::RrMode => match t.to_ascii_lowercase().as_str() {
            "performance" => "perf".to_owned(),
            "ultra performance" | "ultra_performance" | "ultra_perf" => "ultra-perf".to_owned(),
            "ultra quality" | "ultra_quality" => "ultra-quality".to_owned(),
            "dlaa" => "native".to_owned(),
            "auto" => "default".to_owned(),
            other => other.to_owned(),
        },
        CoreId::HdrTonemap if t.eq_ignore_ascii_case("game") => "vanilla".to_owned(),
        CoreId::PerfOverlay => match t.to_ascii_lowercase().as_str() {
            "compact" | "small" => "mini".to_owned(),
            "expanded" => "medium".to_owned(),
            other => other.to_owned(),
        },
        CoreId::FrameRate if t.eq_ignore_ascii_case("unlimited") => "0".to_owned(),
        CoreId::HdrPeakNits if t.eq_ignore_ascii_case("display") => "0".to_owned(),
        CoreId::Sharpening if t.eq_ignore_ascii_case("off") => "0".to_owned(),
        _ => t.to_owned(),
    }
}

fn apply_registry_setting(
    def: &'static SettingDef,
    raw: &str,
    persist: bool,
    state: Option<&mut State>,
    expect: &mut ResetExpectations,
) -> SettingResult {
    let key = canonical_key(def);
    let normalized = normalize_registry_value(def, raw);

    if !def.accepts(&normalized) {
        return SettingResult::bad(
            key,
            raw,
            format!("invalid value {raw:?} for {}.{}", def.section, def.key),
        );
    }

    if def.when == CoreWhen::Restart {
        if !persist {
            return SettingResult::start(key, raw, None);
        }
        let Some(lmb_value) = typed_registry_value(def, &normalized) else {
            return SettingResult::bad(key, raw, format!("invalid value {raw:?} for {}.{}", def.section, def.key));
        };
        if let Err(err) = persist_canonical_entry(state, def.section, def.key, Some(lmb_value)) {
            return SettingResult::bad(key, raw, err);
        }
        return SettingResult::start(key, raw, Some(normalized));
    }

    let Some(s) = state else {
        return SettingResult::bad(key, raw, "settings state is not initialized");
    };

    apply_live_or_reset_setting(s, def, &key, raw, &normalized, persist, expect)
}

fn typed_registry_value(def: &SettingDef, token: &str) -> Option<LmbValue> {
    match def.kind {
        Kind::Bool => parse_tolerant_bool(token).map(LmbValue::Bool),
        Kind::IntRange { .. } => token.parse::<i64>().ok().map(LmbValue::Int),
        Kind::FloatStep { .. } => token.parse::<f64>().ok().map(LmbValue::Float),
        Kind::Enum(_) | Kind::Text => Some(LmbValue::Str(token.to_owned())),
    }
}

fn persist_canonical_entry(
    state: Option<&mut State>,
    section: &str,
    key: &str,
    value: Option<LmbValue>,
) -> Result<(), String> {
    let Some(lmb_path) = lmb_config::active_path() else {
        return Err("no active lmb.toml".to_owned());
    };
    let _ = lmb_config::flush_lmb_writes_sync();
    lmb_config::update_canonical_atomic(&lmb_path, |doc| match value {
        Some(v) => doc.set(section, key, v),
        None => {
            doc.remove(section, key);
        }
    })
    .map_err(|e| format!("failed to persist {section}.{key}: {e}"))?;
    if let Some(s) = state {
        s.store.canon_doc = std::cell::OnceCell::new();
    }
    Ok(())
}

fn is_builtin_preset(raw: &str) -> bool {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    BUILTIN_PRESETS.iter().any(|p| p.name.eq_ignore_ascii_case(&norm))
}

fn persist_if_asked(s: &mut State, def: &SettingDef, token: &str, persist: bool) -> Result<(), String> {
    if !persist {
        return Ok(());
    }
    let value = typed_registry_value(def, token)
        .ok_or_else(|| format!("invalid value {token:?} for {}.{}", def.section, def.key))?;
    persist_canonical_entry(Some(s), def.section, def.key, Some(value))
}

fn apply_preset_command(
    raw: &str,
    persist: bool,
    state: Option<&mut State>,
    expect: &mut ResetExpectations,
) -> SettingResult {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    let Some(preset) = BUILTIN_PRESETS.iter().find(|p| p.name.eq_ignore_ascii_case(&norm)) else {
        return SettingResult::bad("preset", raw, format!("unknown preset: {raw:?}"));
    };
    let Some(s) = state else {
        return SettingResult::bad("preset", raw, "settings state is not initialized");
    };
    let lmb_path = lmb_config::active_path();
    if persist && lmb_path.is_none() {
        return SettingResult::bad("preset", raw, "no active lmb.toml");
    }
    match overlay::apply_preset_live(s, preset, persist) {
        Ok(changed) => {
            expect.any_reset |= changed;
            expect.expect_block_reset |= changed;
        }
        Err(why) => return SettingResult::bad("preset", raw, why),
    }
    if persist && let Some(lmb_path) = lmb_path {
        let _ = lmb_config::flush_lmb_writes_sync();
        if let Err(err) = lmb_config::update_canonical_atomic(&lmb_path, |doc| {
            apply_preset(doc, preset);
            doc.set("meta", "profile", preset.name.as_str());
        }) {
            return SettingResult::bad("preset", raw, format!("applied, but not saved: {err}"));
        }
        s.store.canon_doc = std::cell::OnceCell::new();
        s.store.canon_edits.clear();
        s.store.template = None;
    }
    SettingResult::ok("preset", raw, ApplyStatus::Reset, Some(preset.name.clone()))
}

/// Applies the text of a setting the in-game sheet has no choice for, without saving it.
pub(super) fn apply_text_live(s: &mut State, def: &'static SettingDef, text: &str) -> Result<(), String> {
    if def.when == CoreWhen::Restart {
        return Ok(());
    }
    let normalized = normalize_registry_value(def, text);
    let result = apply_live_or_reset_setting(
        s,
        def,
        &canonical_key(def),
        text,
        &normalized,
        false,
        &mut ResetExpectations::default(),
    );
    result.error.map_or(Ok(()), Err)
}

fn leave_path_tracing(s: &mut State, persist: bool) -> Result<(), String> {
    let left = overlay::leave_path_tracing(s).map_err(|_| "path tracing could not be turned off".to_owned())?;
    if left && persist {
        persist_canonical_entry(Some(s), "graphics", "path_tracing", Some(LmbValue::from("off")))?;
    }
    Ok(())
}

fn persist_path_tracing(s: &mut State, mode: &str) -> Result<(), String> {
    let path = lmb_config::active_path().ok_or_else(|| "no active lmb.toml".to_owned())?;
    let _ = lmb_config::flush_lmb_writes_sync();
    let crisp = overlay::runs_crisp(s);
    lmb_config::update_canonical_atomic(&path, |doc| overlay::write_path_tracing(doc, mode, crisp))
        .map_err(|e| format!("failed to persist graphics.path_tracing: {e}"))?;
    if let Ok(o) = overlay::opt(s, "upscaler") {
        s.store.ephemeral_opts.remove("upscaler");
        s.file.set("upscaler", "dlss-rr", s.opts[o].def.page);
    }
    s.store.canon_doc = std::cell::OnceCell::new();
    Ok(())
}

fn apply_raw_block_setting(
    raw_def: &'static RawBlockDef,
    raw: &str,
    persist: bool,
    state: Option<&mut State>,
    expect: &mut ResetExpectations,
) -> SettingResult {
    let key = format!("raw_block.{}", raw_def.key);
    let trimmed = raw.trim();
    if raw_def.key == "manual_mip_bias" {
        let Some(s) = state else {
            return SettingResult::bad(key, raw, "settings state is not initialized");
        };
        let Ok(o) = overlay::opt(s, raw_def.key) else {
            return SettingResult::bad(key, raw, "native sampler setting is unavailable");
        };
        let pick = if trimmed.is_empty() { Some(None) } else { super::parse(s.opts[o].def, trimmed) };
        let Some(pick) = pick else {
            return SettingResult::bad(key, raw, format!("invalid value {raw:?} for raw_block.{}", raw_def.key));
        };
        let token = pick.map(|i| s.opts[o].def.choices[i].text);
        if persist && let Err(err) = persist_canonical_entry(Some(s), "raw_block", raw_def.key, token.map(LmbValue::from)) {
            return SettingResult::bad(key, raw, err);
        }
        if let Err(err) = overlay::set_pick(s, o, token) {
            return SettingResult::bad(key, raw, format!("failed to apply {}: {err:?}", raw_def.key));
        }
        return SettingResult::ok(key, raw, ApplyStatus::Now, Some(token.unwrap_or("default").to_owned()));
    }
    let bvh_tier = raw_def.offset == super::BVH_QUALITY_AT;
    if bvh_tier && super::bvh_tier_forced() {
        return SettingResult::bad(key, raw, "setting raw_block.bvh_quality is locked (LARP_BVH_TIER_FORCE)");
    }
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        if persist && let Err(err) = persist_canonical_entry(state, "raw_block", raw_def.key, None) {
            return SettingResult::bad(key, raw, err);
        }
        if matches!(raw_def.when, CoreWhen::Live | CoreWhen::FrameReset) {
            super::set_raw_override(raw_def.offset, raw_def.kind, None);
        }
        expect.any_reset |= bvh_tier;
        expect.expect_bvh_tier |= bvh_tier;
        return match raw_def.when {
            CoreWhen::Live => SettingResult::ok(key, raw, ApplyStatus::Now, Some("default".to_owned())),
            CoreWhen::FrameReset => SettingResult::ok(key, raw, ApplyStatus::Reset, Some("default".to_owned())),
            CoreWhen::Restart => SettingResult::start(key, raw, Some("default".to_owned())),
        };
    }
    let canonical = if raw_def.kind == BlockKind::Bool {
        match parse_tolerant_bool(trimmed) {
            Some(true) => "on",
            Some(false) => "off",
            None => {
                return SettingResult::bad(
                    key,
                    raw,
                    format!("invalid boolean {raw:?} for raw_block.{}", raw_def.key),
                );
            }
        }
    } else if let Some(choice) = raw_def
        .choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(trimmed))
    {
        choice.text
    } else {
        return SettingResult::bad(
            key,
            raw,
            format!("invalid value {raw:?} for raw_block.{}", raw_def.key),
        );
    };
    let numeric = if raw_def.kind == BlockKind::Bool {
        parse_tolerant_bool(canonical).map(|on| f64::from(u8::from(on)))
    } else {
        raw_def.choices.iter().find(|c| c.text.eq_ignore_ascii_case(canonical)).map(|c| c.value)
    };
    if raw_def.offset == 0x58c && super::rt_local_booted_off() && numeric.is_some_and(|v| v > 0.0) {
        return SettingResult::bad(key, raw, "rt_local_shadows cannot be enabled after booting off");
    }
    if persist
        && let Err(err) =
            persist_canonical_entry(state, "raw_block", raw_def.key, Some(LmbValue::from(canonical)))
    {
        return SettingResult::bad(key, raw, err);
    }
    if matches!(raw_def.when, CoreWhen::Live | CoreWhen::FrameReset) {
        super::set_raw_override(raw_def.offset, raw_def.kind, numeric);
    }
    expect.any_reset |= bvh_tier;
    expect.expect_bvh_tier |= bvh_tier;
    match raw_def.when {
        CoreWhen::Live => SettingResult::ok(key, raw, ApplyStatus::Now, Some(canonical.to_owned())),
        CoreWhen::FrameReset => SettingResult::ok(key, raw, ApplyStatus::Reset, Some(canonical.to_owned())),
        CoreWhen::Restart => SettingResult::start(key, raw, Some(canonical.to_owned())),
    }
}

fn lock_error(reason: larp_ingame_ui::host::LockReason, def: &SettingDef) -> String {
    format!(
        "setting {}.{} is locked ({})",
        def.section,
        def.key,
        reason.label()
    )
}

fn check_ui_lock(s: &State, ui_id: UiSettingId, def: &SettingDef) -> Result<(), String> {
    if let Some(reason) = overlay::lock_reason(s, ui_id) {
        return Err(lock_error(reason, def));
    }
    Ok(())
}

fn opt_pick_index(s: &State, o: usize, text: Option<&str>) -> Result<super::Pick, String> {
    match text {
        None => Ok(None),
        Some(t) => s.opts[o]
            .def
            .choices
            .iter()
            .position(|c| c.text.eq_ignore_ascii_case(t))
            .map(Some)
            .ok_or_else(|| format!("choice {t:?} unavailable for {}", s.opts[o].def.key)),
    }
}

fn apply_opt_setting(
    s: &mut State,
    def: &SettingDef,
    opt_key: &str,
    pick_text: Option<&str>,
    persist: bool,
) -> Result<(ApplyStatus, Option<String>), String> {
    let o = overlay::opt(s, opt_key).map_err(|_| format!("engine option {opt_key} unavailable"))?;
    if let Some(reason) = store::opt_lock(s, o) {
        return Err(lock_error(reason, def));
    }
    let pick = opt_pick_index(s, o, pick_text)?;
    let when = s.opts[o].when_for(s.live, pick);
    if matches!(when, EngineWhen::Start(_)) {
        return Ok((ApplyStatus::Start, overlay::effective(&s.opts[o]).map(str::to_owned)));
    }
    let _ = overlay::set_pick(s, o, pick_text).map_err(|e| format!("failed to apply {opt_key}: {e:?}"))?;
    if persist {
        s.store.ephemeral_opts.remove(s.opts[o].def.key);
        store::persist_pick(s, o).map_err(|e| format!("failed to persist {opt_key}: {e}"))?;
    } else {
        s.store.ephemeral_opts.insert(s.opts[o].def.key);
    }
    if when == EngineWhen::Reset {
        s.store.reset_edited = None;
    }
    let status = match when {
        EngineWhen::Now => ApplyStatus::Now,
        EngineWhen::Reset => ApplyStatus::Reset,
        EngineWhen::Start(_) => ApplyStatus::Start,
    };
    let eff = overlay::effective(&s.opts[o]).map(str::to_owned);
    Ok((status, eff))
}

fn apply_kept_cache_and_persist(
    s: &mut State,
    store_key: &'static str,
    kept_val: &'static str,
    persist: bool,
) -> Result<(), String> {
    if persist {
        s.store.edited.insert(store_key);
        let to = (!kept_val.is_empty()).then_some(kept_val);
        store::write_value(s, store_key, to)
            .map_err(|e| format!("failed to persist {store_key}: {e}"))?;
    }
    Ok(())
}

fn bool_str(on: bool) -> String {
    if on { "on" } else { "off" }.to_owned()
}

fn canonical_scale_token(engine_text: &str) -> String {
    match engine_text.trim().to_ascii_lowercase().as_str() {
        "" | "default" => "default".to_owned(),
        "performance" => "perf".to_owned(),
        "ultra performance" => "ultra-perf".to_owned(),
        "ultra quality" => "ultra-quality".to_owned(),
        other => other.to_owned(),
    }
}

fn engine_scale_token(canonical: &str) -> Option<&'static str> {
    match canonical.to_ascii_lowercase().as_str() {
        "default" => None,
        "native" => Some("native"),
        "ultra-quality" => Some("ultra quality"),
        "quality" => Some("quality"),
        "balanced" => Some("balanced"),
        "perf" => Some("performance"),
        "ultra-perf" => Some("ultra performance"),
        _ => None,
    }
}

fn parse_bool_checked(lower: &str, key: &str, raw: &str) -> Result<bool, SettingResult> {
    parse_tolerant_bool(lower)
        .ok_or_else(|| SettingResult::bad(key, raw, format!("invalid boolean {raw:?} for {key}")))
}

fn apply_live_switch(
    s: &mut State,
    def: &SettingDef,
    id: UiSettingId,
    raw: &str,
    persist: bool,
    ask: fn(bool) -> Result<(), &'static str>,
) -> Result<bool, String> {
    let on = parse_tolerant_bool(raw).ok_or_else(|| format!("invalid boolean {raw:?} for {}", canonical_key(def)))?;
    check_ui_lock(s, id, def)?;
    ask(on)?;
    s.store.canon_edits.insert(id.index(), u16::from(on));
    if persist {
        persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))?;
    }
    Ok(on)
}

fn apply_pt_switch(
    s: &mut State,
    def: &SettingDef,
    id: UiSettingId,
    key: &str,
    raw: &str,
    persist: bool,
    ask: fn(bool) -> Result<(), &'static str>,
    expect: &mut ResetExpectations,
) -> SettingResult {
    match apply_live_switch(s, def, id, raw, persist, ask) {
        Ok(on) => {
            expect.any_reset = true;
            expect.expect_pt_switch = true;
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(bool_str(on)))
        }
        Err(why) => SettingResult::bad(key, raw, why),
    }
}

fn apply_live_or_reset_setting(
    s: &mut State,
    def: &'static SettingDef,
    key: &str,
    raw: &str,
    norm: &str,
    persist: bool,
    expect: &mut ResetExpectations,
) -> SettingResult {
    let lower = norm.to_ascii_lowercase();
    match def.id {
        // ---- 10 FrameReset settings ----
        CoreId::Upscaler => {
            let target_code = match lower.as_str() {
                "off" => dlss::OWN,
                "dlss" => dlss::DLSS,
                "fsr" => dlss::FSR,
                "dittosr" => dlss::DITTO,
                "xess" => dlss::XESS,
                _ => return SettingResult::bad(key, raw, format!("unsupported upscaler: {raw:?}")),
            };
            match apply_opt_setting(s, def, "upscaler", Some(&lower), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((_, eff)) => {
                    if let Err(err) = leave_path_tracing(s, persist) {
                        return SettingResult::bad(key, raw, err);
                    }
                    expect.any_reset = true;
                    expect.expect_upscaler_reset = true;
                    expect.target_upscaler = Some(target_code);
                    if target_code != dlss::OWN {
                        expect.expect_dlss_reset = true;
                    }
                    let canonical_eff = eff.map(|e| if e == "dlss-rr" { "dlss".to_owned() } else { e });
                    SettingResult::ok(key, raw, ApplyStatus::Reset, canonical_eff.or(Some(lower)))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::UpscalerMode => {
            let Some(engine_tok) = engine_scale_token(&lower) else {
                return SettingResult::bad(key, raw, format!("invalid upscaler_mode: {raw:?}"));
            };
            match apply_opt_setting(s, def, "upscaler_mode", Some(engine_tok), persist) {
                Ok((ApplyStatus::Start, eff)) => {
                    SettingResult::start(key, raw, eff.map(|e| canonical_scale_token(&e)))
                }
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_upscaler_reset = true;
                    expect.expect_dlss_reset = true;
                    SettingResult::ok(
                        key,
                        raw,
                        ApplyStatus::Reset,
                        eff.map(|e| canonical_scale_token(&e)).or(Some(lower)),
                    )
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::DlssPreset => {
            if let Err(err) = check_ui_lock(s, UiSettingId::DlssPreset, def) {
                return SettingResult::bad(key, raw, err);
            }
            let kept = match lower.as_str() {
                "default" => "",
                "j" => "j",
                "k" => "k",
                "l" => "l",
                "m" => "m",
                _ => return SettingResult::bad(key, raw, format!("invalid dlss_preset: {raw:?}")),
            };
            dlss::set_sr_preset(kept);
            if let Err(err) = apply_kept_cache_and_persist(s, "dlss_preset", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            expect.any_reset = true;
            expect.expect_upscaler_reset = true;
            expect.expect_dlss_reset = true;
            let eff = if kept.is_empty() { "default" } else { kept }.to_owned();
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(eff))
        }
        CoreId::RayReconstruction => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let v = u8::from(on);
            let o = match overlay::opt(s, "upscaler") {
                Ok(o) => o,
                Err(_) => return SettingResult::bad(key, raw, "upscaler option unavailable"),
            };
            if let Some(reason) = store::opt_lock(s, o) {
                return SettingResult::bad(key, raw, lock_error(reason, def));
            }
            let target_text = match overlay::rr_text(s, u16::from(v)) {
                Ok(t) => t,
                Err(_) => {
                    return SettingResult::bad(
                        key,
                        raw,
                        "ray_reconstruction requires upscaler=dlss",
                    );
                }
            };
            if let Some(text) = target_text {
                match apply_opt_setting(s, def, "upscaler", Some(text), persist) {
                    Ok((ApplyStatus::Start, _)) => {
                        let cur = overlay::chosen(&s.opts[o])
                            .is_some_and(|t| t.eq_ignore_ascii_case("dlss-rr"));
                        return SettingResult::start(key, raw, Some(bool_str(cur)));
                    }
                    Ok(_) => {
                        expect.any_reset = true;
                        expect.expect_upscaler_reset = true;
                        expect.expect_dlss_reset = true;
                        expect.target_upscaler = Some(if on { dlss::DLSS_RR } else { dlss::DLSS });
                    }
                    Err(err) => return SettingResult::bad(key, raw, err),
                }
            }
            if !on && let Err(err) = leave_path_tracing(s, persist) {
                return SettingResult::bad(key, raw, err);
            }
            let cur = overlay::chosen(&s.opts[o])
                .is_some_and(|t| t.eq_ignore_ascii_case("dlss-rr"));
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(bool_str(cur)))
        }
        CoreId::RrMode => {
            let pick_text = if lower == "default" {
                None
            } else {
                match engine_scale_token(&lower) {
                    Some(tok) => Some(tok),
                    None => return SettingResult::bad(key, raw, format!("invalid rr_mode: {raw:?}")),
                }
            };
            match apply_opt_setting(s, def, "rr_mode", pick_text, persist) {
                Ok((ApplyStatus::Start, eff)) => {
                    SettingResult::start(key, raw, eff.map(|e| canonical_scale_token(&e)))
                }
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_upscaler_reset = true;
                    expect.expect_dlss_reset = true;
                    let out = if pick_text.is_none() {
                        "default".to_owned()
                    } else {
                        eff.map_or_else(|| lower.clone(), |e| canonical_scale_token(&e))
                    };
                    SettingResult::ok(key, raw, ApplyStatus::Reset, Some(out))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::FgMultiplier => {
            let generated = match lower.as_str() {
                "off" => 0u32,
                "2x" => 1,
                "3x" => 2,
                "4x" => 3,
                "5x" => 4,
                "6x" => 5,
                _ => return SettingResult::bad(key, raw, format!("invalid fg_multiplier: {raw:?}")),
            };
            if generated > 0
                && (super::frame_generation_needs_streamline_restart()
                    || super::frame_generator_awaits_restart())
            {
                let cur = overlay::opt(s, "frame_generation")
                    .ok()
                    .and_then(|o| overlay::effective(&s.opts[o]).map(str::to_owned));
                return SettingResult::start(key, raw, cur);
            }
            match apply_opt_setting(s, def, "frame_generation", Some(&lower), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expected_fg = Some(generated);
                    SettingResult::ok(key, raw, ApplyStatus::Reset, eff.or(Some(lower)))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::MotionBlur => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let pick = if on { "on" } else { "off" };
            match apply_opt_setting(s, def, "motion_blur", Some(pick), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_block_reset = true;
                    SettingResult::ok(key, raw, ApplyStatus::Reset, eff.or_else(|| Some(bool_str(on))))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::ScalingMode => {
            let pick = (lower != "default").then_some(lower.as_str());
            match apply_opt_setting(s, def, "scaling_mode", pick, persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_block_reset = true;
                    let out = if pick.is_none() { "default".to_owned() } else { eff.unwrap_or(lower) };
                    SettingResult::ok(key, raw, ApplyStatus::Reset, Some(out))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::Taa => {
            let pick = (lower != "default").then_some(lower.as_str());
            match apply_opt_setting(s, def, "taa", pick, persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_block_reset = true;
                    let out = if pick.is_none() { "default".to_owned() } else { eff.unwrap_or(lower) };
                    SettingResult::ok(key, raw, ApplyStatus::Reset, Some(out))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::SyncInterval => {
            let n: i64 = lower.parse().unwrap_or(-1);
            let pick_str = (n > 0).then(|| n.to_string());
            match apply_opt_setting(s, def, "sync_interval", pick_str.as_deref(), persist) {
                Ok((ApplyStatus::Start, eff)) => {
                    SettingResult::start(key, raw, eff.or_else(|| Some("0".to_owned())))
                }
                Ok((_, eff)) => {
                    expect.any_reset = true;
                    expect.expect_block_reset = true;
                    let out = if n == 0 {
                        "0".to_owned()
                    } else {
                        eff.unwrap_or_else(|| n.to_string())
                    };
                    SettingResult::ok(key, raw, ApplyStatus::Reset, Some(out))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }

        // ---- 36 Live settings ----
        CoreId::LatencyMode => {
            if let Err(err) = check_ui_lock(s, UiSettingId::Reflex, def) {
                return SettingResult::bad(key, raw, err);
            }
            let current_eff = |st: &State| -> Option<String> {
                if overlay::frame_warp_on(st) {
                    return Some("frame_warp".to_owned());
                }
                overlay::opt(st, "reflex")
                    .ok()
                    .and_then(|o| overlay::effective(&st.opts[o]))
                    .map(|t| match t {
                        "off" => "off",
                        "boost" => "reflex_boost",
                        _ => "reflex",
                    })
                    .map(str::to_owned)
            };
            // Runtime Takes::Start: entering or leaving frame_warp requires restart; never mutate.
            if lower == "frame_warp" || overlay::frame_warp_on(s) {
                return SettingResult::start(key, raw, current_eff(s));
            }
            let reflex_pick = match lower.as_str() {
                "off" => "off",
                "reflex" => "on",
                "reflex_boost" => "boost",
                _ => return SettingResult::bad(key, raw, format!("invalid latency_mode: {raw:?}")),
            };
            match apply_opt_setting(s, def, "reflex", Some(reflex_pick), persist) {
                Ok((ApplyStatus::Start, _)) => SettingResult::start(key, raw, current_eff(s)),
                Ok((status, _)) => SettingResult::ok(key, raw, status, Some(lower)),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::Sharpening => {
            let f: f64 = lower.parse().unwrap_or(0.0);
            let pick = if f.abs() < 1e-6 {
                "off".to_owned()
            } else if (f - 1.0).abs() < 1e-6 {
                "1".to_owned()
            } else {
                format!("{f:.1}")
            };
            match apply_opt_setting(s, def, "upscaler_sharpening", Some(&pick), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => {
                    let out = eff.map(|e| if e == "off" { "0".to_owned() } else { e });
                    SettingResult::ok(key, raw, status, out)
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::SharpenMode => {
            if let Err(err) = check_ui_lock(s, UiSettingId::SharpenMode, def) {
                return SettingResult::bad(key, raw, err);
            }
            let (v, kept) = match lower.as_str() {
                "nis" => (ui_value::SHARPEN_NIS, "nis"),
                "cas" => (ui_value::SHARPEN_CAS, "cas"),
                _ => return SettingResult::bad(key, raw, format!("invalid sharpen_mode: {raw:?}")),
            };
            let Some(mode) = overlay::sharpen_mode(v) else {
                return SettingResult::bad(key, raw, format!("invalid sharpen_mode: {raw:?}"));
            };
            larp_gpu::sharpen::set_mode(mode);
            if let Err(err) = apply_kept_cache_and_persist(s, "sharpen_mode", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::TextureDetail => match apply_opt_setting(s, def, "texture_detail", Some(&lower), persist) {
            Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
            Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(lower))),
            Err(err) => SettingResult::bad(key, raw, err),
        },
        CoreId::SunShadowSharpness => match apply_opt_setting(s, def, "sun_shadow_sharpness", Some(&lower), persist) {
            Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
            Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(lower))),
            Err(err) => SettingResult::bad(key, raw, err),
        },
        CoreId::TextureBias => {
            sampler::set_nvidia_curve(false);
            match apply_opt_setting(s, def, "texture_bias", Some(&lower), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(lower))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::DepthOfField => {
            if let Err(err) = check_ui_lock(s, UiSettingId::DepthOfField, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "on" } else { "off" };
            super::set_dof_enabled(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "depth_of_field", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(super::dof_enabled())))
        }
        CoreId::Vignette => {
            if let Err(err) = check_ui_lock(s, UiSettingId::Vignette, def) {
                return SettingResult::bad(key, raw, err);
            }
            if !overlay::vignette_live() {
                let cur = bool_str(larp_gpu::tonemap::vignette_strength() > 0.0);
                return SettingResult::start(key, raw, Some(cur));
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            larp_gpu::tonemap::set_vignette_off(!on);
            if let Err(err) = apply_kept_cache_and_persist(s, "vignette", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::Gamma => {
            let n: i64 = lower.parse().unwrap_or(15);
            let tok = n.to_string();
            match apply_opt_setting(s, def, "gamma", Some(&tok), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(tok))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::MotionBlurScale => {
            let f: f64 = lower.parse().unwrap_or(1.0);
            let tok = format_clean_float(f);
            match apply_opt_setting(s, def, "motion_blur_scale", Some(&tok), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(tok))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::MotionBlurLimit => {
            let f: f64 = lower.parse().unwrap_or(16.0);
            let tok = format_clean_float(f);
            match apply_opt_setting(s, def, "motion_blur_limit", Some(&tok), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(tok))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::WindowMode => {
            if let Err(err) = check_ui_lock(s, UiSettingId::WindowMode, def) {
                return SettingResult::bad(key, raw, err);
            }
            let kept: &'static str = match lower.as_str() {
                "borderless" => "borderless",
                "fullscreen" => "fullscreen",
                "windowed" => "windowed",
                _ => return SettingResult::bad(key, raw, format!("invalid window_mode: {raw:?}")),
            };
            if !larp_gpu::set_borderless(matches!(kept, "borderless" | "fullscreen")) {
                return SettingResult::start(key, raw, None);
            }
            if let Err(err) = apply_kept_cache_and_persist(s, "display_mode", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::FrameRate => {
            let n: i64 = lower.parse().unwrap_or(0);
            let opt_tok = match n {
                0 | 1000 => Some("unlimited"),
                30 => Some("30"),
                40 => Some("40"),
                60 => Some("60"),
                120 => Some("120"),
                240 => Some("240"),
                _ => None,
            };
            if let Some(tok) = opt_tok {
                match apply_opt_setting(s, def, "frame_rate", Some(tok), persist) {
                    Ok((ApplyStatus::Start, eff)) => {
                        let out = eff.map(|e| if e == "unlimited" { "0".to_owned() } else { e });
                        SettingResult::start(key, raw, out)
                    }
                    Ok((status, eff)) => {
                        let out = eff.map(|e| if e == "unlimited" { "0".to_owned() } else { e });
                        SettingResult::ok(key, raw, status, out)
                    }
                    Err(err) => SettingResult::bad(key, raw, err),
                }
            } else {
                // Arbitrary integer in 1..=999 allowed by REGISTRY: apply live frame interval directly.
                let o = match overlay::opt(s, "frame_rate") {
                    Ok(o) => o,
                    Err(_) => return SettingResult::bad(key, raw, "frame_rate option unavailable"),
                };
                if let Some(reason) = store::opt_lock(s, o) {
                    return SettingResult::bad(key, raw, lock_error(reason, def));
                }
                if !s.live {
                    return SettingResult::start(key, raw, overlay::effective(&s.opts[o]).map(str::to_owned));
                }
                store::apply_continuous(s, o, n as f64);
                larp_gpu::frame::apply_live_fps(Some(n as u32));
                if persist
                    && let Some(lmb_path) = lmb_config::active_path()
                    && let Err(err) = lmb_config::update_atomic(&lmb_path, |doc| {
                        doc.set("display", "frame_rate", lmb_config::LmbValue::Int(n));
                    })
                {
                    return SettingResult::bad(key, raw, format!("failed to persist frame_rate: {err}"));
                }
                SettingResult::ok(key, raw, ApplyStatus::Now, Some(n.to_string()))
            }
        }
        CoreId::Vsync => {
            if let Err(err) = check_ui_lock(s, UiSettingId::Vsync, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            larp_gpu::set_vsync(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "vsync", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::HdrTonemap => {
            let engine_tok = if lower == "vanilla" { "game" } else { lower.as_str() };
            match apply_opt_setting(s, def, "hdr_tonemap", Some(engine_tok), persist) {
                Ok((ApplyStatus::Start, eff)) => {
                    let out = eff.map(|e| if e == "game" { "vanilla".to_owned() } else { e });
                    SettingResult::start(key, raw, out)
                }
                Ok((status, eff)) => {
                    let out = eff.map(|e| if e == "game" { "vanilla".to_owned() } else { e });
                    SettingResult::ok(key, raw, status, out.or(Some(lower)))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::HdrPeakNits => {
            let n: i64 = lower.parse().unwrap_or(0);
            let exact_tok = if n == 0 { "display".to_owned() } else { n.to_string() };
            let o = match overlay::opt(s, "hdr_peak_nits") {
                Ok(o) => o,
                Err(_) => return SettingResult::bad(key, raw, "hdr_peak_nits option unavailable"),
            };
            if let Some(reason) = store::opt_lock(s, o) {
                return SettingResult::bad(key, raw, lock_error(reason, def));
            }
            if opt_pick_index(s, o, Some(&exact_tok)).is_ok() {
                match apply_opt_setting(s, def, "hdr_peak_nits", Some(&exact_tok), persist) {
                    Ok((ApplyStatus::Start, eff)) => {
                        let out = eff.map(|e| if e == "display" { "0".to_owned() } else { e });
                        SettingResult::start(key, raw, out)
                    }
                    Ok((status, eff)) => {
                        let out = eff.map(|e| if e == "display" { "0".to_owned() } else { e });
                        SettingResult::ok(key, raw, status, out)
                    }
                    Err(err) => SettingResult::bad(key, raw, err),
                }
            } else {
                store::apply_continuous(s, o, n as f64);
                if persist
                    && let Some(lmb_path) = lmb_config::active_path()
                    && let Err(err) = lmb_config::update_atomic(&lmb_path, |doc| {
                        doc.set("display", "hdr_peak_nits", lmb_config::LmbValue::Int(n));
                    })
                {
                    return SettingResult::bad(key, raw, format!("failed to persist hdr_peak_nits: {err}"));
                }
                SettingResult::ok(key, raw, ApplyStatus::Now, Some(n.to_string()))
            }
        }
        CoreId::HdrPaperWhite => {
            let n: i64 = lower.parse().unwrap_or(203);
            let tok = n.to_string();
            let o = match overlay::opt(s, "hdr_game_nits") {
                Ok(o) => o,
                Err(_) => return SettingResult::bad(key, raw, "hdr_game_nits option unavailable"),
            };
            if let Some(reason) = store::opt_lock(s, o) {
                return SettingResult::bad(key, raw, lock_error(reason, def));
            }
            if opt_pick_index(s, o, Some(&tok)).is_ok() {
                match apply_opt_setting(s, def, "hdr_game_nits", Some(&tok), persist) {
                    Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                    Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or(Some(tok))),
                    Err(err) => SettingResult::bad(key, raw, err),
                }
            } else {
                store::apply_continuous(s, o, n as f64);
                if persist
                    && let Some(lmb_path) = lmb_config::active_path()
                    && let Err(err) = lmb_config::update_atomic(&lmb_path, |doc| {
                        doc.set("display", "hdr_paper_white", lmb_config::LmbValue::Int(n));
                    })
                {
                    return SettingResult::bad(key, raw, format!("failed to persist hdr_paper_white: {err}"));
                }
                SettingResult::ok(key, raw, ApplyStatus::Now, Some(tok))
            }
        }
        CoreId::HdrBrightness => {
            if let Err(err) = check_ui_lock(s, UiSettingId::HdrBrightness, def) {
                return SettingResult::bad(key, raw, err);
            }
            let Some(idx) = overlay::brightness_index(&lower) else {
                return SettingResult::bad(key, raw, format!("invalid hdr_brightness: {raw:?}"));
            };
            let kept = overlay::HDR_BRIGHTNESS_STEPS[idx];
            let parsed: f32 = match kept.parse() {
                Ok(v) => v,
                Err(_) => return SettingResult::bad(key, raw, format!("invalid hdr_brightness: {raw:?}")),
            };
            larp_gpu::tonemap::set_brightness(parsed);
            if let Err(err) = apply_kept_cache_and_persist(s, "hdr_brightness", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(format_clean_float(f64::from(parsed))))
        }
        CoreId::KbmEnabled => {
            if let Err(err) = check_ui_lock(s, UiSettingId::KbmEnabled, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let res = if persist {
                mouse::set_live_enabled(on).map(|_| ())
            } else {
                mouse::set_live_enabled_ephemeral(on)
            };
            match res {
                Ok(()) => SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(mouse::live_enabled()))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::KeyboardDriving => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            if persist {
                if let Err(err) = mouse::set_keyboard_driving(on) {
                    return SettingResult::bad(key, raw, err);
                }
            } else {
                mouse::set_keyboard_driving_ephemeral(on);
            }
            SettingResult::ok(
                key,
                raw,
                ApplyStatus::Now,
                Some(bool_str(mouse::keyboard_driving_wanted())),
            )
        }
        CoreId::Prompts => {
            if let Err(err) = check_ui_lock(s, UiSettingId::Prompts, def) {
                return SettingResult::bad(key, raw, err);
            }
            let (v, kept, eff) = match lower.as_str() {
                "auto" => (0u8, "", "auto"),
                "xbox" => (1, "xbox", "xbox"),
                "playstation" => (2, "playstation", "playstation"),
                "keys" => (3, "keys", "keys"),
                "steam" => (4, "steam", "steam"),
                _ => return SettingResult::bad(key, raw, format!("invalid prompts: {raw:?}")),
            };
            larp_game::prompts::hook::set_mode(v);
            if let Err(err) = apply_kept_cache_and_persist(s, "prompts", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(eff.to_owned()))
        }
        CoreId::ControlPreset => {
            let Some(profile) = mouse::Profile::parse(&lower) else {
                return SettingResult::bad(key, raw, format!("invalid controls.preset: {raw:?}"));
            };
            let kept: &'static str = match lower.as_str() {
                "default" => "default",
                "classic" => "classic",
                "vodka" => "vodka",
                "custom" => "custom",
                _ => return SettingResult::bad(key, raw, format!("invalid controls.preset: {raw:?}")),
            };
            if persist {
                if let Err(err) = mouse::set_profile(profile) {
                    return SettingResult::bad(key, raw, err);
                }
            } else {
                mouse::set_profile_ephemeral(profile);
            }
            if let Err(err) = apply_kept_cache_and_persist(s, "preset", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::FirstPerson => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let pick = if on { "on" } else { "off" };
            match apply_opt_setting(s, def, "first_person", Some(pick), persist) {
                Ok((ApplyStatus::Start, eff)) => SettingResult::start(key, raw, eff),
                Ok((status, eff)) => SettingResult::ok(key, raw, status, eff.or_else(|| Some(bool_str(on)))),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::PadFirstPerson => {
            if let Err(err) = check_ui_lock(s, UiSettingId::PadFirstPerson, def) {
                return SettingResult::bad(key, raw, err);
            }
            let (v, kept): (u8, &'static str) = match lower.as_str() {
                "off" => (0, "off"),
                "square_dpad_down" => (1, "square_dpad_down"),
                "stick_clicks" => (2, "stick_clicks"),
                "steam_grip" => (3, "steam_grip"),
                _ => return SettingResult::bad(key, raw, format!("invalid pad_first_person: {raw:?}")),
            };
            crate::modules::gameinput::set_pad_first_person(v);
            if let Err(err) = apply_kept_cache_and_persist(s, "pad_first_person", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::DsHaptics => {
            if let Err(err) = check_ui_lock(s, UiSettingId::DsHaptics, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            crate::modules::gameinput::set_haptics(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "ds_haptics", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::DsTriggers => {
            if let Err(err) = check_ui_lock(s, UiSettingId::DsTriggers, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            crate::modules::gameinput::set_adaptive_triggers(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "ds_triggers", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::DsTouchpadMap => {
            if let Err(err) = check_ui_lock(s, UiSettingId::TouchpadMap, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            crate::modules::gameinput::set_touchpad_map(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "ds_touchpad_map", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::PerfOverlay => {
            if let Err(err) = check_ui_lock(s, UiSettingId::PerfHud, def) {
                return SettingResult::bad(key, raw, err);
            }
            let (v, kept, eff) = match lower.as_str() {
                "off" => (ui_value::HUD_OFF, "off", "off"),
                "mini" => (ui_value::HUD_COMPACT, "compact", "mini"),
                "medium" => (ui_value::HUD_EXPANDED, "expanded", "medium"),
                _ => return SettingResult::bad(key, raw, format!("invalid perf_overlay: {raw:?}")),
            };
            larp_gpu::overlay::ingame::set_hud_mode(v as u8);
            if !larp_gpu::overlay::ingame::usable()
                || larp_gpu::overlay::perf::classic_pinned()
            {
                larp_gpu::overlay::perf::set_size(larp_gpu::overlay::perf::Size::of(u32::from(v)));
            }
            if let Err(err) = apply_kept_cache_and_persist(s, "overlay_hud", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(eff.to_owned()))
        }
        CoreId::PerfOverlayStyle => {
            if let Err(err) = check_ui_lock(s, UiSettingId::PerfOverlayStyle, def) {
                return SettingResult::bad(key, raw, err);
            }
            let (v, kept): (u8, &'static str) = match lower.as_str() {
                "modern" => (0, "modern"),
                "classic" => (1, "classic"),
                _ => return SettingResult::bad(key, raw, format!("invalid perf_overlay_style: {raw:?}")),
            };
            let style = larp_gpu::overlay::perf::Style::from_choice(v);
            larp_gpu::overlay::perf::set_style(style);
            if let Err(err) = apply_kept_cache_and_persist(s, "perf_overlay_style", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::OverlayStyle => {
            if let Err(err) = check_ui_lock(s, UiSettingId::OverlayStyle, def) {
                return SettingResult::bad(key, raw, err);
            }
            let Some(kept) = super::lmb_config::overlay_style_choice(&lower) else {
                return SettingResult::bad(key, raw, format!("invalid overlay_style: {raw:?}"));
            };
            larp_gpu::overlay::ingame::set_style(kept == "classic");
            if let Err(err) = apply_kept_cache_and_persist(s, "overlay_style", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::PanelCorner => {
            if let Err(err) = check_ui_lock(s, UiSettingId::PerfCorner, def) {
                return SettingResult::bad(key, raw, err);
            }
            let kept: &'static str = match lower.as_str() {
                "top-right" => "top-right",
                "top-center" => "top-center",
                "top-left" => "top-left",
                "bottom-right" => "bottom-right",
                "bottom-left" => "bottom-left",
                _ => return SettingResult::bad(key, raw, format!("invalid panel_corner: {raw:?}")),
            };
            let _ = larp_gpu::overlay::panels::set("panel_corner", kept);
            if let Err(err) = apply_kept_cache_and_persist(s, "panel_corner", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(kept.to_owned()))
        }
        CoreId::ShaderToast => {
            if let Err(err) = check_ui_lock(s, UiSettingId::ShaderToast, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            larp_gpu::overlay::perf::set_shader_toast(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "shader_toast", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::ReduceMotion => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "" };
            if let Err(err) = apply_kept_cache_and_persist(s, "overlay_reduce_motion", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::BootHint => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "" } else { "0" };
            if let Err(err) = apply_kept_cache_and_persist(s, "overlay_hint", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::PadChord => {
            if let Err(err) = check_ui_lock(s, UiSettingId::PadChord, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            if let Err(err) = apply_kept_cache_and_persist(s, "overlay_pad_chord", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::AchievementsEnabled => {
            if let Err(err) = check_ui_lock(s, UiSettingId::Achievements, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let mut cfg = crate::achievements::config();
            cfg.enabled = on;
            crate::achievements::set_config(cfg);
            if persist
                && let Err(err) = crate::achievements::update_config(cfg)
            {
                return SettingResult::bad(
                    key,
                    raw,
                    format!("failed to persist achievements.enabled: {err}"),
                );
            }
            SettingResult::ok(
                key,
                raw,
                ApplyStatus::Now,
                Some(bool_str(crate::achievements::config().enabled)),
            )
        }
        CoreId::FirstPersonFov => {
            let n: i64 = lower.parse().unwrap_or(0);
            let pick = (n != 0).then(|| n.to_string());
            match apply_opt_setting(s, def, "first_person_fov", pick.as_deref(), persist) {
                Ok((ApplyStatus::Start, eff)) => {
                    SettingResult::start(key, raw, eff.or_else(|| Some("0".to_owned())))
                }
                Ok((status, eff)) => {
                    let out = if n == 0 {
                        "0".to_owned()
                    } else {
                        eff.unwrap_or_else(|| n.to_string())
                    };
                    SettingResult::ok(key, raw, status, Some(out))
                }
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::RainFix => {
            if let Err(err) = check_ui_lock(s, UiSettingId::RainFix, def) {
                return SettingResult::bad(key, raw, err);
            }
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(b) => b,
                Err(res) => return res,
            };
            let kept = if on { "1" } else { "0" };
            super::set_rain_fix_enabled(on);
            if let Err(err) = apply_kept_cache_and_persist(s, "rain_fix", kept, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(super::rain_fix_enabled())))
        }
        // All remaining variants in REGISTRY are When::Restart and handled above.
        CoreId::RtGiUltra => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            if let Err(err) = check_ui_lock(s, UiSettingId::RtGiUltra, def) {
                return SettingResult::bad(key, raw, err);
            }
            if let Err(why) = super::ask_gi_ultra(on) {
                return SettingResult::bad(key, raw, why);
            }
            overlay::keep(s, "rt_gi_ultra", if on { "1" } else { "0" });
            if !on && let Err(err) = leave_path_tracing(s, persist) {
                return SettingResult::bad(key, raw, err);
            }
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(bool_str(on)))
        }
        CoreId::StandaloneRtao => {
            apply_pt_switch(s, def, UiSettingId::StandaloneRtao, key, raw, persist, larp_gpu::pt::ask_rtao, expect)
        }
        CoreId::RtDistantFull => {
            match apply_live_switch(s, def, UiSettingId::RtDistantFull, raw, persist, crate::rt_distant::set_full) {
                Ok(_) => SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(crate::rt_distant::is_full()))),
                Err(why) => SettingResult::bad(key, raw, why),
            }
        }
        CoreId::PathTracing => {
            let mode = match lower.as_str() {
                "off" => 0u16,
                "lite" => 1,
                "full" => 2,
                _ => return SettingResult::bad(key, raw, format!("invalid path_tracing: {raw:?}")),
            };
            if mode != 0 && let Err(err) = check_ui_lock(s, UiSettingId::PathTracing, def) {
                return SettingResult::bad(key, raw, err);
            }
            if let Err(why) = overlay::pick_path_tracing(s, mode) {
                return SettingResult::bad(key, raw, why);
            }
            expect.any_reset = true;
            expect.expect_pt_switch = true;
            if mode != 0 {
                expect.expect_upscaler_reset = true;
                expect.expect_dlss_reset = true;
                expect.target_upscaler = Some(dlss::DLSS_RR);
            }
            let saved = match (persist, mode) {
                (false, _) => Ok(()),
                (true, 0) => persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from("off"))),
                (true, _) => persist_path_tracing(s, &lower),
            };
            if let Err(err) = saved {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(lower))
        }
        CoreId::RtUltra => {
            let m = match lower.as_str() {
                "crisp" | "auto" => 1,
                "max" => 2,
                "raw" | "rr" => 3,
                _ => 0,
            };
            crate::rtultra::ask_mode(m);
            overlay::keep(s, "rt_ultra", if m == 0 { "" } else { &lower });
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from(lower.as_str())))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(lower))
        }
        CoreId::Heatwave => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            larp_gpu::pipeline::set_heatwave_enabled(on);
            overlay::keep(s, "heatwave", if on { "1" } else { "0" });
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::ViewDistance => {
            let scale = lower.parse::<f64>().ok().filter(|v| v.is_finite());
            super::set_lod_default(scale);
            if persist
                && let Some(v) = scale
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Float(v)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::CardBudget => {
            let mb = lower.parse::<u64>().unwrap_or(0);
            larp_gpu::cardmem::ask((mb > 0).then_some(mb << 20));
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Int(mb as i64)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::BackgroundFps => {
            let fps = lower.parse::<u32>().unwrap_or(0);
            larp_gpu::frame::apply_unfocused_fps((fps > 0).then_some(fps));
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Int(i64::from(fps))))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::FramePacing => {
            larp_gpu::frame::set_pacing_token(&lower);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from(lower.as_str())))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::NoTearing => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            larp_gpu::set_no_tearing(on);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::HudSpecs => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            larp_gpu::overlay::ingame::set_hud_specs_enabled(on);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::FgCamera => {
            if let Err(err) = check_ui_lock(s, UiSettingId::FgCamera, def) {
                return SettingResult::bad(key, raw, err);
            }
            let camera = if lower == "projection" { "projection" } else { "real" };
            if persist {
                let saved = if lmb_config::active_path().is_some() {
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from(camera)))
                } else {
                    apply_kept_cache_and_persist(s, "fg_camera", camera, true)
                };
                if let Err(err) = saved {
                    return SettingResult::bad(key, raw, err);
                }
            }
            larp_gpu::dlssfg::set_camera_mode(camera);
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(camera.to_owned()))
        }
        CoreId::FrameWarpWithFg => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            larp_gpu::framewarp::set_with_fg(on);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Bool(on)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Reset, Some(bool_str(on)))
        }
        CoreId::PrewarmTier => {
            larp_gpu::pipeline::set_prewarm_tier(&lower);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from(lower.as_str())))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::CompileSpeed => {
            larp_gpu::pipeline::set_compile_speed(&lower);
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::from(lower.as_str())))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DlssNrIntensity | CoreId::DlssNrStructure | CoreId::DlssNrTone | CoreId::DlssNrSkin => {
            let field = match def.id {
                CoreId::DlssNrIntensity => 0,
                CoreId::DlssNrStructure => 1,
                CoreId::DlssNrTone => 2,
                _ => 3,
            };
            let Some(pct) = lower.parse::<f64>().ok().filter(|v| v.is_finite()) else {
                return SettingResult::bad(key, raw, format!("invalid percentage {raw:?} for {key}"));
            };
            larp_gpu::nr::ask(field, Some((pct / 100.0).clamp(0.0, 1.0)));
            if persist
                && let Err(err) =
                    persist_canonical_entry(Some(s), def.section, def.key, Some(LmbValue::Int(pct.round() as i64)))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DsHapticsGain => {
            crate::modules::gameinput::haptics::set_gain_db(Some(&lower), false);
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DsSpeakerGain => {
            crate::modules::gameinput::haptics::set_speaker_gain_db(Some(&lower));
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DsSpeaker => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            crate::modules::gameinput::haptics::set_speaker_enabled(on);
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::DsPoliceRadio => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            crate::modules::gameinput::haptics::set_police_radio(on);
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::DsTriggerStrength => {
            crate::modules::gameinput::playstation::set_trigger_strength(Some(&lower));
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DsTriggerRumble => {
            crate::modules::gameinput::playstation::set_trigger_rumble(Some(&lower));
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::DsLightbar => {
            crate::modules::gameinput::playstation::set_lightbar_override(Some(&lower));
            if let Err(err) = persist_if_asked(s, def, norm, persist) {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        CoreId::MixedInput => {
            let on = match parse_bool_checked(&lower, key, raw) {
                Ok(v) => v,
                Err(bad) => return bad,
            };
            if let Err(err) = check_ui_lock(s, UiSettingId::MixedInput, def) {
                return SettingResult::bad(key, raw, err);
            }
            crate::modules::gameinput::set_mixed_input_enabled(on);
            if persist {
                let kept = store::persisted_mixed_input_value(on, crate::modules::gameinput::mouse::controls_mode());
                s.store.edited.insert("mixed_input");
                if let Err(err) = store::write_value(s, "mixed_input", kept) {
                    return SettingResult::bad(key, raw, format!("failed to persist mixed_input: {err}"));
                }
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(bool_str(on)))
        }
        CoreId::VramLimit => {
            let share = if lower == "off" { "off".to_owned() } else { format!("{lower}%") };
            match apply_opt_setting(s, def, "vram_limit", Some(&share), persist) {
                Ok((status, _)) => SettingResult::ok(key, raw, status, Some(lower)),
                Err(err) => SettingResult::bad(key, raw, err),
            }
        }
        CoreId::Movies | CoreId::CheckUpdates | CoreId::UpdateChannel => {
            if persist
                && let Some(val) = typed_registry_value(def, norm)
                && let Err(err) = persist_canonical_entry(Some(s), def.section, def.key, Some(val))
            {
                return SettingResult::bad(key, raw, err);
            }
            SettingResult::ok(key, raw, ApplyStatus::Now, Some(lower))
        }
        _ => {
            if let larp_settings_core::registry::Backend::GameBlock { offset, kind } = def.backend
                && matches!(def.when, CoreWhen::Live | CoreWhen::FrameReset)
            {
                let numeric = if lower == "default" {
                    None
                } else if kind == BlockKind::Bool {
                    parse_tolerant_bool(&lower).map(|on| f64::from(u8::from(on)))
                } else if let Kind::Enum(choices) = def.kind {
                    choices.iter().find(|c| c.text.eq_ignore_ascii_case(&lower)).map(|c| c.value)
                } else {
                    lower.parse::<f64>().ok().filter(|v| v.is_finite())
                };
                super::set_raw_override(offset, kind, numeric);
                if persist
                    && let Some(val) = typed_registry_value(def, norm)
                    && let Err(err) = persist_canonical_entry(Some(s), def.section, def.key, Some(val))
                {
                    return SettingResult::bad(key, raw, err);
                }
                let status = if def.when == CoreWhen::Live { ApplyStatus::Now } else { ApplyStatus::Reset };
                return SettingResult::ok(key, raw, status, Some(lower));
            }
            SettingResult::start(key, raw, None)
        }
    }
}

fn format_clean_float(v: f64) -> String {
    if (v - v.round()).abs() < 1e-6 {
        format!("{}", v.round() as i64)
    } else {
        let mut s = format!("{v:.4}");
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        s
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use larp_game::settings::SETTINGS;

    pub(in crate::settings) static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct ActiveLmbGuard(Option<PathBuf>);
    impl Drop for ActiveLmbGuard {
        fn drop(&mut self) {
            lmb_config::set_active_path(self.0.take());
        }
    }

    struct FgResetGuard;
    impl Drop for FgResetGuard {
        fn drop(&mut self) {
            larp_gpu::dlssfg::ask_generator(None);
            larp_gpu::dlssfg::ask(0);
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-settings-inbox-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn fresh_state(path: PathBuf) -> State {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let file = super::super::file::File::parse(&text);
        let opts = SETTINGS
            .iter()
            .map(|def| {
                let wanted = file
                    .entries()
                    .find(|e| e.key == def.key)
                    .and_then(|e| def.choices.iter().position(|c| c.text == e.value));
                super::super::Opt {
                    def,
                    wanted,
                    running: wanted,
                    launch_value: None,
                    queued: None,
                    title: None,
                    env: None,
                }
            })
            .collect();
        State {
            path,
            file,
            opts,
            store: store::Store::default(),
            manager: None,
            live: true,
            applied: false,
        }
    }

    fn probe_headless() -> LiveProbe {
        LiveProbe {
            live_gpu: false,
            world_live: true,
            dlss_live: false,
            has_pending_reset: false,
            upscaler_mode: dlss::DLSS,
            render_scale: 0.667,
            evaluated_count: 10,
            reset_req_gen: 0,
            reset_done_gen: 0,
            fg_generated: 0,
        }
    }

    #[test]
    fn parser_handles_directives_comments_aliases_and_errors() {
        let text = "\u{FEFF}
# Comment line
@seq = 42
@persist = true
@settle_timeout_ms = 2500

graphics.upscaler_mode = balanced
sharpening = 0.4
texture_detail = \"1 level down\"
diag.rr_mask = responsivity
bad_line_without_equals
@unknown_dir = 1
@seq = not_a_number
@persist = maybe
";
        let batch = parse_batch(text);
        assert_eq!(batch.seq, Some(42));
        assert!(batch.persist);
        assert_eq!(batch.settle_timeout_ms, 2500);
        assert_eq!(batch.entries.len(), 4);
        assert_eq!(batch.entries[0].raw_key, "graphics.upscaler_mode");
        assert_eq!(batch.entries[0].requested, "balanced");
        assert_eq!(batch.entries[1].raw_key, "sharpening");
        assert_eq!(batch.entries[1].requested, "0.4");
        assert_eq!(batch.entries[2].raw_key, "texture_detail");
        assert_eq!(batch.entries[2].requested, "1 level down");
        assert_eq!(batch.entries[3].raw_key, "diag.rr_mask");
        assert_eq!(batch.entries[3].requested, "responsivity");
        assert_eq!(batch.pre_errors.len(), 4);
        for err in &batch.pre_errors {
            assert_eq!(err.status, ApplyStatus::Bad);
            assert!(err.error.is_some());
        }
    }

    #[test]
    fn native_warp_ack_preserves_readback_when_finished_or_timed_out() {
        fn begin(_: &str, _: bool, timeout: Duration) -> Result<WarpTicket, String> {
            let ticket = WarpTicket::new(Instant::now() + timeout);
            *TICKET.lock().unwrap() = Some(ticket.clone());
            Ok(ticket)
        }
        static TICKET: Mutex<Option<WarpTicket>> = Mutex::new(None);
        install_warp(begin);
        let input = std::env::temp_dir().join(format!("warp-inbox-{}", std::process::id()));
        let output = done_path_for(&input);
        let probe = LiveProbe::now();
        for stage in ["settled", "collision_streaming", "camera_view_mismatch", "waiting_for_script_tick"] {
            let mut ctrl = Controller::new();
            let now = Instant::now();
            let mut batch = Some(parse_batch("@seq = 91\ndiag.warp_json = spot.json"));
            ctrl.poll_present_with(&input, 1, now, probe, None, || batch.take());
            ctrl.poll_present_with(&input, 2, now, probe, None, || None);
            assert!(!output.exists());

            let ticket = TICKET.lock().unwrap().take().unwrap();
            let visit = WarpReadback {
                stage,
                ticks_run: 7,
                ped: Some([13, 44]),
                ped_exists: Some(true),
                interior_id: Some(504577),
                interior_ready: Some(true),
                collision_ready: Some(false),
                pos_err: Some(0.125),
                cam_rot: (stage == "camera_view_mismatch").then_some([-32.0, 0.25, 48.0]),
                target_rot: (stage == "camera_view_mismatch").then_some([-33.0, 0.125, 49.0]),
                script_placed: true,
                ..WarpReadback::default()
            };
            if stage == "settled" {
                let detail = serde_json::json!({"settled": true, "clock": "08:56:46"});
                assert_eq!(ticket.publish(now, &visit, Ok(Some(detail))), Some(true));
                ctrl.poll_present_with(&input, 3, now, probe, None, || None);
            } else {
                if stage != "waiting_for_script_tick" {
                    assert_eq!(ticket.publish(now, &visit, Ok(None)), None);
                }
                ctrl.poll_present_with(&input, 3, ticket.deadline, probe, None, || None);
                assert_eq!(ticket.publish(ticket.deadline, &visit, Ok(None)), Some(false));
            }

            let ack: serde_json::Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
            assert_eq!(ack["seq"], 91);
            assert_eq!(ack["settled"], stage == "settled");
            let item = &ack["results"][0];
            let detail = &item["detail"];
            if stage == "settled" {
                assert_eq!(item["status"], "now");
                assert_eq!(detail["clock"], "08:56:46");
            } else {
                assert_eq!(item["status"], "bad");
                assert_eq!(detail["stage"], stage);
                assert!(item["error"].as_str().unwrap().contains(&detail.to_string()));
                if stage == "collision_streaming" {
                    assert_eq!(detail["ticks_run"], 7);
                    assert_eq!(detail["ped"], serde_json::json!([13, 44]));
                    assert_eq!(detail["ped_exists"], true);
                    assert_eq!(detail["interior_id"], 504577);
                    assert_eq!(detail["interior_ready"], true);
                    assert_eq!(detail["collision_ready"], false);
                    assert_eq!(detail["pos_err"], 0.125);
                    assert_eq!(detail["script_placed"], true);
                } else if stage == "camera_view_mismatch" {
                    assert_eq!(detail["cam_rot"], serde_json::json!([-32.0, 0.25, 48.0]));
                    assert_eq!(detail["target_rot"], serde_json::json!([-33.0, 0.125, 49.0]));
                } else {
                    assert_eq!(detail["ticks_run"], 0);
                    assert_eq!(detail["ped"], serde_json::Value::Null);
                    assert_eq!(detail["script_placed"], false);
                }
                if stage != "camera_view_mismatch" {
                    assert!(detail["cam_rot"].is_null());
                    assert!(detail["target_rot"].is_null());
                }
                for unavailable in ["cam_rendering", "cam_pos", "view_err"] {
                    assert_eq!(detail[unavailable], serde_json::Value::Null);
                }
            }
            std::fs::remove_file(&output).unwrap();
        }
    }

    #[test]
    fn diagnostic_counter_modes_return_structured_acknowledgements() {
        for (mode, reset) in [("dump", false), ("reset", true), ("dump_reset", true)] {
            let batch = parse_batch(&format!("diag.counters = {mode}"));
            let (results, expect) = apply_batch(&batch, None);
            assert!(!expect.any_reset);
            let ack: serde_json::Value =
                serde_json::from_str(&format_done_json(1, 2, 0, 0, true, &results)).unwrap();
            let item = &ack["results"][0];
            assert_eq!(item["status"], "now");
            assert_eq!(item["detail"]["reset"], reset);
            if mode != "reset" {
                for key in ["pt_bounce", "pt_rtao_half", "pt_reuse", "pt_probe_step1", "rt_plants", "rr_frontdoor", "reflection_cut", "hostmem", "rt"] {
                    assert!(item["detail"][key].is_object(), "{key}");
                }
            }
        }
    }

    #[test]
    fn parser_defaults_persist_false_and_timeout_6000() {
        let batch = parse_batch("upscaler_mode = quality\n");
        assert_eq!(batch.seq, None);
        assert!(!batch.persist);
        assert_eq!(batch.settle_timeout_ms, 6_000);
        assert_eq!(batch.entries.len(), 1);
        assert!(batch.pre_errors.is_empty());
    }

    #[test]
    fn registry_counts_and_unambiguous_resolution_cover_all_settings_and_diagnostics() {
        let live_count = REGISTRY.iter().filter(|d| d.when == CoreWhen::Live).count();
        let reset_count = REGISTRY.iter().filter(|d| d.when == CoreWhen::FrameReset).count();
        let restart_count = REGISTRY.iter().filter(|d| d.when == CoreWhen::Restart).count();
        assert_eq!(REGISTRY.len(), 112);
        assert_eq!(live_count, 68);
        assert_eq!(reset_count, 20);
        assert_eq!(restart_count, 24);

        for def in REGISTRY {
            let full = format!("{}.{}", def.section, def.key);
            assert!(
                matches!(resolve_key(&full), ResolvedKey::Registry(d) if d.id == def.id),
                "canonical key {full} failed to resolve"
            );
            assert!(
                matches!(resolve_key(def.key), ResolvedKey::Registry(d) if d.id == def.id),
                "short key {} failed to resolve unambiguously",
                def.key
            );
        }

        assert_eq!(DiagKey::ALL.len(), 26);
        for diag in DiagKey::ALL {
            let full = diag.canonical_name();
            let short = full.strip_prefix("diag.").unwrap();
            assert!(matches!(resolve_key(full), ResolvedKey::Diag(d) if d == diag));
            assert!(matches!(resolve_key(short), ResolvedKey::Diag(d) if d == diag));
        }

        assert!(matches!(resolve_key("graphics_preset"), ResolvedKey::Preset));
        assert!(matches!(resolve_key("raw_block.shadow_alpha_shadow_quality"), ResolvedKey::RawBlock(_)));
        assert!(matches!(resolve_key("graphics.nonexistent"), ResolvedKey::Unknown));
        assert!(matches!(resolve_key("diag.nonexistent"), ResolvedKey::Unknown));
        for retired in ["graphics.rr_raw", "graphics.rr_rt_blend", "graphics.pt_gi_only", "diag.rr_raw", "diag.rr_raw_keep", "diag.rr_raw_guides", "diag.rr_raw_specmv"] {
            assert!(matches!(resolve_key(retired), ResolvedKey::Unknown), "{retired}");
        }
    }

    #[test]
    fn diag_skip_pipelines_applies_and_clears_without_reset() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (raw, status, count) in [
            ("34992f2b,06bb6e72", ApplyStatus::Now, Some("2")),
            ("invalid", ApplyStatus::Bad, None),
            ("none", ApplyStatus::Now, Some("0")),
        ] {
            let (results, expect) = apply_batch(&parse_batch(&format!("diag.skip_pipelines={raw}\n")), None);
            assert!(!expect.any_reset);
            assert_eq!(results.len(), 1);
            let item = &results[0];
            assert_eq!(item.key, "diag.skip_pipelines");
            assert_eq!(item.status, status);
            assert_eq!(item.effective.as_deref(), count);
            assert_eq!(item.error.is_some(), count.is_none());
        }
    }

    #[test]
    fn diag_rr_reflection_cut_switches_live_without_reset() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        rrhit::set_reflection_cut_enabled(true);
        for (raw, status, effective, enabled) in [
            ("off", ApplyStatus::Now, Some("off"), false),
            ("sideways", ApplyStatus::Bad, None, false),
            ("on", ApplyStatus::Now, Some("on"), true),
        ] {
            let (results, expect) = apply_batch(&parse_batch(&format!("diag.rr_reflection_cut={raw}\n")), None);
            assert!(!expect.any_reset);
            assert_eq!(results.len(), 1);
            let item = &results[0];
            assert_eq!(item.key, "diag.rr_reflection_cut");
            assert_eq!(item.status, status);
            assert_eq!(item.effective.as_deref(), effective);
            assert_eq!(item.error.is_some(), effective.is_none());
            assert_eq!(rrhit::reflection_cut_enabled(), enabled);
        }
    }

    #[test]
    fn classification_live_reset_start_frame_warp_and_bad() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _fg_guard = FgResetGuard;
        // Use native MVFG generator (live-switchable 2x..6x without Streamline proxy).
        larp_gpu::dlssfg::ask_generator(Some(3));
        let dir = scratch("classify");
        let mut s = fresh_state(dir.join("settings.ini"));

        let batch = parse_batch(
            "
            @seq = 7
            # Live settings
            graphics.sharpening = 0.5
            sharpen_mode = cas
            display.gamma = 20
            ui.shader_toast = off
            graphics.latency_mode = reflex_boost
            # Runtime Takes::Start on a Live setting (LatencyMode = frame_warp)
            graphics.latency_mode = frame_warp
            # FrameReset settings (block + dlss_preset + fg_multiplier)
            graphics.motion_blur = off
            graphics.dlss_preset = k
            graphics.fg_multiplier = 6x
            # Restart settings
            graphics.rt_ultra = max
            display.hdr = on
            # Bad: unknown, invalid value, out of range
            graphics.does_not_exist = 1
            graphics.sharpening = 9.9
            display.gamma = 99
            ",
        );

        let (results, expect) = apply_batch(&batch, Some(&mut s));
        let by_idx = |i: usize| &results[i];

        assert_eq!(by_idx(0).key, "graphics.sharpening");
        assert_eq!(by_idx(0).status, ApplyStatus::Now);
        assert_eq!(by_idx(0).effective.as_deref(), Some("0.5"));

        assert_eq!(by_idx(1).key, "graphics.sharpen_mode");
        assert_eq!(by_idx(1).status, ApplyStatus::Now);
        assert_eq!(by_idx(1).effective.as_deref(), Some("cas"));

        assert_eq!(by_idx(2).key, "display.gamma");
        assert_eq!(by_idx(2).status, ApplyStatus::Now);
        assert_eq!(by_idx(2).effective.as_deref(), Some("20"));

        assert_eq!(by_idx(3).key, "ui.shader_toast");
        assert_eq!(by_idx(3).status, ApplyStatus::Now);
        assert_eq!(by_idx(3).effective.as_deref(), Some("off"));

        assert_eq!(by_idx(4).key, "graphics.latency_mode");
        assert_eq!(by_idx(4).status, ApplyStatus::Now);
        assert_eq!(by_idx(4).effective.as_deref(), Some("reflex_boost"));

        // LatencyMode = frame_warp -> "start", and must NOT overwrite reflex back to "on" or enable frame_warp.
        assert_eq!(by_idx(5).key, "graphics.latency_mode");
        assert_eq!(by_idx(5).status, ApplyStatus::Start);
        assert_eq!(by_idx(5).effective.as_deref(), Some("reflex_boost"));
        assert!(!overlay::frame_warp_on(&s));

        assert_eq!(by_idx(6).key, "graphics.motion_blur");
        assert_eq!(by_idx(6).status, ApplyStatus::Reset);
        assert!(expect.expect_block_reset);

        assert_eq!(by_idx(7).key, "graphics.dlss_preset");
        assert_eq!(by_idx(7).status, ApplyStatus::Reset);
        assert_eq!(by_idx(7).effective.as_deref(), Some("k"));
        assert!(expect.expect_upscaler_reset);

        assert_eq!(by_idx(8).key, "graphics.fg_multiplier");
        assert_eq!(by_idx(8).status, ApplyStatus::Reset);
        assert_eq!(by_idx(8).effective.as_deref(), Some("6x"));
        assert_eq!(expect.expected_fg, Some(5));

        assert_eq!(by_idx(9).key, "graphics.rt_ultra");
        assert_eq!(by_idx(9).status, ApplyStatus::Reset);

        assert_eq!(by_idx(10).key, "display.hdr");
        assert_eq!(by_idx(10).status, ApplyStatus::Start);

        assert_eq!(by_idx(11).status, ApplyStatus::Bad);
        assert!(by_idx(11).error.as_deref().unwrap().contains("unknown setting"));

        assert_eq!(by_idx(12).status, ApplyStatus::Bad);
        assert!(by_idx(12).error.is_some());

        assert_eq!(by_idx(13).status, ApplyStatus::Bad);
        assert!(by_idx(13).error.is_some());

        super::super::QUEUED.store(false, Ordering::Release);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_fg_camera_switches_live_from_the_menu_and_the_inbox_without_a_frame_reset() {
        const CHILD: &str = "LARP_TEST_FG_CAMERA_LIVE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env_remove("LARP_FG_CAMERA")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }
        use larp_gpu::dlssfg::camera_mode;
        use larp_ingame_ui::settings::value::{FG_CAMERA_PROJECTION, FG_CAMERA_REAL};

        let request = Box::leak(Box::new(0u8));
        dlss::reset_hooked(std::ptr::from_mut(request) as usize);
        dlss::render_thread_hooked();
        dlss::resetting();
        let dir = scratch("fg-camera-live");
        let mut s = fresh_state(dir.join("settings.ini"));
        assert_eq!(camera_mode(), "real");
        for canonical in [false, true] {
            if canonical {
                let lmb = dir.join("lmb.toml");
                std::fs::write(&lmb, "[graphics]\n").unwrap();
                lmb_config::set_active_path(Some(lmb));
            }
            for (choice, mode) in [(FG_CAMERA_PROJECTION, "projection"), (FG_CAMERA_REAL, "real")] {
                assert_eq!(overlay::apply(&mut s, UiSettingId::FgCamera, choice), Ok(larp_ingame_ui::When::Now));
                assert_eq!(camera_mode(), mode, "menu, canonical file {canonical}");
            }
            for mode in ["projection", "real"] {
                let batch = parse_batch(&format!("@persist = true\ngraphics.fg_camera = {mode}\n"));
                let (res, expect) = apply_batch(&batch, Some(&mut s));
                assert_eq!((res[0].status, res[0].effective.as_deref()), (ApplyStatus::Now, Some(mode)));
                assert_eq!(camera_mode(), mode, "inbox, canonical file {canonical}");
                let picked = if mode == "projection" { FG_CAMERA_PROJECTION } else { FG_CAMERA_REAL };
                assert_eq!(overlay::shown(&s, UiSettingId::FgCamera), Some(picked));
                assert!(!expect.any_reset);
                if canonical {
                    let text = std::fs::read_to_string(dir.join("lmb.toml")).unwrap();
                    let doc = lmb_config::LmbDocument::parse(&text);
                    assert_eq!(doc.get_str("graphics", "fg_camera").as_deref(), Some(mode));
                } else {
                    let text = std::fs::read_to_string(super::super::menu_path(&s.path)).unwrap();
                    assert!(text.lines().any(|line| line == format!("fg_camera = {mode}")));
                }
            }
        }
        dlss::render_frame_begins(1);
        assert_eq!(*request, 0);
        assert!(!super::super::QUEUED.load(Ordering::Acquire));

        dlss::request_pt_reset();
        dlss::render_frame_begins(2);
        assert_eq!(*request, 1);
        lmb_config::set_active_path(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_inbox_reset_goes_at_once_and_takes_resting_menu_resets_with_it() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("reset-rest");
        let mut s = fresh_state(dir.join("settings.ini"));
        let mirror = overlay::opt(&s, "mirror_quality").unwrap();
        store::apply_pick(&mut s, mirror, Some(2));
        let resting = store::take_due(&mut s, Instant::now());
        assert!(resting.resting && resting.picks.is_empty());

        let (live, _) = apply_batch(&parse_batch("graphics.sun_shadow_sharpness = 100\n"), Some(&mut s));
        assert_eq!(live[0].status, ApplyStatus::Now, "{:?}", live[0]);
        assert!(store::take_due(&mut s, Instant::now()).resting);

        let (reset, _) = apply_batch(&parse_batch("graphics.motion_blur = off\n"), Some(&mut s));
        assert_eq!(reset[0].status, ApplyStatus::Reset, "{:?}", reset[0]);
        let blur = overlay::opt(&s, "motion_blur").unwrap();
        let due = store::take_due(&mut s, Instant::now());
        assert!(!due.resting);
        let mut keys: Vec<usize> = due.picks.iter().map(|&(o, _)| o).collect();
        keys.sort_unstable();
        let mut want = vec![mirror, blur];
        want.sort_unstable();
        assert_eq!(keys, want);

        super::super::QUEUED.store(false, Ordering::Release);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_locked_setting_returns_bad_with_clear_error() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("env-lock");
        let mut s = fresh_state(dir.join("settings.ini"));
        s.store.lock_policy.launch = true;
        let o = overlay::opt(&s, "upscaler_sharpening").unwrap();
        s.opts[o].env = Some(("0.3".to_owned(), 0.3));

        let batch = parse_batch("graphics.sharpening = 0.8\n");
        let (results, _) = apply_batch(&batch, Some(&mut s));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].status, ApplyStatus::Bad);
        assert!(
            results[0].error.as_deref().unwrap_or("").contains("locked"),
            "{:?}",
            results[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_inbox_never_triggers_bench_mode() {
        for (k, v) in [
            ("LARP_SETTINGS_INBOX", r"D:\fixtures\qa\inbox.txt"),
            ("LARP_QA_REMOTE", "1"),
            ("LARP_BENCH_ROUTE", r"D:\fixtures\qa\route.txt"),
            ("LARP_ENFORCE_PIPELINE", "1"),
        ] {
            assert!(
                !larp_gpu::overlay::ingame::bench_mode([(k.to_owned(), v.to_owned())]),
                "{k} must not trigger bench_mode"
            );
        }
    }

    #[test]
    fn atomic_file_round_trip_deletes_inbox_and_writes_done_json() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("roundtrip");
        let inbox = dir.join("inbox.txt");
        let tmp = dir.join("inbox.tmp");
        let done = done_path_for(&inbox);
        let mut s = fresh_state(dir.join("settings.ini"));

        std::fs::write(
            &tmp,
            "@seq = 101\n@persist = false\ngraphics.sharpening = 0.2\ndiag.rr_mask = off\n",
        )
        .unwrap();
        std::fs::rename(&tmp, &inbox).unwrap();
        assert!(inbox.exists());

        let consumed = try_consume_file(&inbox).expect("batch consumed");
        assert!(!inbox.exists(), "inbox file must be removed immediately after read");

        let mut ctrl = Controller::new();
        let mut queue = VecDeque::from([consumed]);
        let now = Instant::now();
        ctrl.poll_present_with(&inbox, 1, now, probe_headless(), Some(&mut s), || queue.pop_front());

        assert!(done.exists(), "done file must be written atomically at {}", done.display());
        let text = std::fs::read_to_string(&done).unwrap();
        assert!(text.contains("\"schema\": \"larp.settings_inbox.v1\""), "{text}");
        assert!(text.contains("\"seq\": 101"), "{text}");
        assert!(text.contains("\"settled\": true"), "{text}");
        assert!(text.contains("\"key\": \"graphics.sharpening\""), "{text}");
        assert!(text.contains("\"status\": \"now\""), "{text}");
        assert!(text.contains("\"key\": \"diag.rr_mask\""), "{text}");
        assert_eq!(last_inbox_seq(), 101);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_mip_bias_uses_the_live_sampler_from_boot_inbox_and_overlay() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _active = ActiveLmbGuard(lmb_config::active_path());
        let dir = scratch("manual-mip-bias");
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[raw_block]\nmanual_mip_bias = -0.5\n").unwrap();
        lmb_config::set_active_path(Some(path.clone()));
        let mut state = fresh_state(dir.join("settings.ini"));
        let option = overlay::opt(&state, "manual_mip_bias").unwrap();
        let saved = lmb_config::LmbDocument::load_file(&path).unwrap();
        let saved_token = lmb_config::read_game_settings(&saved).into_iter()
            .find(|(key, _)| key == "manual_mip_bias").unwrap().1;
        assert!(super::super::take_saved(&mut state.opts[option], &saved_token));
        super::super::apply_startup_with(&mut state.opts[option..=option], super::super::ours);
        assert_eq!(sampler::manual_mip_bias(), -0.5);

        let (updates, expect) = apply_batch(
            &parse_batch("@persist = false\nraw_block.manual_mip_bias = 1\n"),
            Some(&mut state),
        );
        assert_eq!(updates[0].status, ApplyStatus::Now);
        assert!(!expect.any_reset);
        assert_eq!(sampler::manual_mip_bias(), 1.0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[raw_block]\nmanual_mip_bias = -0.5\n");

        let (bad, _) = apply_batch(
            &parse_batch("@persist = false\nraw_block.manual_mip_bias = -8\n"),
            Some(&mut state),
        );
        assert_eq!(bad[0].status, ApplyStatus::Bad);
        assert_eq!(sampler::manual_mip_bias(), 1.0);

        assert_eq!(overlay::apply(&mut state, UiSettingId::RawManualMipBias, 1), Ok(larp_ingame_ui::When::Now));
        assert_eq!(sampler::manual_mip_bias(), -2.0);

        let (reset, _) = apply_batch(
            &parse_batch("@persist = true\nraw_block.manual_mip_bias = default\n"),
            Some(&mut state),
        );
        assert_eq!(reset[0].status, ApplyStatus::Now);
        assert_eq!(sampler::manual_mip_bias(), 0.0);
        let saved = lmb_config::canonical_snapshot(&path).unwrap();
        assert!(saved.get("raw_block", "manual_mip_bias").is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reset_batch_waits_for_settle_barrier_and_reports_timeout() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _fg_guard = FgResetGuard;
        // Enable live-switchable MVFG so fg_multiplier = 3x/4x exercises Reset + fg_settled barrier.
        larp_gpu::dlssfg::ask_generator(Some(3));
        let dir = scratch("settle");
        let inbox = dir.join("inbox.txt");
        let done = done_path_for(&inbox);
        let mut s = fresh_state(dir.join("settings.ini"));

        let batch = parse_batch(
            "@seq = 202\n@settle_timeout_ms = 500\ngraphics.dlss_preset = l\ngraphics.fg_multiplier = 3x\n",
        );
        let mut ctrl = Controller::new();
        let mut queue = VecDeque::from([batch]);
        let t0 = Instant::now();

        let mut probe = LiveProbe {
            live_gpu: true,
            world_live: true,
            dlss_live: true,
            has_pending_reset: true,
            upscaler_mode: dlss::DLSS,
            render_scale: 0.667,
            evaluated_count: 100,
            reset_req_gen: 10,
            reset_done_gen: 10,
            fg_generated: 0,
        };

        // Present 1: applies batch, arms pending settle (must NOT write .done yet).
        ctrl.poll_present_with(&inbox, 1, t0, probe, Some(&mut s), || queue.pop_front());
        assert!(!done.exists());
        let required = ctrl.pending.as_ref().expect("pending settle").required_reset_gen;
        assert!(required > 0);

        // Present 2 (waited=1 < 2): still waiting.
        ctrl.poll_present_with(&inbox, 2, t0 + Duration::from_millis(16), probe, Some(&mut s), || None);
        assert!(!done.exists());

        // Present 3 (waited=2), but still has_pending_reset=true and fg_generated=0 != 2: still waiting.
        ctrl.poll_present_with(&inbox, 3, t0 + Duration::from_millis(32), probe, Some(&mut s), || None);
        assert!(!done.exists());

        // Present 4: upscaler settled + reset_done_gen >= required, but fg_generated still 0: still waiting.
        probe.has_pending_reset = false;
        probe.reset_req_gen = required;
        probe.reset_done_gen = required;
        ctrl.poll_present_with(&inbox, 4, t0 + Duration::from_millis(48), probe, Some(&mut s), || None);
        assert!(!done.exists());

        // Present 5: fg_generated == 2 -> settled!
        probe.fg_generated = 2;
        ctrl.poll_present_with(&inbox, 5, t0 + Duration::from_millis(64), probe, Some(&mut s), || None);
        assert!(done.exists());
        let text = std::fs::read_to_string(&done).unwrap();
        assert!(text.contains("\"seq\": 202"), "{text}");
        assert!(text.contains("\"settled\": true"), "{text}");
        assert_eq!(last_inbox_seq(), 202);

        // Now verify timeout sets "settled": false instead of hanging.
        let _ = std::fs::remove_file(&done);
        let batch2 = parse_batch("@seq = 203\n@settle_timeout_ms = 100\ngraphics.fg_multiplier = 4x\n");
        let mut queue2 = VecDeque::from([batch2]);
        probe.fg_generated = 2; // never reaches 3
        ctrl.poll_present_with(&inbox, 10, t0 + Duration::from_millis(100), probe, Some(&mut s), || queue2.pop_front());
        assert!(!done.exists());
        ctrl.poll_present_with(&inbox, 12, t0 + Duration::from_millis(250), probe, Some(&mut s), || None);
        assert!(done.exists());
        let text2 = std::fs::read_to_string(&done).unwrap();
        assert!(text2.contains("\"seq\": 203"), "{text2}");
        assert!(text2.contains("\"settled\": false"), "{text2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_false_never_touches_lmb_toml_or_settings_files() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("no-persist");
        let ini_path = dir.join("settings.ini");
        let menu_path = dir.join("menu_style.ini");
        let lmb_path = dir.join("lmb.toml");
        let original_lmb = "[graphics]\nsharpening = 0.0\n";
        std::fs::write(&lmb_path, original_lmb).unwrap();

        let _lmb_guard = ActiveLmbGuard(lmb_config::active_path());
        lmb_config::set_active_path(Some(lmb_path.clone()));

        let mut s = fresh_state(ini_path.clone());

        let batch = parse_batch(
            "
            @seq = 301
            @persist = false
            graphics.sharpening = 0.7
            graphics.sharpen_mode = cas
            graphics.depth_of_field = off
            graphics.rain_fix = off
            display.vsync = on
            display.hdr_brightness = 1.25
            ui.perf_overlay = medium
            ui.panel_corner = bottom-left
            ui.shader_toast = off
            ui.reduce_motion = on
            ui.boot_hint = off
            ui.pad_chord = off
            controls.prompts = xbox
            controls.keyboard_driving = on
            controls.preset = classic
            achievements.enabled = off
            ",
        );

        let (results, _) = apply_batch(&batch, Some(&mut s));
        for r in &results {
            assert_eq!(r.status, ApplyStatus::Now, "unexpected result: {r:?}");
        }
        let _ = lmb_config::flush_lmb_writes_sync();

        assert_eq!(
            std::fs::read_to_string(&lmb_path).unwrap(),
            original_lmb,
            "@persist = false must never modify lmb.toml"
        );
        assert!(!ini_path.exists(), "@persist = false must not create settings.ini");
        assert!(!menu_path.exists(), "@persist = false must not create menu_style.ini");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_46_live_and_reset_settings_plus_diag_apply_cleanly() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _gpu = store::GPU_SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let sync_before = larp_gpu::explicit_sync_interval();
        let dir = scratch("all-46");
        let mut s = fresh_state(dir.join("settings.ini"));

        let diag_batch = parse_batch(
            "
            diag.rr_preset = f
            diag.rr_mask = responsivity
            diag.rr_hit_distance = off
            diag.rr_hit_filter = nearest
            diag.mv_flicker = verbose
            ",
        );
        let (diag_res, diag_expect) = apply_batch(&diag_batch, Some(&mut s));
        assert_eq!(diag_res[0].status, ApplyStatus::Reset);
        assert_eq!(diag_res[1].status, ApplyStatus::Now);
        assert_eq!(diag_res[1].effective.as_deref(), Some("responsivity"));
        assert_eq!(diag_res[2].status, ApplyStatus::Now);
        assert_eq!(diag_res[2].effective.as_deref(), Some("off"));
        assert_eq!(diag_res[3].status, ApplyStatus::Now);
        assert_eq!(diag_res[3].effective.as_deref(), Some("nearest"));
        assert!(diag_expect.expect_upscaler_reset);
        assert_eq!(diag_res[4].status, ApplyStatus::Now);
        assert_eq!(diag_res[4].effective.as_deref(), Some("verbose"));
        assert_eq!(mv_flicker::mode(), 2);
        let bad_mvf = parse_batch("diag.mv_flicker = bogus
");
        let (bad_mvf_res, _) = apply_batch(&bad_mvf, Some(&mut s));
        assert_eq!(bad_mvf_res[0].status, ApplyStatus::Bad);
        // Reset diag globals back to defaults.
        dlss::set_rr_mask_mode(dlss::RrMaskMode::Bias);
        rrhit::set_hit_distance_enabled(true);
        rrdecode::set_hit_filter(rrdecode::HitFilter::Bilateral3);
        dlss::ask_rr_preset(None);
        mv_flicker::set_mode(0);

        // Exercise remaining Live + FrameReset settings not covered in the classification test:
        // FrameRate (discrete + arbitrary), HdrPeakNits, HdrPaperWhite, HdrTonemap, FirstPerson,
        // FirstPersonFov, MotionBlurScale, MotionBlurLimit, ScalingMode, Taa, SyncInterval,
        // TextureDetail, TextureBias, PadFirstPerson, DsHaptics, DsTriggers, DsTouchpadMap,
        // PerfOverlayStyle, KbmEnabled, WindowMode, Vignette, Upscaler/UpscalerMode/RayReconstruction/RrMode.
        let sweep = parse_batch(
            "
            display.frame_rate = 60
            display.frame_rate = 90
            display.hdr_peak_nits = 1000
            display.hdr_peak_nits = 813
            display.hdr_paper_white = 250
            display.hdr_paper_white = 475
            display.hdr_tonemap = renodrt
            controls.first_person = on
            controls.first_person_fov = 95
            graphics.motion_blur_scale = 0.5
            graphics.motion_blur_limit = 24
            graphics.scaling_mode = 3/4
            graphics.taa = 1
            display.sync_interval = 2
            graphics.texture_detail = 1 level down
            graphics.texture_bias = 0.5
            controls.pad_first_person = stick_clicks
            controls.ds_haptics = off
            controls.ds_triggers = off
            controls.ds_touchpad_map = off
            ui.perf_overlay_style = classic
            graphics.upscaler = dlss
            graphics.upscaler_mode = balanced
            graphics.ray_reconstruction = on
            graphics.rr_mode = perf
            graphics.sun_shadow_sharpness = 1000
            ",
        );
        let (res, _) = apply_batch(&sweep, Some(&mut s));
        assert_eq!(res.len(), 26);
        for item in &res {
            assert_ne!(
                item.status,
                ApplyStatus::Bad,
                "valid setting should never return bad: {item:?}"
            );
        }
        // Check block-backed FrameReset settings returned Reset (s.live == true):
        assert_eq!(res[11].key, "graphics.scaling_mode");
        assert_eq!(res[11].status, ApplyStatus::Reset);
        assert_eq!(res[12].key, "graphics.taa");
        assert_eq!(res[12].status, ApplyStatus::Reset);
        assert_eq!(res[13].key, "display.sync_interval");
        assert_eq!(res[13].status, ApplyStatus::Reset);
        assert_eq!(larp_gpu::explicit_sync_interval(), Some(2));
        assert_eq!(res[25].key, "graphics.sun_shadow_sharpness");
        assert_eq!(res[25].status, ApplyStatus::Now);
        assert_eq!(res[25].effective.as_deref(), Some("1000"));
        let (off, _) = apply_batch(&parse_batch("display.sync_interval = 0\n"), Some(&mut s));
        assert_eq!(off[0].status, ApplyStatus::Reset, "{:?}", off[0]);
        assert_eq!(off[0].effective.as_deref(), Some("0"));
        assert_eq!(larp_gpu::explicit_sync_interval(), None);
        larp_gpu::set_sync_interval(sync_before);

        // Verify ray_reconstruction=on rejects non-DLSS upscaler cleanly as "bad".
        let o = overlay::opt(&s, "upscaler").unwrap();
        s.opts[o].wanted = s.opts[o].def.choices.iter().position(|c| c.text == "fsr");
        let rr_bad = parse_batch("graphics.ray_reconstruction = on\n");
        let (rr_res, _) = apply_batch(&rr_bad, Some(&mut s));
        assert_eq!(rr_res[0].status, ApplyStatus::Bad);
        assert!(rr_res[0].error.as_deref().unwrap_or("").contains("upscaler=dlss"));

        super::super::QUEUED.store(false, Ordering::Release);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_claim_renames_and_prevents_double_processing() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("atomic-claim");
        let inbox = dir.join("inbox.txt");
        let processing = processing_path_for(&inbox);

        std::fs::write(&inbox, "@seq = 401\ngraphics.sharpening = 0.5\n").unwrap();

        let first = try_consume_file(&inbox).expect("first consume must claim and parse");
        assert_eq!(first.seq, Some(401));
        assert_eq!(first.entries.len(), 1);
        assert!(!inbox.exists(), "claimed inbox file must be moved away");
        assert!(!processing.exists(), "processing file must be deleted after read");

        // Second poll must never double-process.
        assert!(try_consume_file(&inbox).is_none());

        // Verify remove_file_with_retry surfaces an error instead of returning Ok(()) when removal fails.
        let dir_target = dir.join("cannot_remove_as_file");
        std::fs::create_dir_all(&dir_target).unwrap();
        std::fs::write(dir_target.join("nested.txt"), "keep").unwrap();
        assert!(
            remove_file_with_retry(&dir_target).is_err(),
            "remove_file_with_retry must return Err when removal fails"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_init_batch_defers_until_overlay_state_ready_and_succeeds() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("pre-init-defer");
        let inbox = dir.join("inbox.txt");
        let done = done_path_for(&inbox);
        let ini_path = dir.join("settings.ini");

        let mut s = fresh_state(ini_path);
        let mut ctrl = Controller::new();
        let t0 = Instant::now();
        let probe = LiveProbe::now();

        // Batch arrives while OverlaySettings state is still None during boot.
        let mut q1 = VecDeque::from([parse_batch(
            "@seq = 501\n@settle_timeout_ms = 2000\ngraphics.sharpening = 0.6\n",
        )]);
        ctrl.poll_present_with(&inbox, 1, t0, probe, None, || q1.pop_front());
        assert!(q1.is_empty(), "batch should be popped into deferred slot");
        assert!(!done.exists(), "must not emit bad immediately before init");

        // Still None at +500ms -> stays deferred, no .done yet.
        ctrl.poll_present_with(&inbox, 2, t0 + Duration::from_millis(500), probe, None, || None);
        assert!(!done.exists(), "must stay deferred while within @settle_timeout_ms");

        // OverlaySettings initializes at +800ms -> deferred batch applies cleanly!
        ctrl.poll_present_with(&inbox, 3, t0 + Duration::from_millis(800), probe, Some(&mut s), || None);
        assert!(done.exists(), ".done must be written once state initializes");
        let text = std::fs::read_to_string(&done).unwrap();
        assert!(text.contains("\"seq\": 501"), "{text}");
        assert!(text.contains("\"settled\": true"), "{text}");
        assert!(text.contains("\"status\": \"now\""), "{text}");
        assert!(!text.contains("\"status\": \"bad\""), "{text}");

        // Second pre-init batch that NEVER receives state must time out at @settle_timeout_ms.
        let _ = std::fs::remove_file(&done);
        let mut q2 = VecDeque::from([parse_batch(
            "@seq = 502\n@settle_timeout_ms = 300\ngraphics.sharpening = 0.4\n",
        )]);
        ctrl.poll_present_with(&inbox, 4, t0 + Duration::from_millis(1000), probe, None, || q2.pop_front());
        assert!(!done.exists());
        ctrl.poll_present_with(&inbox, 5, t0 + Duration::from_millis(1350), probe, None, || None);
        assert!(done.exists());
        let text2 = std::fs::read_to_string(&done).unwrap();
        assert!(text2.contains("\"seq\": 502"), "{text2}");
        assert!(text2.contains("\"settled\": false"), "{text2}");
        assert!(text2.contains("settings state is not initialized"), "{text2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ephemeral_controls_menu_and_blur_scale_do_not_leak_on_subsequent_persisted_write() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("no-ephemeral-leak");
        let ini_path = dir.join("settings.ini");
        let menu_path = super::super::menu_path(&ini_path);
        let lmb_path = dir.join("lmb.toml");

        // --- Case 1: Menu/kept key + MotionBlurScale in settings.ini / menu_style.ini (no lmb.toml) ---
        let _lmb_guard = ActiveLmbGuard(lmb_config::active_path());
        lmb_config::set_active_path(None);

        let mut s = fresh_state(ini_path.clone());
        let ephem_menu = parse_batch(
            "@persist = false\nui.shader_toast = off\ngraphics.motion_blur_scale = 0.5\n",
        );
        let (res, _) = apply_batch(&ephem_menu, Some(&mut s));
        assert_eq!(res[0].status, ApplyStatus::Now);
        assert_eq!(res[1].status, ApplyStatus::Now);
        assert!(!s.store.edited.contains("shader_toast"), "ephemeral write must not mark edited");
        assert!(
            store::value(&s, "shader_toast").is_none(),
            "ephemeral write must not mutate store cached values"
        );
        assert!(s.store.ephemeral_opts.contains("motion_blur_scale"));

        // Now perform a persisted write of a DIFFERENT kept key -> shader_toast must NOT leak into menu_style.ini!
        let persist_other = parse_batch("@persist = true\nui.panel_corner = bottom-left\n");
        let (res2, _) = apply_batch(&persist_other, Some(&mut s));
        assert_eq!(res2[0].status, ApplyStatus::Now);
        let menu_text = std::fs::read_to_string(&menu_path).unwrap_or_default();
        assert!(menu_text.contains("panel_corner = bottom-left"), "{menu_text}");
        assert!(
            !menu_text.contains("shader_toast"),
            "ephemeral shader_toast leaked into menu_style.ini: {menu_text}"
        );

        // Now persist MotionBlur toggle via overlay::OverlayHost / overlay::apply + persist -> ephemeral
        // motion_blur_scale must NOT be serialized into settings.ini!
        let mut host = overlay::OverlaySettings;
        {
            let mut g = super::super::state();
            // Swap our test state into global state temporarily to test OverlayHost::persist_setting.
            let prev = g.replace(s);
            drop(g);
            // Choice 2 in BLUR_STEPS is 0.5 (same scale, blur=on).
            let _ = larp_ingame_ui::host::OverlayHost::apply_live_setting(
                &mut host,
                UiSettingId::MotionBlur,
                2,
                larp_ingame_ui::When::Reset,
            );
            let persist_res = larp_ingame_ui::host::OverlayHost::persist_setting(
                &mut host,
                UiSettingId::MotionBlur,
                2,
            );
            assert!(persist_res.is_ok(), "persist MotionBlur failed: {persist_res:?}");
            let mut g = super::super::state();
            s = g.take().unwrap();
            *g = prev;
        }
        let ini_text = std::fs::read_to_string(&ini_path).unwrap_or_default();
        assert!(ini_text.contains("motion_blur = on"), "{ini_text}");
        assert!(
            !ini_text.contains("motion_blur_scale"),
            "ephemeral motion_blur_scale leaked into settings.ini: {ini_text}"
        );

        // --- Case 2: Controls keys with @persist = false followed by persisted controls write to lmb.toml ---
        std::fs::write(&lmb_path, "[controls]\nsensitivity = 1.0\n").unwrap();
        lmb_config::set_active_path(Some(lmb_path.clone()));

        // Establish known persisted baseline in mouse store + lmb.toml.
        mouse::set_keyboard_driving(false).unwrap();
        mouse::set_profile(mouse::Profile::Modern).unwrap();
        let baseline_enabled = mouse::live_enabled();
        let _ = lmb_config::flush_lmb_writes_sync();

        // Apply ephemeral controls tweaks via inbox (@persist = false).
        let ephem_ctrl = parse_batch(&format!(
            "@persist = false\ncontrols.kbm_enabled = {}\ncontrols.keyboard_driving = on\ncontrols.preset = classic\n",
            if baseline_enabled { "off" } else { "on" }
        ));
        let (cres, _) = apply_batch(&ephem_ctrl, Some(&mut s));
        for item in &cres {
            assert_eq!(item.status, ApplyStatus::Now, "{item:?}");
        }
        // Live runtime getters reflect ephemeral values.
        assert_eq!(mouse::live_enabled(), !baseline_enabled);
        assert!(mouse::keyboard_driving_wanted());
        assert_eq!(mouse::profile(), mouse::Profile::Classic);

        // Now persist an UNRELATED controls setting (sensitivity) to lmb.toml!
        mouse::set_sensitivity(1.75).unwrap();
        let _ = lmb_config::flush_lmb_writes_sync();

        let lmb_text = std::fs::read_to_string(&lmb_path).unwrap();
        let doc = lmb_config::LmbDocument::parse(&lmb_text);
        // Sparse canonical serialization omits default values (`kbm_enabled = true`,
        // `keyboard_driving = false`), so verify the effective persisted values did not
        // absorb the non-default ephemeral overrides.
        assert_eq!(
            doc.get_bool("controls", "kbm_enabled").unwrap_or(true),
            baseline_enabled,
            "ephemeral kbm_enabled leaked into lmb.toml:\n{lmb_text}"
        );
        assert_eq!(
            doc.get_bool("controls", "keyboard_driving").unwrap_or(false),
            false,
            "ephemeral keyboard_driving leaked into lmb.toml:\n{lmb_text}"
        );
        assert_ne!(
            doc.get("controls", "preset"),
            Some(&lmb_config::LmbValue::Str("classic".to_owned())),
            "ephemeral preset=classic leaked into lmb.toml:\n{lmb_text}"
        );
        // Live runtime getters must STILL reflect the active ephemeral overrides!
        assert_eq!(mouse::live_enabled(), !baseline_enabled);
        assert!(mouse::keyboard_driving_wanted());
        assert_eq!(mouse::profile(), mouse::Profile::Classic);

        mouse::clear_ephemeral_overrides_for_test();
        super::super::QUEUED.store(false, Ordering::Release);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn standalone_rtao_is_refused_without_its_hooks_and_never_reads_a_bad_value_as_on() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = fresh_state(scratch("standalone-rtao").join("settings.ini"));
        let batch = parse_batch("@persist = false\ngraphics.standalone_rtao = perhaps\n");
        let (res, _) = apply_batch(&batch, Some(&mut s));
        assert_eq!((res[0].key.as_str(), res[0].status), ("graphics.standalone_rtao", ApplyStatus::Bad));
        if larp_gpu::pt::available().is_err() {
            let batch = parse_batch("@persist = false\ngraphics.standalone_rtao = on\n");
            let (res, _) = apply_batch(&batch, Some(&mut s));
            assert_eq!(res[0].status, ApplyStatus::Bad);
            assert!(!larp_gpu::pt::rtao_asked());
        }
    }

    struct Boot {
        dir: PathBuf,
        inbox: PathBuf,
        state: State,
        controller: Controller,
        request: *mut u8,
        started: Instant,
        present: u64,
        seq: u64,
    }

    impl Boot {
        fn new(name: &str) -> Self {
            let request = Box::into_raw(Box::new(0u8));
            dlss::ask_upscaler(Some(dlss::OWN));
            dlss::reset_hooked(request as usize);
            dlss::render_thread_hooked();
            dlss::resetting();
            let dir = scratch(name);
            Self {
                inbox: dir.join("settings.inbox"),
                state: fresh_state(dir.join("settings.ini")),
                controller: Controller::new(),
                request,
                started: Instant::now(),
                present: 0,
                seq: 0,
                dir,
            }
        }

        fn sr_first(name: &str) -> Self {
            larp_gpu::slfg::ready_for_test();
            let mut boot = Self::new(name);
            let upscaler = overlay::opt(&boot.state, "upscaler").unwrap();
            overlay::set_pick(&mut boot.state, upscaler, Some("dlss")).unwrap();
            boot.frame_reset();
            assert_eq!(dlss::upscaler_mode(), dlss::DLSS);
            boot
        }

        fn present(&mut self, batch: Option<ParsedBatch>) {
            self.present += 1;
            let now = self.started + 2 * POLL_INTERVAL * u32::try_from(self.present).unwrap();
            let mut batch = batch;
            self.controller.poll_present_with(
                &self.inbox,
                self.present,
                now,
                probe_headless(),
                Some(&mut self.state),
                || batch.take(),
            );
        }

        fn ask(&mut self, lines: &str) {
            self.seq += 1;
            self.present(Some(parse_batch(&format!("@seq = {}\n@persist = false\n{lines}\n", self.seq))));
        }

        fn acknowledged(&mut self) -> Option<String> {
            for _ in 0..=MIN_SETTLE_PRESENTS {
                self.present(None);
            }
            let done = done_path_for(&self.inbox);
            let text = std::fs::read_to_string(&done).ok()?;
            std::fs::remove_file(&done).unwrap();
            assert!(text.contains(&format!("\"seq\": {},", self.seq)) && text.contains("\"settled\": true"), "{text}");
            Some(text)
        }

        fn reset_requested(&mut self) -> bool {
            dlss::render_frame_begins(self.present);
            unsafe { std::mem::take(&mut *self.request) == 1 }
        }

        fn frame_reset(&mut self) {
            assert!(self.reset_requested());
            dlss::resetting();
        }

        fn takes_now(&mut self, key: &str, value: &str, effective: &str) {
            self.ask(&format!("{key} = {value}"));
            let text = self.acknowledged().expect("a live key needs no reset");
            assert!(text.contains(&row(key, value, "now", effective)), "{text}");
            assert!(!self.reset_requested(), "{key} raised a frame reset");
        }

        fn refuses(&mut self, key: &str, value: &str) {
            self.ask(&format!("{key} = {value}"));
            let text = self.acknowledged().expect("a refusal is told at once");
            assert!(text.contains(&format!("{{\"key\": \"{key}\", \"requested\": \"{value}\", \"status\": \"bad\"")), "{text}");
            assert!(!self.reset_requested(), "{key} raised a frame reset");
        }
    }

    impl Drop for Boot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn row(key: &str, requested: &str, status: &str, effective: &str) -> String {
        format!(
            "{{\"key\": \"{key}\", \"requested\": \"{requested}\", \"status\": \"{status}\", \"effective\": \"{effective}\", \"error\": null}}"
        )
    }

    fn in_a_boot_of_its_own(run: impl FnOnce()) {
        const CHILD: &str = "LARP_TEST_INBOX_BOOT";
        if std::env::var_os(CHILD).is_some() {
            return run();
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", std::thread::current().name().unwrap(), "--nocapture"]);
        for (var, _) in std::env::vars_os() {
            if var.to_string_lossy().starts_with("LARP_") {
                child.env_remove(var);
            }
        }
        let output = child.env(CHILD, "1").output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
    }

    fn path_tracing_built_in() {
        assert!(larp_gpu::pt::install(|| Some((0, 1))));
        larp_gpu::pt::publish();
        larp_gpu::pt::hit_scene_hooked();
        larp_gpu::pt::lights_hooked();
    }

    #[test]
    fn standalone_ray_tracing_switches_wait_for_the_frame_reset_and_leave_nothing_asked() {
        in_a_boot_of_its_own(|| {
            use larp_gpu::pt;
            let mut boot = Boot::new("standalone-switches");
            for key in ["graphics.standalone_rtao", "diag.pt_gi_only", "graphics.path_tracing"] {
                boot.refuses(key, if key.ends_with("path_tracing") { "full" } else { "on" });
            }
            path_tracing_built_in();
            let asked = || (pt::rtao_asked(), pt::gi_only_asked(), pt::hit_scene_needed(), pt::uncapped_lights_enabled());
            assert_eq!(asked(), (false, false, false, false));
            for (key, on) in [
                ("graphics.standalone_rtao", (true, false, false, false)),
                ("diag.pt_gi_only", (false, true, true, true)),
            ] {
                boot.refuses(key, "perhaps");
                assert_eq!(asked(), (false, false, false, false));
                for (value, after) in [("on", on), ("off", (false, false, false, false)), ("on", on), ("off", (false, false, false, false))] {
                    boot.ask(&format!("{key} = {value}"));
                    assert_eq!(asked().0, after.0, "{key} is taken in the same frame");
                    assert_eq!(asked().1, after.1, "{key} is taken in the same frame");
                    assert_eq!(boot.acknowledged(), None, "{key} = {value} was acknowledged before its frame reset");
                    boot.frame_reset();
                    let text = boot.acknowledged().expect("the reset went by");
                    let running = if key.ends_with("rtao") { pt::rtao_running() } else { pt::gi_only_running() };
                    assert!(text.contains(&row(key, value, "reset", if running { "on" } else { "off" })), "{text}");
                    assert_eq!(asked(), after, "{key} = {value}");
                    assert!(!boot.reset_requested(), "one switch, one reset");
                }
            }
        });
    }

    #[test]
    fn path_tracing_and_standalone_gi_are_never_shown_or_asked_together() {
        in_a_boot_of_its_own(|| {
            use larp_gpu::pt;
            use larp_ingame_ui::settings::value;
            let mut boot = Boot::new("gi-or-pt");
            path_tracing_built_in();
            let shown = |boot: &Boot| overlay::shown(&boot.state, UiSettingId::PathTracing);
            assert!(batch_requires_state(&parse_batch("diag.pt_gi_only = on")));
            boot.ask("diag.pt_gi_only = on");
            assert_eq!((shown(&boot), pt::gi_only_asked()), (Some(value::PT_OFF), true));
            boot.frame_reset();
            assert!(boot.acknowledged().is_some());

            boot.ask("graphics.path_tracing = full");
            assert_eq!((shown(&boot), pt::gi_only_asked()), (Some(value::PT_FULL), false));
            boot.frame_reset();
            let text = boot.acknowledged().expect("one reset takes the switch");
            assert!(!text.contains("\"bad\"") && !pt::switch_pending(), "{text}");
            assert_eq!(pt::suspended().map(|(mode, _)| mode), Some(2), "this boot has no ray reconstruction");

            boot.ask("diag.pt_gi_only = on");
            assert_eq!((shown(&boot), pt::gi_only_asked()), (Some(value::PT_OFF), true));
            boot.frame_reset();
            assert!(boot.acknowledged().is_some());
            assert_eq!(pt::suspended(), None, "path tracing is off, not waiting");

            boot.ask("diag.pt_gi_only = off");
            boot.frame_reset();
            assert!(boot.acknowledged().is_some());
            assert_eq!((shown(&boot), pt::gi_only_asked(), pt::suspended()), (Some(value::PT_OFF), false, None));
        });
    }

    #[test]
    fn bounce_light_and_distant_shadow_switches_act_at_once() {
        in_a_boot_of_its_own(|| {
            use larp_gpu::pt;
            let mut boot = Boot::new("live-switches");
            let on = || [pt::real_bounce_asked(), pt::uncapped_lights_asked(), crate::rt_distant::is_full()];
            let keys = ["diag.pt_real_bounce", "diag.pt_uncapped_lights", "graphics.rt_distant_full"];
            for key in keys {
                boot.refuses(key, "on");
            }
            assert_eq!(on(), [false; 3]);
            path_tracing_built_in();
            crate::rt_distant::hooked();
            for (i, key) in keys.into_iter().enumerate() {
                boot.refuses(key, "perhaps");
                assert_eq!(on(), [false; 3]);
                for value in ["on", "off", "on", "off"] {
                    boot.takes_now(key, value, value);
                    assert_eq!(on(), std::array::from_fn(|other| other == i && value == "on"), "{key}");
                }
            }
            assert!(!pt::hit_scene_needed() && !pt::uncapped_lights_enabled() && !pt::switch_pending());
        });
    }

    #[test]
    fn wave_two_switches_start_off_and_each_acts_alone_at_once() {
        in_a_boot_of_its_own(|| {
            use larp_gpu::pt;
            let mut boot = Boot::new("wave-two-switches");
            let on = || {
                [
                    rrdecode::specular_motion_enabled(),
                    pt::rtao_half_res_enabled(),
                    pt::pt_bounce_full_estimator_enabled(),
                    pt::retire_probe_resolve_requested(),
                    pt::sun_stats_enabled(),
                    pt::pt_reservoirs_enabled(),
                    pt::pt_radiance_cache_enabled(),
                ]
            };
            let keys = [
                "diag.rr_specular_motion",
                "diag.rtao_half_res",
                "diag.pt_bounce_full_estimator",
                "diag.pt_retire_probe_resolve",
                "diag.pt_sun_stats",
                "diag.pt_reservoirs",
                "diag.pt_radiance_cache",
            ];
            assert_eq!(on(), [false; 7]);
            for (i, key) in keys.into_iter().enumerate() {
                boot.refuses(key, "perhaps");
                assert_eq!(on(), [false; 7], "{key}");
                for value in ["on", "off", "on"] {
                    boot.takes_now(key, value, value);
                    assert_eq!(on(), std::array::from_fn(|other| other == i && value == "on"), "{key} = {value}");
                }
                boot.refuses(key, "perhaps");
                assert_eq!(on(), std::array::from_fn(|other| other == i), "{key} kept its value");
                boot.takes_now(key, "off", "off");
            }
            assert_eq!(on(), [false; 7]);
        });
    }

    #[test]
    fn the_exposure_knee_starts_on_and_changes_without_a_reset() {
        in_a_boot_of_its_own(|| {
            const KEY: &str = "diag.rr_exposure_knee";
            let mut boot = Boot::new("exposure-knee");
            assert!(rrdecode::frontdoor::exposure_knee_enabled());
            boot.refuses(KEY, "perhaps");
            assert!(rrdecode::frontdoor::exposure_knee_enabled());
            for value in ["off", "on", "off"] {
                boot.takes_now(KEY, value, value);
                assert_eq!(rrdecode::frontdoor::exposure_knee_enabled(), value == "on");
                assert!(!boot.reset_requested());
            }
        });
    }

    #[test]
    fn plant_shadows_start_on_and_change_without_a_reset() {
        in_a_boot_of_its_own(|| {
            use larp_gpu::pt::plants::plant_shadows_enabled;
            const KEY: &str = "diag.pt_plant_shadows";
            let mut boot = Boot::new("plant-shadows");
            assert!(plant_shadows_enabled());
            boot.refuses(KEY, "perhaps");
            assert!(plant_shadows_enabled());
            for value in ["off", "on", "off"] {
                boot.takes_now(KEY, value, value);
                assert_eq!(plant_shadows_enabled(), value == "on");
                assert!(!boot.reset_requested());
            }
        });
    }

    #[test]
    fn the_reflection_cut_is_acknowledged_off_while_a_ray_prepass_runs_on_stock_noise() {
        in_a_boot_of_its_own(|| {
            const KEY: &str = "diag.rr_reflection_cut";
            let mut boot = Boot::new("reflection-cut-latch");
            for value in ["on", "off", "on"] {
                boot.takes_now(KEY, value, value);
            }
            rrhit::RR_HASHED_FALLBACK.fetch_add(1, Ordering::Relaxed);
            for value in ["on", "off", "on"] {
                boot.takes_now(KEY, value, "off");
                assert_eq!(rrhit::reflection_cut_enabled(), value == "on");
            }
        });
    }

    #[test]
    fn the_reflection_rate_is_acknowledged_once_the_title_runs_it() {
        in_a_boot_of_its_own(|| {
            const KEY: &str = "diag.rr_full_rate";
            let mut boot = Boot::new("reflection-rate");
            boot.refuses(KEY, "full");
            let title = crate::rtultra::testing::ReflectionTitle::booted(None);
            let stock = title.rows();
            boot.refuses(KEY, "double");
            for (value, runs) in [("full", "full"), ("0", "half"), ("grid", "grid"), ("1", "full"), ("half", "half")] {
                boot.ask(&format!("{KEY} = {value}"));
                assert_eq!(boot.acknowledged(), None, "{value}");
                boot.frame_reset();
                title.frame_reset();
                let text = boot.acknowledged().expect("the reset went by");
                assert!(text.contains(&row(KEY, value, "reset", runs)), "{text}");
                assert!(!boot.reset_requested(), "one switch, one reset");
            }
            assert_eq!(title.rows(), stock);
        });
    }

    fn opaque_reflection_rate_roundtrip(enable: &str, pt: bool) {
        let mut boot = Boot::sr_first("opaque-rate-switch");
        let title = crate::rtultra::testing::ReflectionTitle::booted_from_env();
        let stock = title.rows();
        assert_eq!(crate::rtultra::reflection_rate(), ReflectionRate::Half);
        assert_eq!(stock.0.map(|row| row[0]), [1; 3]);
        if pt {
            path_tracing_built_in();
            title.enable_q3();
            larp_gpu::pt::pickable().unwrap();
        }

        for (setting, rate, shift) in [
            (enable, ReflectionRate::Full, 0),
            ("graphics.ray_reconstruction = off", ReflectionRate::Half, 1),
        ] {
            boot.ask(setting);
            assert!(
                crate::rtultra::reflection_rate_pending(),
                "{setting}: opaque rate stayed at {}, acknowledgement: {:?}",
                crate::rtultra::reflection_rate().as_str(),
                boot.acknowledged(),
            );
            assert_ne!(crate::rtultra::reflection_rate(), rate, "{setting}");
            boot.frame_reset();
            assert_eq!(boot.acknowledged(), None, "{setting}: reflection reset still pending");
            title.frame_reset();
            assert_eq!(crate::rtultra::reflection_rate(), rate, "{setting}");
            assert_eq!(title.rows().0.map(|row| row[0]), [shift; 3], "{setting}");
            assert_eq!(rrhit::full_res_reflections(), shift == 0, "{setting}");
            boot.acknowledged().unwrap();
        }
        assert_eq!(title.rows(), stock);
    }

    #[test]
    fn menu_switches_take_the_latched_opaque_rate_in_one_reset() {
        use crate::rtultra::{reflection_rate, reflection_rate_pending, testing::ReflectionTitle};
        use ReflectionRate::{Full, Grid, Half};
        in_a_boot_of_its_own(|| {
            larp_gpu::slfg::ready_for_test();
            for (env, sr, rr) in [("auto", Half, Full), ("half", Half, Half), ("grid", Grid, Grid), ("full", Full, Full)] {
                unsafe { std::env::set_var("LARP_RR_FULL_RATE", env) };
                let mut boot = Boot::new("menu-rate");
                dlss::ask_upscaler(Some(dlss::DLSS_RR));
                boot.frame_reset();
                let title = ReflectionTitle::booted_from_env();
                assert_eq!(reflection_rate(), rr);
                for (mode, expected) in [(dlss::DLSS, sr), (dlss::DLSS_RR, rr)] {
                    dlss::ask_upscaler(Some(mode));
                    assert!(!reflection_rate_pending());
                    boot.frame_reset();
                    assert_eq!(dlss::upscaler_mode(), mode);
                    title.frame_reset();
                    let (rows, culls, upscale) = title.rows();
                    let shift = u32::from(expected == Half);
                    assert_eq!(rows.map(|row| row[0]), [shift; 3]);
                    assert_eq!(culls, [if expected == Full { [-1.0, -0.5] } else { [0.0, 0.25] }; 4]);
                    assert_eq!(upscale, shift as u8);
                    assert_eq!(reflection_rate(), expected);
                    assert!(!reflection_rate_pending() && !boot.reset_requested());
                }
            }
        });
    }

    #[test]
    fn opaque_reflection_rate_follows_sr_rr_at_the_reset() {
        in_a_boot_of_its_own(|| opaque_reflection_rate_roundtrip("graphics.ray_reconstruction = on", false));
    }

    #[test]
    fn opaque_reflection_rate_follows_sr_pt_at_the_reset() {
        in_a_boot_of_its_own(|| opaque_reflection_rate_roundtrip("graphics.path_tracing = full", true));
    }

    #[test]
    fn opaque_reflection_rate_keeps_overrides_across_rr_toggles() {
        use ReflectionRate::{Full, Grid, Half};
        in_a_boot_of_its_own(|| {
            const KEY: &str = "diag.rr_full_rate";
            const ON: &str = "graphics.ray_reconstruction = on";
            const OFF: &str = "graphics.ray_reconstruction = off";
            for (env, [sr, rr], diag) in [
                ("full", [Full, Full], Half),
                ("half", [Half, Half], Full),
                ("grid", [Grid, Grid], Half),
                ("auto", [Half, Full], Half),
            ] {
                unsafe { std::env::set_var("LARP_RR_FULL_RATE", env) };
                let mut boot = Boot::sr_first("opaque-rate-override");
                let title = crate::rtultra::testing::ReflectionTitle::booted_from_env();
                assert_eq!(crate::rtultra::reflection_rate(), sr, "{env}");

                for (batch, rate) in [
                    (ON.to_owned(), rr),
                    (format!("{KEY} = {}", diag.as_str()), diag),
                    (OFF.to_owned(), diag),
                    (ON.to_owned(), diag),
                    (format!("{KEY} = auto\n{OFF}"), sr),
                    (format!("{ON}\n{KEY} = default"), rr),
                ] {
                    let changes = crate::rtultra::reflection_rate() != rate;
                    boot.ask(&batch);
                    assert_eq!(crate::rtultra::reflection_rate_pending(), changes, "{env}: {batch}");
                    if changes {
                        boot.frame_reset();
                    } else {
                        dlss::resetting();
                    }
                    title.frame_reset();
                    assert_eq!(crate::rtultra::reflection_rate(), rate, "{env}: {batch}");
                    boot.acknowledged().unwrap();
                }
            }
        });
    }

    #[test]
    fn a_pane_cut_disabled_in_the_boot_environment_stays_off_until_it_is_asked_for() {
        in_a_boot_of_its_own(|| {
            unsafe { std::env::set_var("LARP_RR_GLASS_CUT", "0") };
            unsafe { std::env::set_var("LARP_RR_WATER_CUT", " off ") };
            assert!(!rrhit::glass_cut_enabled() && !rrhit::water_cut_enabled());
            let mut boot = Boot::new("pane-cuts-disabled-at-boot");
            for (key, on) in [("diag.rr_glass_cut", [true, false]), ("diag.rr_water_cut", [true, true])] {
                boot.refuses(key, "perhaps");
                boot.takes_now(key, "on", "on");
                assert_eq!([rrhit::glass_cut_enabled(), rrhit::water_cut_enabled()], on, "{key}");
            }
        });
    }

    #[test]
    fn a_pane_cut_is_acknowledged_once_its_full_rate_targets_are_made() {
        in_a_boot_of_its_own(|| {
            let mut boot = Boot::new("pane-rates");
            let title = crate::rtultra::testing::ReflectionTitle::booted(None);
            let stock = title.pane_shifts();
            for key in ["diag.rr_glass_cut", "diag.rr_water_cut"] {
                boot.takes_now(key, "on", "on");
                boot.takes_now(key, "off", "off");
            }
            dlss::ask_upscaler(Some(dlss::DLSS_RR));
            dlss::resetting();
            for (key, pane) in [("diag.rr_glass_cut", 0), ("diag.rr_water_cut", 1)] {
                for value in ["on", "off", "on"] {
                    boot.ask(&format!("{key} = {value}"));
                    assert_eq!(boot.acknowledged(), None, "{key} {value}");
                    boot.frame_reset();
                    title.frame_reset();
                    assert_eq!(boot.acknowledged(), None, "the targets are not made yet");
                    title.recreates();
                    let text = boot.acknowledged().expect("the targets were made");
                    assert!(text.contains(&row(key, value, "reset", value)), "{text}");
                    assert!(!boot.reset_requested(), "one switch, one reset");
                    boot.takes_now(key, value, value);
                }
                assert_eq!(title.pane_shifts()[pane], [0; 4]);
            }
            for key in ["diag.rr_glass_cut", "diag.rr_water_cut"] {
                boot.ask(&format!("{key} = off"));
                boot.frame_reset();
                title.recreates();
                boot.acknowledged().expect("the reset went by");
            }
            assert_eq!(title.pane_shifts(), stock);

            boot.ask("diag.rr_glass_cut = on");
            boot.frame_reset();
            title.frame_reset();
            crate::rtultra::panes_recreated([false; 2]);
            let text = boot.acknowledged().expect("the targets were made at another size");
            assert!(text.contains(&row("diag.rr_glass_cut", "on", "reset", "off")), "{text}");
        });
    }

    #[test]
    fn the_pane_cuts_start_on_and_are_acknowledged_once_they_are_seen_running() {
        in_a_boot_of_its_own(|| {
            const KEYS: [&str; 2] = ["diag.rr_glass_cut", "diag.rr_water_cut"];
            assert!(rrhit::glass_cut_enabled() && rrhit::water_cut_enabled());
            let mut boot = Boot::new("pane-cuts-from-boot");
            let title = crate::rtultra::testing::ReflectionTitle::booted(None);
            dlss::ask_upscaler(Some(dlss::DLSS_RR));
            dlss::resetting();
            title.frame_reset();
            crate::rtultra::panes_recreated([false; 2]);
            let mut runs = ["off"; 2];
            for pane in [GLASS, WATER] {
                for (key, runs) in KEYS.into_iter().zip(runs) {
                    boot.takes_now(key, "on", runs);
                }
                crate::rtultra::pane_seen_whole(pane);
                runs[pane] = "on";
            }
            for key in KEYS {
                boot.takes_now(key, "on", "on");
            }
            assert!(!boot.reset_requested());
        });
    }

    static TITLE_TIER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);
    static BUILT_TIER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);

    fn title_takes_its_settings(own: u32) {
        assert!(super::super::QUEUED.swap(false, Ordering::AcqRel));
        TITLE_TIER.store(super::super::asked_bvh_tier().map_or(own, |tier| tier as u32), Ordering::Release);
    }

    fn bvh_tiers_read_back(forced: bool) {
        super::super::set_bvh_tier_readers(super::super::BvhTierReaders {
            set: || Some(TITLE_TIER.load(Ordering::Acquire)),
            running: || Some(BUILT_TIER.load(Ordering::Acquire)),
            forced,
        });
    }

    #[test]
    fn every_bvh_tier_is_switched_live_and_acknowledged_once_it_is_built() {
        in_a_boot_of_its_own(|| {
            const KEY: &str = "raw_block.bvh_quality";
            const OWN: u32 = 2;
            let mut boot = Boot::new("bvh-tier");
            bvh_tiers_read_back(false);
            boot.refuses(KEY, "highest");
            for (value, tier) in [
                ("low", 0),
                ("medium", 1),
                ("high", 2),
                ("ultra", 3),
                ("ultra+", 4),
                ("low", 0),
                ("default", OWN),
                ("ultra+", 4),
                ("default", OWN),
            ] {
                boot.ask(&format!("{KEY} = {value}"));
                assert_eq!(boot.acknowledged(), None, "the title has not taken {value}");
                super::super::follow_bvh_tier();
                assert!(!boot.reset_requested(), "no reset before the title has the tier");
                title_takes_its_settings(OWN);
                assert_eq!(boot.acknowledged(), None, "{value} is not built");
                super::super::follow_bvh_tier();
                boot.frame_reset();
                BUILT_TIER.store(TITLE_TIER.load(Ordering::Acquire), Ordering::Release);
                let text = boot.acknowledged().expect("the tier is built");
                let runs = if value == "default" { "high" } else { value };
                assert!(text.contains(&row(KEY, value, "reset", runs)), "{text}");
                assert_eq!(BUILT_TIER.load(Ordering::Acquire), tier);
                super::super::follow_bvh_tier();
                assert!(!boot.reset_requested(), "one switch, one reset");
            }
        });
    }

    #[test]
    fn a_bvh_tier_forced_at_launch_refuses_the_inbox() {
        in_a_boot_of_its_own(|| {
            let mut boot = Boot::new("bvh-forced");
            bvh_tiers_read_back(true);
            boot.refuses("raw_block.bvh_quality", "low");
            assert_eq!(super::super::asked_bvh_tier(), None);
            assert_eq!(overlay::lock_reason(&boot.state, UiSettingId::RawBvhQuality), Some(larp_ingame_ui::host::LockReason::Launch));
        });
    }

    #[test]
    fn unified_inbox_supports_restart_preset_scope_and_ephemeral_isolation() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("unified-preset-restart");
        let lmb = dir.join("lmb.toml");
        let seed = "[graphics]\nlod_scale = \"4\"\nupscaler_mode = \"quality\"\n\n[display]\nframe_rate = 90\n";
        std::fs::write(&lmb, seed).unwrap();
        lmb_config::set_active_path(Some(lmb.clone()));
        let mut s = fresh_state(dir.join("settings.ini"));

        let eph = parse_batch(
            "
            @persist = false
            graphics.rt_gi_ultra = on
            preset = ps5_pro
            preset = does_not_exist
            display.hdr_paper_white = 550
            rt_gi_ultra = 1
            ",
        );
        let (res, _) = apply_batch(&eph, Some(&mut s));
        assert_eq!(res[0].key, "graphics.rt_gi_ultra");
        assert_eq!(res[0].status, ApplyStatus::Reset);
        assert_eq!(res[1].key, "preset");
        assert_eq!(res[1].status, ApplyStatus::Reset);
        assert_eq!(res[1].effective.as_deref(), Some("ps5_pro"));
        assert_eq!(res[2].status, ApplyStatus::Bad);
        assert_eq!(res[3].status, ApplyStatus::Bad);
        assert_eq!((res[4].key.as_str(), res[4].status), ("graphics.rt_gi_ultra", ApplyStatus::Reset));
        assert_eq!(std::fs::read_to_string(&lmb).unwrap(), seed, "@persist = false must not mutate lmb.toml");

        let p1 = parse_batch("@persist = true\ngraphics.rt_gi_ultra = on\n");
        let (r1, _) = apply_batch(&p1, Some(&mut s));
        assert_eq!(r1[0].status, ApplyStatus::Reset);
        let after_gi = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&lmb).unwrap());
        assert_eq!(after_gi.get("graphics", "rt_gi_ultra"), Some(&LmbValue::Bool(true)));

        let p2 = parse_batch("@persist = true\npreset = ps5_pro\n");
        let (r2, _) = apply_batch(&p2, Some(&mut s));
        assert_eq!(r2[0].status, ApplyStatus::Reset);
        assert_eq!(r2[0].effective.as_deref(), Some("ps5_pro"));
        let after_preset = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&lmb).unwrap());
        assert_eq!(after_preset.get("graphics", "lod_scale"), None, "preset must clear leaked lod_scale");
        assert_eq!(after_preset.get("graphics", "rt_gi_ultra"), Some(&LmbValue::Bool(false)));
        assert_eq!(after_preset.get("graphics", "rt_ultra").and_then(LmbValue::as_str), Some("crisp"));
        assert_eq!(
            after_preset.get("meta", "profile").and_then(LmbValue::as_str),
            Some("ps5_pro")
        );
        assert_eq!(
            after_preset.get("display", "frame_rate"),
            Some(&LmbValue::Int(90)),
            "UserPersonal frame_rate must survive preset switch"
        );

        lmb_config::set_active_path(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_controller_and_memory_settings_reach_the_file_and_session_ones_do_not() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _lmb_guard = ActiveLmbGuard(lmb_config::active_path());
        let dir = scratch("persist-live-arms");
        let lmb = dir.join("lmb.toml");
        std::fs::write(&lmb, "[display]\nframe_rate = 90\n").unwrap();
        lmb_config::set_active_path(Some(lmb.clone()));
        let mut s = fresh_state(dir.join("settings.ini"));
        let kept = crate::modules::gameinput::mixed_input_enabled();

        for id in [
            CoreId::DsHapticsGain,
            CoreId::DsSpeakerGain,
            CoreId::DsSpeaker,
            CoreId::DsPoliceRadio,
            CoreId::DsTriggerStrength,
            CoreId::DsTriggerRumble,
            CoreId::DsLightbar,
            CoreId::MixedInput,
            CoreId::VramLimit,
        ] {
            let def = REGISTRY.iter().find(|def| def.id == id).unwrap();
            let tokens: Vec<String> = match def.kind {
                Kind::Bool => vec!["on".into(), "off".into()],
                Kind::Enum(choices) => choices.iter().map(|c| c.text.to_owned()).collect(),
                Kind::IntRange { min, max, .. } => vec![min.to_string(), max.to_string()],
                Kind::FloatStep { .. } | Kind::Text => vec![def.default.to_owned()],
            };
            let other = tokens.iter().find(|token| !token.eq_ignore_ascii_case(def.default)).unwrap_or(&tokens[0]);
            let read = || {
                let text = std::fs::read_to_string(&lmb).unwrap();
                larp_settings_core::toml::LmbDoc::parse(&text).get(def.section, def.key).cloned()
            };
            for (persist, want) in [(false, None), (true, typed_registry_value(def, other))] {
                let batch = parse_batch(&format!("@persist = {persist}\n{}.{} = {other}\n", def.section, def.key));
                let (results, _) = apply_batch(&batch, Some(&mut s));
                assert_eq!((results[0].status, results[0].error.as_deref()), (ApplyStatus::Now, None), "{}", def.key);
                assert_eq!(read(), want, "{} = {other}, persist {persist}", def.key);
            }
        }
        assert!(!crate::modules::gameinput::mixed_input_enabled());
        assert_eq!(overlay::chosen(&s.opts[overlay::opt(&s, "vram_limit").unwrap()]), Some("50%"));

        crate::modules::gameinput::set_mixed_input_enabled(kept);
        larp_gpu::cardmem::ask_percent(0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
