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
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use larp_game::settings::When as EngineWhen;
use larp_gpu::dlss;
use larp_gpu::hot_swap::{self, LiveProbe};
use larp_gpu::mv_flicker;
use larp_gpu::rrdecode;
use larp_gpu::rrhit;
use larp_gpu::rrraw::state as rrraw;
use larp_gpu::sampler;
use larp_ingame_ui::SettingId as UiSettingId;
use larp_ingame_ui::settings::value as ui_value;
use larp_settings_core::presets::{BUILTIN_PRESETS, apply_preset};
use larp_settings_core::registry::{BlockKind, Kind, RAW_BLOCK_REGISTRY, REGISTRY, RawBlockDef, SettingDef, SettingId as CoreId, When as CoreWhen};
use larp_settings_core::toml::{LmbValue, parse_tolerant_bool};

use super::overlay;
use super::{State, lmb_config, state, store};
use crate::modules::gameinput::mouse;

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
    RrPreset,
    RrMask,
    RrHitDistance,
    RrHitFilter,
    RrRaw,
    RrRawKeep,
    RrRawGuides,
    RrRawSpecmv,
    MvFlicker,
}

impl DiagKey {
    #[cfg(test)]
    pub const ALL: [Self; 9] = [
        Self::RrPreset,
        Self::RrMask,
        Self::RrHitDistance,
        Self::RrHitFilter,
        Self::RrRaw,
        Self::RrRawKeep,
        Self::RrRawGuides,
        Self::RrRawSpecmv,
        Self::MvFlicker,
    ];

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::RrPreset => "diag.rr_preset",
            Self::RrMask => "diag.rr_mask",
            Self::RrHitDistance => "diag.rr_hit_distance",
            Self::RrHitFilter => "diag.rr_hit_filter",
            Self::RrRaw => "diag.rr_raw",
            Self::RrRawKeep => "diag.rr_raw_keep",
            Self::RrRawGuides => "diag.rr_raw_guides",
            Self::RrRawSpecmv => "diag.rr_raw_specmv",
            Self::MvFlicker => "diag.mv_flicker",
        }
    }

    fn from_key(key: &str) -> Option<Self> {
        let lower = key.trim().to_ascii_lowercase();
        let short = lower.strip_prefix("diag.").unwrap_or(&lower);
        match short {
            "rr_preset" => Some(Self::RrPreset),
            "rr_mask" => Some(Self::RrMask),
            "rr_hit_distance" => Some(Self::RrHitDistance),
            "rr_hit_filter" => Some(Self::RrHitFilter),
            "rr_raw" => Some(Self::RrRaw),
            "rr_raw_keep" => Some(Self::RrRawKeep),
            "rr_raw_guides" => Some(Self::RrRawGuides),
            "rr_raw_specmv" => Some(Self::RrRawSpecmv),
            "mv_flicker" => Some(Self::MvFlicker),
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
}

impl SettingResult {
    fn ok(key: impl Into<String>, requested: impl Into<String>, status: ApplyStatus, effective: Option<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status,
            effective,
            error: None,
        }
    }

    fn start(key: impl Into<String>, requested: impl Into<String>, effective: Option<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status: ApplyStatus::Start,
            effective,
            error: None,
        }
    }

    fn bad(key: impl Into<String>, requested: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            requested: requested.into(),
            status: ApplyStatus::Bad,
            effective: None,
            error: Some(error.into()),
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
struct ResetExpectations {
    any_reset: bool,
    expect_upscaler_reset: bool,
    expect_dlss_reset: bool,
    target_upscaler: Option<u32>,
    expected_fg: Option<u32>,
    expect_block_reset: bool,
    expected_raw: Option<rrraw::Request>,
}

struct PendingDone {
    seq: u64,
    started_at: Instant,
    settle_timeout: Duration,
    ready_present_seq: Option<u64>,
    required_reset_gen: u64,
    upscaler_switch_observed: bool,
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
        ResolvedKey::Diag(_) | ResolvedKey::RawBlock(_) | ResolvedKey::Preset | ResolvedKey::Unknown | ResolvedKey::Ambiguous => false,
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

        if !expect.any_reset {
            let applied_ms = now
                .saturating_duration_since(queued_at)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64;
            let reset_count = dlss::reset_count();
            let settled = !timed_out_waiting_init;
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

            if pending.ready_present_seq.is_none() {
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
                let raw_check = check_raw_settled(pending.expect.expected_raw, probe.raw);
                if let Err(refused) = raw_check {
                    for item in &mut pending.results {
                        if item.key.starts_with("diag.rr_raw") && item.status == ApplyStatus::Reset {
                            item.error = Some(refused.clone());
                        }
                    }
                    finished = Some(false);
                } else if waited >= MIN_SETTLE_PRESENTS {
                    if !probe.live_gpu {
                        let block_settled =
                            !pending.expect.expect_block_reset || !super::QUEUED.load(Ordering::Acquire);
                        if raw_check == Ok(true) && block_settled {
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
                            && raw_check == Ok(true)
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
        refresh_post_settle_effective(&mut pending.results, probe);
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
            settled,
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

fn check_raw_settled(req: Option<rrraw::Request>, probe: rrraw::Probe) -> Result<bool, String> {
    let Some(req) = req else {
        return Ok(true);
    };
    if let (Some(asked), Some((refused, why))) = (req.keep, probe.keep_refused)
        && asked == refused
    {
        return Err(format!("rr_raw_keep {asked:03x} refused: {why}"));
    }
    Ok(req.wanted.is_none_or(|want| probe.settled(want))
        && req.keep.is_none_or(|keep| probe.knobs.keep == keep)
        && req.guides.is_none_or(|guides| probe.knobs.guides == guides)
        && req.specmv.is_none_or(|specmv| probe.knobs.specmv == specmv))
}

fn refresh_post_settle_effective(results: &mut [SettingResult], probe: LiveProbe) {
    for item in results {
        if item.status != ApplyStatus::Reset {
            continue;
        }
        match item.key.as_str() {
            "diag.rr_raw" => {
                item.effective = Some(if probe.raw.engaged { "1" } else { "0" }.to_owned());
            }
            "diag.rr_raw_keep" => {
                item.effective = Some(format!("{:03x}", probe.raw.knobs.keep));
            }
            "diag.rr_raw_guides" => {
                item.effective = Some(if probe.raw.knobs.guides { "surfaces" } else { "none" }.to_owned());
            }
            "diag.rr_raw_specmv" => {
                item.effective = Some(if probe.raw.knobs.specmv { "1" } else { "0" }.to_owned());
            }
            "diag.rr_preset" => {
                item.effective = Some(dlss::effective_rr_preset().to_owned());
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Batch application across all 104 REGISTRY settings + 8 diag.* keys
// ---------------------------------------------------------------------------

fn apply_batch(batch: &ParsedBatch, mut state: Option<&mut State>) -> (Vec<SettingResult>, ResetExpectations) {
    let mut results = batch.pre_errors.clone();
    let mut expect = ResetExpectations::default();

    // Collect diag.rr_raw* requests so multiple raw lines stage atomically together.
    let mut raw_req = rrraw::Request::default();
    let mut raw_result_indices: Vec<(usize, DiagKey)> = Vec::new();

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
            ResolvedKey::Diag(diag) => match diag {
                DiagKey::RrRaw | DiagKey::RrRawKeep | DiagKey::RrRawGuides | DiagKey::RrRawSpecmv => {
                    match parse_diag_raw_field(diag, &entry.requested, &mut raw_req) {
                        Ok(()) => {
                            let idx = results.len();
                            results.push(SettingResult::ok(
                                diag.canonical_name(),
                                &entry.requested,
                                ApplyStatus::Reset,
                                None,
                            ));
                            raw_result_indices.push((idx, diag));
                        }
                        Err(err) => results.push(SettingResult::bad(
                            diag.canonical_name(),
                            &entry.requested,
                            err,
                        )),
                    }
                }
                _ => {
                    let res = apply_diag_non_raw(diag, &entry.requested, &mut expect);
                    results.push(res);
                }
            },
            ResolvedKey::Preset => {
                let res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut());
                results.push(res);
            }
            ResolvedKey::RawBlock(raw_def) => {
                let res = apply_raw_block_setting(raw_def, &entry.requested, batch.persist, state.as_deref_mut());
                results.push(res);
            }
            ResolvedKey::Registry(def) => {
                if entry.raw_key.trim().eq_ignore_ascii_case("preset") && is_builtin_preset(&entry.requested) {
                    let res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut());
                    results.push(res);
                } else if def.id == CoreId::GraphicsPreset && is_builtin_preset(&entry.requested) {
                    let mut res = apply_preset_command(&entry.requested, batch.persist, state.as_deref_mut());
                    res.key = canonical_key(def);
                    results.push(res);
                } else {
                    let res = apply_registry_setting(def, &entry.requested, batch.persist, state.as_deref_mut(), &mut expect);
                    results.push(res);
                }
            }
        }
    }

    if !raw_result_indices.is_empty() {
        match rrraw::stage(raw_req) {
            Ok(()) => {
                expect.any_reset = true;
                expect.expected_raw = Some(raw_req);
                let probe = rrraw::probe();
                for (idx, diag) in raw_result_indices {
                    results[idx].effective = Some(match diag {
                        DiagKey::RrRaw => if probe.engaged { "1" } else { "0" }.to_owned(),
                        DiagKey::RrRawKeep => format!("{:03x}", probe.knobs.keep),
                        DiagKey::RrRawGuides => if probe.knobs.guides { "surfaces" } else { "none" }.to_owned(),
                        DiagKey::RrRawSpecmv => if probe.knobs.specmv { "1" } else { "0" }.to_owned(),
                        _ => unreachable!(),
                    });
                }
            }
            Err(refusal) => {
                let msg = hot_swap::raw_refusal_message(refusal).to_owned();
                for (idx, _) in raw_result_indices {
                    results[idx].status = ApplyStatus::Bad;
                    results[idx].effective = None;
                    results[idx].error = Some(msg.clone());
                }
            }
        }
    }

    (results, expect)
}

fn parse_diag_raw_field(diag: DiagKey, raw: &str, out: &mut rrraw::Request) -> Result<(), String> {
    match diag {
        DiagKey::RrRaw => {
            let b = rrraw::parse_switch(raw)
                .or_else(|| parse_tolerant_bool(raw))
                .ok_or_else(|| format!("invalid diag.rr_raw: {raw:?} (expected 0/1/off/on)"))?;
            out.wanted = Some(b);
            Ok(())
        }
        DiagKey::RrRawKeep => {
            let mask = rrraw::parse_keep(raw).map_err(|why| {
                format!("invalid diag.rr_raw_keep: {raw:?} ({why}; nonzero hex mask up to 12 bits)")
            })?;
            out.keep = Some(mask);
            Ok(())
        }
        DiagKey::RrRawGuides => {
            let guides = rrraw::parse_guides(raw)
                .ok_or_else(|| format!("invalid diag.rr_raw_guides: {raw:?} (expected surfaces or none)"))?;
            out.guides = Some(guides);
            Ok(())
        }
        DiagKey::RrRawSpecmv => {
            let b = rrraw::parse_switch(raw)
                .or_else(|| parse_tolerant_bool(raw))
                .ok_or_else(|| format!("invalid diag.rr_raw_specmv: {raw:?} (expected 0/1/off/on)"))?;
            out.specmv = Some(b);
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn apply_diag_non_raw(diag: DiagKey, raw: &str, expect: &mut ResetExpectations) -> SettingResult {
    let key = diag.canonical_name();
    match diag {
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
        _ => unreachable!(),
    }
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

    // All 59 When::Restart settings (including graphics.rr_raw) are recognized and reported as
    // "start". With @persist = false (the default), nothing on disk is touched. With @persist = true,
    // persist atomically to lmb.toml through the unified canonical document path.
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

fn apply_preset_command(raw: &str, persist: bool, state: Option<&mut State>) -> SettingResult {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    let Some(preset) = BUILTIN_PRESETS.iter().find(|p| p.name.eq_ignore_ascii_case(&norm)) else {
        return SettingResult::bad("preset", raw, format!("unknown preset: {raw:?}"));
    };
    if !persist {
        return SettingResult::start("preset", raw, Some(preset.name.clone()));
    }
    let Some(lmb_path) = lmb_config::active_path() else {
        return SettingResult::bad("preset", raw, "no active lmb.toml");
    };
    let _ = lmb_config::flush_lmb_writes_sync();
    if let Err(err) = lmb_config::update_canonical_atomic(&lmb_path, |doc| {
        apply_preset(doc, preset);
        doc.set("meta", "profile", preset.name.as_str());
    }) {
        return SettingResult::bad("preset", raw, format!("failed to persist preset: {err}"));
    }
    if let Some(s) = state {
        s.store.canon_doc = std::cell::OnceCell::new();
        s.store.template = None;
    }
    SettingResult::start("preset", raw, Some(preset.name.clone()))
}

fn apply_raw_block_setting(
    raw_def: &'static RawBlockDef,
    raw: &str,
    persist: bool,
    state: Option<&mut State>,
) -> SettingResult {
    let key = format!("raw_block.{}", raw_def.key);
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        if persist && let Err(err) = persist_canonical_entry(state, "raw_block", raw_def.key, None) {
            return SettingResult::bad(key, raw, err);
        }
        return SettingResult::start(key, raw, Some("default".to_owned()));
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
    if persist
        && let Err(err) =
            persist_canonical_entry(state, "raw_block", raw_def.key, Some(LmbValue::from(canonical)))
    {
        return SettingResult::bad(key, raw, err);
    }
    SettingResult::start(key, raw, Some(canonical.to_owned()))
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
        _ => SettingResult::start(key, raw, None),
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
mod tests {
    use super::*;
    use larp_game::settings::SETTINGS;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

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
            raw: rrraw::probe(),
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
        assert_eq!(REGISTRY.len(), 107);
        assert_eq!(live_count, 36);
        assert_eq!(reset_count, 10);
        assert_eq!(restart_count, 61);

        for def in REGISTRY {
            let full = format!("{}.{}", def.section, def.key);
            assert!(
                matches!(resolve_key(&full), ResolvedKey::Registry(d) if d.id == def.id),
                "canonical key {full} failed to resolve"
            );
            if def.id == CoreId::RrRaw {
                // Bare `rr_raw` exists in both `graphics.rr_raw` and `diag.rr_raw`.
                assert!(matches!(resolve_key(def.key), ResolvedKey::Ambiguous));
            } else {
                assert!(
                    matches!(resolve_key(def.key), ResolvedKey::Registry(d) if d.id == def.id),
                    "short key {} failed to resolve unambiguously",
                    def.key
                );
            }
        }

        assert_eq!(DiagKey::ALL.len(), 9);
        for diag in DiagKey::ALL {
            let full = diag.canonical_name();
            let short = full.strip_prefix("diag.").unwrap();
            assert!(matches!(resolve_key(full), ResolvedKey::Diag(d) if d == diag));
            if diag == DiagKey::RrRaw {
                assert!(matches!(resolve_key(short), ResolvedKey::Ambiguous));
            } else {
                assert!(matches!(resolve_key(short), ResolvedKey::Diag(d) if d == diag));
            }
        }

        assert!(matches!(resolve_key("graphics_preset"), ResolvedKey::Preset));
        assert!(matches!(resolve_key("raw_block.shadow_alpha_shadow_quality"), ResolvedKey::RawBlock(_)));
        assert!(matches!(resolve_key("graphics.nonexistent"), ResolvedKey::Unknown));
        assert!(matches!(resolve_key("diag.nonexistent"), ResolvedKey::Unknown));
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
        assert_eq!(by_idx(9).status, ApplyStatus::Start);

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
            ("LARP_SETTINGS_INBOX", r"C:\larp\qa\inbox.txt"),
            ("LARP_QA_REMOTE", "1"),
            ("LARP_BENCH_ROUTE", r"C:\larp\qa\route.txt"),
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
            raw: rrraw::probe(),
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

        // Verify all 8 diag keys: 4 non-raw apply cleanly; rr_raw* fails closed when boot is not armed.
        let diag_batch = parse_batch(
            "
            diag.rr_preset = f
            diag.rr_mask = responsivity
            diag.rr_hit_distance = off
            diag.rr_hit_filter = nearest
            diag.rr_raw = 1
            diag.rr_raw_keep = fff
            diag.rr_raw_guides = surfaces
            diag.rr_raw_specmv = 1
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
        // Unarmed test boot: rr_raw* must be refused fail-closed as "bad" with refusal reason.
        for item in &diag_res[4..8] {
            assert_eq!(item.status, ApplyStatus::Bad, "{item:?}");
            assert!(item.error.as_deref().unwrap_or("").contains("LARP_RR_RAW"), "{item:?}");
        }
        assert_eq!(diag_res[8].status, ApplyStatus::Now);
        assert_eq!(diag_res[8].effective.as_deref(), Some("verbose"));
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
            ",
        );
        let (res, _) = apply_batch(&sweep, Some(&mut s));
        assert_eq!(res.len(), 25);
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
    fn unified_inbox_supports_rr_raw_preset_scope_and_ephemeral_isolation() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch("unified-preset-rr-raw");
        let lmb = dir.join("lmb.toml");
        let seed = "[graphics]\nlod_scale = \"4\"\nupscaler_mode = \"quality\"\n\n[display]\nframe_rate = 90\n";
        std::fs::write(&lmb, seed).unwrap();
        lmb_config::set_active_path(Some(lmb.clone()));
        let mut s = fresh_state(dir.join("settings.ini"));

        // 1. @persist = false: graphics.rr_raw and preset = ps5_pro report Start without writing lmb.toml;
        //    display.hdr_paper_white = 550 is rejected (aligned 80..=500 range); bare rr_raw is Ambiguous.
        let eph = parse_batch(
            "
            @persist = false
            graphics.rr_raw = on
            preset = ps5_pro
            preset = does_not_exist
            display.hdr_paper_white = 550
            rr_raw = 1
            ",
        );
        let (res, _) = apply_batch(&eph, Some(&mut s));
        assert_eq!(res[0].key, "graphics.rr_raw");
        assert_eq!(res[0].status, ApplyStatus::Start);
        assert_eq!(res[1].key, "preset");
        assert_eq!(res[1].status, ApplyStatus::Start);
        assert_eq!(res[1].effective.as_deref(), Some("ps5_pro"));
        assert_eq!(res[2].status, ApplyStatus::Bad);
        assert_eq!(res[3].status, ApplyStatus::Bad);
        assert_eq!(res[4].status, ApplyStatus::Bad);
        assert!(res[4].error.as_deref().unwrap_or("").contains("ambiguous"));
        assert_eq!(std::fs::read_to_string(&lmb).unwrap(), seed, "@persist = false must not mutate lmb.toml");

        // 2. @persist = true: graphics.rr_raw persists to lmb.toml.
        let p1 = parse_batch("@persist = true\ngraphics.rr_raw = on\n");
        let (r1, _) = apply_batch(&p1, Some(&mut s));
        assert_eq!(r1[0].status, ApplyStatus::Start);
        let after_rr = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&lmb).unwrap());
        assert_eq!(after_rr.get("graphics", "rr_raw"), Some(&LmbValue::Bool(true)));

        // 3. @persist = true: PS5 Pro enables Beer RR, clears leaked LOD scale,
        //    and preserves the user's frame rate cap.
        let p2 = parse_batch("@persist = true\npreset = ps5_pro\n");
        let (r2, _) = apply_batch(&p2, Some(&mut s));
        assert_eq!(r2[0].status, ApplyStatus::Start);
        assert_eq!(r2[0].effective.as_deref(), Some("ps5_pro"));
        let after_preset = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&lmb).unwrap());
        assert_eq!(after_preset.get("graphics", "lod_scale"), None, "preset must clear leaked lod_scale");
        assert_eq!(after_preset.get("graphics", "rr_raw"), Some(&LmbValue::Bool(true)));
        assert_eq!(after_preset.get("graphics", "rt_ultra").and_then(LmbValue::as_str), Some("crisp"));
        assert_eq!(after_preset.get("graphics", "rr_rt_blend").and_then(LmbValue::as_str), Some("off"));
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
}
