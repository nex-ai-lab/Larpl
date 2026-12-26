//! Background release update checker (dynamic `winhttp.dll` FFI, zero new crates)
//! and atomic staged zip updater with mandatory `SHA256SUMS.txt` verification,
//! split-part reassembly, Windows `.old` self-replace + rollback, and
//! strict preservation of user files (`lmb.toml`, `saves/`, `data/`, `mods/`,
//! `mfg/`, `bin/mfg/`, `bin/dlssnr/`, `logs/`, and shader caches), pre-update
//! `lmb.toml` backup snapshots, and user-initiated rollback to the previous version.

use super::*;
use larp_settings::{legacy::parse_engine_version, semver::Version};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Seek, SeekFrom};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};

#[cfg(windows)]
mod winhttp;

/// Primary GitHub Releases API endpoint (all releases; drafts ignored).
pub const DEFAULT_RELEASE_API: &str =
    "https://api.github.com/repos/larp-more-better/larp-more-better/releases";
/// Optional release mirror for distributor builds.
pub const DEFAULT_FALLBACK_RELEASE_API: Option<&str> = option_env!("LARP_FALLBACK_RELEASE_API");
/// Default web releases page used for Release Notes fallback.
pub const DEFAULT_RELEASES_PAGE: &str =
    "https://github.com/larp-more-better/larp-more-better/releases";

pub const EXTERNAL_UPDATER_VAR: &str = "RECOMPLAUNCHER";
const MAX_API_BYTES: usize = 4 << 20;
const MAX_SUMS_BYTES: usize = 2 << 20;
const MAX_DOWNLOAD_BYTES: usize = 2 << 30;
const MAX_ENTRY_BYTES: u64 = 512 << 20;
const MAX_TOTAL_EXTRACTED_BYTES: u64 = 3 << 30;
const STREAM_CHUNK_BYTES: usize = 64 << 10;
const PART_PREFIX: &str = ".update-download-";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateChannel {
    #[default]
    Auto,
    Stable,
    Experimental,
}

impl UpdateChannel {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stable" => Self::Stable,
            "experimental" | "preview" | "beta" | "prerelease" | "pre" => Self::Experimental,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Stable => "stable",
            Self::Experimental => "experimental",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Stable => "Stable",
            Self::Experimental => "Experimental",
        }
    }

    /// `"auto"` tracks prereleases when currently running a prerelease (e.g.
    /// `v0.7.0-experimental`) and tracks stable when running a stable release.
    pub fn includes_prereleases(self, current: &Version) -> bool {
        match self {
            Self::Stable => false,
            Self::Experimental => true,
            Self::Auto => !current.pre.is_empty(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAssetPart {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: String,
    pub notes: String,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub html_url: Option<String>,
    pub asset_name: Option<String>,
    pub asset_url: Option<String>,
    pub asset_sha256: Option<String>,
    #[serde(default)]
    pub asset_parts: Vec<ReleaseAssetPart>,
    #[serde(default)]
    pub checksums_url: Option<String>,
    #[serde(default)]
    pub total_bytes: Option<u64>,
    #[serde(default)]
    pub source: Option<String>,
}

impl ReleaseInfo {
    pub fn has_download(&self) -> bool {
        self.asset_url.is_some() || !self.asset_parts.is_empty()
    }

    pub fn release_page_url(&self) -> String {
        if let Some(url) = self
            .html_url
            .as_deref()
            .map(str::trim)
            .filter(|u| u.starts_with("https://"))
        {
            return url.to_string();
        }
        if self.tag.trim().is_empty() {
            DEFAULT_RELEASES_PAGE.into()
        } else {
            format!("{DEFAULT_RELEASES_PAGE}/tag/{}", self.tag.trim())
        }
    }

    /// Compact single-line changelog preview suitable for the Home banner.
    pub fn notes_preview(&self, max_chars: usize) -> String {
        let mut pieces = Vec::new();
        for raw in self.notes.lines() {
            let trimmed = raw
                .trim()
                .trim_start_matches('#')
                .trim()
                .trim_start_matches(['-', '*', '•'])
                .trim();
            if trimmed.is_empty() || trimmed.starts_with("```") {
                continue;
            }
            let cleaned = trimmed.replace(['`', '*'], "");
            let cleaned = cleaned.trim();
            if !cleaned.is_empty() {
                pieces.push(cleaned.to_string());
                if pieces.len() >= 2 {
                    break;
                }
            }
        }
        let joined = pieces.join(" · ");
        if joined.chars().count() <= max_chars {
            joined
        } else {
            let mut out: String = joined.chars().take(max_chars.saturating_sub(1)).collect();
            out.push('…');
            out
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpdateStatus {
    UpToDate(String),
    UpdateAvailable(ReleaseInfo),
    Skipped(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostUpdateAction {
    ReconvertPePreservingPacks,
    InvalidateShaders,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdatePlan {
    pub post_update_actions: Vec<PostUpdateAction>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateApplyReport {
    pub files_updated: usize,
    #[serde(default)]
    pub plan: UpdatePlan,
    #[serde(default)]
    pub rollback_snapshot_pending: bool,
    pub awaiting_exit: bool,
    #[serde(default)]
    pub relaunch_exe: Option<PathBuf>,
    pub preserved_paths: Vec<String>,
    #[serde(default)]
    pub lmb_backup_path: Option<PathBuf>,
    #[serde(default)]
    pub rolled_back: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackInfo {
    pub from_version: String,
    pub to_version: String,
    pub created_at: i64,
    pub paths: Vec<PathBuf>,
    pub has_lmb_backup: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpdateStage {
    #[default]
    Idle,
    Checking,
    Downloading,
    Verifying,
    Extracting,
    Applying,
    Restarting,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateProgress {
    pub stage: UpdateStage,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
    pub detail: String,
}

impl UpdateProgress {
    pub fn fraction(&self) -> Option<f32> {
        match self.stage {
            UpdateStage::Downloading => self
                .bytes_total
                .filter(|&t| t > 0)
                .map(|t| (self.bytes_done as f32 / t as f32).clamp(0.0, 1.0)),
            UpdateStage::Verifying => Some(0.92),
            UpdateStage::Extracting => Some(0.95),
            UpdateStage::Applying => Some(0.98),
            UpdateStage::Restarting => Some(1.0),
            UpdateStage::Idle | UpdateStage::Checking => None,
        }
    }

    pub fn summary(&self) -> String {
        match self.stage {
            UpdateStage::Idle => String::new(),
            UpdateStage::Checking => {
                if self.detail.is_empty() {
                    "Checking for updates…".into()
                } else {
                    self.detail.clone()
                }
            }
            UpdateStage::Downloading => match self.bytes_total.filter(|&t| t > 0) {
                Some(total) => {
                    let pct = ((self.bytes_done as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                    format!(
                        "Downloading update · {} / {} ({:.0}%)",
                        format_bytes(self.bytes_done),
                        format_bytes(total),
                        pct
                    )
                }
                None if self.bytes_done > 0 => {
                    format!("Downloading update · {}", format_bytes(self.bytes_done))
                }
                None => "Downloading update…".into(),
            },
            UpdateStage::Verifying => "Verifying SHA-256 checksum…".into(),
            UpdateStage::Extracting => "Extracting update safely…".into(),
            UpdateStage::Applying => "Applying update & preserving user files…".into(),
            UpdateStage::Restarting => "Restarting updated launcher…".into(),
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn set_progress(
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
    stage: UpdateStage,
    bytes_done: u64,
    bytes_total: Option<u64>,
    detail: impl Into<String>,
) {
    if let Some(p) = progress
        && let Ok(mut guard) = p.lock()
    {
        guard.stage = stage;
        guard.bytes_done = bytes_done;
        guard.bytes_total = bytes_total;
        guard.detail = detail.into();
    }
}

#[derive(Clone, Debug, Default)]
pub struct UpdateCheckOptions<'a> {
    pub channel: UpdateChannel,
    pub skipped_version: Option<&'a str>,
    pub ignore_skipped: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CliUpdateCheckOutput {
    pub status: String,
    pub installed_version: String,
    pub channel: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_tag: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_name: Option<String>,
    pub split_parts: usize,
    pub has_checksums: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Use the package version for update checks, including before native setup.
pub fn installed_version(root: &Path) -> String {
    if let Some(version) = read_version_from_json(&root.join(crate::native_setup::RELEASE_MANIFEST))
    {
        return version;
    }
    if let Ok(manifest) = crate::discover::read_hosted_version_manifest(root) {
        let v = manifest.version.trim();
        if !v.is_empty() {
            return v.to_string();
        }
    }
    format!("v{}", env!("CARGO_PKG_VERSION"))
}

pub fn format_display_version(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return format!("v{}", env!("CARGO_PKG_VERSION"));
    }
    if trimmed.starts_with('v') || trimmed.starts_with('V') {
        trimmed.to_string()
    } else {
        format!("v{trimmed}")
    }
}

pub fn compare_versions(a: &str, b: &str) -> Option<std::cmp::Ordering> {
    let va = parse_engine_version(a)?;
    let vb = parse_engine_version(b)?;
    Some(va.cmp(&vb))
}

const RUNNING: u8 = 0;
const CANCELED: u8 = 1;
const COMMITTED: u8 = 2;

/// Shared stop signal for a running update, checked on every chunk read.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicU8>);

impl CancelToken {
    fn settle(&self, outcome: u8) -> bool {
        let settled = self
            .0
            .compare_exchange(RUNNING, outcome, Ordering::SeqCst, Ordering::SeqCst);
        settled.is_ok() || settled == Err(outcome)
    }

    /// Requests a stop. Returns false once the update is already changing installed files.
    pub fn cancel(&self) -> bool {
        self.settle(CANCELED)
    }

    pub fn is_canceled(&self) -> bool {
        self.0.load(Ordering::SeqCst) == CANCELED
    }

    pub fn can_cancel(&self) -> bool {
        self.0.load(Ordering::SeqCst) != COMMITTED
    }

    fn check(&self) -> Result<()> {
        ensure!(!self.is_canceled(), "Update canceled");
        Ok(())
    }

    /// Marks the point where installed files start changing. Fails if the update was canceled.
    pub fn commit(&self) -> Result<()> {
        ensure!(self.settle(COMMITTED), "Update canceled");
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResponseHead {
    pub status: u32,
    pub content_length: Option<u64>,
    pub content_range: Option<String>,
}

/// Receives a response as it arrives. An error from either method stops the transfer.
pub trait ResponseSink {
    fn head(&mut self, head: &ResponseHead) -> Result<()>;
    fn chunk(&mut self, bytes: &[u8]) -> Result<()>;
}

pub trait HttpClient {
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>>;

    fn get_bytes_with_headers(
        &self,
        url: &str,
        max_bytes: usize,
        _headers: &[(&str, &str)],
    ) -> Result<Vec<u8>> {
        self.get_bytes(url, max_bytes)
    }

    fn stream(
        &self,
        url: &str,
        max_bytes: usize,
        headers: &[(&str, &str)],
        sink: &mut dyn ResponseSink,
        cancel: &CancelToken,
    ) -> Result<()> {
        cancel.check()?;
        let bytes = self.get_bytes_with_headers(url, max_bytes, headers)?;
        sink.head(&ResponseHead {
            status: 200,
            content_length: Some(bytes.len() as u64),
            content_range: None,
        })?;
        bytes
            .chunks(STREAM_CHUNK_BYTES)
            .try_for_each(|chunk| sink.chunk(chunk))
    }
}

struct BytesSink {
    max_bytes: usize,
    out: Vec<u8>,
}

impl BytesSink {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            out: Vec::new(),
        }
    }
}

impl ResponseSink for BytesSink {
    fn head(&mut self, head: &ResponseHead) -> Result<()> {
        ensure!(head.status == 200, "HTTP {}", head.status);
        if let Some(length) = head.content_length {
            ensure!(
                length <= self.max_bytes as u64,
                "Download exceeded limit ({} bytes)",
                self.max_bytes
            );
            self.out.reserve(length.min(64 << 20) as usize);
        }
        Ok(())
    }

    fn chunk(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(
            self.out.len().saturating_add(bytes.len()) <= self.max_bytes,
            "Download exceeded limit ({} bytes)",
            self.max_bytes
        );
        self.out.extend_from_slice(bytes);
        Ok(())
    }
}

/// Zero-dependency HTTP client backed by dynamic `winhttp.dll` FFI on Windows.
pub struct WinHttpClient;

impl HttpClient for WinHttpClient {
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        self.get_bytes_with_headers(url, max_bytes, &[])
    }

    fn get_bytes_with_headers(
        &self,
        url: &str,
        max_bytes: usize,
        headers: &[(&str, &str)],
    ) -> Result<Vec<u8>> {
        let mut sink = BytesSink::new(max_bytes);
        self.stream(url, max_bytes, headers, &mut sink, &CancelToken::default())?;
        Ok(sink.out)
    }

    fn stream(
        &self,
        url: &str,
        max_bytes: usize,
        headers: &[(&str, &str)],
        sink: &mut dyn ResponseSink,
        cancel: &CancelToken,
    ) -> Result<()> {
        #[cfg(windows)]
        {
            winhttp_stream(url, max_bytes, headers, sink, cancel)
        }
        #[cfg(not(windows))]
        {
            let _ = (url, max_bytes, headers, sink, cancel);
            bail!("WinHTTP transport is only available on Windows")
        }
    }
}

#[cfg(windows)]
fn winhttp_stream(
    url: &str,
    max_bytes: usize,
    headers: &[(&str, &str)],
    sink: &mut dyn ResponseSink,
    cancel: &CancelToken,
) -> Result<()> {
    ensure!(
        url.starts_with("https://"),
        "Updater only permits HTTPS URLs"
    );
    // Short timeouts (5s connect / 10s read) for metadata checks so startup never hangs;
    // longer read timeout for large binary downloads.
    let timeouts = if max_bytes <= MAX_API_BYTES {
        winhttp::Timeouts {
            resolve_ms: 5_000,
            connect_ms: 5_000,
            send_ms: 8_000,
            receive_ms: 10_000,
        }
    } else {
        winhttp::Timeouts {
            resolve_ms: 5_000,
            connect_ms: 10_000,
            send_ms: 15_000,
            receive_ms: 60_000,
        }
    };
    let target = winhttp::Target::parse(url)?;
    winhttp::stream(&target, &timeouts, headers, sink, cancel)
}

fn source_label(url: &str) -> String {
    let lower = url.to_ascii_lowercase();
    if lower.contains("api.github.com") || lower.contains("github.com") {
        "github".into()
    } else {
        url.strip_prefix("https://")
            .unwrap_or(url)
            .split('/')
            .next()
            .unwrap_or("custom")
            .to_string()
    }
}

fn api_headers_for(url: &str) -> &'static [(&'static str, &'static str)] {
    if url.to_ascii_lowercase().contains("api.github.com") {
        &[
            ("Accept", "application/vnd.github+json"),
            ("X-GitHub-Api-Version", "2022-11-28"),
        ]
    } else {
        &[("Accept", "application/json")]
    }
}

fn zip_asset_priority(lower_name: &str) -> u8 {
    if lower_name.contains("pdb") || lower_name.contains("symbols") {
        return 0;
    }
    if lower_name.starts_with("larpmorebetter") || lower_name.starts_with("larp-more-better") {
        3
    } else if lower_name.starts_with("lmb") {
        2
    } else {
        1
    }
}

/// Split `<base>.zip.<digits>` (e.g. `LarpMoreBetter-v0.7.1.zip.001`) into `(base_zip_name, part_num)`.
fn parse_split_zip_part(name: &str) -> Option<(String, u32)> {
    let (prefix, ext) = name.rsplit_once('.')?;
    if ext.is_empty() || ext.len() > 4 || !ext.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if !prefix.to_ascii_lowercase().ends_with(".zip") {
        return None;
    }
    let part_num = ext.parse::<u32>().ok()?;
    if part_num == 0 {
        return None;
    }
    Some((prefix.to_string(), part_num))
}

fn is_checksums_asset(lower_name: &str) -> u8 {
    if lower_name == "sha256sums.txt" {
        3
    } else if lower_name.ends_with(".sha256sums.txt") || lower_name.ends_with("-sha256sums.txt") {
        2
    } else if lower_name.contains("sha256") && lower_name.ends_with(".txt") {
        1
    } else {
        0
    }
}

fn extract_inline_sha256(asset: &serde_json::Value) -> Option<String> {
    asset
        .get("digest")
        .or_else(|| asset.get("sha256"))
        .and_then(|s| s.as_str())
        .map(|s| {
            s.strip_prefix("sha256:")
                .unwrap_or(s)
                .trim()
                .to_ascii_lowercase()
        })
        .filter(|s| larp_settings::hash(s))
}

fn parse_release_value(v: &serde_json::Value) -> Result<Option<ReleaseInfo>> {
    if v.get("draft").and_then(|b| b.as_bool()).unwrap_or(false) {
        return Ok(None);
    }
    let tag = v
        .get("tag_name")
        .and_then(|s| s.as_str())
        .context("Missing tag_name in release JSON")?
        .trim()
        .to_string();
    let ver = parse_engine_version(&tag).with_context(|| format!("Invalid semver tag '{tag}'"))?;
    let prerelease = v
        .get("prerelease")
        .and_then(|b| b.as_bool())
        .unwrap_or(false)
        || !ver.pre.is_empty();
    let notes = v
        .get("body")
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string();
    let html_url = v
        .get("html_url")
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|u| u.starts_with("https://"))
        .map(str::to_string);

    let mut best_zip: Option<(u8, String, String, Option<String>, Option<u64>)> = None;
    let mut split_groups: BTreeMap<String, (String, Vec<(u32, ReleaseAssetPart)>)> =
        BTreeMap::new();
    let mut best_sums: Option<(u8, String)> = None;

    if let Some(assets) = v.get("assets").and_then(|a| a.as_array()) {
        for asset in assets {
            let name = asset
                .get("name")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .trim();
            let url = asset
                .get("browser_download_url")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .trim();
            if name.is_empty() || url.is_empty() {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let size = asset.get("size").and_then(|n| n.as_u64());
            let inline_sha = extract_inline_sha256(asset);

            let sums_prio = is_checksums_asset(&lower);
            if sums_prio > 0 {
                if best_sums.as_ref().is_none_or(|(p, _)| sums_prio > *p) {
                    best_sums = Some((sums_prio, url.to_string()));
                }
                continue;
            }

            if lower.ends_with(".zip") {
                let prio = zip_asset_priority(&lower);
                if prio > 0 && best_zip.as_ref().is_none_or(|(p, ..)| prio > *p) {
                    best_zip = Some((prio, name.to_string(), url.to_string(), inline_sha, size));
                }
                continue;
            }

            if let Some((base_name, part_num)) = parse_split_zip_part(name) {
                let key = base_name.to_ascii_lowercase();
                let entry = split_groups
                    .entry(key)
                    .or_insert_with(|| (base_name, Vec::new()));
                entry.1.push((
                    part_num,
                    ReleaseAssetPart {
                        name: name.to_string(),
                        url: url.to_string(),
                        size,
                        sha256: inline_sha,
                    },
                ));
            }
        }
    }

    let checksums_url = best_sums.map(|(_, u)| u);
    let mut asset_name = None;
    let mut asset_url = None;
    let mut asset_sha256 = None;
    let mut asset_parts = Vec::new();
    let mut total_bytes = None;

    // Pick the highest-priority valid contiguous split-part group (`.zip.001`, `.zip.002`, ...).
    let mut best_split: Option<(u8, String, Vec<ReleaseAssetPart>)> = None;
    for (lower_base, (base_name, mut parts)) in split_groups {
        let prio = zip_asset_priority(&lower_base);
        if prio == 0 || parts.is_empty() {
            continue;
        }
        parts.sort_by_key(|(num, _)| *num);
        // Enforce contiguous 1..=N without duplicates or gaps.
        let contiguous = parts
            .iter()
            .enumerate()
            .all(|(idx, (num, _))| *num == (idx as u32) + 1);
        if !contiguous {
            continue;
        }
        let ordered: Vec<ReleaseAssetPart> = parts.into_iter().map(|(_, p)| p).collect();
        if best_split.as_ref().is_none_or(|(p, ..)| prio > *p) {
            best_split = Some((prio, base_name, ordered));
        }
    }

    let prefer_split = match (&best_zip, &best_split) {
        (None, Some(_)) => true,
        (Some((zip_prio, ..)), Some((split_prio, ..))) => *split_prio > *zip_prio,
        _ => false,
    };

    if prefer_split {
        if let Some((_, base_name, ordered)) = best_split {
            total_bytes = ordered
                .iter()
                .try_fold(0u64, |acc, p| p.size.map(|s| acc.saturating_add(s)));
            asset_url = ordered.first().map(|p| p.url.clone());
            asset_name = Some(base_name);
            asset_parts = ordered;
        }
    } else if let Some((_, name, url, sha, size)) = best_zip {
        asset_name = Some(name);
        asset_url = Some(url);
        asset_sha256 = sha;
        total_bytes = size;
    }

    Ok(Some(ReleaseInfo {
        tag,
        version: ver.to_string(),
        notes,
        prerelease,
        html_url,
        asset_name,
        asset_url,
        asset_sha256,
        asset_parts,
        checksums_url,
        total_bytes,
        source: None,
    }))
}

/// Parse a single GitHub / Gitea release JSON object into `ReleaseInfo` (rejects drafts).
pub fn parse_release_json(bytes: &[u8]) -> Result<ReleaseInfo> {
    let v: serde_json::Value = serde_json::from_slice(bytes).context("Invalid release JSON")?;
    parse_release_value(&v)?.context("Release is a draft")
}

/// Parse a GitHub / Gitea `/releases` JSON array (or single `/releases/latest` object),
/// ignoring drafts and entries with non-semver tags.
pub fn parse_releases_json(bytes: &[u8]) -> Result<Vec<ReleaseInfo>> {
    let v: serde_json::Value = serde_json::from_slice(bytes).context("Invalid releases JSON")?;
    match v {
        serde_json::Value::Array(items) => {
            let mut out = Vec::new();
            for item in &items {
                if let Ok(Some(info)) = parse_release_value(item) {
                    out.push(info);
                }
            }
            Ok(out)
        }
        serde_json::Value::Object(_) => Ok(parse_release_value(&v)?.into_iter().collect()),
        _ => bail!("Expected JSON array or object from releases API"),
    }
}

/// Choose the highest-SemVer release eligible for `channel` given `current_ver`.
pub fn select_best_release(
    releases: &[ReleaseInfo],
    current_ver: &Version,
    channel: UpdateChannel,
) -> Option<ReleaseInfo> {
    let allow_pre = channel.includes_prereleases(current_ver);
    let mut best: Option<(Version, ReleaseInfo)> = None;
    for info in releases {
        if info.prerelease && !allow_pre {
            continue;
        }
        let Ok(ver) = Version::parse(&info.version) else {
            continue;
        };
        let replace = match &best {
            None => true,
            Some((best_ver, best_info)) => {
                ver > *best_ver
                    || (ver == *best_ver && info.has_download() && !best_info.has_download())
            }
        };
        if replace {
            best = Some((ver, info.clone()));
        }
    }
    best.map(|(_, info)| info)
}

/// Parse GNU `sha256sum` format (`<64-hex>  <filename>` or `<64-hex> *<filename>`).
/// Rejects malformed lines so corrupt `SHA256SUMS.txt` files abort verification cleanly.
pub fn parse_sha256sums(text: &str) -> Result<BTreeMap<String, String>> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut out = BTreeMap::new();
    for (idx, raw) in stripped.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let hash = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim();
        let file = rest
            .trim_start_matches('*')
            .trim_start_matches("./")
            .replace('\\', "/");
        ensure!(
            larp_settings::hash(&hash),
            "SHA256SUMS.txt line {} has invalid SHA-256 digest",
            idx + 1
        );
        ensure!(
            !file.is_empty(),
            "SHA256SUMS.txt line {} is missing a filename",
            idx + 1
        );
        out.insert(file, hash);
    }
    ensure!(
        !out.is_empty(),
        "SHA256SUMS.txt contains no checksum entries"
    );
    Ok(out)
}

pub fn lookup_sha256(sums: &BTreeMap<String, String>, filename: &str) -> Option<String> {
    let norm = filename.trim().trim_start_matches("./").replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    // Prefer exact case-insensitive path match, then basename match.
    sums.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(&norm))
        .or_else(|| {
            sums.iter()
                .find(|(k, _)| k.rsplit('/').next().unwrap_or(k).eq_ignore_ascii_case(base))
        })
        .map(|(_, v)| v.clone())
}

pub fn startup_check_allowed(external_updater: Option<&std::ffi::OsStr>) -> bool {
    external_updater.is_none_or(|v| v != std::ffi::OsStr::new("1"))
}

fn version_matches_skipped(latest_ver: &Version, latest_tag: &str, skipped: &str) -> bool {
    let s = skipped.trim();
    if s.is_empty() {
        return false;
    }
    if let Some(sv) = parse_engine_version(s) {
        return sv == *latest_ver;
    }
    s.eq_ignore_ascii_case(latest_tag.trim())
}

fn fetch_releases_from(url: &str, client: &dyn HttpClient) -> Result<Vec<ReleaseInfo>> {
    let headers = api_headers_for(url);
    let payload = client.get_bytes_with_headers(url, MAX_API_BYTES, headers)?;
    let mut releases = parse_releases_json(&payload)?;
    let label = source_label(url);
    for r in &mut releases {
        r.source = Some(label.clone());
    }
    Ok(releases)
}

/// Background or manual update check comparing `current_version` against `release_api`
/// (with automatic `fallback_api` on network/HTTP/parse errors or empty results).
pub fn check_for_updates_with_options(
    current_version: &str,
    release_api: &str,
    fallback_api: Option<&str>,
    opts: &UpdateCheckOptions<'_>,
    client: &dyn HttpClient,
) -> Result<UpdateStatus> {
    let Some(cur_ver) = parse_engine_version(current_version) else {
        return Ok(UpdateStatus::Skipped(format!(
            "Unrecognized local version '{current_version}'"
        )));
    };

    let primary_res = fetch_releases_from(release_api, client);
    let chosen = match primary_res {
        Ok(releases) => {
            if let Some(best) = select_best_release(&releases, &cur_ver, opts.channel) {
                Some(best)
            } else if let Some(fb) = fallback_api.filter(|s| !s.trim().is_empty()) {
                match fetch_releases_from(fb, client) {
                    Ok(fb_releases) => select_best_release(&fb_releases, &cur_ver, opts.channel),
                    Err(_) => None,
                }
            } else {
                None
            }
        }
        Err(primary_err) => {
            if let Some(fb) = fallback_api.filter(|s| !s.trim().is_empty()) {
                let fb_releases = fetch_releases_from(fb, client).with_context(|| {
                    format!("Primary ({primary_err:#}) and fallback release checks failed")
                })?;
                select_best_release(&fb_releases, &cur_ver, opts.channel)
            } else {
                return Err(primary_err);
            }
        }
    };

    let Some(info) = chosen else {
        return Ok(UpdateStatus::UpToDate(cur_ver.to_string()));
    };
    let latest_ver = Version::parse(&info.version)?;
    if latest_ver > cur_ver {
        if !opts.ignore_skipped
            && opts
                .skipped_version
                .is_some_and(|sk| version_matches_skipped(&latest_ver, &info.tag, sk))
        {
            return Ok(UpdateStatus::Skipped(format!("Skipped {}", info.tag)));
        }
        Ok(UpdateStatus::UpdateAvailable(info))
    } else {
        Ok(UpdateStatus::UpToDate(cur_ver.to_string()))
    }
}

/// Passive background update check with default channel (`Auto`), comparing `current_version`
/// against `release_api` (with automatic `fallback_api` on primary error).
pub fn check_for_updates(
    current_version: &str,
    release_api: &str,
    fallback_api: Option<&str>,
    client: &dyn HttpClient,
) -> Result<UpdateStatus> {
    check_for_updates_with_options(
        current_version,
        release_api,
        fallback_api,
        &UpdateCheckOptions::default(),
        client,
    )
}

/// Execute a headless update check (for `--check-update` CLI) and return a structured result.
pub fn run_cli_check(
    root: &Path,
    channel_override: Option<&str>,
    client: &dyn HttpClient,
) -> Result<CliUpdateCheckOutput> {
    let installed = installed_version(root);
    let cfg = crate::store::load_lmb(root).unwrap_or_default();
    let channel = UpdateChannel::parse(channel_override.unwrap_or(&cfg.updates.channel));
    let opts = UpdateCheckOptions {
        channel,
        skipped_version: None,
        ignore_skipped: true,
    };
    let status = check_for_updates_with_options(
        &installed,
        DEFAULT_RELEASE_API,
        DEFAULT_FALLBACK_RELEASE_API,
        &opts,
        client,
    )?;
    Ok(match status {
        UpdateStatus::UpToDate(ver) => CliUpdateCheckOutput {
            status: "up_to_date".into(),
            installed_version: format_display_version(&ver),
            channel: channel.as_str().into(),
            latest_tag: None,
            latest_version: Some(ver),
            source: None,
            release_url: None,
            asset_name: None,
            split_parts: 0,
            has_checksums: false,
            detail: None,
        },
        UpdateStatus::UpdateAvailable(info) => CliUpdateCheckOutput {
            status: "update_available".into(),
            installed_version: format_display_version(&installed),
            channel: channel.as_str().into(),
            latest_tag: Some(info.tag.clone()),
            latest_version: Some(info.version.clone()),
            source: info.source.clone(),
            release_url: Some(info.release_page_url()),
            asset_name: info.asset_name.clone(),
            split_parts: info.asset_parts.len(),
            has_checksums: info.checksums_url.is_some() || info.asset_sha256.is_some(),
            detail: Some(info.notes_preview(140)),
        },
        UpdateStatus::Skipped(reason) => CliUpdateCheckOutput {
            status: "skipped".into(),
            installed_version: format_display_version(&installed),
            channel: channel.as_str().into(),
            latest_tag: None,
            latest_version: None,
            source: None,
            release_url: None,
            asset_name: None,
            split_parts: 0,
            has_checksums: false,
            detail: Some(reason),
        },
    })
}

fn map_idle_error(err: anyhow::Error) -> anyhow::Error {
    if err.is::<crate::launch::GameRunning>() {
        anyhow::anyhow!("Close the game before applying the update")
    } else {
        err
    }
}

/// A persistent file whose OS lock is held by setup and update jobs.
pub const NATIVE_SETUP_LOCK: &str = "moonshot-setup.lock";
const LEGACY_SETUP_LOCK: &str = ".moonshot-setup.lock";

pub(crate) fn lock_native_setup_for_update(root: &Path) -> Result<fs::File> {
    lock(root, NATIVE_SETUP_LOCK)
        .context("Wait for game setup to finish before updating or rolling back")
}

pub(crate) fn is_hosted_game_exe(name: &std::ffi::OsStr) -> bool {
    if crate::native_setup::is_package_tool(name) {
        return false;
    }
    let name = name.to_string_lossy().to_ascii_lowercase();
    name.starts_with("larp")
        && name.ends_with(".exe")
        && !name.starts_with("larp-launcher")
        && !name.starts_with("larp_launcher")
}

fn is_update_game_exe(name: &std::ffi::OsStr) -> bool {
    name.eq_ignore_ascii_case(crate::native_setup::LEGACY.exe) || is_hosted_game_exe(name)
}

fn ensure_game_process_idle(
    name: &std::ffi::OsStr,
    first_arg: Option<&std::ffi::OsStr>,
) -> Result<()> {
    let read_only_query = is_hosted_game_exe(name)
        && first_arg.is_some_and(|arg| arg == "nv-profile" || arg == "cpu-variant");
    ensure!(
        !is_update_game_exe(name) || read_only_query,
        "Close {} before updating or rolling back",
        name.to_string_lossy()
    );
    Ok(())
}

pub fn ensure_idle_for_update(root: &Path) -> Result<()> {
    let setup = lock_native_setup_for_update(root)?;
    let result = ensure_game_and_setup_marker_idle(root);
    let _ = setup.unlock();
    result
}

pub(crate) fn ensure_no_legacy_setup_marker(root: &Path) -> Result<()> {
    let path = inside(root, Path::new(NATIVE_SETUP_LOCK))?;
    match fs::metadata(path) {
        Ok(metadata) => ensure!(
            metadata.len() == 0,
            "Wait for game setup to finish before updating or rolling back"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

pub(crate) fn ensure_game_and_setup_marker_idle(root: &Path) -> Result<()> {
    ensure_no_legacy_setup_marker(root)?;
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
    let mut system = System::new();
    system.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
    let candidates: Vec<_> = system
        .processes()
        .values()
        .filter(|process| {
            process.pid().as_u32() != std::process::id() && is_update_game_exe(process.name())
        })
        .map(|process| process.pid())
        .collect();
    if !candidates.is_empty() {
        system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&candidates),
            true,
            ProcessRefreshKind::nothing().with_cmd(UpdateKind::Always),
        );
    }
    for pid in candidates {
        if let Some(process) = system.process(pid) {
            ensure_game_process_idle(
                process.name(),
                process.cmd().get(1).map(|arg| arg.as_os_str()),
            )?;
        }
    }
    crate::launch::ensure_idle(root).map_err(map_idle_error)
}

/// A download in progress, kept beside the install so an interrupted update can resume.
pub struct PartialDownload {
    path: PathBuf,
    file: fs::File,
}

impl PartialDownload {
    fn open(root: &Path, digest: &str) -> Result<Self> {
        let key = digest.get(..16).context("Invalid SHA-256 digest")?;
        let name = format!("{PART_PREFIX}{key}.part");
        let path = inside(root, Path::new(&name))?;
        remove_partial_downloads(root, Some(&name));
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .context("Cannot create the update download file")?;
        file.try_lock()
            .context("The previous download is still stopping. Try again in a moment.")?;
        Ok(Self { path, file })
    }

    fn discard(self) {
        let _ = self.file.set_len(0);
    }
}

impl Drop for PartialDownload {
    fn drop(&mut self) {
        let empty = self.file.metadata().is_ok_and(|meta| meta.len() == 0);
        if empty {
            let _ = fs::remove_file(&self.path);
        }
        let _ = self.file.unlock();
    }
}

fn remove_partial_downloads(root: &Path, keep: Option<&str>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        let stale = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.starts_with(PART_PREFIX) && name.ends_with(".part") && keep != Some(name)
            });
        if !stale || clean(&path).is_err() || !path.is_file() {
            continue;
        }
        let Ok(file) = fs::OpenOptions::new().write(true).open(&path) else {
            continue;
        };
        if file.try_lock().is_ok() {
            let _ = fs::remove_file(&path);
            let _ = file.unlock();
        }
    }
}

/// Removes interrupted downloads that no longer match an available update.
pub fn discard_partial_downloads(root: &Path) {
    remove_partial_downloads(root, None);
}

struct Segment<'a> {
    name: &'a str,
    url: &'a str,
    start: u64,
    size: Option<u64>,
    sha256: Option<&'a str>,
    last: bool,
}

impl Segment<'_> {
    fn resumable(&self, file_len: u64) -> u64 {
        let existing = file_len.saturating_sub(self.start);
        match self.size {
            Some(size) if self.last && existing > size => 0,
            Some(size) => existing.min(size),
            None if self.last => existing,
            None => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentRange {
    Bytes {
        first: u64,
        end: u64,
        total: Option<u64>,
    },
    Unsatisfied {
        total: u64,
    },
}

fn parse_content_range(raw: &str) -> Option<ContentRange> {
    let number = |text: &str| -> Option<u64> {
        let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
        digits.then(|| text.parse().ok()).flatten()
    };
    let (range, total) = raw.trim().strip_prefix("bytes ")?.trim().split_once('/')?;
    if range == "*" {
        return Some(ContentRange::Unsatisfied {
            total: number(total)?,
        });
    }
    let (first, last) = range.split_once('-')?;
    let (first, end) = (number(first)?, number(last)?.checked_add(1)?);
    let total = match total {
        "*" => None,
        total => Some(number(total)?),
    };
    (first < end && total.is_none_or(|total| end <= total)).then_some(ContentRange::Bytes {
        first,
        end,
        total,
    })
}

struct PartSink<'a> {
    file: &'a mut fs::File,
    start: u64,
    offset: u64,
    done: u64,
    total: Option<u64>,
    already_complete: bool,
    range_rejected: bool,
    cancel: &'a CancelToken,
    on_progress: &'a mut dyn FnMut(u64, Option<u64>),
}

impl ResponseSink for PartSink<'_> {
    fn head(&mut self, head: &ResponseHead) -> Result<()> {
        self.cancel.check()?;
        let range = head.content_range.as_deref().and_then(parse_content_range);
        let expected_end = |end: u64| {
            head.content_length
                .is_none_or(|length| self.offset.checked_add(length) == Some(end))
        };
        match (head.status, range) {
            (200, _) => {
                self.done = 0;
                self.total = head.content_length;
                self.file.set_len(self.start)?;
            }
            (206, Some(ContentRange::Bytes { first, end, total }))
                if self.offset > 0 && first == self.offset && expected_end(end) =>
            {
                self.done = self.offset;
                self.total = total.or(Some(end));
            }
            (416, Some(ContentRange::Unsatisfied { total }))
                if self.offset > 0 && total == self.offset =>
            {
                self.done = self.offset;
                self.total = Some(total);
                self.already_complete = true;
            }
            (206 | 416, _) => {
                self.range_rejected = true;
                bail!("The server could not resume the download");
            }
            (status, _) => bail!("HTTP {status}"),
        }
        ensure!(
            self.total
                .is_none_or(|total| total <= MAX_DOWNLOAD_BYTES as u64),
            "Download exceeded limit ({MAX_DOWNLOAD_BYTES} bytes)"
        );
        self.file.seek(SeekFrom::Start(self.start + self.done))?;
        (self.on_progress)(self.done, self.total);
        Ok(())
    }

    fn chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.cancel.check()?;
        if self.already_complete {
            return Ok(());
        }
        let done = self
            .done
            .checked_add(bytes.len() as u64)
            .filter(|done| *done <= MAX_DOWNLOAD_BYTES as u64)
            .with_context(|| format!("Download exceeded limit ({MAX_DOWNLOAD_BYTES} bytes)"))?;
        ensure!(
            self.total.is_none_or(|total| done <= total),
            "The server sent more than it announced"
        );
        self.file.write_all(bytes)?;
        self.done = done;
        (self.on_progress)(self.done, self.total);
        Ok(())
    }
}

fn download_segment(
    client: &dyn HttpClient,
    segment: &Segment,
    file: &mut fs::File,
    mut offset: u64,
    cancel: &CancelToken,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<u64> {
    loop {
        cancel.check()?;
        let range = format!("bytes={offset}-");
        let headers = [("Range", range.as_str())];
        let headers = if offset > 0 { &headers[..] } else { &[] };
        let mut sink = PartSink {
            file,
            start: segment.start,
            offset,
            done: 0,
            total: None,
            already_complete: false,
            range_rejected: false,
            cancel,
            on_progress,
        };
        let outcome = client.stream(segment.url, MAX_DOWNLOAD_BYTES, headers, &mut sink, cancel);
        let (done, total, rejected) = (sink.done, sink.total, sink.range_rejected);
        if rejected && offset > 0 {
            offset = 0;
            continue;
        }
        outcome.with_context(|| format!("Failed to download {}", segment.name))?;
        ensure!(
            total.is_none_or(|total| total == done),
            "The download of {} stopped early. Update again to resume it.",
            segment.name
        );
        return Ok(done);
    }
}

fn fetch_segment(
    client: &dyn HttpClient,
    segment: &Segment,
    file: &mut fs::File,
    cancel: &CancelToken,
    on_progress: &mut dyn FnMut(UpdateStage, u64, Option<u64>),
) -> Result<u64> {
    let mut have = segment.resumable(file.metadata()?.len());
    loop {
        let resumed = have > 0;
        let done = if resumed && segment.size == Some(have) {
            have
        } else {
            let mut downloading = |done, total| on_progress(UpdateStage::Downloading, done, total);
            download_segment(client, segment, file, have, cancel, &mut downloading)?
        };
        let Some(expected) = segment.sha256 else {
            return Ok(done);
        };
        on_progress(UpdateStage::Verifying, done, Some(done));
        let actual = hash_range(file, segment.start, done, cancel)?;
        if actual.eq_ignore_ascii_case(expected) {
            return Ok(done);
        }
        if resumed {
            have = 0;
            continue;
        }
        file.set_len(0)?;
        bail!(
            "Update SHA-256 mismatch for {}: expected {expected}, got {actual}",
            segment.name
        );
    }
}

fn matching_digest(
    sums: Option<&BTreeMap<String, String>>,
    name: &str,
    inline: Option<&str>,
) -> Result<Option<String>> {
    let listed = sums.and_then(|sums| lookup_sha256(sums, name));
    if let (Some(listed), Some(inline)) = (listed.as_deref(), inline) {
        ensure!(
            listed.eq_ignore_ascii_case(inline),
            "Conflicting SHA-256 digests between SHA256SUMS.txt and release API for {name}"
        );
    }
    Ok(listed.or_else(|| inline.map(str::to_owned)))
}

/// Streams a release archive (one `.zip` or its split parts) into a resumable `.part` file under
/// `root` and verifies its full SHA-256 before returning it. A canceled or interrupted download
/// keeps the `.part` file; a digest mismatch deletes it.
pub fn download_and_verify_release(
    root: &Path,
    info: &ReleaseInfo,
    client: &dyn HttpClient,
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
    cancel: &CancelToken,
) -> Result<(PartialDownload, String)> {
    ensure_idle_for_update(root)?;
    ensure!(
        info.has_download(),
        "Release {} has no downloadable Windows archive",
        info.tag
    );
    cancel.check()?;

    set_progress(
        progress,
        UpdateStage::Checking,
        0,
        info.total_bytes,
        "Fetching SHA256SUMS.txt…",
    );
    let sums = match &info.checksums_url {
        Some(url) => {
            let mut sink = BytesSink::new(MAX_SUMS_BYTES);
            client
                .stream(url, MAX_SUMS_BYTES, &[], &mut sink, cancel)
                .context("Failed to download SHA256SUMS.txt for update verification")?;
            let text =
                std::str::from_utf8(&sink.out).context("SHA256SUMS.txt is not valid UTF-8")?;
            Some(parse_sha256sums(text).context("Corrupt SHA256SUMS.txt")?)
        }
        None => None,
    };

    let single = [ReleaseAssetPart {
        name: info
            .asset_name
            .clone()
            .unwrap_or_else(|| "release.zip".into()),
        url: info.asset_url.clone().unwrap_or_default(),
        size: info.total_bytes,
        sha256: info.asset_sha256.clone(),
    }];
    let split = !info.asset_parts.is_empty();
    let assets = if split {
        &info.asset_parts
    } else {
        &single[..]
    };
    let archive_name = single[0].name.as_str();
    let expected = matching_digest(sums.as_ref(), archive_name, info.asset_sha256.as_deref())?;
    let digests = assets
        .iter()
        .map(|asset| matching_digest(sums.as_ref(), &asset.name, asset.sha256.as_deref()))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        expected.is_some() || digests.iter().all(Option::is_some),
        "Update verification aborted: SHA256SUMS.txt is missing a SHA-256 digest for {archive_name}"
    );
    let identity = expected.clone().unwrap_or_else(|| {
        let joined: Vec<_> = digests.iter().flatten().map(String::as_str).collect();
        format!("{:x}", Sha256::digest(joined.join("\n")))
    });

    let mut part = PartialDownload::open(root, &identity)?;
    let mut start = 0;
    for (index, (asset, digest)) in assets.iter().zip(&digests).enumerate() {
        let segment = Segment {
            name: &asset.name,
            url: &asset.url,
            start,
            size: asset.size,
            sha256: digest.as_deref(),
            last: index + 1 == assets.len(),
        };
        let mut report = |stage: UpdateStage, done: u64, total: Option<u64>| {
            let total = if split {
                info.total_bytes
            } else {
                total.or(info.total_bytes)
            };
            set_progress(progress, stage, start + done, total, asset.name.as_str());
        };
        start += fetch_segment(client, &segment, &mut part.file, cancel, &mut report)?;
    }
    part.file.set_len(start)?;
    part.file.sync_all()?;
    if !split && let Some(verified) = expected {
        return Ok((part, verified));
    }

    set_progress(
        progress,
        UpdateStage::Verifying,
        start,
        Some(start),
        "Verifying SHA-256 checksum…",
    );
    let actual = hash_range(&mut part.file, 0, start, cancel)?;
    if let Some(expected) = expected
        && !actual.eq_ignore_ascii_case(&expected)
    {
        part.discard();
        bail!("Update SHA-256 mismatch for {archive_name}: expected {expected}, got {actual}");
    }
    Ok((part, actual))
}

/// Downloads, verifies, extracts and applies `info` to `root`. `cancel` stops the download and
/// verification; installed files are only touched after that point.
pub fn download_and_apply_update(
    root: &Path,
    info: &ReleaseInfo,
    client: &dyn HttpClient,
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
    cancel: &CancelToken,
) -> Result<UpdateApplyReport> {
    let (mut part, verified_sha) =
        download_and_verify_release(root, info, client, progress, cancel)?;
    cancel.commit()?;
    let running = current_running_exe_in(root);
    let report = apply_staged_update_reader(
        root,
        &mut part.file,
        Some(&verified_sha),
        running.as_deref(),
        progress,
        replace_staged_file,
        replace_staged_file,
    )?;
    part.discard();
    if report.awaiting_exit {
        set_progress(
            progress,
            UpdateStage::Restarting,
            0,
            None,
            "Restarting updated launcher…",
        );
    }
    Ok(report)
}

fn is_converted_game_file(name: &str) -> bool {
    crate::native_setup::GENERATIONS.into_iter().any(|names| {
        [
            names.exe,
            names.game_dir,
            names.manifest,
            names.manifest_sha,
        ]
        .into_iter()
        .any(|file| name.eq_ignore_ascii_case(file))
            || name.eq_ignore_ascii_case(&format!("{}.sha256", names.manifest))
    })
}

pub fn is_protected_user_path(rel: &Path) -> bool {
    for comp in rel.components() {
        let seg = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if seg == "achievements.json"
            || seg == "achievements.txt"
            || seg == "achievements-catalog.tsv"
            || seg == "achievement-icons"
            || seg == "achievement-sound.wav"
            || (seg.starts_with("achievements-backup-") && seg.ends_with(".json"))
        {
            return true;
        }
    }
    let mut comps = rel.components();
    let Some(first) = comps.next() else {
        return true;
    };
    let s = first.as_os_str().to_string_lossy();
    let lower_first = s.to_ascii_lowercase();
    if lower_first == "data"
        || lower_first == "saves"
        || lower_first == "lmb.toml"
        || lower_first == "lmb.toml.bak"
        || lower_first == "settings-backup"
        || lower_first == "logs"
        || lower_first == "cache"
        || lower_first.starts_with("cache-")
        || lower_first == "mods"
        || lower_first == "mfg"
        || is_converted_game_file(&lower_first)
        || crate::migrate::HOSTED_MARKERS.contains(&lower_first.as_str())
        || lower_first == "moonshot-setup.json"
        || lower_first == NATIVE_SETUP_LOCK
        || lower_first == LEGACY_SETUP_LOCK
        || lower_first == "packs"
        || lower_first == "shaders"
    {
        return true;
    }
    if lower_first == "bin"
        && let Some(second) = comps.next()
    {
        let child = second.as_os_str().to_string_lossy().to_ascii_lowercase();
        if child == "dlssnr"
            || child == "mfg"
            || child == "sm86"
            || child.starts_with("xinput1_4.dll")
            || child.starts_with("vise")
            || child.starts_with("vicehook.dll")
            || child == "plugins"
            || child == "scripts"
            || child == "mods"
            || child.starts_with("dxgi.dll")
            || child.starts_with("d3d12.dll")
            || child.starts_with("reshade")
            || child == "reshade-presets"
            || child.contains(".addon")
        {
            return true;
        }
    }
    false
}

/// Reject raw zip entry names containing Zip-Slip traversal, absolute/UNC paths,
/// Windows drive prefixes, or null bytes before trusting platform path parsing.
fn validate_raw_zip_entry_name(raw_name: &str) -> Result<()> {
    ensure!(
        !raw_name.is_empty() && !raw_name.contains('\0'),
        "Unsafe path in update archive"
    );
    ensure!(
        !raw_name.starts_with('/') && !raw_name.starts_with('\\') && !raw_name.contains(':'),
        "Unsafe absolute or drive-prefixed path in update archive: {raw_name}"
    );
    for seg in raw_name.split(['/', '\\']) {
        ensure!(
            seg != "..",
            "Zip-Slip path traversal rejected in update archive: {raw_name}"
        );
    }
    Ok(())
}

fn old_backup_path(exe: &Path) -> PathBuf {
    let mut name = exe.file_name().unwrap_or_default().to_os_string();
    name.push(".old");
    exe.with_file_name(name)
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    let (Ok(ca), Ok(cb)) = (a.canonicalize(), b.canonicalize()) else {
        return false;
    };
    if cfg!(windows) {
        ca.to_string_lossy()
            .eq_ignore_ascii_case(&cb.to_string_lossy())
    } else {
        ca == cb
    }
}

fn current_running_exe_in(root: &Path) -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    let cur = std::env::current_exe().ok()?.canonicalize().ok()?;
    let canon_root = root.canonicalize().ok()?;
    let cur_str = cur.to_string_lossy();
    let root_str = canon_root.to_string_lossy();
    let in_root = if cfg!(windows) {
        cur_str
            .to_ascii_lowercase()
            .starts_with(&root_str.to_ascii_lowercase())
    } else {
        cur.starts_with(&canon_root)
    };
    in_root.then_some(cur)
}

fn replace_staged_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use windows::{Win32::Storage::FileSystem::*, core::HSTRING};
        unsafe {
            MoveFileExW(
                &HSTRING::from(src),
                &HSTRING::from(dst),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
            .map_err(|e| std::io::Error::from_raw_os_error(e.code().0))
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
}

fn hash_reader<R: std::io::Read + Seek>(reader: &mut R) -> Result<String> {
    let digest = hash_range(reader, 0, u64::MAX, &CancelToken::default())?;
    reader.seek(SeekFrom::Start(0))?;
    Ok(digest)
}

fn hash_range<R: std::io::Read + Seek>(
    reader: &mut R,
    start: u64,
    length: u64,
    cancel: &CancelToken,
) -> Result<String> {
    reader.seek(SeekFrom::Start(start))?;
    let mut reader = reader.take(length);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        cancel.check()?;
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Verify SHA-256 (if supplied), extract a release `.zip` into a sibling staging folder
/// inside `root`, and atomically replace files while strictly preserving user files
/// (`lmb.toml`, `saves/`, `data/`, `mods/`, `bin/dlssnr/`, `logs/`, and shader caches).
pub fn apply_staged_update(
    root: &Path,
    zip_bytes: &[u8],
    expected_sha256: Option<&str>,
) -> Result<UpdateApplyReport> {
    let mut cursor = std::io::Cursor::new(zip_bytes);
    let running = current_running_exe_in(root);
    apply_staged_update_reader(
        root,
        &mut cursor,
        expected_sha256,
        running.as_deref(),
        None,
        replace_staged_file,
        replace_staged_file,
    )
}

fn is_version_manifest_rel(rel: &Path) -> bool {
    let rel = rel.to_string_lossy().replace('\\', "/");
    rel.eq_ignore_ascii_case("bin/version.json")
        || rel.eq_ignore_ascii_case(crate::native_setup::RELEASE_MANIFEST)
}

fn native_dll_key(rel: &Path) -> Option<(&'static str, &'static str)> {
    use crate::native_setup::{GENERATIONS, TOOLS_DIR};

    let name = rel.file_name()?;
    let parent = rel.parent()?.as_os_str();
    if !parent.is_empty()
        && !parent.eq_ignore_ascii_case("bin")
        && !parent.eq_ignore_ascii_case(TOOLS_DIR)
    {
        return None;
    }
    GENERATIONS
        .into_iter()
        .flat_map(|names| {
            [
                (names.runtime, "runtime_sha256"),
                (names.znver5_runtime, "runtime_sha256"),
                (names.hal, "hal_sha256"),
            ]
        })
        .find(|(dll, _)| name.eq_ignore_ascii_case(dll))
}

fn update_metadata(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&read(path, 4 << 20).ok()?).ok()
}

fn metadata_version(value: &serde_json::Value) -> Option<String> {
    value
        .as_u64()
        .map(|version| version.to_string())
        .or_else(|| {
            let version = value.as_str()?.trim();
            (!version.is_empty()).then(|| version.to_owned())
        })
}

fn update_dll_hash(path: &Path) -> Result<Option<String>> {
    match fs::File::open(path) {
        Ok(mut file) => hash_reader(&mut file).map(Some),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("Hash {}", path.display())),
    }
}

fn is_tools_dll(rel: &Path, name: &str) -> bool {
    use crate::native_setup::TOOLS_DIR;

    rel.parent()
        .is_some_and(|parent| parent.as_os_str().eq_ignore_ascii_case(TOOLS_DIR))
        && rel
            .file_name()
            .is_some_and(|leaf| leaf.eq_ignore_ascii_case(name))
}

fn is_tools_runtime(rel: &Path) -> bool {
    crate::native_setup::GENERATIONS
        .into_iter()
        .flat_map(|names| [names.runtime, names.znver5_runtime])
        .any(|name| is_tools_dll(rel, name))
}

fn retired_tools(root: &Path, files: &Path, paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    use crate::native_setup::{GENERATIONS, RELEASE_MANIFEST, TOOLS_DIR};

    let shipped = |name: &str| paths.iter().any(|rel| is_tools_dll(rel, name));
    let manifest = update_metadata(&files.join(RELEASE_MANIFEST)).unwrap_or_default();
    if let Some(listed) = manifest["files"].as_object() {
        for name in GENERATIONS
            .into_iter()
            .flat_map(|names| [names.runtime, names.znver5_runtime])
        {
            let in_manifest = listed.keys().any(|file| {
                native_dll_key(Path::new(&file.replace('\\', "/")))
                    .is_some_and(|(dll, _)| dll == name)
            });
            ensure!(
                in_manifest == shipped(name),
                "This update's {RELEASE_MANIFEST} does not match the files in it ({name})"
            );
        }
    }
    let mut retired = Vec::new();
    for names in GENERATIONS {
        let replaced = shipped(names.converter)
            .then(|| names.retired_by().package_tools())
            .into_iter()
            .flatten();
        let optimized = shipped(names.runtime).then_some(names.znver5_runtime);
        for name in replaced.chain(optimized).filter(|name| !shipped(name)) {
            let tool = Path::new(TOOLS_DIR).join(name);
            if inside(root, &tool)?.try_exists()? {
                retired.push(tool);
            }
        }
    }
    Ok(retired)
}

/// `candidate` contains only staged files. A listed file absent from it represents
/// removal. ABI metadata comes from `bin/version.json`.
pub fn plan_native_update(root: &Path, candidate: &Path, paths: &[PathBuf]) -> Result<UpdatePlan> {
    use crate::native_setup::{GENERATIONS, NativeNames, RuntimeVariant, SetupJournal, TOOLS_DIR};

    let conversion = SetupJournal::load(root)
        .ok()
        .flatten()
        .and_then(|journal| journal.conversion);
    let installed_variant = conversion
        .as_ref()
        .map_or(RuntimeVariant::Generic, |key| key.runtime_variant);
    let mut plan = UpdatePlan::default();
    let installed_names = NativeNames::of_install(root);
    let manifest_path = inside(root, Path::new(installed_names.manifest))?;
    let has_manifest = manifest_path.try_exists()?;
    let manifest = update_metadata(&manifest_path).unwrap_or_default();
    let recorded = |name: &str, flat_key: &str| {
        manifest["output_sha256"][name]
            .as_str()
            .or_else(|| manifest[flat_key].as_str())
            .filter(|hash| hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase)
    };
    let mut dll_changed = false;
    let mut reconvert = false;
    if paths.iter().any(|rel| is_tools_runtime(rel)) {
        let supported = match installed_variant {
            RuntimeVariant::Znver5 => RuntimeVariant::Znver5,
            RuntimeVariant::Generic => RuntimeVariant::detect(),
        };
        let listed = |name: &str| paths.iter().any(|rel| is_tools_dll(rel, name));
        let staged_tools = candidate.join(TOOLS_DIR);
        let installed_tools = root.join(TOOLS_DIR);
        let updated_names = NativeNames::shipped(|name| {
            let from = if listed(name) {
                &staged_tools
            } else {
                &installed_tools
            };
            from.join(name).is_file()
        });
        let selected = |updated: bool, supported: RuntimeVariant| {
            let names = if updated {
                updated_names
            } else {
                NativeNames::of_tools(&installed_tools)
            };
            let hash = |name: &str| {
                let from = if updated && listed(name) {
                    candidate
                } else {
                    root
                };
                update_dll_hash(&inside(from, &Path::new(TOOLS_DIR).join(name))?)
            };
            let generic = hash(names.runtime)?;
            if supported == RuntimeVariant::Znver5
                && generic.is_some()
                && let Some(optimized) = hash(names.znver5_runtime)?
            {
                return Ok((RuntimeVariant::Znver5, Some(optimized)));
            }
            let generic = match generic {
                Some(generic) => Some(generic),
                None => update_dll_hash(&inside(root, Path::new(names.runtime))?)?,
            };
            anyhow::Ok((RuntimeVariant::Generic, generic))
        };
        let (_, installed) = selected(false, installed_variant)?;
        let (variant, next) = selected(true, supported)?;
        let converted = recorded(installed_names.runtime, "runtime_sha256")
            .or_else(|| conversion.map(|key| key.runtime_sha256))
            .or_else(|| installed.clone());
        reconvert |= has_manifest && (variant != installed_variant || next != converted);
        dll_changed |= next != installed;
    }
    for (rel, (_, flat_key)) in paths
        .iter()
        .filter(|rel| !is_tools_runtime(rel))
        .filter_map(|path| Some((path, native_dll_key(path)?)))
        .filter(|(_, (name, _))| {
            GENERATIONS
                .iter()
                .all(|names| names.znver5_runtime != *name)
        })
    {
        let installed = update_dll_hash(&inside(root, rel)?)?;
        let next = update_dll_hash(&inside(candidate, rel)?)?;
        let converted_name = if flat_key == "hal_sha256" {
            installed_names.hal
        } else {
            installed_names.runtime
        };
        let converted = recorded(converted_name, flat_key).or_else(|| installed.clone());
        reconvert |= has_manifest && next != converted;
        dll_changed |= next != installed;
    }
    if reconvert {
        plan.post_update_actions
            .push(PostUpdateAction::ReconvertPePreservingPacks);
    }
    if let Some(rel) = paths.iter().find(|path| is_version_manifest_rel(path)) {
        let old = update_metadata(&inside(root, rel)?).unwrap_or_default();
        let new = update_metadata(&inside(candidate, rel)?).unwrap_or_default();
        // Compare like-for-like versions. Older releases publish cache_epoch;
        // the Native runtime can publish the ABI directly.
        use crate::native_setup::SHADER_EPOCH_FIELD;

        for key in [SHADER_EPOCH_FIELD, "shader_cache_abi", "cache_epoch"] {
            if key != SHADER_EPOCH_FIELD && !dll_changed {
                continue;
            }
            let before = metadata_version(&old[key]).or_else(|| metadata_version(&manifest[key]));
            if let (Some(before), Some(after)) = (before, metadata_version(&new[key])) {
                if before != after {
                    plan.post_update_actions
                        .push(PostUpdateAction::InvalidateShaders);
                }
                break;
            }
        }
    }
    Ok(plan)
}

fn apply_staged_update_reader<R, F, G>(
    root: &Path,
    reader: &mut R,
    expected_sha256: Option<&str>,
    running_exe: Option<&Path>,
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
    install_fn: F,
    restore_fn: G,
) -> Result<UpdateApplyReport>
where
    R: std::io::Read + Seek,
    F: Fn(&Path, &Path) -> std::io::Result<()>,
    G: Fn(&Path, &Path) -> std::io::Result<()>,
{
    if let Some(expected) = expected_sha256 {
        set_progress(
            progress,
            UpdateStage::Verifying,
            0,
            None,
            "Verifying SHA-256 checksum…",
        );
        let actual = hash_reader(reader)?;
        ensure!(
            actual.eq_ignore_ascii_case(expected.trim()),
            "Update SHA-256 mismatch: expected {expected}, got {actual}"
        );
    } else {
        reader.seek(SeekFrom::Start(0))?;
    }

    set_progress(
        progress,
        UpdateStage::Extracting,
        0,
        None,
        "Validating update archive…",
    );
    let mut archive = zip::ZipArchive::new(reader).context("Invalid or corrupt update ZIP")?;
    let mut top_dirs = BTreeSet::new();
    let mut all_have_top = !archive.is_empty();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        validate_raw_zip_entry_name(entry.name())?;
        ensure!(
            !entry.is_symlink(),
            "Symlinks are not permitted in update archives"
        );
        let Some(rel) = entry.enclosed_name() else {
            bail!("Unsafe path in update archive");
        };
        let mut comps = rel.components();
        match (comps.next(), comps.next()) {
            (Some(std::path::Component::Normal(first)), Some(_)) => {
                top_dirs.insert(first.to_os_string());
            }
            (Some(std::path::Component::Normal(first)), None) if entry.is_dir() => {
                top_dirs.insert(first.to_os_string());
            }
            _ => {
                all_have_top = false;
            }
        }
    }
    let strip_prefix_dir = (all_have_top && top_dirs.len() == 1)
        .then(|| top_dirs.into_iter().next().unwrap())
        .filter(|top| {
            !["bin", "tools", "D3D12", "streamline", "fsr"]
                .iter()
                .any(|dir| top.eq_ignore_ascii_case(dir))
                && !is_protected_user_path(Path::new(top))
        });

    let _lock = lock(root, ".launcher-start.lock")?;
    let _setup = lock_native_setup_for_update(root)?;
    ensure_game_and_setup_marker_idle(root)?;
    let is_native =
        crate::discover::launch_target(root) == crate::discover::LaunchTarget::NativeDirect;
    let pending = inside(root, Path::new(PENDING))?;
    ensure!(
        !pending.try_exists()?,
        "An update is pending. Restart the launcher."
    );

    let stage = tempfile::Builder::new()
        .prefix(".update-stage-")
        .tempdir_in(root)?;
    let files = stage.path().join("files");
    fs::create_dir(&files)?;
    fs::create_dir(stage.path().join("before"))?;

    let mut report = UpdateApplyReport::default();
    let mut paths = Vec::new();
    let mut names = BTreeSet::new();
    let mut total_extracted: u64 = 0;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        validate_raw_zip_entry_name(entry.name())?;
        ensure!(
            !entry.is_symlink(),
            "Symlinks are not permitted in update archives"
        );
        if !entry.is_file() {
            continue;
        }
        let raw = entry
            .enclosed_name()
            .context("Unsafe path in update archive")?;
        let rel = match &strip_prefix_dir {
            Some(prefix) => raw.strip_prefix(prefix)?,
            None => raw.as_path(),
        };
        let native_dll = is_native.then(|| native_dll_key(rel)).flatten();
        let staged_dll =
            native_dll.map(|(name, _)| Path::new(crate::native_setup::TOOLS_DIR).join(name));
        let rel = staged_dll.as_deref().unwrap_or(rel);
        if is_protected_user_path(rel) {
            report
                .preserved_paths
                .push(rel.to_string_lossy().into_owned());
            continue;
        }
        validate_target(rel)?;
        ensure!(
            names.insert(rel.to_string_lossy().replace('\\', "/").to_lowercase()),
            "Duplicate update path"
        );
        let size = entry.size();
        ensure!(size <= MAX_ENTRY_BYTES, "Update file too large");
        total_extracted = total_extracted.saturating_add(size);
        ensure!(
            total_extracted <= MAX_TOTAL_EXTRACTED_BYTES,
            "Update archive exceeds maximum extracted size"
        );
        let staged = inside(&files, rel)?;
        fs::create_dir_all(staged.parent().context("stage parent")?)?;
        let mut output = fs::File::create_new(&staged)?;
        ensure!(
            std::io::copy(&mut (&mut entry).take(size + 1), &mut output)? == size,
            "Incomplete update file"
        );
        output.sync_all()?;
        paths.push(rel.to_owned());
    }
    ensure!(!paths.is_empty(), "No installable files");
    let retired = retired_tools(root, &files, &paths)?;
    paths.extend(retired.iter().cloned());
    paths.sort();
    report.plan = plan_native_update(root, &files, &paths)?;

    // Determine whether one of the target files is the currently running launcher binary.
    let mut self_rel: Option<PathBuf> = None;
    for rel in &paths {
        let dst = update_target(root, rel)?;
        let is_self = running_exe.is_some_and(|run| paths_refer_to_same_file(&dst, run));
        if is_self {
            self_rel = Some(rel.clone());
        }
        preflight_target(&dst, is_self)?;
        if is_self {
            let old_exe = old_backup_path(&dst);
            if old_exe.try_exists()? {
                fs::remove_file(&old_exe).with_context(|| {
                    format!(
                        "Cannot clear previous launcher backup {}",
                        old_exe.display()
                    )
                })?;
            }
        }
    }

    set_progress(
        progress,
        UpdateStage::Applying,
        0,
        None,
        "Applying update & preserving user files…",
    );

    // Order swaps: ordinary files first, then running launcher via `.old` rename,
    // and `bin/version.json` LAST so an interrupted update never advertises the new version.
    let mut ordered_paths: Vec<PathBuf> = paths
        .iter()
        .filter(|rel| self_rel.as_ref() != Some(*rel) && !is_version_manifest_rel(rel))
        .cloned()
        .collect();
    if let Some(sr) = &self_rel {
        ordered_paths.push(sr.clone());
    }
    for rel in &paths {
        if self_rel.as_ref() != Some(rel) && is_version_manifest_rel(rel) {
            ordered_paths.push(rel.clone());
        }
    }

    // Capture pre-update version metadata and snapshot `lmb.toml` before applying.
    let from_version = installed_version(root);
    let to_version = read_version_from_json(&files.join(crate::native_setup::RELEASE_MANIFEST))
        .or_else(|| read_version_from_json(&files.join("bin/version.json")))
        .unwrap_or_default();
    let mut has_lmb_backup = false;
    let lmb_src = root.join("lmb.toml");
    if lmb_src.is_file() {
        let stage_lmb = stage.path().join("lmb.toml.bak");
        fs::copy(&lmb_src, &stage_lmb)?;
        fs::OpenOptions::new()
            .write(true)
            .open(&stage_lmb)?
            .sync_all()?;
        has_lmb_backup = true;
        if let Ok(backup_path) = backup_lmb_snapshot(root, &lmb_src, "pre-update") {
            report.lmb_backup_path = Some(backup_path);
        }
    }

    // Back up EVERY existing target (including `self_rel`) into `stage/before/` before
    // promoting the stage to the crash-recoverable `.launcher-update` journal.
    for rel in &ordered_paths {
        let dst = update_target(root, rel)?;
        if dst.try_exists()? {
            let old = inside(&stage.path().join("before"), rel)?;
            fs::create_dir_all(old.parent().context("backup parent")?)?;
            fs::copy(&dst, &old)?;
            fs::OpenOptions::new().write(true).open(&old)?.sync_all()?;
            if !retired.contains(rel) {
                let staged = inside(&files, rel)?;
                fs::set_permissions(staged, dst.metadata()?.permissions())?;
            }
        }
    }
    let rollback_info = RollbackInfo {
        from_version,
        to_version,
        created_at: unix_epoch_now(),
        paths: ordered_paths.clone(),
        has_lmb_backup,
    };
    atomic(
        &stage.path().join("rollback.json"),
        &serde_json::to_vec(&rollback_info)?,
    )?;
    atomic(
        &stage.path().join("plan.json"),
        &serde_json::to_vec(&ordered_paths)?,
    )?;
    atomic(&stage.path().join("applying"), b"1")?;
    ensure_game_and_setup_marker_idle(root)?;
    fs::rename(stage.path(), &pending)?;
    let _ = stage.keep();

    let pending_files = pending.join("files");
    let pending_before = pending.join("before");
    let mut applied_non_self: Vec<PathBuf> = Vec::new();
    let mut self_swap: Option<(PathBuf, PathBuf)> = None;

    let swap_result: Result<()> = (|| {
        for rel in &ordered_paths {
            let src = inside(&pending_files, rel)?;
            let dst = update_target(root, rel)?;
            fs::create_dir_all(dst.parent().context("install folder")?)?;
            if self_rel.as_ref() == Some(rel) {
                let old_exe = old_backup_path(&dst);
                // Windows permits renaming a running executable on the same NTFS volume.
                install_fn(&dst, &old_exe).with_context(|| {
                    format!("Back up running launcher to {}", old_exe.display())
                })?;
                self_swap = Some((dst.clone(), old_exe.clone()));
                install_fn(&src, &dst)
                    .with_context(|| format!("Install updated {}", dst.display()))?;
            } else if retired.contains(rel) {
                fs::remove_file(&dst).with_context(|| format!("Remove {}", dst.display()))?;
                applied_non_self.push(rel.clone());
            } else {
                install_fn(&src, &dst).with_context(|| format!("Replace {}", dst.display()))?;
                applied_non_self.push(rel.clone());
            }
        }
        atomic(&pending.join("committed"), b"1")
    })();

    if let Err(err) = swap_result {
        let mut rollback_errs: Vec<String> = Vec::new();
        // Roll back self-replaced launcher directly via atomic replace (never pre-delete `dst`).
        if let Some((dst, old_exe)) = self_swap {
            if old_exe.try_exists().unwrap_or(false) {
                if let Err(re) = restore_fn(&old_exe, &dst) {
                    rollback_errs.push(format!("restore {}: {re}", dst.display()));
                }
            } else if let Some(sr) = &self_rel {
                match inside(&pending_before, sr) {
                    Ok(before_exe) if before_exe.try_exists().unwrap_or(false) => {
                        if let Err(re) = restore_from_backup(&before_exe, &dst, &restore_fn) {
                            rollback_errs.push(format!("restore {}: {re:#}", dst.display()));
                        }
                    }
                    Ok(_) => {
                        rollback_errs.push(format!("missing launcher backup for {}", dst.display()))
                    }
                    Err(re) => rollback_errs.push(format!("resolve launcher backup: {re:#}")),
                }
            }
        }
        // Roll back every replaced non-self file and remove newly added files, tracking all errors.
        for rel in applied_non_self.iter().rev() {
            let step: Result<()> = (|| {
                let dst = update_target(root, rel)?;
                let old = inside(&pending_before, rel)?;
                if old.try_exists()? {
                    restore_from_backup(&old, &dst, &restore_fn)?;
                } else if dst.try_exists()? {
                    fs::remove_file(&dst)
                        .with_context(|| format!("remove added {}", dst.display()))?;
                }
                Ok(())
            })();
            if let Err(re) = step {
                rollback_errs.push(format!("{}: {re:#}", rel.display()));
            }
        }

        if rollback_errs.is_empty() {
            let rolled_back = root.join(format!(".update-rolledback-{}", nonce()));
            if fs::rename(&pending, &rolled_back).is_ok() {
                let _ = fs::remove_dir_all(&rolled_back);
            }
            return Err(err.context(
                "Update failed and rolled back cleanly; original installation preserved",
            ));
        }
        let retained = retain_failed(root, &pending).unwrap_or_else(|_| pending.clone());
        return Err(err.context(format!(
            "Update failed and rollback was INCOMPLETE ({}); original backups preserved in {}",
            rollback_errs.join("; "),
            retained.display()
        )));
    }

    report.rollback_snapshot_pending = preserve_rollback_point(root, &pending).is_err();
    report.files_updated = ordered_paths.len();
    if let Some((dst, _)) = self_swap {
        report.awaiting_exit = true;
        report.relaunch_exe = Some(dst);
    }
    Ok(report)
}

/// Silently delete leftover `larp-launcher.exe.old` (and `<current_exe>.old` + legacy
/// helper binary) left over from a completed previous self-update.
/// Never fails launcher startup.
pub fn cleanup_old_binaries(root: &Path) {
    let mut candidates = BTreeSet::new();
    candidates.insert(root.join("larp-launcher.exe.old"));
    candidates.insert(root.join(".lmb-update-helper.exe"));
    if let Ok(cur) = std::env::current_exe()
        && let (Ok(canon_root), Ok(canon_cur)) = (root.canonicalize(), cur.canonicalize())
        && canon_cur.parent() == Some(canon_root.as_path())
    {
        candidates.insert(old_backup_path(&root.join(cur.file_name().unwrap())));
    }
    for path in candidates {
        if !path.is_file() {
            continue;
        }
        for attempt in 0..5 {
            match fs::remove_file(&path) {
                Ok(()) => break,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && attempt < 4 => {
                    std::thread::sleep(std::time::Duration::from_millis(40));
                }
                Err(_) => break,
            }
        }
    }
}

/// Spawn the newly updated launcher executable detached so the old process can exit cleanly.
pub fn relaunch_launcher(exe: &Path) -> Result<()> {
    ensure!(
        exe.is_file(),
        "Updated launcher missing at {}",
        exe.display()
    );
    let mut cmd = std::process::Command::new(exe);
    #[cfg(windows)]
    cmd.env("LMB_GUI_RESTART_PID", std::process::id().to_string());
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    cmd.spawn()
        .with_context(|| format!("Failed to relaunch {}", exe.display()))?;
    Ok(())
}

const PENDING: &str = ".launcher-update";
const ROLLBACK_DIR: &str = ".update-rollback";

fn unix_epoch_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn read_version_from_json(path: &Path) -> Option<String> {
    let bytes = read(path, 64 * 1024).ok()?;
    let val: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    val.get("version")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn backup_lmb_snapshot(root: &Path, lmb_src: &Path, tag: &str) -> Result<PathBuf> {
    let dir = inside(root, Path::new("settings-backup"))?;
    fs::create_dir_all(&dir)?;
    let dst = dir.join(format!("{tag}-lmb-{}.toml", nonce()));
    fs::copy(lmb_src, &dst)?;
    fs::OpenOptions::new().write(true).open(&dst)?.sync_all()?;
    Ok(dst)
}

fn preserve_rollback_point(root: &Path, pending: &Path) -> Result<()> {
    let rollback_dir = inside(root, Path::new(ROLLBACK_DIR))?;
    let stale = root.join(format!(".update-rollback-old-{}", nonce()));
    let had_previous = rollback_dir.try_exists()?;
    if had_previous {
        fs::rename(&rollback_dir, &stale).context("Retire previous rollback snapshot")?;
    }
    if let Err(error) = fs::rename(pending, &rollback_dir) {
        if had_previous {
            fs::rename(&stale, &rollback_dir).with_context(|| {
                format!("Keep previous rollback snapshot at {}", stale.display())
            })?;
        }
        return Err(error).context("Retain committed update journal");
    }
    let _ = fs::remove_dir_all(rollback_dir.join("files"));
    if had_previous {
        let _ = fs::remove_dir_all(stale);
    }
    Ok(())
}

/// Returns metadata about the retained rollback snapshot from the previous completed update,
/// if intact and safe to apply.
pub fn available_rollback(root: &Path) -> Option<RollbackInfo> {
    let dir = inside(root, Path::new(ROLLBACK_DIR)).ok()?;
    if !dir.join("committed").is_file() || !dir.join("rollback.json").is_file() {
        return None;
    }
    let bytes = read(&dir.join("rollback.json"), 4 << 20).ok()?;
    let mut info: RollbackInfo = serde_json::from_slice(&bytes).ok()?;
    info.paths.retain(|path| !is_protected_user_path(path));
    if info.paths.is_empty() || info.paths.iter().any(|rel| validate_target(rel).is_err()) {
        return None;
    }
    Some(info)
}

/// Roll back the most recently applied update using `.update-rollback/` (restoring replaced
/// binaries via `.old` self-replace when needed, removing files added by the update, and
/// optionally restoring the pre-update `lmb.toml` snapshot).
pub fn rollback_previous_update(root: &Path, restore_lmb: bool) -> Result<UpdateApplyReport> {
    let running = std::env::current_exe().ok();
    rollback_previous_update_with(root, restore_lmb, running.as_deref(), replace_staged_file)
}

fn rollback_previous_update_with<F>(
    root: &Path,
    restore_lmb: bool,
    running_exe: Option<&Path>,
    restore_fn: F,
) -> Result<UpdateApplyReport>
where
    F: Fn(&Path, &Path) -> std::io::Result<()>,
{
    let _lock = lock(root, ".launcher-start.lock")?;
    let _setup = lock_native_setup_for_update(root)?;
    ensure_game_and_setup_marker_idle(root)?;
    let info =
        available_rollback(root).context("No previous update backup available to roll back")?;
    let rb_dir = inside(root, Path::new(ROLLBACK_DIR))?;
    let before_dir = rb_dir.join("before");

    let mut self_rel: Option<PathBuf> = None;
    for rel in &info.paths {
        validate_target(rel)?;
        let dst = update_target(root, rel)?;
        let is_self = running_exe.is_some_and(|run| paths_refer_to_same_file(&dst, run));
        if is_self {
            self_rel = Some(rel.clone());
        }
        preflight_target(&dst, is_self)?;
        if is_self {
            let old_exe = old_backup_path(&dst);
            if old_exe.try_exists()? {
                fs::remove_file(&old_exe).with_context(|| {
                    format!(
                        "Cannot clear previous launcher backup {}",
                        old_exe.display()
                    )
                })?;
            }
        }
    }

    // Restore ordinary files first, then running launcher via `.old` rename, then `bin/version.json` LAST.
    let mut ordered: Vec<PathBuf> = info
        .paths
        .iter()
        .filter(|rel| self_rel.as_ref() != Some(*rel) && !is_version_manifest_rel(rel))
        .cloned()
        .collect();
    if let Some(sr) = &self_rel {
        ordered.push(sr.clone());
    }
    for rel in &info.paths {
        if self_rel.as_ref() != Some(rel) && is_version_manifest_rel(rel) {
            ordered.push(rel.clone());
        }
    }

    let mut report = UpdateApplyReport {
        rolled_back: true,
        plan: plan_native_update(root, &before_dir, &ordered)?,
        ..Default::default()
    };
    let mut self_relaunch: Option<PathBuf> = None;

    // Keep the current files until every reverse swap succeeds. The retained
    // rollback point remains available if any file could not be restored.
    let current = tempfile::Builder::new()
        .prefix(".update-reverse-")
        .tempdir_in(root)?;
    for rel in &ordered {
        let dst = update_target(root, rel)?;
        if dst.try_exists()? {
            let saved = inside(current.path(), rel)?;
            fs::create_dir_all(saved.parent().context("rollback backup parent")?)?;
            fs::copy(&dst, &saved)?;
            fs::OpenOptions::new().write(true).open(saved)?.sync_all()?;
        }
    }
    let lmb_bak = rb_dir.join("lmb.toml.bak");
    let restore_settings = restore_lmb && lmb_bak.is_file();
    let lmb_dst = if restore_settings {
        inside(root, Path::new("lmb.toml"))?
    } else {
        root.join("lmb.toml")
    };
    let previous_lmb = restore_settings
        .then(|| read(&lmb_bak, 16 << 20))
        .transpose()?;
    let current_lmb = if restore_settings && lmb_dst.try_exists()? {
        report.lmb_backup_path = backup_lmb_snapshot(root, &lmb_dst, "pre-rollback").ok();
        Some(read(&lmb_dst, 16 << 20)?)
    } else {
        None
    };
    ensure_game_and_setup_marker_idle(root)?;
    let retired = root.join(format!(".update-rollback-done-{}", nonce()));
    let mut changed = Vec::new();
    let mut settings_touched = false;
    let restore_result: Result<()> = (|| {
        for rel in &ordered {
            let dst = update_target(root, rel)?;
            let backup = inside(&before_dir, rel)?;
            if self_rel.as_ref() == Some(rel) {
                ensure!(
                    backup.try_exists()?,
                    "Cannot roll back a running launcher without a previous image"
                );
                let old_exe = old_backup_path(&dst);
                restore_fn(&dst, &old_exe).with_context(|| {
                    format!("Back up current launcher to {}", old_exe.display())
                })?;
                changed.push(rel);
                restore_from_backup(&backup, &dst, &restore_fn)?;
                self_relaunch = Some(dst);
            } else if backup.try_exists()? {
                fs::create_dir_all(dst.parent().context("restore folder")?)?;
                restore_from_backup(&backup, &dst, &restore_fn)?;
                changed.push(rel);
            } else if dst.try_exists()? {
                fs::remove_file(&dst)
                    .with_context(|| format!("Remove file added by update: {}", dst.display()))?;
                changed.push(rel);
            }
        }
        if let Some(bytes) = previous_lmb {
            settings_touched = true;
            atomic(&lmb_dst, &bytes)?;
        }
        fs::rename(&rb_dir, &retired)?;
        Ok(())
    })();
    if let Err(error) = restore_result {
        let mut failures = Vec::new();
        if settings_touched {
            let result = match current_lmb {
                Some(bytes) => atomic(&lmb_dst, &bytes),
                None if lmb_dst.is_file() => fs::remove_file(&lmb_dst).map_err(Into::into),
                None => Ok(()),
            };
            if let Err(error) = result {
                failures.push(format!("lmb.toml: {error:#}"));
            }
        }
        for rel in changed.into_iter().rev() {
            let result: Result<()> = (|| {
                let dst = update_target(root, rel)?;
                if self_rel.as_ref() == Some(rel) {
                    replace_staged_file(&old_backup_path(&dst), &dst)?;
                } else {
                    let saved = inside(current.path(), rel)?;
                    if saved.try_exists()? {
                        restore_from_backup(&saved, &dst, &replace_staged_file)?;
                    } else {
                        fs::remove_file(&dst)?;
                    }
                }
                Ok(())
            })();
            if let Err(error) = result {
                failures.push(format!("{}: {error:#}", rel.display()));
            }
        }
        if failures.is_empty() {
            return Err(error.context("Rollback stopped. Current installation preserved"));
        }
        return Err(error.context(format!(
            "Rollback recovery was incomplete ({}). Backups retained at {}",
            failures.join(", "),
            current.keep().display()
        )));
    }
    let _ = fs::remove_dir_all(retired);

    report.files_updated = ordered.len();
    if let Some(exe) = self_relaunch {
        report.awaiting_exit = true;
        report.relaunch_exe = Some(exe);
    }
    Ok(report)
}
#[cfg(windows)]
const HELPER: &str = ".lmb-update-helper.exe";

fn validate_target(rel: &Path) -> Result<()> {
    ensure!(!rel.as_os_str().is_empty() && !is_protected_user_path(rel));
    for component in rel.components() {
        let std::path::Component::Normal(name) = component else {
            bail!("Unsafe update path")
        };
        let name = name.to_str().context("Non-Unicode update path")?;
        ensure!(
            !name.starts_with('.') && !name.ends_with([' ', '.']) && !name.contains([':', '\\']),
            "Reserved update path"
        );
    }
    Ok(())
}

fn update_target(root: &Path, rel: &Path) -> Result<PathBuf> {
    validate_target(rel)?;
    let dst = inside(root, rel)?;
    if dst.try_exists()? {
        let root = root.canonicalize()?;
        let resolved = dst.canonicalize()?;
        ensure!(
            !is_protected_user_path(resolved.strip_prefix(root)?),
            "Update target aliases a protected user file"
        );
    }
    Ok(dst)
}

fn preflight_target(dst: &Path, running_image: bool) -> Result<()> {
    if dst.try_exists()? {
        let md = dst.metadata()?;
        ensure!(
            md.is_file() && !md.permissions().readonly(),
            "Cannot replace {}",
            dst.display()
        );
        if !running_image {
            let mut options = fs::OpenOptions::new();
            options.write(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                // GENERIC_WRITE | DELETE. An open handle denying deletion prevents replacement.
                options.access_mode(0x40000000 | 0x00010000);
            }
            let handle = options
                .open(dst)
                .with_context(|| format!("File in use: {}", dst.display()))?;
            handle
                .try_lock()
                .with_context(|| format!("File locked: {}", dst.display()))?;
        }
    }
    let parent = dst
        .ancestors()
        .skip(1)
        .find(|p| p.exists())
        .context("Missing install folder")?;
    tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("Cannot write {}", parent.display()))?;
    Ok(())
}

fn restore_from_backup<G>(backup: &Path, dst: &Path, restore_fn: &G) -> Result<()>
where
    G: Fn(&Path, &Path) -> std::io::Result<()>,
{
    let parent = dst.parent().context("destination parent")?;
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    fs::copy(backup, temp.path())?;
    temp.as_file().sync_all()?;
    let temp_path = temp.into_temp_path();
    restore_fn(&temp_path, dst).with_context(|| format!("restore {}", dst.display()))?;
    Ok(())
}

fn retain_failed(root: &Path, pending: &Path) -> Result<PathBuf> {
    let dest = root.join(format!(".update-failed-{}", nonce()));
    fs::rename(pending, &dest)?;
    Ok(dest)
}

fn rollback(root: &Path, pending: &Path, paths: &[PathBuf]) -> Result<()> {
    for rel in paths.iter().rev() {
        let staged = inside(&pending.join("files"), rel)?;
        let dst = update_target(root, rel)?;
        let old = inside(&pending.join("before"), rel)?;
        let old_exe = old_backup_path(&dst);
        if staged.try_exists()?
            && (dst.try_exists()? || (!old.try_exists()? && !old_exe.try_exists()?))
        {
            continue;
        }
        if old_exe.try_exists()? && !dst.try_exists()? {
            replace_staged_file(&old_exe, &dst)
                .with_context(|| format!("restore {}", dst.display()))?;
        } else if old.try_exists()? {
            restore_from_backup(&old, &dst, &replace_staged_file)?;
        } else if dst.try_exists()? {
            fs::remove_file(dst)?;
        }
    }
    Ok(())
}

fn install_files(
    root: &Path,
    pending: &Path,
    paths: &[PathBuf],
    install: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    for rel in paths {
        let dst = update_target(root, rel)?;
        preflight_target(&dst, false)?;
        if dst.try_exists()? {
            let old = inside(&pending.join("before"), rel)?;
            fs::create_dir_all(old.parent().context("backup parent")?)?;
            fs::copy(&dst, &old)?;
            fs::OpenOptions::new().write(true).open(&old)?.sync_all()?;
            let staged = inside(&pending.join("files"), rel)?;
            fs::set_permissions(staged, dst.metadata()?.permissions())?;
        }
    }
    atomic(&pending.join("applying"), b"1")?;
    for rel in paths {
        let src = inside(&pending.join("files"), rel)?;
        let dst = update_target(root, rel)?;
        fs::create_dir_all(dst.parent().context("install folder")?)?;
        install(&src, &dst).with_context(|| format!("Replace {}", dst.display()))?;
    }
    atomic(&pending.join("committed"), b"1")
}

fn finish_pending(root: &Path) -> Result<()> {
    let pending = inside(root, Path::new(PENDING))?;
    if !pending.try_exists()? {
        return Ok(());
    }
    let mut paths: Vec<PathBuf> =
        serde_json::from_slice(&read(&pending.join("plan.json"), 4 << 20)?)?;
    paths.retain(|path| !is_protected_user_path(path));
    for rel in &paths {
        validate_target(rel)?;
    }
    if !pending.join("committed").try_exists()? {
        let result = if pending.join("applying").try_exists()? {
            Err(anyhow::anyhow!("Interrupted update"))
        } else {
            install_files(root, &pending, &paths, replace_staged_file)
        };
        if let Err(err) = result {
            if pending.join("applying").try_exists()? {
                rollback(root, &pending, &paths)
                    .with_context(|| format!("Recovery pending after {err:#}"))?;
            }
            retain_failed(root, &pending)?;
            return Err(err.context("Update stopped. Original installation preserved"));
        }
    }
    if pending.join("rollback.json").is_file() {
        preserve_rollback_point(root, &pending)?;
    } else {
        let committed = root.join(format!(".update-complete-{}", nonce()));
        fs::rename(pending, &committed)?;
        let _ = fs::remove_dir_all(committed);
    }
    Ok(())
}

#[cfg(windows)]
fn start_update_helper(root: &Path) -> Result<()> {
    let helper = inside(root, Path::new(HELPER))?;
    let exe = std::env::current_exe()?;
    // The helper is a copy of the installed launcher. The downloaded executable is never run here.
    if !helper.try_exists()? || read(&helper, 64 << 20)? != read(&exe, 64 << 20)? {
        atomic(&helper, &read(&exe, 64 << 20)?)?;
    }
    std::process::Command::new(helper)
        .arg("--finish-update")
        .arg(std::process::id().to_string())
        .spawn()?;
    Ok(())
}

#[cfg(windows)]
pub fn finish_after_exit(root: &Path, parent: u32) -> Result<()> {
    use windows::Win32::{Foundation::*, System::Threading::*};
    ensure!(
        std::env::current_exe()?
            .file_name()
            .is_some_and(|n| n == HELPER)
    );
    unsafe {
        match OpenProcess(PROCESS_SYNCHRONIZE, false, parent) {
            Ok(handle) => {
                let wait = WaitForSingleObject(handle, INFINITE);
                CloseHandle(handle)?;
                ensure!(wait == WAIT_OBJECT_0, "Could not wait for launcher exit");
            }
            Err(e) if e.code() == windows::core::HRESULT::from_win32(ERROR_INVALID_PARAMETER.0) => {
            }
            Err(e) => return Err(e.into()),
        }
    }
    let _lock = lock(root, ".launcher-start.lock")?;
    let _setup = lock_native_setup_for_update(root)?;
    ensure_game_and_setup_marker_idle(root)?;
    finish_pending(root)?;
    let launcher = root.join("larp-launcher.exe");
    if launcher.is_file() {
        let _ = relaunch_launcher(&launcher);
    }
    Ok(())
}

/// Complete or recover any interrupted update journal and clean up `.old` launcher backups.
pub fn resume_update(root: &Path) -> Result<bool> {
    if !inside(root, Path::new(PENDING))?.try_exists()? {
        cleanup_old_binaries(root);
        return Ok(false);
    }
    let _lock = lock(root, ".launcher-start.lock")?;
    let _setup = lock_native_setup_for_update(root)?;
    ensure_game_and_setup_marker_idle(root)?;
    #[cfg(windows)]
    start_update_helper(root)?;
    #[cfg(not(windows))]
    finish_pending(root)?;
    Ok(cfg!(windows))
}

#[cfg(test)]
mod download_tests;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_update_and_rollback_preserve_user_generated_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        assert!(!is_protected_user_path(Path::new("bin/larp.exe")));
        let protected = [
            "larp.exe",
            "larp-game-dir.txt",
            "larp-manifest.json",
            "larp-manifest.json.sha256",
            "larp-manifest.sha256",
            "larp-hosted-legacy.json",
            "native-vi-hosted-legacy.json",
            "Native-VI.exe",
            "native-vi-game-dir.txt",
            "native-vi-manifest.json",
            "native-vi-manifest.json.sha256",
            "native-vi-manifest.sha256",
            "moonshot-setup.json",
            "shaders/shaders.data",
            "packs/nested/a.txp",
            "packs/nvds.pack",
            "packs/nvds.index",
            "cache/shaders.bin",
            "lmb.toml",
            "saves/world.sav",
            "data/local.dat",
            "mods/mod.ini",
            "mfg/user.ini",
            "bin/mfg/user.ini",
            "bin/dlssnr/config.ini",
            "logs/play.log",
        ];
        for rel in protected {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, b"original")?;
        }
        fs::write(root.join("bin/launcher-data.json"), b"old release")?;
        let paths: Vec<_> = protected
            .into_iter()
            .chain(["bin/launcher-data.json"])
            .collect();
        let report = apply_staged_update(root, &update_archive(&paths)?, None)?;
        assert_eq!(report.files_updated, 1);
        assert_eq!(report.preserved_paths.len(), protected.len());
        assert_eq!(fs::read(root.join("bin/launcher-data.json"))?, b"new");
        for rel in protected {
            assert_eq!(fs::read(root.join(rel))?, b"original", "{rel}");
        }
        // Simulate a rollback snapshot written before these paths were protected.
        let rb = root.join(ROLLBACK_DIR);
        let mut info = available_rollback(root).unwrap();
        info.paths.extend(
            protected
                .into_iter()
                .filter(|rel| !rel.starts_with("cache/"))
                .map(PathBuf::from),
        );
        fs::write(rb.join("rollback.json"), serde_json::to_vec(&info)?)?;
        assert_eq!(rollback_previous_update(root, false)?.files_updated, 1);
        assert_eq!(
            fs::read(root.join("bin/launcher-data.json"))?,
            b"old release"
        );
        for rel in protected {
            assert_eq!(fs::read(root.join(rel))?, b"original", "{rel}");
        }
        Ok(())
    }

    #[test]
    fn runtime_and_hal_drift_preserve_packs_and_compare_explicit_abis() -> Result<()> {
        let current = br#"{"version":"v0.8.3","shader_cache_abi":12}"#;
        let new_same_abi = br#"{"version":"v0.8.4","shader_cache_abi":"12"}"#;
        let new_other_abi = br#"{"version":"v0.8.4","shader_cache_abi":13}"#;
        let new_unknown_abi = br#"{"version":"v0.8.4"}"#;
        for (dll, key, converted) in
            crate::native_setup::GENERATIONS
                .into_iter()
                .flat_map(|names| {
                    [
                        (names.runtime.to_owned(), "runtime_sha256", names.manifest),
                        (format!("bin/{}", names.hal), "hal_sha256", names.manifest),
                    ]
                })
        {
            let dll = dll.as_str();
            for (bytes, next, actions) in [
                (b"old".as_slice(), new_same_abi.as_slice(), vec![]),
                (
                    b"new".as_slice(),
                    new_same_abi.as_slice(),
                    vec![PostUpdateAction::ReconvertPePreservingPacks],
                ),
                (
                    b"new".as_slice(),
                    new_unknown_abi.as_slice(),
                    vec![PostUpdateAction::ReconvertPePreservingPacks],
                ),
                (
                    b"new".as_slice(),
                    new_other_abi.as_slice(),
                    vec![
                        PostUpdateAction::ReconvertPePreservingPacks,
                        PostUpdateAction::InvalidateShaders,
                    ],
                ),
            ] {
                let dir = tempfile::tempdir()?;
                let root = dir.path();
                fs::create_dir(root.join("bin"))?;
                fs::create_dir_all(root.join("packs/nested"))?;
                fs::write(root.join("packs/nested/a.txp"), b"verified")?;
                fs::write(root.join(dll), b"old")?;
                fs::write(root.join("bin/version.json"), current)?;
                let saved = serde_json::to_vec(
                    &serde_json::json!({ key: format!("{:x}", Sha256::digest(b"old")) }),
                )?;
                fs::write(root.join(converted), &saved)?;
                let archive = custom_archive(&[
                    ("release/bin/version.json", next),
                    (&format!("release/{dll}"), bytes),
                    ("release/packs/nested/a.txp", b"unverified"),
                ])?;
                let report = apply_staged_update(root, &archive, None)?;
                assert_eq!(report.plan.post_update_actions, actions);
                assert_eq!(fs::read(root.join("packs/nested/a.txp"))?, b"verified");
                let rollback = rollback_previous_update(root, false)?;
                let expected = if next == new_other_abi.as_slice() {
                    vec![PostUpdateAction::InvalidateShaders]
                } else {
                    vec![]
                };
                assert_eq!(rollback.plan.post_update_actions, expected);
                assert_eq!(fs::read(root.join(dll))?, b"old");
                assert_eq!(fs::read(root.join("packs/nested/a.txp"))?, b"verified");
                assert_eq!(fs::read(root.join(converted))?, saved);
            }
        }
        Ok(())
    }

    #[test]
    fn runtime_plan_uses_the_converted_manifest_hash() -> Result<()> {
        let install = tempfile::tempdir()?;
        let candidate = tempfile::tempdir()?;
        let rel = PathBuf::from("tools/native_vi_runtime.dll");
        for path in [install.path(), candidate.path()] {
            fs::create_dir(path.join("tools"))?;
            fs::write(path.join(&rel), b"current")?;
        }
        for (recorded_bytes, expected) in [
            (
                b"sealed".as_slice(),
                vec![PostUpdateAction::ReconvertPePreservingPacks],
            ),
            (b"current".as_slice(), vec![]),
        ] {
            fs::write(
                install.path().join("native-vi-manifest.json"),
                serde_json::to_vec(&serde_json::json!({
                    "output_sha256": {
                        "native_vi_runtime.dll": format!("{:X}", Sha256::digest(recorded_bytes)),
                    },
                }))?,
            )?;
            let plan =
                plan_native_update(install.path(), candidate.path(), std::slice::from_ref(&rel))?;
            assert_eq!(plan.post_update_actions, expected);
        }
        Ok(())
    }

    #[test]
    fn a_retired_runtime_comes_back_when_the_update_fails_or_is_interrupted() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let generic = "tools/native_vi_runtime.dll";
        let optimized = "tools/native_vi_runtime_znver5.dll";
        fs::create_dir(root.join("tools"))?;
        fs::write(root.join(generic), b"generic 1")?;
        fs::write(root.join(optimized), b"optimized 1")?;
        fs::write(
            root.join("release-manifest.json"),
            br#"{"version":"0.8.3"}"#,
        )?;
        let archive = custom_archive(&[
            (generic, b"generic 2".as_slice()),
            ("release-manifest.json", br#"{"version":"0.8.4"}"#),
        ])?;
        let unchanged = || -> Result<()> {
            assert_eq!(fs::read(root.join(generic))?, b"generic 1");
            assert_eq!(fs::read(root.join(optimized))?, b"optimized 1");
            assert_eq!(installed_version(root), "0.8.3");
            Ok(())
        };
        let retired_before_failure = std::cell::Cell::new(false);
        let error = apply_staged_update_reader(
            root,
            &mut std::io::Cursor::new(&archive),
            None,
            None,
            None,
            |src, dst| {
                if dst.ends_with("release-manifest.json") {
                    retired_before_failure.set(!root.join(optimized).exists());
                    return Err(std::io::Error::other("simulated failure"));
                }
                fs::rename(src, dst)
            },
            replace_staged_file,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("rolled back cleanly"));
        assert!(retired_before_failure.get());
        unchanged()?;

        apply_staged_update(root, &archive, None)?;
        assert!(!root.join(optimized).exists());
        let pending = root.join(PENDING);
        fs::rename(root.join(ROLLBACK_DIR), &pending)?;
        fs::remove_file(pending.join("committed"))?;
        fs::create_dir(pending.join("files"))?;
        let recovered = finish_pending(root).unwrap_err();
        assert!(format!("{recovered:#}").contains("Original installation preserved"));
        unchanged()
    }

    #[test]
    fn setup_marker_blocks_apply_and_rollback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let archive = update_archive(&["app.dat"])?;
        fs::write(root.join("app.dat"), b"initial")?;
        fs::write(root.join(NATIVE_SETUP_LOCK), b"setup in progress")?;
        assert!(
            format!(
                "{:#}",
                apply_staged_update(root, &archive, None).unwrap_err()
            )
            .contains("setup to finish")
        );
        assert_eq!(fs::read(root.join("app.dat"))?, b"initial");
        fs::remove_file(root.join(NATIVE_SETUP_LOCK))?;
        apply_staged_update(root, &archive, None)?;
        fs::write(root.join(NATIVE_SETUP_LOCK), b"setup in progress")?;
        assert!(
            format!("{:#}", rollback_previous_update(root, false).unwrap_err())
                .contains("setup to finish")
        );
        assert_eq!(fs::read(root.join("app.dat"))?, b"new");
        assert!(available_rollback(root).is_some());
        fs::remove_file(root.join(NATIVE_SETUP_LOCK))?;
        rollback_previous_update(root, false)?;
        assert_eq!(fs::read(root.join("app.dat"))?, b"initial");
        Ok(())
    }

    #[test]
    fn setup_file_lock_blocks_apply_and_rollback_while_held() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let archive = update_archive(&["app.dat"])?;
        fs::write(root.join("app.dat"), b"initial")?;
        let setup = lock(root, NATIVE_SETUP_LOCK)?;
        assert!(apply_staged_update(root, &archive, None).is_err());
        drop(setup);
        assert!(root.join(NATIVE_SETUP_LOCK).is_file());
        apply_staged_update(root, &archive, None)?;
        let setup = lock(root, NATIVE_SETUP_LOCK)?;
        assert!(rollback_previous_update(root, false).is_err());
        drop(setup);
        rollback_previous_update(root, false)?;
        assert_eq!(fs::read(root.join("app.dat"))?, b"initial");
        Ok(())
    }

    #[test]
    fn running_game_processes_are_refused_and_read_only_queries_are_allowed() {
        use std::ffi::OsStr;
        for name in [
            "Native-VI.exe",
            "native-vi.EXE",
            "larp.exe",
            "larp-new-variant.exe",
        ] {
            assert!(
                ensure_game_process_idle(OsStr::new(name), None).is_err(),
                "{name}"
            );
        }
        assert!(
            ensure_game_process_idle(OsStr::new("Native-VI.exe"), Some(OsStr::new("cpu-variant")))
                .is_err()
        );
        assert!(
            ensure_game_process_idle(OsStr::new("larp.exe"), Some(OsStr::new("nv-profile")))
                .is_ok()
        );
        assert!(
            ensure_game_process_idle(OsStr::new("larp.exe"), Some(OsStr::new("cpu-variant")))
                .is_ok()
        );
        assert!(ensure_game_process_idle(OsStr::new("larp-launcher.exe"), None).is_ok());
        assert!(ensure_game_process_idle(OsStr::new("larp_launcher.exe"), None).is_ok());
        for tool in [
            "larp-convert.exe",
            "larp-baker.exe",
            "larp-shader-baker.exe",
        ] {
            assert!(
                ensure_game_process_idle(OsStr::new(tool), None).is_ok(),
                "{tool}"
            );
        }
    }

    #[test]
    fn failed_explicit_rollback_restores_current_release_and_remains_retriable() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::write(root.join("a.dll"), b"previous a")?;
        fs::write(root.join("b.dll"), b"previous b")?;
        apply_staged_update(root, &update_archive(&["a.dll", "b.dll"])?, None)?;
        let error = rollback_previous_update_with(root, false, None, |src, dst| {
            if dst.ends_with("b.dll") {
                return Err(std::io::Error::other("simulated blocked image"));
            }
            replace_staged_file(src, dst)
        })
        .unwrap_err();
        assert!(format!("{error:#}").contains("Current installation preserved"));
        assert_eq!(fs::read(root.join("a.dll"))?, b"new");
        assert_eq!(fs::read(root.join("b.dll"))?, b"new");
        rollback_previous_update(root, false)?;
        assert_eq!(fs::read(root.join("a.dll"))?, b"previous a");
        assert_eq!(fs::read(root.join("b.dll"))?, b"previous b");
        Ok(())
    }

    struct MockHttp {
        responses: Map<Result<Vec<u8>, String>>,
    }
    impl HttpClient for MockHttp {
        fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
            match self.responses.get(url) {
                Some(Ok(b)) => Ok(b.clone()),
                Some(Err(e)) => bail!("{e}"),
                None => bail!("404 {url}"),
            }
        }
    }

    fn update_archive(paths: &[&str]) -> Result<Vec<u8>> {
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for rel in paths {
            zip.start_file(
                format!("release/{rel}"),
                zip::write::SimpleFileOptions::default(),
            )?;
            zip.write_all(b"new")?;
        }
        Ok(zip.finish()?.into_inner())
    }

    fn custom_archive(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default();
        for (name, data) in entries {
            zip.start_file(*name, opts)?;
            zip.write_all(data)?;
        }
        Ok(zip.finish()?.into_inner())
    }

    #[test]
    fn default_endpoint_targets_github() {
        assert_eq!(
            DEFAULT_RELEASE_API,
            "https://api.github.com/repos/larp-more-better/larp-more-better/releases"
        );
    }

    #[test]
    fn semver_and_prerelease_ordering_matches_spec() {
        let ordered = [
            "v0.6.3",
            "v0.7.0-experimental",
            "v0.7.0-experimental.2",
            "v0.7.0-hotfix1",
            "v0.7.0",
            "v0.7.1",
        ];
        for pair in ordered.windows(2) {
            assert_eq!(
                compare_versions(pair[0], pair[1]),
                Some(std::cmp::Ordering::Less),
                "expected {} < {}",
                pair[0],
                pair[1]
            );
            assert_eq!(
                compare_versions(pair[1], pair[0]),
                Some(std::cmp::Ordering::Greater),
                "expected {} > {}",
                pair[1],
                pair[0]
            );
        }
        assert_eq!(
            compare_versions("v0.7.0-experimental.2", "0.7.0-experimental.2"),
            Some(std::cmp::Ordering::Equal)
        );
    }

    #[test]
    fn channel_auto_stable_experimental_and_draft_filtering() -> Result<()> {
        let payload = br#"[
            {
                "tag_name": "v0.8.0-draft",
                "draft": true,
                "prerelease": false,
                "body": "Secret draft",
                "assets": [{"name": "LarpMoreBetter-v0.8.0-draft.zip", "browser_download_url": "https://example.test/draft.zip"}]
            },
            {
                "tag_name": "v0.7.0-experimental.2",
                "draft": false,
                "prerelease": true,
                "html_url": "https://github.com/larp-more-better/larp-more-better/releases/tag/v0.7.0-experimental.2",
                "body": "Experimental fixes",
                "assets": [
                    {"name": "LarpMoreBetter-v0.7.0-experimental.2.zip", "browser_download_url": "https://example.test/exp2.zip"},
                    {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.test/exp2-sums.txt"}
                ]
            },
            {
                "tag_name": "v0.7.0",
                "draft": false,
                "prerelease": false,
                "body": "Stable release",
                "assets": [{"name": "LarpMoreBetter-v0.7.0.zip", "browser_download_url": "https://example.test/070.zip"}]
            },
            {
                "tag_name": "v0.7.1-experimental",
                "draft": false,
                "prerelease": true,
                "body": "Next experimental",
                "assets": [{"name": "LarpMoreBetter-v0.7.1-experimental.zip", "browser_download_url": "https://example.test/071exp.zip"}]
            }
        ]"#;
        let client = MockHttp {
            responses: Map::from([(DEFAULT_RELEASE_API.into(), Ok(payload.to_vec()))]),
        };

        // Running prerelease + Auto channel receives newer experimental (and ignores draft).
        let exp_auto = check_for_updates_with_options(
            "v0.7.0-experimental",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Auto,
                skipped_version: None,
                ignore_skipped: false,
            },
            &client,
        )?;
        match exp_auto {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag, "v0.7.1-experimental");
                assert!(info.prerelease);
            }
            other => panic!("expected v0.7.1-experimental, got {other:?}"),
        }

        // Running stable v0.7.0 + Auto channel stays on stable (ignores v0.7.1-experimental & draft).
        let stable_auto = check_for_updates_with_options(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Auto,
                skipped_version: None,
                ignore_skipped: false,
            },
            &client,
        )?;
        assert_eq!(stable_auto, UpdateStatus::UpToDate("0.7.0".into()));

        // Running stable v0.7.0 + Experimental channel receives v0.7.1-experimental.
        let stable_exp = check_for_updates_with_options(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Experimental,
                skipped_version: None,
                ignore_skipped: false,
            },
            &client,
        )?;
        match stable_exp {
            UpdateStatus::UpdateAvailable(info) => assert_eq!(info.tag, "v0.7.1-experimental"),
            other => panic!("expected experimental update, got {other:?}"),
        }

        // Running v0.7.0-experimental + Stable channel promotes directly to stable v0.7.0.
        let exp_to_stable = check_for_updates_with_options(
            "v0.7.0-experimental",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Stable,
                skipped_version: None,
                ignore_skipped: false,
            },
            &client,
        )?;
        match exp_to_stable {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag, "v0.7.0");
                assert!(!info.prerelease);
            }
            other => panic!("expected stable v0.7.0, got {other:?}"),
        }

        // Skipped version suppresses v0.7.1-experimental on auto check, but NOT when newer or manual.
        let skipped = check_for_updates_with_options(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Experimental,
                skipped_version: Some("v0.7.1-experimental"),
                ignore_skipped: false,
            },
            &client,
        )?;
        assert!(matches!(skipped, UpdateStatus::Skipped(_)));

        let manual = check_for_updates_with_options(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Experimental,
                skipped_version: Some("v0.7.1-experimental"),
                ignore_skipped: true,
            },
            &client,
        )?;
        assert!(matches!(manual, UpdateStatus::UpdateAvailable(_)));

        let newer_not_skipped = check_for_updates_with_options(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            None,
            &UpdateCheckOptions {
                channel: UpdateChannel::Experimental,
                skipped_version: Some("v0.7.0-experimental.2"),
                ignore_skipped: false,
            },
            &client,
        )?;
        assert!(matches!(
            newer_not_skipped,
            UpdateStatus::UpdateAvailable(_)
        ));
        Ok(())
    }

    #[test]
    fn github_rate_limit_falls_back_to_mirror_split_zip_and_reassembles() -> Result<()> {
        const TEST_FALLBACK_RELEASE_API: &str = "https://mirror.example/api/v1/releases";
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin/dlssnr"))?;
        fs::create_dir_all(root.join("saves"))?;
        fs::create_dir_all(root.join("data/2053159A"))?;
        fs::create_dir_all(root.join("mods"))?;
        fs::create_dir_all(root.join("logs"))?;
        fs::write(root.join("lmb.toml"), "[meta]\nprofile = \"high-end\"\n")?;
        fs::write(root.join("saves/s1.sav"), b"save-root")?;
        fs::write(root.join("bin/dlssnr/custom.bin"), b"keep-dlssnr")?;
        fs::write(root.join("logs/launcher.log"), b"keep-log")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let full_zip = custom_archive(&[
            (
                "LarpMoreBetter-v0.7.1/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
            ("LarpMoreBetter-v0.7.1/bin/larp.exe", b"new-engine-binary"),
            ("LarpMoreBetter-v0.7.1/lmb.toml", b"EVIL"),
            ("LarpMoreBetter-v0.7.1/saves/s1.sav", b"EVIL"),
            ("LarpMoreBetter-v0.7.1/bin/dlssnr/custom.bin", b"EVIL"),
            ("LarpMoreBetter-v0.7.1/logs/launcher.log", b"EVIL"),
        ])?;
        let chunk = (full_zip.len() / 3).max(1);
        let p1 = full_zip[..chunk].to_vec();
        let p2 = full_zip[chunk..chunk * 2].to_vec();
        let p3 = full_zip[chunk * 2..].to_vec();
        let sha_full = format!("{:x}", Sha256::digest(&full_zip));
        let sha_p1 = format!("{:x}", Sha256::digest(&p1));
        let sha_p2 = format!("{:x}", Sha256::digest(&p2));
        let sha_p3 = format!("{:x}", Sha256::digest(&p3));
        let sums_txt = format!(
            "{sha_full}  LarpMoreBetter-v0.7.1.zip\n\
             {sha_p1}  LarpMoreBetter-v0.7.1.zip.001\n\
             {sha_p2}  LarpMoreBetter-v0.7.1.zip.002\n\
             {sha_p3}  LarpMoreBetter-v0.7.1.zip.003\n"
        );

        // Intentionally return parts out-of-order in JSON to verify numeric part sorting!
        let mirror_json = format!(
            r###"[{{
                "tag_name": "v0.7.1",
                "draft": false,
                "prerelease": false,
                "html_url": "https://mirror.example/larp-more-better/larp-more-better/releases/tag/v0.7.1",
                "body": "## Highlights\n- Fixed shader stalls\n- Auto updater",
                "assets": [
                    {{"name": "LarpMoreBetter-v0.7.1.zip.003", "size": {}, "browser_download_url": "https://mirror.example/dl/p3"}},
                    {{"name": "LarpMoreBetter-v0.7.1.SHA256SUMS.txt", "browser_download_url": "https://mirror.example/dl/sums"}},
                    {{"name": "LarpMoreBetter-v0.7.1.zip.001", "size": {}, "browser_download_url": "https://mirror.example/dl/p1"}},
                    {{"name": "LarpMoreBetter-v0.7.1.zip.002", "size": {}, "browser_download_url": "https://mirror.example/dl/p2"}}
                ]
            }}]"###,
            p3.len(),
            p1.len(),
            p2.len()
        );

        let client = MockHttp {
            responses: Map::from([
                (
                    DEFAULT_RELEASE_API.into(),
                    Err("HTTP 403 from api.github.com".into()),
                ),
                (
                    TEST_FALLBACK_RELEASE_API.into(),
                    Ok(mirror_json.into_bytes()),
                ),
                (
                    "https://mirror.example/dl/sums".into(),
                    Ok(sums_txt.into_bytes()),
                ),
                ("https://mirror.example/dl/p1".into(), Ok(p1.clone())),
                ("https://mirror.example/dl/p2".into(), Ok(p2.clone())),
                ("https://mirror.example/dl/p3".into(), Ok(p3.clone())),
            ]),
        };

        let status = check_for_updates(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            Some(TEST_FALLBACK_RELEASE_API),
            &client,
        )?;
        let UpdateStatus::UpdateAvailable(info) = status else {
            panic!("expected UpdateAvailable, got {status:?}");
        };
        assert_eq!(info.source.as_deref(), Some("mirror.example"));
        assert_eq!(
            info.asset_name.as_deref(),
            Some("LarpMoreBetter-v0.7.1.zip")
        );
        assert_eq!(info.asset_parts.len(), 3);
        assert_eq!(info.asset_parts[0].name, "LarpMoreBetter-v0.7.1.zip.001");
        assert_eq!(info.asset_parts[1].name, "LarpMoreBetter-v0.7.1.zip.002");
        assert_eq!(info.asset_parts[2].name, "LarpMoreBetter-v0.7.1.zip.003");
        assert_eq!(info.total_bytes, Some(full_zip.len() as u64));

        // Tamper part 2 -> MUST abort before extracting anything and clean up temp files!
        let mut tampered_p2 = p2.clone();
        tampered_p2[0] ^= 0xFF;
        let bad_client = MockHttp {
            responses: Map::from([
                (
                    "https://mirror.example/dl/sums".into(),
                    Ok(format!(
                        "{sha_full}  LarpMoreBetter-v0.7.1.zip\n\
                         {sha_p1}  LarpMoreBetter-v0.7.1.zip.001\n\
                         {sha_p2}  LarpMoreBetter-v0.7.1.zip.002\n\
                         {sha_p3}  LarpMoreBetter-v0.7.1.zip.003\n"
                    )
                    .into_bytes()),
                ),
                ("https://mirror.example/dl/p1".into(), Ok(p1)),
                ("https://mirror.example/dl/p2".into(), Ok(tampered_p2)),
                ("https://mirror.example/dl/p3".into(), Ok(p3)),
            ]),
        };
        let cancel = CancelToken::default();
        let err = download_and_apply_update(root, &info, &bad_client, None, &cancel).unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256"), "{err:#}");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );
        assert!(!fs::read_dir(root)?.flatten().any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".update-download-")
        }));

        // Good download -> reassembles, verifies, extracts, preserves all user files!
        let prog = Arc::new(Mutex::new(UpdateProgress::default()));
        let report =
            download_and_apply_update(root, &info, &client, Some(&prog), &CancelToken::default())?;
        assert_eq!(report.files_updated, 2);
        assert_eq!(report.preserved_paths.len(), 4);
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.1"}"#
        );
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"new-engine-binary");
        assert_eq!(
            fs::read_to_string(root.join("lmb.toml"))?,
            "[meta]\nprofile = \"high-end\"\n"
        );
        assert_eq!(fs::read(root.join("saves/s1.sav"))?, b"save-root");
        assert_eq!(
            fs::read(root.join("bin/dlssnr/custom.bin"))?,
            b"keep-dlssnr"
        );
        assert_eq!(fs::read(root.join("logs/launcher.log"))?, b"keep-log");
        Ok(())
    }

    #[test]
    fn missing_or_corrupt_sha256sums_aborts_online_download_without_extracting() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let zip_bytes =
            custom_archive(&[("bin/version.json", br#"{"version":"v0.7.1"}"#.as_slice())])?;

        let no_digest = ReleaseInfo {
            tag: "v0.7.1".into(),
            version: "0.7.1".into(),
            notes: String::new(),
            prerelease: false,
            html_url: None,
            asset_name: Some("LarpMoreBetter-v0.7.1.zip".into()),
            asset_url: Some("https://example.test/release.zip".into()),
            asset_sha256: None,
            asset_parts: vec![],
            checksums_url: None,
            total_bytes: None,
            source: Some("github".into()),
        };
        let client = MockHttp {
            responses: Map::from([
                ("https://example.test/release.zip".into(), Ok(zip_bytes)),
                (
                    "https://example.test/bad-sums.txt".into(),
                    Ok(b"not-a-valid-sha  LarpMoreBetter-v0.7.1.zip\n".to_vec()),
                ),
            ]),
        };
        let cancel = CancelToken::default();
        assert!(download_and_apply_update(root, &no_digest, &client, None, &cancel).is_err());
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );

        let mut corrupt_sums = no_digest.clone();
        corrupt_sums.checksums_url = Some("https://example.test/bad-sums.txt".into());
        let cancel = CancelToken::default();
        assert!(download_and_apply_update(root, &corrupt_sums, &client, None, &cancel).is_err());
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );
        Ok(())
    }

    #[test]
    fn zip_slip_traversal_and_absolute_paths_are_rejected() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        for evil in [
            "../escape.exe",
            "release/../../escape.exe",
            "release\\..\\..\\escape.exe",
            "/etc/passwd",
            "C:\\Windows\\System32\\evil.dll",
        ] {
            let zip_bytes = custom_archive(&[(evil, b"pwn")])?;
            let err = apply_staged_update(&root, &zip_bytes, None);
            assert!(err.is_err(), "expected Zip-Slip rejection for {evil}");
            assert!(!d.path().join("escape.exe").exists());
        }
        Ok(())
    }

    #[test]
    fn self_replace_renames_to_old_relaunches_and_rolls_back_on_mid_swap_failure() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        let launcher = root.join("larp-launcher.exe");
        fs::write(&launcher, b"old-launcher-exe")?;
        fs::write(root.join("bin/larp.exe"), b"old-engine")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let zip_bytes = custom_archive(&[
            ("release/larp-launcher.exe", b"new-launcher-exe"),
            ("release/bin/larp.exe", b"new-engine"),
            (
                "release/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
        ])?;
        let sha = format!("{:x}", Sha256::digest(&zip_bytes));

        // 1. Mid-swap failure right after larp-launcher.exe -> larp-launcher.exe.old MUST roll back cleanly!
        let mut cursor = std::io::Cursor::new(&zip_bytes);
        let fail_res = apply_staged_update_reader(
            root,
            &mut cursor,
            Some(&sha),
            Some(&launcher),
            None,
            |src, dst| {
                if dst == launcher && src.file_name().is_some_and(|n| n == "larp-launcher.exe") {
                    return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
                }
                fs::rename(src, dst)
            },
            |src, dst| fs::rename(src, dst),
        );
        assert!(fail_res.is_err());
        assert!(format!("{:#}", fail_res.unwrap_err()).contains("rolled back cleanly"));
        assert_eq!(fs::read(&launcher)?, b"old-launcher-exe");
        assert!(!root.join("larp-launcher.exe.old").exists());
        assert!(!root.join(PENDING).exists());
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"old-engine");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );

        // 2. Failure on final `bin/version.json` AFTER launcher swap restores launcher atomically without pre-delete.
        let mut cursor_v = std::io::Cursor::new(&zip_bytes);
        let fail_ver = apply_staged_update_reader(
            root,
            &mut cursor_v,
            Some(&sha),
            Some(&launcher),
            None,
            |src, dst| {
                if dst.ends_with("version.json") {
                    return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
                }
                fs::rename(src, dst)
            },
            |src, dst| fs::rename(src, dst),
        );
        assert!(fail_ver.is_err());
        assert_eq!(fs::read(&launcher)?, b"old-launcher-exe");
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"old-engine");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );

        // 3. Successful self-replace creates .old backup, installs new launcher + bin/, clears journal, requests restart.
        let mut cursor2 = std::io::Cursor::new(&zip_bytes);
        let report = apply_staged_update_reader(
            root,
            &mut cursor2,
            Some(&sha),
            Some(&launcher),
            None,
            |src, dst| fs::rename(src, dst),
            |src, dst| fs::rename(src, dst),
        )?;
        assert!(!root.join(PENDING).exists());
        assert_eq!(report.files_updated, 3);
        assert!(report.awaiting_exit);
        assert_eq!(report.relaunch_exe.as_deref(), Some(launcher.as_path()));
        assert_eq!(fs::read(&launcher)?, b"new-launcher-exe");
        assert_eq!(
            fs::read(root.join("larp-launcher.exe.old"))?,
            b"old-launcher-exe"
        );
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"new-engine");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.1"}"#
        );

        // 3. Startup cleanup silently removes leftover larp-launcher.exe.old.
        cleanup_old_binaries(root);
        assert!(!root.join("larp-launcher.exe.old").exists());
        assert_eq!(fs::read(&launcher)?, b"new-launcher-exe");
        Ok(())
    }

    #[test]
    fn later_readonly_target_preserves_entire_install() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let files = ["bin/larp.exe", "bin/version.json", "larp-launcher.exe"];
        fs::create_dir(root.join("bin"))?;
        for rel in files {
            fs::write(root.join(rel), b"old")?;
        }
        let last = root.join(files[2]);
        let original = last.metadata()?.permissions();
        let mut readonly = original.clone();
        readonly.set_readonly(true);
        fs::set_permissions(&last, readonly)?;
        let result = apply_staged_update(root, &update_archive(&files)?, None);
        fs::set_permissions(last, original)?;
        assert!(result.is_err());
        for rel in files {
            assert_eq!(fs::read(root.join(rel))?, b"old");
        }
        Ok(())
    }

    #[test]
    fn interrupted_batch_restores_replaced_files_and_removes_new_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let pending = root.join(PENDING);
        let paths: Vec<PathBuf> = [
            "bin/addon.dll",
            "bin/larp.exe",
            "bin/version.json",
            "larp-launcher.exe",
        ]
        .iter()
        .map(PathBuf::from)
        .collect();
        fs::create_dir(root.join("bin"))?;
        fs::create_dir_all(pending.join("files/bin"))?;
        fs::create_dir(pending.join("before"))?;
        for rel in &paths {
            fs::write(pending.join("files").join(rel), b"new")?;
            if rel != &paths[0] {
                fs::write(root.join(rel), b"original")?;
            }
        }
        atomic(&pending.join("plan.json"), &serde_json::to_vec(&paths)?)?;
        let fault = install_files(root, &pending, &paths, |src, dst| {
            if dst.ends_with("larp-launcher.exe") {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
            fs::rename(src, dst)
        });
        assert!(fault.is_err());
        assert_eq!(fs::read(root.join("bin/version.json"))?, b"new");
        assert!(finish_pending(root).is_err());
        assert!(!root.join(&paths[0]).exists());
        for rel in &paths[1..] {
            assert_eq!(fs::read(root.join(rel))?, b"original");
        }
        assert!(!pending.exists());
        assert!(fs::read_dir(root)?.flatten().any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".update-failed-")
        }));
        Ok(())
    }

    #[test]
    fn startup_check_yields_only_to_recomplauncher_one() {
        use std::ffi::OsStr;
        assert_eq!(EXTERNAL_UPDATER_VAR, "RECOMPLAUNCHER");
        assert!(!startup_check_allowed(Some(OsStr::new("1"))));
        for other in ["", "0", "true", "11", " 1"] {
            assert!(startup_check_allowed(Some(OsStr::new(other))), "{other:?}");
        }
        assert!(startup_check_allowed(None));
    }

    #[test]
    fn semver_update_check_and_fallback() -> Result<()> {
        let primary = "https://primary.test/latest";
        let fallback = "https://fallback.test/latest";
        let body = br#"{
            "tag_name": "v0.7.2",
            "body": "Bugfixes and faster prewarm",
            "assets": [
                {"name": "lmb-v0.7.2.zip", "browser_download_url": "https://fallback.test/lmb-v0.7.2.zip"}
            ]
        }"#;
        let client = MockHttp {
            responses: Map::from([
                (primary.into(), Err("timeout".into())),
                (fallback.into(), Ok(body.to_vec())),
            ]),
        };

        let status = check_for_updates("v0.7.0", primary, Some(fallback), &client)?;
        match status {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag, "v0.7.2");
                assert_eq!(info.version, "0.7.2");
                assert_eq!(info.asset_name.as_deref(), Some("lmb-v0.7.2.zip"));
            }
            other => panic!("expected UpdateAvailable, got {other:?}"),
        }

        let same = check_for_updates("v0.7.2", fallback, None, &client)?;
        assert_eq!(same, UpdateStatus::UpToDate("0.7.2".into()));

        let newer = check_for_updates("v0.7.3", fallback, None, &client)?;
        assert_eq!(newer, UpdateStatus::UpToDate("0.7.3".into()));
        Ok(())
    }

    #[test]
    fn staged_update_verifies_sha256_and_strictly_preserves_data_and_lmb_toml() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("data/1234ABCD/saves"))?;
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("lmb.toml"), "[meta]\nprofile = \"ps5-pro\"\n")?;
        fs::write(root.join("data/1234ABCD/saves/slot0.sav"), b"keep-save")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let mut zip_buf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("lmb-v0.7.2/bin/version.json", opts)?;
            zw.write_all(br#"{"version":"v0.7.2"}"#)?;
            zw.start_file("lmb-v0.7.2/lmb.toml", opts)?;
            zw.write_all(b"SHOULD NOT OVERWRITE")?;
            zw.start_file("lmb-v0.7.2/data/1234ABCD/saves/slot0.sav", opts)?;
            zw.write_all(b"SHOULD NOT OVERWRITE SAVE")?;
            zw.finish()?;
        }
        let zip_bytes = zip_buf.into_inner();
        let good_sha = format!("{:x}", Sha256::digest(&zip_bytes));

        // Bad SHA-256 must be rejected
        assert!(apply_staged_update(root, &zip_bytes, Some(&"0".repeat(64))).is_err());

        // A crash marker must not block a verified update.
        let marker = larp_settings_core::lock::lock_path(&root.join("lmb.toml"));
        fs::write(&marker, b"corrupt")?;
        let report = apply_staged_update(root, &zip_bytes, Some(&good_sha))?;
        assert!(!marker.exists());
        assert_eq!(report.files_updated, 1);
        assert_eq!(report.preserved_paths.len(), 2);
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.2"}"#
        );
        assert_eq!(
            fs::read_to_string(root.join("lmb.toml"))?,
            "[meta]\nprofile = \"ps5-pro\"\n"
        );
        assert_eq!(
            fs::read(root.join("data/1234ABCD/saves/slot0.sav"))?,
            b"keep-save"
        );
        Ok(())
    }

    #[test]
    fn updater_preserves_user_files_dlssnr_saves_mods_vise_and_reshade_paths() {
        for protected in [
            "lmb.toml",
            "saves/slot0.sav",
            "data/2053159A/saves/slot0.sav",
            "logs/play.log",
            "cache/pipeline.bin",
            "cache-v071/pipeline.bin",
            "mods/custom.dll",
            "bin/dlssnr/nvngx_dlss.dll",
            "bin/dlssnr/preset.bin",
            "bin/xinput1_4.dll",
            "bin/xinput1_4.dll.off",
            "bin/vise_core.dll",
            "bin/vise.ini",
            "bin/ViceHook.dll",
            "bin/plugins/vise-menu.asi",
            "bin/scripts/sprint.luau",
            "bin/mods/stream/car.ztd",
            "bin/dxgi.dll",
            "bin/d3d12.dll.disabled",
            "bin/ReShade.ini",
            "bin/reshade-presets/custom.ini",
            "bin/hdr-larp.addon64",
            "achievements.json",
            "achievements.txt",
            "achievements-catalog.tsv",
            "achievement-icons/1.png",
            "achievement-sound.wav",
            "data/2053159A/achievements.json",
            "data/2053159A/achievements.txt",
            "data/2053159A/achievements-catalog.tsv",
            "data/2053159A/achievement-icons/14.jpg",
            "data/2053159A/achievements-backup-20261217-120000.json",
            "data/achievement-sound.wav",
            "bin/achievements.json",
        ] {
            assert!(
                is_protected_user_path(Path::new(protected)),
                "must protect {protected}"
            );
        }
        for updatable in [
            "bin/larp.exe",
            "bin/larp-znver5.exe",
            "bin/version.json",
            "bin/SDL3.dll",
            "larp-launcher.exe",
        ] {
            assert!(
                !is_protected_user_path(Path::new(updatable)),
                "must allow updating {updatable}"
            );
        }
    }

    #[test]
    fn running_game_error_maps_to_a_close_game_message() {
        let running = crate::launch::GameRunning { since: Some(12345) };
        for error in [
            anyhow::Error::new(running),
            anyhow::Error::new(running).context("Cannot apply the update"),
        ] {
            assert_eq!(
                format!("{:#}", map_idle_error(error)),
                "Close the game before applying the update"
            );
        }
        let lookalike = anyhow::anyhow!("a different game already running elsewhere");
        assert_eq!(
            format!("{:#}", map_idle_error(lookalike)),
            "a different game already running elsewhere"
        );
    }

    #[test]
    fn run_cli_check_reports_structured_update_status_without_network() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::write(
            root.join("bin/version.json"),
            br#"{"version":"v0.7.0-experimental"}"#,
        )?;

        let payload = br#"[{
            "tag_name": "v0.7.0-experimental.2",
            "draft": false,
            "prerelease": true,
            "html_url": "https://github.com/larp-more-better/larp-more-better/releases/tag/v0.7.0-experimental.2",
            "body": "- Smoother frame pacing",
            "assets": [
                {"name": "LarpMoreBetter-v0.7.0-experimental.2.zip", "browser_download_url": "https://example.test/exp2.zip"},
                {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.test/sums.txt"}
            ]
        }]"#;
        let client = MockHttp {
            responses: Map::from([(DEFAULT_RELEASE_API.into(), Ok(payload.to_vec()))]),
        };

        let auto_out = run_cli_check(root, None, &client)?;
        assert_eq!(auto_out.status, "update_available");
        assert_eq!(auto_out.channel, "auto");
        assert_eq!(
            auto_out.latest_tag.as_deref(),
            Some("v0.7.0-experimental.2")
        );
        assert!(auto_out.has_checksums);

        let stable_out = run_cli_check(root, Some("stable"), &client)?;
        assert_eq!(stable_out.status, "up_to_date");
        assert_eq!(stable_out.channel, "stable");
        Ok(())
    }

    #[test]
    fn installed_moonshot_payload_is_not_offered_again_before_native_setup() -> Result<()> {
        use crate::native_setup::{CONVERTER, NATIVE_EXE, RELEASE_MANIFEST, TOOLS_DIR};

        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::create_dir(root.join("bin"))?;
        fs::write(root.join("bin/larp.exe"), b"hosted fixture")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"0.8.1"}"#)?;
        assert_eq!(installed_version(root), "0.8.1");

        fs::create_dir(root.join(TOOLS_DIR))?;
        fs::write(root.join(TOOLS_DIR).join(CONVERTER), b"tool fixture")?;
        fs::write(root.join(RELEASE_MANIFEST), br#"{"version":"0.8.3"}"#)?;
        assert!(!root.join(NATIVE_EXE).exists());
        assert_eq!(installed_version(root), "0.8.3");
        assert_eq!(
            crate::discover::read_version_manifest(root)?.version,
            "0.8.1"
        );

        let payload = br#"[{
            "tag_name": "v0.8.3",
            "draft": false,
            "prerelease": false,
            "assets": [
                {"name": "LarpMoreBetter-v0.8.3.zip", "browser_download_url": "https://example.test/moonshot.zip"}
            ]
        }]"#;
        let client = MockHttp {
            responses: Map::from([(DEFAULT_RELEASE_API.into(), Ok(payload.to_vec()))]),
        };
        let out = run_cli_check(root, Some("stable"), &client)?;
        assert_eq!(out.status, "up_to_date");
        assert_eq!(out.installed_version, "v0.8.3");
        Ok(())
    }

    #[test]
    fn incomplete_rollback_retains_backups_and_reports_incomplete_error() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        let launcher = root.join("larp-launcher.exe");
        fs::write(&launcher, b"old-launcher")?;
        fs::write(root.join("bin/larp.exe"), b"old-engine")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let zip_bytes = custom_archive(&[
            ("release/larp-launcher.exe", b"new-launcher"),
            ("release/bin/larp.exe", b"new-engine"),
            (
                "release/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
        ])?;
        let sha = format!("{:x}", Sha256::digest(&zip_bytes));

        // Fail on bin/version.json AND fail rollback restore of larp-launcher.exe:
        // must keep new launcher intact (never pre-deleted), retain `.update-failed-*` with
        // `before/` backups, and report INCOMPLETE rollback (never "rolled back cleanly").
        let mut cursor = std::io::Cursor::new(&zip_bytes);
        let err = apply_staged_update_reader(
            root,
            &mut cursor,
            Some(&sha),
            Some(&launcher),
            None,
            |src, dst| {
                if dst.ends_with("version.json") {
                    return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
                }
                fs::rename(src, dst)
            },
            |src, dst| {
                if dst == launcher {
                    return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
                }
                fs::rename(src, dst)
            },
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("INCOMPLETE"), "{msg}");
        assert!(!msg.contains("rolled back cleanly"), "{msg}");
        // Launcher file must STILL exist (not pre-deleted before restore attempt).
        assert_eq!(fs::read(&launcher)?, b"new-launcher");
        // Engine file rolled back cleanly, version.json stayed at v0.7.0.
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"old-engine");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );
        // Retained `.update-failed-*` directory still holds the intact original backups!
        let retained = fs::read_dir(root)?
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with(".update-failed-"))
            })
            .context("expected retained .update-failed-* backup dir")?;
        assert_eq!(
            fs::read(retained.join("before/larp-launcher.exe"))?,
            b"old-launcher"
        );
        assert_eq!(
            fs::read(retained.join("before/bin/larp.exe"))?,
            b"old-engine"
        );
        Ok(())
    }

    #[test]
    fn crash_between_launcher_renames_recovers_from_on_disk_journal() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let pending = root.join(PENDING);
        let paths: Vec<PathBuf> = ["bin/larp.exe", "larp-launcher.exe", "bin/version.json"]
            .iter()
            .map(PathBuf::from)
            .collect();
        fs::create_dir_all(root.join("bin"))?;
        fs::create_dir_all(pending.join("files/bin"))?;
        fs::create_dir_all(pending.join("before/bin"))?;

        // Simulate crash right after bin/larp.exe swapped and larp-launcher.exe -> .old,
        // BEFORE new larp-launcher.exe or bin/version.json moved in.
        fs::write(root.join("bin/larp.exe"), b"new-engine")?;
        fs::write(root.join("larp-launcher.exe.old"), b"old-launcher")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
        fs::write(pending.join("before/bin/larp.exe"), b"old-engine")?;
        fs::write(pending.join("before/larp-launcher.exe"), b"old-launcher")?;
        fs::write(
            pending.join("before/bin/version.json"),
            br#"{"version":"v0.7.0"}"#,
        )?;
        // staged bin/larp.exe already moved out; staged launcher & version.json still remain
        fs::write(pending.join("files/larp-launcher.exe"), b"new-launcher")?;
        fs::write(
            pending.join("files/bin/version.json"),
            br#"{"version":"v0.7.1"}"#.as_slice(),
        )?;
        atomic(&pending.join("plan.json"), &serde_json::to_vec(&paths)?)?;
        atomic(&pending.join("applying"), b"1")?;

        assert!(finish_pending(root).is_err());
        assert_eq!(fs::read(root.join("larp-launcher.exe"))?, b"old-launcher");
        assert!(!root.join("larp-launcher.exe.old").exists());
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"old-engine");
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );
        Ok(())
    }

    fn make_zip(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        use std::io::Write;
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            for (name, bytes) in entries {
                zw.start_file(*name, opts)?;
                zw.write_all(bytes)?;
            }
            zw.finish()?;
        }
        Ok(buf.into_inner())
    }

    #[test]
    fn installed_sm86_files_survive_an_update() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let kept = [
            "version.dll",
            "dlssg_sm86.ini",
            "dlssg_sm86/runtime/nvngx_dlssg.dll",
        ];
        for name in kept {
            let path = root.join("bin/sm86").join(name);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, b"user-sm86")?;
        }
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
        let zip_bytes = make_zip(&[
            (
                "LarpMoreBetter-v0.7.1/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/sm86/version.dll",
                b"WIPED".as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/SM86/dlssg_sm86.ini",
                b"WIPED".as_slice(),
            ),
        ])?;
        let report = apply_staged_update_reader(
            root,
            &mut std::io::Cursor::new(zip_bytes),
            None,
            None,
            None,
            replace_staged_file,
            replace_staged_file,
        )?;
        assert_eq!((report.files_updated, report.preserved_paths.len()), (1, 2));
        for name in kept {
            assert_eq!(
                fs::read(root.join("bin/sm86").join(name))?,
                b"user-sm86",
                "{name}"
            );
        }
        assert!(!is_protected_user_path(Path::new("bin/sm86.dll")));
        Ok(())
    }

    #[test]
    fn mfg_and_bin_mfg_are_protected_during_update() -> Result<()> {
        assert!(is_protected_user_path(Path::new("mfg/unlocker.dll")));
        assert!(is_protected_user_path(Path::new("MFG/config.ini")));
        assert!(is_protected_user_path(Path::new("bin/mfg/nvngx_dlssg.dll")));
        assert!(is_protected_user_path(Path::new("bin/MFG/sl.dlss_g.dll")));
        assert!(!is_protected_user_path(Path::new("bin/larp.exe")));

        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("mfg"))?;
        fs::create_dir_all(root.join("bin/mfg"))?;
        fs::write(root.join("mfg/unlocker.dll"), b"user-root-mfg")?;
        fs::write(root.join("bin/mfg/nvngx_dlssg.dll"), b"user-bin-mfg")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;

        let zip_bytes = make_zip(&[
            (
                "LarpMoreBetter-v0.7.1/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/mfg/unlocker.dll",
                b"WIPED".as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/mfg/nvngx_dlssg.dll",
                b"WIPED".as_slice(),
            ),
        ])?;
        let mut cursor = std::io::Cursor::new(zip_bytes);
        let report = apply_staged_update_reader(
            root,
            &mut cursor,
            None,
            None,
            None,
            replace_staged_file,
            replace_staged_file,
        )?;
        assert_eq!(report.files_updated, 1);
        assert_eq!(report.preserved_paths.len(), 2);
        assert_eq!(fs::read(root.join("mfg/unlocker.dll"))?, b"user-root-mfg");
        assert_eq!(
            fs::read(root.join("bin/mfg/nvngx_dlssg.dll"))?,
            b"user-bin-mfg"
        );
        Ok(())
    }

    #[test]
    fn update_creates_lmb_backup_and_user_rollback_restores_previous_version_and_lmb() -> Result<()>
    {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("larp-launcher.exe"), b"old-launcher-v070")?;
        fs::write(root.join("bin/larp.exe"), b"old-engine-v070")?;
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
        fs::write(
            root.join("lmb.toml"),
            br#"[meta]
profile = "ps5-pro"
"#,
        )?;

        let zip_bytes = make_zip(&[
            (
                "LarpMoreBetter-v0.7.1/larp-launcher.exe",
                b"new-launcher-v071".as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/larp.exe",
                b"new-engine-v071".as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/added_in_v071.bin",
                b"brand-new-file".as_slice(),
            ),
            (
                "LarpMoreBetter-v0.7.1/bin/version.json",
                br#"{"version":"v0.7.1"}"#.as_slice(),
            ),
        ])?;
        let mut cursor = std::io::Cursor::new(zip_bytes);
        let exe = root.join("larp-launcher.exe");
        let report = apply_staged_update_reader(
            root,
            &mut cursor,
            None,
            Some(&exe),
            None,
            replace_staged_file,
            replace_staged_file,
        )?;
        assert_eq!(report.files_updated, 4);
        assert!(report.awaiting_exit);
        assert_eq!(report.relaunch_exe.as_deref(), Some(exe.as_path()));
        let backup = report
            .lmb_backup_path
            .as_ref()
            .context("expected pre-update lmb backup")?;
        assert!(backup.is_file());
        assert_eq!(
            fs::read(backup)?,
            br#"[meta]
profile = "ps5-pro"
"#
        );

        let rb_info = available_rollback(root).context("expected rollback snapshot")?;
        assert_eq!(rb_info.from_version, "v0.7.0");
        assert_eq!(rb_info.to_version, "v0.7.1");
        assert!(rb_info.has_lmb_backup);

        // User edits lmb.toml after updating, then decides to roll back.
        fs::write(
            root.join("lmb.toml"),
            br#"[meta]
profile = "high-end"
"#,
        )?;

        let rb_report = rollback_previous_update_with(root, true, Some(&exe), replace_staged_file)?;
        assert!(rb_report.rolled_back);
        assert!(rb_report.awaiting_exit);
        assert_eq!(rb_report.relaunch_exe.as_deref(), Some(exe.as_path()));
        assert_eq!(
            fs::read(root.join("larp-launcher.exe"))?,
            b"old-launcher-v070"
        );
        assert_eq!(
            fs::read(root.join("larp-launcher.exe.old"))?,
            b"new-launcher-v071".as_slice()
        );
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"old-engine-v070");
        assert_eq!(
            fs::read(root.join("bin/version.json"))?,
            br#"{"version":"v0.7.0"}"#
        );
        assert!(!root.join("bin/added_in_v071.bin").exists());
        assert_eq!(
            fs::read(root.join("lmb.toml"))?,
            br#"[meta]
profile = "ps5-pro"
"#
        );
        assert!(available_rollback(root).is_none());
        Ok(())
    }
}
