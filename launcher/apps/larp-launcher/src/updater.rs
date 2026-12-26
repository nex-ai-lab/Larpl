//! Background release update checker (dynamic `winhttp.dll` FFI, zero new crates)
//! and atomic staged zip updater with mandatory `SHA256SUMS.txt` verification,
//! GTA HUB split-part reassembly, Windows `.old` self-replace + rollback, and
//! strict preservation of user files (`lmb.toml`, `saves/`, `data/`, `mods/`,
//! `mfg/`, `bin/mfg/`, `bin/dlssnr/`, `logs/`, and shader caches), pre-update
//! `lmb.toml` backup snapshots, and user-initiated rollback to the previous version.

use super::*;
use larp_settings::{legacy::parse_engine_version, semver::Version};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Seek, SeekFrom};
use std::sync::{Arc, Mutex};

/// Primary GitHub Releases API endpoint (all releases; drafts ignored).
pub const DEFAULT_RELEASE_API: &str =
    "https://api.github.com/repos/larp-more-better/larp-more-better/releases";
/// Automatic fallback GTA HUB Gitea Releases API endpoint.
pub const DEFAULT_FALLBACK_RELEASE_API: &str =
    "https://git.gtahub.st/api/v1/repos/larp-more-better/larp-more-better/releases";
/// Default web releases page used for Release Notes fallback.
pub const DEFAULT_RELEASES_PAGE: &str =
    "https://github.com/larp-more-better/larp-more-better/releases";

pub const EXTERNAL_UPDATER_VAR: &str = "RECOMPLAUNCHER";
const MAX_API_BYTES: usize = 4 << 20;
const MAX_SUMS_BYTES: usize = 2 << 20;
const MAX_DOWNLOAD_BYTES: usize = 2 << 30;
const MAX_ENTRY_BYTES: u64 = 512 << 20;
const MAX_TOTAL_EXTRACTED_BYTES: u64 = 3 << 30;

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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateApplyReport {
    pub files_updated: usize,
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

/// Resolve the currently installed version from `bin/version.json`, falling back
/// to the compiled launcher crate version (`env!("CARGO_PKG_VERSION")`).
pub fn installed_version(root: &Path) -> String {
    if let Ok(manifest) = crate::discover::read_version_manifest(root) {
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

    fn get_bytes_with_progress(
        &self,
        url: &str,
        max_bytes: usize,
        headers: &[(&str, &str)],
        on_progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<Vec<u8>> {
        let bytes = self.get_bytes_with_headers(url, max_bytes, headers)?;
        let len = bytes.len() as u64;
        on_progress(len, Some(len));
        Ok(bytes)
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
        self.get_bytes_with_progress(url, max_bytes, headers, &mut |_, _| {})
    }

    fn get_bytes_with_progress(
        &self,
        url: &str,
        max_bytes: usize,
        headers: &[(&str, &str)],
        on_progress: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<Vec<u8>> {
        #[cfg(windows)]
        {
            winhttp_get(url, max_bytes, headers, on_progress)
        }
        #[cfg(not(windows))]
        {
            let _ = (url, max_bytes, headers, on_progress);
            bail!("WinHTTP transport is only available on Windows")
        }
    }
}

#[cfg(windows)]
fn winhttp_get(
    url: &str,
    max_bytes: usize,
    headers: &[(&str, &str)],
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<Vec<u8>> {
    use std::ffi::c_void;
    use windows::{
        Win32::{
            Foundation::FreeLibrary,
            System::LibraryLoader::{GetProcAddress, LoadLibraryW},
        },
        core::{PCSTR, w},
    };

    type HInternet = *mut c_void;
    const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;
    const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
    const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
    const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
    const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

    #[repr(C)]
    struct UrlComponents {
        dw_struct_size: u32,
        lpsz_scheme: *mut u16,
        dw_scheme_length: u32,
        n_scheme: i32,
        lpsz_host_name: *mut u16,
        dw_host_name_length: u32,
        n_port: u16,
        lpsz_user_name: *mut u16,
        dw_user_name_length: u32,
        lpsz_password: *mut u16,
        dw_password_length: u32,
        lpsz_url_path: *mut u16,
        dw_url_path_length: u32,
        lpsz_extra_info: *mut u16,
        dw_extra_info_length: u32,
    }

    type FnOpen =
        unsafe extern "system" fn(*const u16, u32, *const u16, *const u16, u32) -> HInternet;
    type FnSetTimeouts = unsafe extern "system" fn(HInternet, i32, i32, i32, i32) -> i32;
    type FnConnect = unsafe extern "system" fn(HInternet, *const u16, u16, u32) -> HInternet;
    type FnOpenRequest = unsafe extern "system" fn(
        HInternet,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const *const u16,
        u32,
    ) -> HInternet;
    type FnSendRequest = unsafe extern "system" fn(
        HInternet,
        *const u16,
        u32,
        *const c_void,
        u32,
        u32,
        usize,
    ) -> i32;
    type FnReceiveResponse = unsafe extern "system" fn(HInternet, *mut c_void) -> i32;
    type FnQueryHeaders = unsafe extern "system" fn(
        HInternet,
        u32,
        *const u16,
        *mut c_void,
        *mut u32,
        *mut u32,
    ) -> i32;
    type FnQueryDataAvailable = unsafe extern "system" fn(HInternet, *mut u32) -> i32;
    type FnReadData = unsafe extern "system" fn(HInternet, *mut c_void, u32, *mut u32) -> i32;
    type FnCloseHandle = unsafe extern "system" fn(HInternet) -> i32;
    type FnCrackUrl = unsafe extern "system" fn(*const u16, u32, u32, *mut UrlComponents) -> i32;

    ensure!(
        url.starts_with("https://"),
        "Updater only permits HTTPS URLs"
    );

    unsafe {
        let hmod = LoadLibraryW(w!("winhttp.dll")).context("Failed to load winhttp.dll")?;
        struct LibGuard(windows::Win32::Foundation::HMODULE);
        impl Drop for LibGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
        let _lib = LibGuard(hmod);

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let f = GetProcAddress(hmod, PCSTR(concat!($name, "\0").as_ptr()))
                    .with_context(|| format!("Missing WinHTTP symbol {}", $name))?;
                std::mem::transmute::<_, $ty>(f)
            }};
        }

        let p_open: FnOpen = sym!("WinHttpOpen", FnOpen);
        let p_timeouts: FnSetTimeouts = sym!("WinHttpSetTimeouts", FnSetTimeouts);
        let p_connect: FnConnect = sym!("WinHttpConnect", FnConnect);
        let p_open_req: FnOpenRequest = sym!("WinHttpOpenRequest", FnOpenRequest);
        let p_send: FnSendRequest = sym!("WinHttpSendRequest", FnSendRequest);
        let p_recv: FnReceiveResponse = sym!("WinHttpReceiveResponse", FnReceiveResponse);
        let p_headers: FnQueryHeaders = sym!("WinHttpQueryHeaders", FnQueryHeaders);
        let p_avail: FnQueryDataAvailable = sym!("WinHttpQueryDataAvailable", FnQueryDataAvailable);
        let p_read: FnReadData = sym!("WinHttpReadData", FnReadData);
        let p_close: FnCloseHandle = sym!("WinHttpCloseHandle", FnCloseHandle);
        let p_crack: FnCrackUrl = sym!("WinHttpCrackUrl", FnCrackUrl);

        struct HandleGuard(HInternet, FnCloseHandle);
        impl Drop for HandleGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe {
                        (self.1)(self.0);
                    }
                }
            }
        }

        let url_w: Vec<u16> = url.encode_utf16().chain(Some(0)).collect();
        let mut host_buf = vec![0u16; 512];
        let mut path_buf = vec![0u16; 4096];
        let mut extra_buf = vec![0u16; 4096];
        let mut comp = UrlComponents {
            dw_struct_size: std::mem::size_of::<UrlComponents>() as u32,
            lpsz_scheme: std::ptr::null_mut(),
            dw_scheme_length: 0,
            n_scheme: 0,
            lpsz_host_name: host_buf.as_mut_ptr(),
            dw_host_name_length: host_buf.len() as u32,
            n_port: 0,
            lpsz_user_name: std::ptr::null_mut(),
            dw_user_name_length: 0,
            lpsz_password: std::ptr::null_mut(),
            dw_password_length: 0,
            lpsz_url_path: path_buf.as_mut_ptr(),
            dw_url_path_length: path_buf.len() as u32,
            lpsz_extra_info: extra_buf.as_mut_ptr(),
            dw_extra_info_length: extra_buf.len() as u32,
        };
        ensure!(
            p_crack(url_w.as_ptr(), 0, 0, &mut comp) != 0,
            "WinHttpCrackUrl failed"
        );
        host_buf.truncate(comp.dw_host_name_length as usize);
        let host_display = String::from_utf16_lossy(&host_buf);
        host_buf.push(0);
        let mut full_path = path_buf[..comp.dw_url_path_length as usize].to_vec();
        full_path.extend_from_slice(&extra_buf[..comp.dw_extra_info_length as usize]);
        if full_path.is_empty() {
            full_path.push(b'/' as u16);
        }
        full_path.push(0);

        let ua_str = format!("LMB-Launcher/{}\0", env!("CARGO_PKG_VERSION"));
        let ua: Vec<u16> = ua_str.encode_utf16().collect();
        let h_session = p_open(
            ua.as_ptr(),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        ensure!(!h_session.is_null(), "WinHttpOpen failed");
        let _g_session = HandleGuard(h_session, p_close);
        // Short timeouts (5s connect / 10s read) for metadata checks so startup never hangs;
        // longer read timeout for large binary downloads.
        let (resolve_ms, connect_ms, send_ms, recv_ms) = if max_bytes <= MAX_API_BYTES {
            (5_000, 5_000, 8_000, 10_000)
        } else {
            (5_000, 10_000, 15_000, 60_000)
        };
        let _ = p_timeouts(h_session, resolve_ms, connect_ms, send_ms, recv_ms);

        let port = if comp.n_port == 0 { 443 } else { comp.n_port };
        let h_conn = p_connect(h_session, host_buf.as_ptr(), port, 0);
        ensure!(
            !h_conn.is_null(),
            "WinHttpConnect failed for {host_display}"
        );
        let _g_conn = HandleGuard(h_conn, p_close);

        let verb: Vec<u16> = "GET\0".encode_utf16().collect();
        let h_req = p_open_req(
            h_conn,
            verb.as_ptr(),
            full_path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            WINHTTP_FLAG_SECURE,
        );
        ensure!(!h_req.is_null(), "WinHttpOpenRequest failed");
        let _g_req = HandleGuard(h_req, p_close);

        let header_block: Vec<u16> = if headers.is_empty() {
            Vec::new()
        } else {
            let mut joined = String::new();
            for (k, v) in headers {
                joined.push_str(k);
                joined.push_str(": ");
                joined.push_str(v);
                joined.push_str("\r\n");
            }
            joined.encode_utf16().chain(Some(0)).collect()
        };
        let (hdr_ptr, hdr_len) = if header_block.is_empty() {
            (std::ptr::null(), 0u32)
        } else {
            (header_block.as_ptr(), (header_block.len() - 1) as u32)
        };
        ensure!(
            p_send(h_req, hdr_ptr, hdr_len, std::ptr::null(), 0, 0, 0) != 0,
            "WinHttpSendRequest failed for {host_display}"
        );
        ensure!(
            p_recv(h_req, std::ptr::null_mut()) != 0,
            "WinHttpReceiveResponse failed for {host_display}"
        );

        let mut status: u32 = 0;
        let mut status_len = std::mem::size_of::<u32>() as u32;
        ensure!(
            p_headers(
                h_req,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                std::ptr::null(),
                (&mut status as *mut u32).cast(),
                &mut status_len,
                std::ptr::null_mut(),
            ) != 0,
            "WinHttpQueryHeaders failed"
        );
        ensure!(status == 200, "HTTP {status} from {host_display}");

        let mut content_length: Option<u64> = None;
        let mut cl_buf = [0u16; 32];
        let mut cl_bytes = (cl_buf.len() * std::mem::size_of::<u16>()) as u32;
        if p_headers(
            h_req,
            WINHTTP_QUERY_CONTENT_LENGTH,
            std::ptr::null(),
            cl_buf.as_mut_ptr().cast(),
            &mut cl_bytes,
            std::ptr::null_mut(),
        ) != 0
        {
            let units = (cl_bytes as usize) / std::mem::size_of::<u16>();
            if let Ok(parsed) = String::from_utf16_lossy(&cl_buf[..units])
                .trim()
                .parse::<u64>()
            {
                ensure!(
                    parsed as usize <= max_bytes,
                    "Download exceeded limit ({max_bytes} bytes)"
                );
                content_length = Some(parsed);
            }
        }

        let mut out = match content_length {
            Some(cl) if (cl as usize) <= (64 << 20) => Vec::with_capacity(cl as usize),
            _ => Vec::new(),
        };
        on_progress(0, content_length);
        loop {
            let mut avail: u32 = 0;
            ensure!(
                p_avail(h_req, &mut avail) != 0,
                "WinHttpQueryDataAvailable failed"
            );
            if avail == 0 {
                break;
            }
            let to_read = (avail as usize).min(65536);
            ensure!(
                out.len().saturating_add(to_read) <= max_bytes,
                "Download exceeded limit ({max_bytes} bytes)"
            );
            let mut chunk = vec![0u8; to_read];
            let mut got: u32 = 0;
            ensure!(
                p_read(h_req, chunk.as_mut_ptr().cast(), to_read as u32, &mut got) != 0,
                "WinHttpReadData failed"
            );
            if got == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..got as usize]);
            on_progress(out.len() as u64, content_length);
        }
        Ok(out)
    }
}

fn source_label(url: &str) -> String {
    let lower = url.to_ascii_lowercase();
    if lower.contains("api.github.com") || lower.contains("github.com") {
        "github".into()
    } else if lower.contains("git.gtahub.st") || lower.contains("gtahub.st") {
        "gtahub".into()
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
        Some(DEFAULT_FALLBACK_RELEASE_API),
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
    let msg = format!("{err:#}");
    if msg.contains("game already running") {
        anyhow::anyhow!("Close GTA VI before applying the update")
    } else {
        err
    }
}

/// Refuse to update while `larp.exe` / `larp-znver5.exe` / `larp-alderlake.exe` is running.
pub fn ensure_idle_for_update(root: &Path) -> Result<()> {
    crate::launch::ensure_idle(root).map_err(map_idle_error)
}

/// Download a release archive (single `.zip` or GTA HUB `.zip.001`/`.zip.002`/`.zip.003` split parts)
/// into a temporary file under `root`, and MANDATORILY verify its SHA-256 against
/// `SHA256SUMS.txt` (and/or inline release digest) BEFORE returning.
/// On any mismatch or corruption, the temp file is automatically deleted.
pub fn download_and_verify_release(
    root: &Path,
    info: &ReleaseInfo,
    client: &dyn HttpClient,
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
) -> Result<(tempfile::NamedTempFile, String)> {
    ensure_idle_for_update(root)?;
    ensure!(
        info.has_download(),
        "Release {} has no downloadable Windows archive",
        info.tag
    );

    set_progress(
        progress,
        UpdateStage::Checking,
        0,
        info.total_bytes,
        "Fetching SHA256SUMS.txt…",
    );
    let sums = match &info.checksums_url {
        Some(url) => {
            let bytes = client
                .get_bytes(url, MAX_SUMS_BYTES)
                .context("Failed to download SHA256SUMS.txt for update verification")?;
            let text = std::str::from_utf8(&bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
            Some(parse_sha256sums(text).context("Corrupt SHA256SUMS.txt")?)
        }
        None => None,
    };

    let mut temp = tempfile::Builder::new()
        .prefix(".update-download-")
        .suffix(".zip.tmp")
        .tempfile_in(root)?;

    if !info.asset_parts.is_empty() {
        let base_name = info
            .asset_name
            .as_deref()
            .context("Split release archive missing base filename")?;
        let expected_combined = sums
            .as_ref()
            .and_then(|m| lookup_sha256(m, base_name))
            .or_else(|| info.asset_sha256.clone());

        if let (Some(from_sums), Some(inline)) = (
            sums.as_ref().and_then(|m| lookup_sha256(m, base_name)),
            info.asset_sha256.as_deref(),
        ) {
            ensure!(
                from_sums.eq_ignore_ascii_case(inline),
                "Conflicting SHA-256 digests between SHA256SUMS.txt and release API for {base_name}"
            );
        }

        let mut per_part_expected: Vec<Option<String>> = Vec::with_capacity(info.asset_parts.len());
        for part in &info.asset_parts {
            let from_sums = sums.as_ref().and_then(|m| lookup_sha256(m, &part.name));
            if let (Some(a), Some(b)) = (from_sums.as_deref(), part.sha256.as_deref()) {
                ensure!(
                    a.eq_ignore_ascii_case(b),
                    "Conflicting SHA-256 digests for split part {}",
                    part.name
                );
            }
            per_part_expected.push(from_sums.or_else(|| part.sha256.clone()));
        }
        let all_parts_have_sha = per_part_expected.iter().all(|h| h.is_some());
        ensure!(
            expected_combined.is_some() || all_parts_have_sha,
            "Update verification aborted: SHA256SUMS.txt is missing digests for split release {base_name}"
        );

        let mut combined_hasher = Sha256::new();
        let mut cumulative_done: u64 = 0;
        let total_known = info.total_bytes;

        for (idx, part) in info.asset_parts.iter().enumerate() {
            let mut on_part_progress = |part_done: u64, _part_total: Option<u64>| {
                set_progress(
                    progress,
                    UpdateStage::Downloading,
                    cumulative_done.saturating_add(part_done),
                    total_known,
                    format!(
                        "Downloading part {}/{} ({})",
                        idx + 1,
                        info.asset_parts.len(),
                        part.name
                    ),
                );
            };
            let part_bytes = client
                .get_bytes_with_progress(&part.url, MAX_DOWNLOAD_BYTES, &[], &mut on_part_progress)
                .with_context(|| format!("Failed to download split part {}", part.name))?;

            set_progress(
                progress,
                UpdateStage::Verifying,
                cumulative_done.saturating_add(part_bytes.len() as u64),
                total_known,
                format!("Verifying {}…", part.name),
            );
            if let Some(expected_part) = &per_part_expected[idx] {
                let actual_part = format!("{:x}", Sha256::digest(&part_bytes));
                ensure!(
                    actual_part.eq_ignore_ascii_case(expected_part),
                    "Update SHA-256 verification failed for {}: expected {expected_part}, got {actual_part}",
                    part.name
                );
            }

            combined_hasher.update(&part_bytes);
            temp.write_all(&part_bytes)?;
            cumulative_done = cumulative_done.saturating_add(part_bytes.len() as u64);
        }

        let combined_sha = format!("{:x}", combined_hasher.finalize());
        if let Some(expected) = expected_combined {
            ensure!(
                combined_sha.eq_ignore_ascii_case(&expected),
                "Reassembled update SHA-256 mismatch for {base_name}: expected {expected}, got {combined_sha}"
            );
        }
        temp.as_file().sync_all()?;
        return Ok((temp, combined_sha));
    }

    // Single-file `.zip` download with mandatory SHA-256 check.
    let url = info
        .asset_url
        .as_deref()
        .context("Release missing archive download URL")?;
    let asset_name = info.asset_name.as_deref().unwrap_or("release.zip");
    let from_sums = sums.as_ref().and_then(|m| lookup_sha256(m, asset_name));
    if let (Some(a), Some(b)) = (from_sums.as_deref(), info.asset_sha256.as_deref()) {
        ensure!(
            a.eq_ignore_ascii_case(b),
            "Conflicting SHA-256 digests between SHA256SUMS.txt and release API for {asset_name}"
        );
    }
    let expected = from_sums
        .or_else(|| info.asset_sha256.clone())
        .with_context(|| {
            format!(
                "Update verification aborted: SHA256SUMS.txt is missing a SHA-256 digest for {asset_name}"
            )
        })?;

    let mut on_progress = |done: u64, total: Option<u64>| {
        set_progress(
            progress,
            UpdateStage::Downloading,
            done,
            total.or(info.total_bytes),
            format!("Downloading {asset_name}…"),
        );
    };
    let bytes = client
        .get_bytes_with_progress(url, MAX_DOWNLOAD_BYTES, &[], &mut on_progress)
        .with_context(|| format!("Failed to download {asset_name}"))?;

    set_progress(
        progress,
        UpdateStage::Verifying,
        bytes.len() as u64,
        Some(bytes.len() as u64),
        "Verifying SHA-256 checksum…",
    );
    let actual = format!("{:x}", Sha256::digest(&bytes));
    ensure!(
        actual.eq_ignore_ascii_case(&expected),
        "Update SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
    );

    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    Ok((temp, actual))
}

/// Download, verify `SHA256SUMS.txt`, extract safely, and atomically apply `info` to `root`.
pub fn download_and_apply_update(
    root: &Path,
    info: &ReleaseInfo,
    client: &dyn HttpClient,
    progress: Option<&Arc<Mutex<UpdateProgress>>>,
) -> Result<UpdateApplyReport> {
    let (mut temp_zip, verified_sha) = download_and_verify_release(root, info, client, progress)?;
    temp_zip.as_file_mut().seek(SeekFrom::Start(0))?;
    let running = current_running_exe_in(root);
    let report = apply_staged_update_reader(
        root,
        temp_zip.as_file_mut(),
        Some(&verified_sha),
        running.as_deref(),
        progress,
        replace_staged_file,
        replace_staged_file,
    )?;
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

fn is_protected_user_path(rel: &Path) -> bool {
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
        || lower_first == "settings-backup"
        || lower_first == "logs"
        || lower_first == "cache"
        || lower_first.starts_with("cache-")
        || lower_first == "mods"
        || lower_first == "mfg"
    {
        return true;
    }
    if lower_first == "bin"
        && let Some(second) = comps.next()
    {
        let child = second.as_os_str().to_string_lossy().to_ascii_lowercase();
        if child == "dlssnr"
            || child == "mfg"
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
    reader.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    reader.seek(SeekFrom::Start(0))?;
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
    rel.to_string_lossy()
        .replace('\\', "/")
        .eq_ignore_ascii_case("bin/version.json")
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
    let strip_prefix_dir =
        (all_have_top && top_dirs.len() == 1).then(|| top_dirs.into_iter().next().unwrap());

    let _lock = lock(root, ".launcher-start.lock")?;
    ensure_idle_for_update(root)?;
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
    paths.sort();

    // Determine whether one of the target files is the currently running launcher binary.
    let mut self_rel: Option<PathBuf> = None;
    for rel in &paths {
        let dst = inside(root, rel)?;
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
    let to_version = read_version_from_json(&files.join("bin/version.json")).unwrap_or_default();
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
        let dst = inside(root, rel)?;
        if dst.try_exists()? {
            let old = inside(&stage.path().join("before"), rel)?;
            fs::create_dir_all(old.parent().context("backup parent")?)?;
            fs::copy(&dst, &old)?;
            fs::OpenOptions::new().write(true).open(&old)?.sync_all()?;
            let staged = inside(&files, rel)?;
            fs::set_permissions(staged, dst.metadata()?.permissions())?;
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
    fs::rename(stage.path(), &pending)?;
    let _ = stage.keep();

    let pending_files = pending.join("files");
    let pending_before = pending.join("before");
    let mut applied_non_self: Vec<PathBuf> = Vec::new();
    let mut self_swap: Option<(PathBuf, PathBuf)> = None;

    let swap_result: Result<()> = (|| {
        for rel in &ordered_paths {
            let src = inside(&pending_files, rel)?;
            let dst = inside(root, rel)?;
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
            } else {
                install_fn(&src, &dst).with_context(|| format!("Replace {}", dst.display()))?;
                applied_non_self.push(rel.clone());
            }
        }
        Ok(())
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
                let dst = inside(root, rel)?;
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

    atomic(&pending.join("committed"), b"1")?;
    preserve_rollback_point(root, &pending)?;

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
    let _ = fs::remove_dir_all(pending.join("files"));
    let rollback_dir = inside(root, Path::new(ROLLBACK_DIR))?;
    if rollback_dir.try_exists()? {
        let stale = root.join(format!(".update-rollback-old-{}", nonce()));
        if fs::rename(&rollback_dir, &stale).is_ok() {
            let _ = fs::remove_dir_all(&stale);
        } else {
            let _ = fs::remove_dir_all(&rollback_dir);
        }
    }
    if fs::rename(pending, &rollback_dir).is_err() {
        let committed = root.join(format!(".update-complete-{}", nonce()));
        fs::rename(pending, &committed)?;
        let _ = fs::remove_dir_all(&committed);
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
    let info: RollbackInfo = serde_json::from_slice(&bytes).ok()?;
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
    ensure_idle_for_update(root)?;
    let info =
        available_rollback(root).context("No previous update backup available to roll back")?;
    let rb_dir = inside(root, Path::new(ROLLBACK_DIR))?;
    let before_dir = rb_dir.join("before");

    let mut self_rel: Option<PathBuf> = None;
    for rel in &info.paths {
        validate_target(rel)?;
        let dst = inside(root, rel)?;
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
        ..Default::default()
    };
    let mut self_relaunch: Option<PathBuf> = None;

    for rel in &ordered {
        let dst = inside(root, rel)?;
        let backup = inside(&before_dir, rel)?;
        if self_rel.as_ref() == Some(rel) {
            if backup.try_exists()? {
                let old_exe = old_backup_path(&dst);
                restore_fn(&dst, &old_exe).with_context(|| {
                    format!("Back up current launcher to {}", old_exe.display())
                })?;
                restore_from_backup(&backup, &dst, &restore_fn)?;
                self_relaunch = Some(dst);
            }
        } else if backup.try_exists()? {
            fs::create_dir_all(dst.parent().context("restore folder")?)?;
            restore_from_backup(&backup, &dst, &restore_fn)?;
        } else if dst.try_exists()? {
            fs::remove_file(&dst)
                .with_context(|| format!("Remove file added by update: {}", dst.display()))?;
        }
    }

    let lmb_bak = rb_dir.join("lmb.toml.bak");
    if restore_lmb && lmb_bak.is_file() {
        let lmb_dst = inside(root, Path::new("lmb.toml"))?;
        if lmb_dst.is_file() {
            if let Ok(saved_cur) = backup_lmb_snapshot(root, &lmb_dst, "pre-rollback") {
                report.lmb_backup_path = Some(saved_cur);
            }
        }
        let bytes = read(&lmb_bak, 16 << 20)?;
        atomic(&lmb_dst, &bytes)?;
    }

    let retired = root.join(format!(".update-rollback-done-{}", nonce()));
    if fs::rename(&rb_dir, &retired).is_ok() {
        let _ = fs::remove_dir_all(&retired);
    } else {
        let _ = fs::remove_dir_all(&rb_dir);
    }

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
        let dst = inside(root, rel)?;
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
        let dst = inside(root, rel)?;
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
        let dst = inside(root, rel)?;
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
    let paths: Vec<PathBuf> = serde_json::from_slice(&read(&pending.join("plan.json"), 4 << 20)?)?;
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
    ensure_idle_for_update(root)?;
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
    ensure_idle_for_update(root)?;
    #[cfg(windows)]
    start_update_helper(root)?;
    #[cfg(not(windows))]
    finish_pending(root)?;
    Ok(cfg!(windows))
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn default_endpoints_target_github_primary_and_gtahub_fallback() {
        assert_eq!(
            DEFAULT_RELEASE_API,
            "https://api.github.com/repos/larp-more-better/larp-more-better/releases"
        );
        assert_eq!(
            DEFAULT_FALLBACK_RELEASE_API,
            "https://git.gtahub.st/api/v1/repos/larp-more-better/larp-more-better/releases"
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
    fn github_rate_limit_falls_back_to_gtahub_split_zip_and_reassembles() -> Result<()> {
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
        let gtahub_json = format!(
            r###"[{{
                "tag_name": "v0.7.1",
                "draft": false,
                "prerelease": false,
                "html_url": "https://git.gtahub.st/larp-more-better/larp-more-better/releases/tag/v0.7.1",
                "body": "## Highlights\n- Fixed shader stalls\n- Auto updater",
                "assets": [
                    {{"name": "LarpMoreBetter-v0.7.1.zip.003", "size": {}, "browser_download_url": "https://git.gtahub.st/dl/p3"}},
                    {{"name": "LarpMoreBetter-v0.7.1.SHA256SUMS.txt", "browser_download_url": "https://git.gtahub.st/dl/sums"}},
                    {{"name": "LarpMoreBetter-v0.7.1.zip.001", "size": {}, "browser_download_url": "https://git.gtahub.st/dl/p1"}},
                    {{"name": "LarpMoreBetter-v0.7.1.zip.002", "size": {}, "browser_download_url": "https://git.gtahub.st/dl/p2"}}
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
                    DEFAULT_FALLBACK_RELEASE_API.into(),
                    Ok(gtahub_json.into_bytes()),
                ),
                (
                    "https://git.gtahub.st/dl/sums".into(),
                    Ok(sums_txt.into_bytes()),
                ),
                ("https://git.gtahub.st/dl/p1".into(), Ok(p1.clone())),
                ("https://git.gtahub.st/dl/p2".into(), Ok(p2.clone())),
                ("https://git.gtahub.st/dl/p3".into(), Ok(p3.clone())),
            ]),
        };

        let status = check_for_updates(
            "v0.7.0",
            DEFAULT_RELEASE_API,
            Some(DEFAULT_FALLBACK_RELEASE_API),
            &client,
        )?;
        let UpdateStatus::UpdateAvailable(info) = status else {
            panic!("expected UpdateAvailable, got {status:?}");
        };
        assert_eq!(info.source.as_deref(), Some("gtahub"));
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
                    "https://git.gtahub.st/dl/sums".into(),
                    Ok(format!(
                        "{sha_full}  LarpMoreBetter-v0.7.1.zip\n\
                         {sha_p1}  LarpMoreBetter-v0.7.1.zip.001\n\
                         {sha_p2}  LarpMoreBetter-v0.7.1.zip.002\n\
                         {sha_p3}  LarpMoreBetter-v0.7.1.zip.003\n"
                    )
                    .into_bytes()),
                ),
                ("https://git.gtahub.st/dl/p1".into(), Ok(p1)),
                ("https://git.gtahub.st/dl/p2".into(), Ok(tampered_p2)),
                ("https://git.gtahub.st/dl/p3".into(), Ok(p3)),
            ]),
        };
        let err = download_and_apply_update(root, &info, &bad_client, None).unwrap_err();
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
        let report = download_and_apply_update(root, &info, &client, Some(&prog))?;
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
        assert!(download_and_apply_update(root, &no_digest, &client, None).is_err());
        assert_eq!(
            fs::read_to_string(root.join("bin/version.json"))?,
            r#"{"version":"v0.7.0"}"#
        );

        let mut corrupt_sums = no_digest.clone();
        corrupt_sums.checksums_url = Some("https://example.test/bad-sums.txt".into());
        assert!(download_and_apply_update(root, &corrupt_sums, &client, None).is_err());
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
    fn running_game_error_maps_to_clear_close_gta_vi_message() {
        let mapped = map_idle_error(anyhow::anyhow!(
            "game already running at this installation since 12345"
        ));
        assert_eq!(
            format!("{mapped:#}"),
            "Close GTA VI before applying the update"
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
