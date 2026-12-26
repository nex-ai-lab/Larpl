//! Official VISE Launcher Contract (`v0.7.1` / `v0.8.0+`):
//! 3-tier fetch (GitHub REST API -> HTML `/releases/latest` fallback -> local ZIP),
//! archive + per-file `SHA256SUMS.txt` verification, atomic staged install,
//! 1-version rollback cache, `preserved_user_files`, foreign `xinput1_4.dll` backup,
//! `enable_luau_watch = true` patch, `vise-mnk.asi` auto-disable, and Master / Menu toggles.

use super::{
    ViseInstallResult, ViseReleaseInfo, bin_dir, bin_plugins, ensure_mods_dirs, move_no_replace,
    pe, remove_path_safe, safe_rel_path, sha256_file_hex, vise_rollback_dir,
};
use crate::{atomic, clean, inside, no_link, updater::HttpClient};
use anyhow::{Context, Result, ensure};
use larp_settings::lmb_config::LmbConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Cursor, Read},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub const DEFAULT_VISE_RELEASE_API: &str =
    "https://api.github.com/repos/letilav0/VISE/releases/latest";
pub const DEFAULT_VISE_RELEASES_HTML: &str = "https://github.com/letilav0/VISE/releases/latest";
pub const MAX_VISE_ZIP_BYTES: usize = 100 << 20;
pub const MAX_VISE_EXTRACTED_BYTES: u64 = 256 << 20;
pub const MAX_VISE_ENTRIES: usize = 500;

const DEFAULT_PRESERVED: &[&str] = &[
    "vise.ini",
    "plugins/vise-menu-settings.json",
    "plugins/vise-mnk.ini",
    "plugins/locales/",
];

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ViseBundleManifest {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub vise_version: String,
    #[serde(default)]
    pub preserved_user_files: Vec<String>,
}

impl ViseBundleManifest {
    pub fn effective_version(&self) -> String {
        let v = if !self.version.trim().is_empty() {
            self.version.trim()
        } else {
            self.vise_version.trim()
        };
        v.trim_start_matches('v').to_string()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ViseInstallState {
    pub version: String,
    pub installed_utc: i64,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RollbackMeta {
    version: String,
    files: Vec<String>,
}

pub fn parse_sha256sums(text: &str) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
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
            hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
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
    Ok(out)
}

pub fn parse_vise_release_json(bytes: &[u8]) -> Result<ViseReleaseInfo> {
    let v: serde_json::Value =
        serde_json::from_slice(bytes).context("Invalid VISE release JSON")?;
    let tag = v
        .get("tag_name")
        .and_then(|s| s.as_str())
        .context("Missing tag_name in VISE release JSON")?
        .trim()
        .to_string();
    ensure!(!tag.is_empty(), "Empty VISE tag_name");
    let version = tag.trim_start_matches('v').to_string();
    let html_url = v
        .get("html_url")
        .and_then(|s| s.as_str())
        .unwrap_or("https://github.com/letilav0/VISE/releases")
        .to_string();

    let assets = v
        .get("assets")
        .and_then(|a| a.as_array())
        .context("VISE release JSON missing assets array")?;

    let mut chosen: Option<(String, String, Option<String>)> = None;
    let mut fallback_zip: Option<(String, String, Option<String>)> = None;
    let mut checksums_url: Option<String> = None;

    for asset in assets {
        let name = asset.get("name").and_then(|s| s.as_str()).unwrap_or("");
        let url = asset
            .get("browser_download_url")
            .and_then(|s| s.as_str())
            .unwrap_or("");
        if name.is_empty() || url.is_empty() {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if lower == "sha256sums.txt" {
            checksums_url = Some(url.to_string());
            continue;
        }
        if !lower.ends_with(".zip") {
            continue;
        }
        let sha = asset
            .get("digest")
            .or_else(|| asset.get("sha256"))
            .and_then(|s| s.as_str())
            .map(|s| {
                s.strip_prefix("sha256:")
                    .unwrap_or(s)
                    .trim()
                    .to_ascii_lowercase()
            })
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));

        if lower.contains("runner-bundle") && lower.contains("windows") {
            chosen = Some((name.to_string(), url.to_string(), sha));
        } else if fallback_zip.is_none()
            && (lower.contains("vise") || lower.contains("windows-x64"))
        {
            fallback_zip = Some((name.to_string(), url.to_string(), sha));
        }
    }

    let (asset_name, asset_url, asset_sha256) = chosen
        .or(fallback_zip)
        .context("No Windows x64 VISE Runner Bundle .zip found in release")?;

    Ok(ViseReleaseInfo {
        tag,
        version,
        asset_name,
        asset_url,
        asset_sha256,
        checksums_url,
        html_url,
    })
}

/// Tier 2 fallback: parse latest release tag from GitHub HTML `/releases/latest` page
/// (avoids the 60 req/hr unauthenticated REST API rate limit).
pub fn parse_vise_release_html(html: &str) -> Result<ViseReleaseInfo> {
    static TAG_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(
            r#"/letilav0/VISE/releases/tag/(v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)"#,
        )
        .unwrap()
    });
    let cap = TAG_RE
        .captures(html)
        .context("Could not find latest VISE release tag in GitHub release page")?;
    let tag = cap[1].to_string();
    let version = tag.trim_start_matches('v').to_string();
    let asset_name = format!("VISE-Runner-Bundle-{version}-windows-x64.zip");
    let asset_url =
        format!("https://github.com/letilav0/VISE/releases/download/{tag}/{asset_name}");
    let checksums_url = Some(format!(
        "https://github.com/letilav0/VISE/releases/download/{tag}/SHA256SUMS.txt"
    ));
    let html_url = format!("https://github.com/letilav0/VISE/releases/tag/{tag}");
    Ok(ViseReleaseInfo {
        tag,
        version,
        asset_name,
        asset_url,
        asset_sha256: None,
        checksums_url,
        html_url,
    })
}

/// Check the latest official VISE release (Tier 1 GitHub API -> Tier 2 HTML redirect fallback).
pub fn check_latest_vise(custom_url: &str, client: &dyn HttpClient) -> Result<ViseReleaseInfo> {
    let custom = custom_url.trim();
    let api_url = if custom.is_empty() {
        DEFAULT_VISE_RELEASE_API
    } else {
        custom
    };
    let headers = [("Accept", "application/vnd.github+json")];
    match client.get_bytes_with_headers(api_url, 2 << 20, &headers) {
        Ok(bytes) => parse_vise_release_json(&bytes),
        Err(api_err) => {
            if !custom.is_empty() {
                return Err(api_err).context("Custom VISE release URL check failed");
            }
            let html_bytes = client
                .get_bytes_with_headers(
                    DEFAULT_VISE_RELEASES_HTML,
                    4 << 20,
                    &[("Accept", "text/html")],
                )
                .with_context(|| {
                    format!(
                        "VISE GitHub API ({api_err:#}) and HTML release fallback both failed; use Import ZIP… for offline install"
                    )
                })?;
            let html = String::from_utf8_lossy(&html_bytes);
            parse_vise_release_html(&html)
        }
    }
}

/// Download and atomically install/upgrade VISE from the official release endpoint.
pub fn install_vise_online(
    root: &Path,
    cfg: &LmbConfig,
    client: &dyn HttpClient,
    progress: Option<&AtomicUsize>,
) -> Result<ViseInstallResult> {
    if let Some(p) = progress {
        p.store(10, Ordering::Relaxed);
    }
    let info = check_latest_vise(&cfg.mods.vise_release_url, client)?;
    let mut expected_sha = info.asset_sha256.clone();

    if expected_sha.is_none()
        && let Some(sums_url) = &info.checksums_url
        && let Ok(sums_bytes) = client.get_bytes(sums_url, 512 << 10)
        && let Ok(text) = std::str::from_utf8(&sums_bytes)
        && let Ok(map) = parse_sha256sums(text)
    {
        expected_sha = map
            .iter()
            .find(|(k, _)| {
                k.eq_ignore_ascii_case(&info.asset_name)
                    || Path::new(k)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(&info.asset_name))
            })
            .map(|(_, h)| h.clone());
    }

    if let Some(p) = progress {
        p.store(35, Ordering::Relaxed);
    }
    let zip_bytes = client
        .get_bytes(&info.asset_url, MAX_VISE_ZIP_BYTES)
        .with_context(|| format!("Failed to download {}", info.asset_name))?;
    if let Some(p) = progress {
        p.store(75, Ordering::Relaxed);
    }

    let res = install_vise_from_zip_bytes(root, &zip_bytes, expected_sha.as_deref(), cfg)?;
    if let Some(p) = progress {
        p.store(100, Ordering::Relaxed);
    }
    Ok(res)
}

/// Tier 3 offline/local installer: install VISE directly from a local `.zip` bundle.
pub fn install_vise_from_zip(
    root: &Path,
    zip_path: &Path,
    cfg: &LmbConfig,
) -> Result<ViseInstallResult> {
    clean(zip_path)?;
    let md = fs::metadata(zip_path)?;
    ensure!(md.is_file(), "VISE archive must be a regular .zip file");
    ensure!(
        md.len() <= MAX_VISE_ZIP_BYTES as u64,
        "VISE archive exceeds maximum allowed size (100 MiB)"
    );
    let bytes = fs::read(zip_path)?;
    install_vise_from_zip_bytes(root, &bytes, None, cfg)
}

/// Quick check whether a `.zip` file is a VISE Runner Bundle (`vise-bundle.json` + `vise_core.dll`).
pub fn is_vise_bundle_zip(zip_path: &Path) -> bool {
    let Ok(f) = fs::File::open(zip_path) else {
        return false;
    };
    let Ok(mut archive) = zip::ZipArchive::new(f) else {
        return false;
    };
    if archive.len() > MAX_VISE_ENTRIES {
        return false;
    }
    let mut has_manifest = false;
    let mut has_core = false;
    for i in 0..archive.len() {
        let Ok(entry) = archive.by_index(i) else {
            return false;
        };
        if !entry.is_file() {
            continue;
        }
        let Some(rel) = entry.enclosed_name() else {
            return false;
        };
        let depth = rel.components().count();
        if depth <= 3
            && let Some(name) = rel.file_name().and_then(|n| n.to_str())
        {
            if name.eq_ignore_ascii_case("vise-bundle.json") {
                has_manifest = true;
            } else if name.eq_ignore_ascii_case("vise_core.dll") {
                has_core = true;
            }
        }
    }
    has_manifest && has_core
}

fn detect_wrapper_strip(archive: &mut zip::ZipArchive<Cursor<&[u8]>>) -> Result<Vec<String>> {
    let mut top_dirs = BTreeSet::new();
    let mut all_under_top = !archive.is_empty();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        let rel = entry
            .enclosed_name()
            .context("Unsafe path (Zip-Slip) in VISE archive")?;
        let mut comps = rel.components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(first)), Some(_)) => {
                top_dirs.insert(first.to_string_lossy().into_owned());
            }
            (Some(Component::Normal(first)), None) if entry.is_dir() => {
                top_dirs.insert(first.to_string_lossy().into_owned());
            }
            _ => {
                all_under_top = false;
            }
        }
    }
    let mut strip = Vec::new();
    if all_under_top && top_dirs.len() == 1 {
        let top = top_dirs.into_iter().next().unwrap();
        // Do not strip real VISE subdirs like plugins/ or scripts/
        if !matches!(
            top.to_ascii_lowercase().as_str(),
            "plugins" | "scripts" | "mods" | "profiles"
        ) {
            strip.push(top);
        }
    }
    Ok(strip)
}

fn is_zip_symlink(entry: &zip::read::ZipFile<'_, Cursor<&[u8]>>) -> bool {
    entry
        .unix_mode()
        .is_some_and(|m| (m & 0o170000) == 0o120000)
}

fn is_preserved_rel(rel_slash: &str, preserved: &[String]) -> bool {
    let lower = rel_slash.to_ascii_lowercase();
    for rule in preserved {
        let r = rule.trim().replace('\\', "/").to_ascii_lowercase();
        let r = r.trim_start_matches("./");
        if r.is_empty() {
            continue;
        }
        if let Some(dir) = r.strip_suffix('/') {
            if lower == dir || lower.starts_with(&format!("{dir}/")) {
                return true;
            }
        } else if lower == r {
            return true;
        }
    }
    false
}

/// Snapshot existing VISE files into `<root>/mods/.versions/vise/previous/` before an upgrade.
fn snapshot_previous_vise(root: &Path) -> Result<Option<String>> {
    let bin = inside(root, Path::new("bin"))?;
    let state_path = bin.join("vise-install-state.json");
    let bundle_path = bin.join("vise-bundle.json");
    if !state_path.is_file() && !bundle_path.is_file() {
        return Ok(None);
    }

    let (prev_version, tracked_files): (String, Vec<String>) = if state_path.is_file() {
        let state: ViseInstallState = serde_json::from_slice(&fs::read(&state_path)?)
            .context("Could not parse existing vise-install-state.json")?;
        (state.version, state.files.keys().cloned().collect())
    } else {
        let manifest: ViseBundleManifest =
            serde_json::from_slice(&fs::read(&bundle_path)?).unwrap_or_default();
        let mut files = Vec::new();
        for rel in [
            "xinput1_4.dll",
            "xinput1_4.dll.off",
            "vise_core.dll",
            "ViceHook.dll",
            "vise-bundle.json",
            "SHA256SUMS.txt",
            "plugins/vise-luau.asi",
            "plugins/vise-menu.asi",
            "plugins/vise_menu.asi",
            "plugins/vise-mnk.asi",
            "plugins/vise-vfs.asi",
            "plugins/.disabled/vise-mnk.asi",
            "plugins/.disabled/vise-menu.asi",
        ] {
            if bin.join(rel).is_file() {
                files.push(rel.to_string());
            }
        }
        (manifest.effective_version(), files)
    };

    if prev_version.is_empty() || tracked_files.is_empty() {
        return Ok(None);
    }

    ensure_mods_dirs(root)?;
    let versions_parent = inside(root, Path::new("mods/.versions/vise"))?;
    fs::create_dir_all(&versions_parent)?;
    no_link(&versions_parent)?;

    let tmp = tempfile::Builder::new()
        .prefix(".previous-tmp-")
        .tempdir_in(&versions_parent)?;
    let mut saved_files = Vec::new();

    for rel in &tracked_files {
        let Ok(clean_rel) = safe_rel_path(Path::new(rel)) else {
            continue;
        };
        let src = bin.join(&clean_rel);
        if !src.is_file() || no_link(&src).is_err() {
            continue;
        }
        let dst = tmp.path().join(&clean_rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&src, &dst)?;
        saved_files.push(rel.replace('\\', "/"));
    }

    if saved_files.is_empty() {
        return Ok(None);
    }

    let meta = RollbackMeta {
        version: prev_version.clone(),
        files: saved_files,
    };
    atomic(
        &tmp.path().join("rollback-meta.json"),
        &serde_json::to_vec_pretty(&meta)?,
    )?;

    let target = vise_rollback_dir(root);
    if target.try_exists()? {
        remove_path_safe(&target)?;
    }
    let tmp_path = tmp.keep();
    fs::rename(&tmp_path, &target)?;
    Ok(Some(prev_version))
}

pub fn rollback_available(root: &Path) -> Option<String> {
    let meta_path = vise_rollback_dir(root).join("rollback-meta.json");
    if !meta_path.is_file() || clean(&meta_path).is_err() {
        return None;
    }
    let bytes = fs::read(&meta_path).ok()?;
    let meta: RollbackMeta = serde_json::from_slice(&bytes).ok()?;
    (!meta.version.is_empty() && !meta.files.is_empty()).then_some(meta.version)
}

/// Restore the cached previous VISE version from `<root>/mods/.versions/vise/previous/`.
pub fn rollback_vise(root: &Path, cfg: &LmbConfig) -> Result<String> {
    let prev_dir = vise_rollback_dir(root);
    clean(&prev_dir)?;
    let meta_path = prev_dir.join("rollback-meta.json");
    ensure!(
        meta_path.is_file(),
        "No previous VISE version cached for rollback"
    );
    let meta: RollbackMeta = serde_json::from_slice(&fs::read(&meta_path)?)?;
    ensure!(!meta.files.is_empty(), "Cached VISE rollback is empty");

    let bin = inside(root, Path::new("bin"))?;
    fs::create_dir_all(&bin)?;
    no_link(&bin)?;

    let preserved: Vec<String> = DEFAULT_PRESERVED.iter().map(|s| (*s).to_string()).collect();
    let mut restored_hashes = BTreeMap::new();

    for rel in &meta.files {
        let rel_path = safe_rel_path(Path::new(rel))?;
        let rel_slash = rel_path.to_string_lossy().replace('\\', "/");
        let src = prev_dir.join(&rel_path);
        if !src.is_file() {
            continue;
        }
        let dst = inside(&bin, &rel_path)?;
        if is_preserved_rel(&rel_slash, &preserved) && dst.try_exists()? {
            continue;
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
            no_link(parent)?;
        }
        let data = fs::read(&src)?;
        let hash = format!("{:x}", Sha256::digest(&data));
        atomic(&dst, &data)?;
        restored_hashes.insert(rel_slash, hash);
    }

    let state = ViseInstallState {
        version: meta.version.clone(),
        installed_utc: time::OffsetDateTime::now_utc().unix_timestamp(),
        files: restored_hashes,
    };
    atomic(
        &bin.join("vise-install-state.json"),
        &serde_json::to_vec_pretty(&state)?,
    )?;

    let _ = ensure_luau_watch_enabled(&bin.join("vise.ini"));
    let _ = sync_vise_mnk(root, cfg);
    remove_path_safe(&prev_dir)?;
    Ok(meta.version)
}

/// Core atomic staged installer for VISE Runner Bundle `.zip` bytes.
pub fn install_vise_from_zip_bytes(
    root: &Path,
    zip_bytes: &[u8],
    expected_archive_sha256: Option<&str>,
    cfg: &LmbConfig,
) -> Result<ViseInstallResult> {
    ensure!(
        zip_bytes.len() <= MAX_VISE_ZIP_BYTES,
        "VISE archive exceeds maximum allowed size (100 MiB)"
    );
    if let Some(expected) = expected_archive_sha256 {
        let actual = format!("{:x}", Sha256::digest(zip_bytes));
        ensure!(
            actual.eq_ignore_ascii_case(expected.trim()),
            "VISE archive SHA-256 mismatch (expected {expected}, got {actual})"
        );
    }

    let mut archive = zip::ZipArchive::new(Cursor::new(zip_bytes))
        .context("Could not open VISE bundle as a .zip archive")?;
    ensure!(
        archive.len() <= MAX_VISE_ENTRIES,
        "VISE archive contains too many entries ({} > {})",
        archive.len(),
        MAX_VISE_ENTRIES
    );

    let strip_dirs = detect_wrapper_strip(&mut archive)?;

    // Stage into `<root>/.staging-vise-<rand>/` before touching `<root>/bin/`
    let stage = tempfile::Builder::new()
        .prefix(".staging-vise-")
        .tempdir_in(root)?;
    let stage_root = stage.path();

    let mut extracted_total = 0u64;
    let mut staged_files: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut seen_lower = BTreeSet::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        ensure!(
            !is_zip_symlink(&entry),
            "Refusing symlink inside VISE archive"
        );
        if !entry.is_file() {
            continue;
        }
        let raw = entry
            .enclosed_name()
            .context("Unsafe path (Zip-Slip) in VISE archive")?;
        let mut rel = raw.as_path();
        for prefix in &strip_dirs {
            if let Ok(next) = rel.strip_prefix(prefix) {
                rel = next;
            }
        }
        // Also strip optional `bin/` prefix if the zip wraps files under `bin/`
        if let Ok(next) = rel.strip_prefix("bin") {
            rel = next;
        }
        if rel.as_os_str().is_empty() {
            continue;
        }
        let clean_rel = safe_rel_path(rel)?;
        let rel_slash = clean_rel.to_string_lossy().replace('\\', "/");
        ensure!(
            seen_lower.insert(rel_slash.to_ascii_lowercase()),
            "Duplicate path '{rel_slash}' in VISE archive"
        );

        let size = entry.size();
        extracted_total = extracted_total.saturating_add(size);
        ensure!(
            extracted_total <= MAX_VISE_EXTRACTED_BYTES,
            "VISE archive extracted size exceeds limit (256 MiB)"
        );

        let dst = stage_root.join(&clean_rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = fs::File::create_new(&dst)?;
        let copied = std::io::copy(&mut (&mut entry).take(size + 1), &mut out)?;
        ensure!(
            copied == size,
            "Truncated or overlong entry '{rel_slash}' in VISE archive"
        );
        out.sync_all()?;
        staged_files.insert(rel_slash, dst);
    }

    // Validate required VISE bundle files in staging
    let manifest_path = staged_files
        .get("vise-bundle.json")
        .context("Archive is not a VISE Runner Bundle (missing vise-bundle.json)")?;
    ensure!(
        staged_files.contains_key("vise_core.dll"),
        "Archive is missing vise_core.dll"
    );
    let staged_xinput = staged_files
        .get("xinput1_4.dll")
        .context("Archive is missing xinput1_4.dll")?;

    // Verify staged xinput1_4.dll is a valid x64 DLL
    pe::validate_x64_dll(staged_xinput)
        .context("Staged xinput1_4.dll failed 64-bit PE verification")?;

    // Verify EVERY entry in bundle SHA256SUMS.txt BEFORE touching `<root>/bin/`!
    if let Some(sums_path) = staged_files.get("SHA256SUMS.txt") {
        let sums_text = fs::read_to_string(sums_path)?;
        let expected_map = parse_sha256sums(&sums_text)?;
        for (rel, expected_hash) in &expected_map {
            let clean_rel = safe_rel_path(Path::new(rel))?;
            let rel_slash = clean_rel.to_string_lossy().replace('\\', "/");
            let staged_path = staged_files.get(&rel_slash).with_context(|| {
                format!("VISE bundle SHA256SUMS.txt lists missing file '{rel_slash}'")
            })?;
            let actual_hash = sha256_file_hex(staged_path)?;
            ensure!(
                actual_hash.eq_ignore_ascii_case(expected_hash),
                "VISE bundle integrity failure on '{rel_slash}': SHA-256 mismatch"
            );
        }
    }

    let manifest: ViseBundleManifest = serde_json::from_slice(&fs::read(manifest_path)?)
        .context("Could not parse vise-bundle.json")?;
    let version = {
        let v = manifest.effective_version();
        if v.is_empty() {
            "unknown".to_string()
        } else {
            v
        }
    };

    let mut preserved: Vec<String> = DEFAULT_PRESERVED.iter().map(|s| (*s).to_string()).collect();
    for p in &manifest.preserved_user_files {
        if !preserved.iter().any(|e| e.eq_ignore_ascii_case(p)) {
            preserved.push(p.clone());
        }
    }

    // All staging checks passed! Now prepare `<root>/bin/` safely.
    let bin = inside(root, Path::new("bin"))?;
    fs::create_dir_all(&bin)?;
    no_link(&bin)?;

    // Snapshot previous VISE version for 1-click rollback before overwriting.
    let rollback_saved_version = snapshot_previous_vise(root)?;

    // Back up any foreign (non-VISE) bin/xinput1_4.dll instead of clobbering it.
    let mut backed_up_foreign_xinput = None;
    let existing_xinput = bin.join("xinput1_4.dll");
    let had_vise_manifest =
        bin.join("vise-bundle.json").is_file() || bin.join("vise-install-state.json").is_file();
    if existing_xinput.is_file()
        && !pe::is_vise_xinput_proxy(&existing_xinput)
        && !had_vise_manifest
    {
        let mut backup = bin.join("xinput1_4.dll.pre-vise.bak");
        if backup.try_exists()? {
            backup = bin.join(format!("xinput1_4.dll.pre-vise-{}.bak", crate::nonce()));
        }
        move_no_replace(&existing_xinput, &backup)?;
        backed_up_foreign_xinput = Some(backup);
    }

    // If VISE was paused (`xinput1_4.dll.off`), remove the old paused proxy so there is no dual copy.
    let paused_xinput = bin.join("xinput1_4.dll.off");
    if paused_xinput.is_file() {
        let _ = remove_path_safe(&paused_xinput);
    }

    // Promote staged files atomically while respecting `preserved_user_files`.
    let mut installed_hashes = BTreeMap::new();
    let mut files_installed = 0usize;

    for (rel_slash, staged_path) in &staged_files {
        let rel_path = Path::new(rel_slash);
        let dst = inside(&bin, rel_path)?;
        if is_preserved_rel(rel_slash, &preserved) && dst.try_exists()? {
            continue;
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
            no_link(parent)?;
        }
        let data = fs::read(staged_path)?;
        let hash = format!("{:x}", Sha256::digest(&data));
        atomic(&dst, &data)?;
        installed_hashes.insert(rel_slash.clone(), hash);
        files_installed += 1;
    }

    // Ensure `enable_luau_watch = true` in `bin/vise.ini`
    ensure_luau_watch_enabled(&bin.join("vise.ini"))?;

    // Auto-disable `vise-mnk.asi` when LMB native KB&M is enabled
    let disabled_mnk = sync_vise_mnk(root, cfg)?;

    // Record install state for future upgrades / rollbacks
    let state = ViseInstallState {
        version: version.clone(),
        installed_utc: time::OffsetDateTime::now_utc().unix_timestamp(),
        files: installed_hashes,
    };
    atomic(
        &bin.join("vise-install-state.json"),
        &serde_json::to_vec_pretty(&state)?,
    )?;

    Ok(ViseInstallResult {
        version,
        backed_up_foreign_xinput,
        disabled_mnk,
        rollback_saved_version,
        files_installed,
    })
}

/// Ensure `enable_luau_watch = true` in `<root>/bin/vise.ini`, preserving all other settings.
pub fn ensure_luau_watch_enabled(ini_path: &Path) -> Result<()> {
    clean(ini_path)?;
    if let Some(parent) = ini_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if !ini_path.try_exists()? {
        atomic(ini_path, b"enable_luau_watch = true\n")?;
        return Ok(());
    }
    let raw = fs::read_to_string(ini_path)?;
    let mut found = false;
    let mut changed = false;
    let mut lines = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('#')
            && !trimmed.starts_with(';')
            && let Some((k, v)) = trimmed.split_once('=')
            && k.trim().eq_ignore_ascii_case("enable_luau_watch")
        {
            found = true;
            if !v.trim().eq_ignore_ascii_case("true") && v.trim() != "1" {
                lines.push("enable_luau_watch = true".to_string());
                changed = true;
                continue;
            }
        }
        lines.push(line.to_string());
    }
    if !found {
        lines.push("enable_luau_watch = true".to_string());
        changed = true;
    }
    if changed {
        let mut out = lines.join("\n");
        out.push('\n');
        atomic(ini_path, out.as_bytes())?;
    }
    Ok(())
}

/// Keep `bin/plugins/vise-mnk.asi` disabled while LMB native KB&M + `vise_auto_disable_mnk` are ON.
pub fn sync_vise_mnk(root: &Path, cfg: &LmbConfig) -> Result<bool> {
    if !(cfg.controls.kbm_enabled && cfg.mods.vise_auto_disable_mnk) {
        return Ok(false);
    }
    let plugins = inside(root, Path::new("bin/plugins"))?;
    let live = plugins.join("vise-mnk.asi");
    if !live.is_file() {
        return Ok(false);
    }
    let disabled_dir = plugins.join(".disabled");
    fs::create_dir_all(&disabled_dir)?;
    let dst = disabled_dir.join("vise-mnk.asi");
    if dst.try_exists()? {
        // User already has a disabled copy — remove the newly unpacked active copy cleanly.
        remove_path_safe(&live)?;
    } else {
        move_no_replace(&live, &dst)?;
    }
    Ok(true)
}

/// Master VISE On/Off toggle (`bin\xinput1_4.dll` <-> `bin\xinput1_4.dll.off`).
pub fn toggle_vise_master(root: &Path, enable: bool) -> Result<bool> {
    let bin = inside(root, Path::new("bin"))?;
    let active = bin.join("xinput1_4.dll");
    let paused = bin.join("xinput1_4.dll.off");
    if enable {
        if active.is_file() {
            return Ok(true);
        }
        ensure!(paused.is_file(), "VISE is not installed");
        move_no_replace(&paused, &active)?;
        Ok(true)
    } else {
        if paused.is_file() && !active.is_file() {
            return Ok(false);
        }
        ensure!(active.is_file(), "VISE is not installed");
        let is_vise = pe::is_vise_xinput_proxy(&active)
            || bin.join("vise-bundle.json").is_file()
            || bin.join("vise-install-state.json").is_file();
        ensure!(
            is_vise,
            "bin\\xinput1_4.dll does not belong to VISE; refusing to pause a foreign proxy"
        );
        move_no_replace(&active, &paused)?;
        Ok(false)
    }
}

/// Locate the VISE Trainer Menu plugin filename (`vise-menu.asi` or `vise_menu.asi`).
pub fn find_vise_menu_state(root: &Path) -> Option<(String, bool)> {
    let plugins = bin_plugins(root);
    let disabled = plugins.join(".disabled");
    for name in ["vise-menu.asi", "vise_menu.asi"] {
        if plugins.join(name).is_file() {
            return Some((name.to_string(), true));
        }
        if disabled.join(name).is_file() {
            return Some((name.to_string(), false));
        }
    }
    None
}

/// 1-click VISE Trainer Menu (`vise-menu.asi`) On/Off toggle right from the VISE Hero Card.
pub fn toggle_vise_menu(root: &Path, enable: bool) -> Result<bool> {
    let plugins = inside(root, Path::new("bin/plugins"))?;
    let (name, currently_on) =
        find_vise_menu_state(root).context("VISE Trainer Menu plugin (vise-menu.asi) not found")?;
    if currently_on == enable {
        return Ok(enable);
    }
    let live = plugins.join(&name);
    let off = plugins.join(".disabled").join(&name);
    if enable {
        move_no_replace(&off, &live)?;
        Ok(true)
    } else {
        fs::create_dir_all(plugins.join(".disabled"))?;
        move_no_replace(&live, &off)?;
        Ok(false)
    }
}

/// Read installed VISE version from `vise-install-state.json` or `vise-bundle.json`.
pub fn installed_vise_version(root: &Path) -> Option<String> {
    let bin = bin_dir(root);
    if let Ok(bytes) = fs::read(bin.join("vise-install-state.json"))
        && let Ok(state) = serde_json::from_slice::<ViseInstallState>(&bytes)
        && !state.version.trim().is_empty()
    {
        return Some(state.version.trim().to_string());
    }
    if let Ok(bytes) = fs::read(bin.join("vise-bundle.json"))
        && let Ok(manifest) = serde_json::from_slice::<ViseBundleManifest>(&bytes)
    {
        let v = manifest.effective_version();
        if !v.is_empty() {
            return Some(v);
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn build_synthetic_vise_zip(version: &str, bad_checksum: bool) -> Vec<u8> {
    let xinput = pe::synthetic_vise_xinput();
    let core_dll = pe::synthetic_pe(0x8664, true, b"vise_core");
    let vicehook = pe::synthetic_pe(0x8664, true, b"vicehook");
    let menu_asi = pe::synthetic_pe(0x8664, true, b"vise-menu");
    let luau_asi = pe::synthetic_pe(0x8664, true, b"vise-luau");
    let mnk_asi = pe::synthetic_pe(0x8664, true, b"vise-mnk");
    let vise_ini = b"enable_luau_watch = false\ncustom_opt = 1\n".to_vec();
    let manifest = format!(
        r#"{{"version":"{version}","preserved_user_files":["vise.ini","plugins/vise-menu-settings.json","plugins/vise-mnk.ini","plugins/locales/"]}}"#
    )
    .into_bytes();

    let files: Vec<(&str, Vec<u8>)> = vec![
        ("xinput1_4.dll", xinput),
        ("vise_core.dll", core_dll),
        ("ViceHook.dll", vicehook),
        ("vise.ini", vise_ini),
        ("vise-bundle.json", manifest),
        ("plugins/vise-menu.asi", menu_asi),
        ("plugins/vise-luau.asi", luau_asi),
        ("plugins/vise-mnk.asi", mnk_asi),
    ];

    let mut sums = String::new();
    for (name, data) in &files {
        let mut h = format!("{:x}", Sha256::digest(data));
        if bad_checksum && *name == "vise_core.dll" {
            h = "0".repeat(64);
        }
        sums.push_str(&format!("{h}  {name}\n"));
    }

    use std::io::Write;
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default();
        for (name, data) in &files {
            zw.start_file(format!("VISE-Runner-Bundle-{version}/{name}"), opts)
                .unwrap();
            zw.write_all(data).unwrap();
        }
        zw.start_file(format!("VISE-Runner-Bundle-{version}/SHA256SUMS.txt"), opts)
            .unwrap();
        zw.write_all(sums.as_bytes()).unwrap();
        zw.finish().unwrap();
    }
    buf.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use std::collections::BTreeMap;

    struct MockHttp(BTreeMap<String, Result<Vec<u8>, String>>);
    impl HttpClient for MockHttp {
        fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
            match self.0.get(url) {
                Some(Ok(b)) => Ok(b.clone()),
                Some(Err(e)) => bail!("{e}"),
                None => bail!("404 {url}"),
            }
        }
    }

    #[test]
    fn vise_online_install_upgrade_rollback_and_toggles() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;

        // Seed a foreign (non-VISE) xinput1_4.dll to confirm backup instead of overwrite
        let foreign = pe::synthetic_pe(0x8664, true, b"foreign-xinput");
        fs::write(root.join("bin/xinput1_4.dll"), &foreign)?;

        let zip_071 = build_synthetic_vise_zip("0.7.1", false);
        let sha_071 = format!("{:x}", Sha256::digest(&zip_071));
        let api_json = format!(
            r#"{{
                "tag_name": "v0.7.1",
                "html_url": "https://github.com/letilav0/VISE/releases/tag/v0.7.1",
                "assets": [
                    {{
                        "name": "VISE-Runner-Bundle-0.7.1-windows-x64.zip",
                        "browser_download_url": "https://dl.test/vise-0.7.1.zip",
                        "digest": "sha256:{sha_071}"
                    }}
                ]
            }}"#
        );

        let client = MockHttp(BTreeMap::from([
            (DEFAULT_VISE_RELEASE_API.into(), Ok(api_json.into_bytes())),
            ("https://dl.test/vise-0.7.1.zip".into(), Ok(zip_071)),
        ]));

        let cfg = LmbConfig::default(); // kbm_enabled = true, vise_auto_disable_mnk = true
        let res = install_vise_online(root, &cfg, &client, None)?;
        assert_eq!(res.version, "0.7.1");
        assert!(res.backed_up_foreign_xinput.is_some());
        assert!(root.join("bin/xinput1_4.dll.pre-vise.bak").is_file());
        assert!(res.disabled_mnk);
        assert!(!root.join("bin/plugins/vise-mnk.asi").exists());
        assert!(root.join("bin/plugins/.disabled/vise-mnk.asi").is_file());
        assert!(
            fs::read_to_string(root.join("bin/vise.ini"))?.contains("enable_luau_watch = true")
        );

        // User edits vise.ini and vise-menu-settings.json — must survive upgrade!
        fs::write(
            root.join("bin/vise.ini"),
            "enable_luau_watch = true\nuser_key = keep\n",
        )?;
        fs::write(
            root.join("bin/plugins/vise-menu-settings.json"),
            r#"{"theme":"neon"}"#,
        )?;

        // Upgrade to 0.8.0 via local zip -> preserves user files + saves 0.7.1 rollback cache
        let zip_080 = build_synthetic_vise_zip("0.8.0", false);
        let zip_path = d.path().join("vise-0.8.0.zip");
        fs::write(&zip_path, &zip_080)?;
        let up = install_vise_from_zip(root, &zip_path, &cfg)?;
        assert_eq!(up.version, "0.8.0");
        assert_eq!(up.rollback_saved_version.as_deref(), Some("0.7.1"));
        assert_eq!(rollback_available(root).as_deref(), Some("0.7.1"));
        assert!(fs::read_to_string(root.join("bin/vise.ini"))?.contains("user_key = keep"));
        assert_eq!(
            fs::read_to_string(root.join("bin/plugins/vise-menu-settings.json"))?,
            r#"{"theme":"neon"}"#
        );

        // Toggle master VISE off/on and VISE menu off/on
        assert!(!toggle_vise_master(root, false)?);
        assert!(root.join("bin/xinput1_4.dll.off").is_file());
        assert!(toggle_vise_master(root, true)?);
        assert!(root.join("bin/xinput1_4.dll").is_file());

        assert!(!toggle_vise_menu(root, false)?);
        assert!(root.join("bin/plugins/.disabled/vise-menu.asi").is_file());
        assert!(toggle_vise_menu(root, true)?);
        assert!(root.join("bin/plugins/vise-menu.asi").is_file());

        // Rollback to 0.7.1
        let rolled = rollback_vise(root, &cfg)?;
        assert_eq!(rolled, "0.7.1");
        assert_eq!(installed_vise_version(root).as_deref(), Some("0.7.1"));
        assert!(fs::read_to_string(root.join("bin/vise.ini"))?.contains("user_key = keep"));
        Ok(())
    }

    #[test]
    fn vise_bad_checksum_aborts_without_touching_bin() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        let bad = build_synthetic_vise_zip("0.8.0", true);
        let err = install_vise_from_zip_bytes(root, &bad, None, &LmbConfig::default()).unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256 mismatch"));
        assert!(!root.join("bin/xinput1_4.dll").exists());
        assert!(!root.join("bin/vise_core.dll").exists());
        Ok(())
    }

    #[test]
    fn vise_html_fallback_on_api_rate_limit() -> Result<()> {
        let html = r#"<html><a href="/letilav0/VISE/releases/tag/v0.8.0">v0.8.0</a></html>"#;
        let client = MockHttp(BTreeMap::from([
            (
                DEFAULT_VISE_RELEASE_API.into(),
                Err("HTTP 403 rate limit".into()),
            ),
            (
                DEFAULT_VISE_RELEASES_HTML.into(),
                Ok(html.as_bytes().to_vec()),
            ),
        ]));
        let info = check_latest_vise("", &client)?;
        assert_eq!(info.tag, "v0.8.0");
        assert_eq!(info.version, "0.8.0");
        assert_eq!(info.asset_name, "VISE-Runner-Bundle-0.8.0-windows-x64.zip");
        assert!(info.checksums_url.is_some());
        Ok(())
    }
}
