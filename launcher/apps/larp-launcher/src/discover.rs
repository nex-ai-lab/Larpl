use super::*;
use larp_settings::{
    Catalog, Conflicts, Manifest, Preset,
    legacy::{self, EngineCompat},
};
use sha2::{Digest, Sha256};

/// Sony vendor ID and DualSense / PSVR2 Sense product IDs (GitHub #140).
pub const SONY_VID: u16 = 0x054C;
pub const DUALSENSE_PID: u16 = 0x0CE6;
pub const DUALSENSE_EDGE_PID: u16 = 0x0DF2;
pub const PSVR2_SENSE_PIDS: [u16; 2] = [0x0E45, 0x0E46];

/// Returns true only for real DualSense / DualSense Edge controllers, explicitly
/// filtering out PSVR2 Sense controllers (`0x0E45`, `0x0E46`) to avoid Bluetooth false positives.
pub fn is_dualsense_hid(vid: u16, pid: u16) -> bool {
    if vid != SONY_VID || PSVR2_SENSE_PIDS.contains(&pid) {
        return false;
    }
    matches!(pid, DUALSENSE_PID | DUALSENSE_EDGE_PID)
}

/// Parse `(vid, pid)` from a Windows USB or Bluetooth HID device path, e.g.
/// `\\?\HID#VID_054C&PID_0CE6...` or `\\?\HID#{...}_VID&0002054C_PID&0CE6...`.
pub fn parse_hid_vid_pid(device_path: &str) -> Option<(u16, u16)> {
    let upper = device_path.to_ascii_uppercase();
    let extract_hex = |prefixes: &[&str]| -> Option<u16> {
        for prefix in prefixes {
            if let Some(pos) = upper.find(prefix) {
                let tail = &upper[pos + prefix.len()..];
                let hex: String = tail.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                if hex.len() >= 4 {
                    let last4 = &hex[hex.len() - 4..];
                    if let Ok(v) = u16::from_str_radix(last4, 16) {
                        return Some(v);
                    }
                }
            }
        }
        None
    };
    let vid = extract_hex(&["VID_", "VID&"])?;
    let pid = extract_hex(&["PID_", "PID&"])?;
    Some((vid, pid))
}

/// Returns true only when `device_path` belongs to a real DualSense / DualSense Edge HID device,
/// filtering out PSVR2 Sense Bluetooth controllers (`0x0E45` / `0x0E46`, GitHub #140).
pub fn is_dualsense_hid_path(device_path: &str) -> bool {
    parse_hid_vid_pid(device_path).is_some_and(|(vid, pid)| is_dualsense_hid(vid, pid))
}

#[cfg(windows)]
fn query_dualsense_connected() -> bool {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RawInputDeviceList {
        device: *mut core::ffi::c_void,
        ty: u32,
    }
    const RIM_TYPEHID: u32 = 2;
    const RIDI_DEVICENAME: u32 = 0x2000_0007;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetRawInputDeviceList(
            devices: *mut RawInputDeviceList,
            num_devices: *mut u32,
            cb_size: u32,
        ) -> u32;
        fn GetRawInputDeviceInfoW(
            device: *mut core::ffi::c_void,
            command: u32,
            data: *mut core::ffi::c_void,
            size: *mut u32,
        ) -> u32;
    }

    unsafe {
        let entry_size = core::mem::size_of::<RawInputDeviceList>() as u32;
        let mut count: u32 = 0;
        if GetRawInputDeviceList(core::ptr::null_mut(), &mut count, entry_size) == u32::MAX
            || count == 0
        {
            return false;
        }
        let mut list = vec![RawInputDeviceList::default(); count as usize];
        let written = GetRawInputDeviceList(list.as_mut_ptr(), &mut count, entry_size);
        if written == u32::MAX {
            return false;
        }
        for dev in list.into_iter().take(written as usize) {
            if dev.ty != RIM_TYPEHID {
                continue;
            }
            let mut chars: u32 = 0;
            if GetRawInputDeviceInfoW(
                dev.device,
                RIDI_DEVICENAME,
                core::ptr::null_mut(),
                &mut chars,
            ) == u32::MAX
                || chars == 0
                || chars > 4096
            {
                continue;
            }
            let mut buf = vec![0u16; chars as usize];
            let got = GetRawInputDeviceInfoW(
                dev.device,
                RIDI_DEVICENAME,
                buf.as_mut_ptr().cast(),
                &mut chars,
            );
            if got == u32::MAX {
                continue;
            }
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let path = String::from_utf16_lossy(&buf[..end]);
            if is_dualsense_hid_path(&path) {
                return true;
            }
        }
        false
    }
}

#[cfg(not(windows))]
#[allow(dead_code)]
fn query_dualsense_connected() -> bool {
    false
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VersionManifest {
    pub version: String,
    #[serde(default)]
    pub min_launcher: Option<String>,
    #[serde(default)]
    pub config_schema: Option<u32>,
    #[serde(default)]
    pub release_api: Option<String>,
    #[serde(default)]
    pub fallback_release_api: Option<String>,
    #[serde(default)]
    pub cache_epoch: Option<String>,
    #[serde(default)]
    pub shader_hash: Option<String>,
}

pub fn read_version_manifest(root: &Path) -> Result<VersionManifest> {
    let package = root.join(native_setup::RELEASE_MANIFEST);
    if launch_target(root) == LaunchTarget::NativeDirect && package.is_file() {
        read_version_at(&package)
    } else {
        read_hosted_version_manifest(root)
    }
}

pub(crate) fn read_hosted_version_manifest(root: &Path) -> Result<VersionManifest> {
    read_version_at(&root.join("bin/version.json"))
}

fn read_version_at(path: &Path) -> Result<VersionManifest> {
    let raw = read(path, 4 << 20).with_context(|| format!("Cannot read {}", path.display()))?;
    let v: serde_json::Value = parse(&raw)?;
    let version = v["version"]
        .as_str()
        .context("missing version")?
        .to_string();
    Ok(VersionManifest {
        version,
        min_launcher: v
            .get("min_launcher")
            .and_then(|x| x.as_str())
            .map(Into::into),
        config_schema: v
            .get("config_schema")
            .and_then(|x| x.as_u64())
            .and_then(|n| u32::try_from(n).ok()),
        release_api: v
            .get("release_api")
            .and_then(|x| x.as_str())
            .map(Into::into),
        fallback_release_api: v
            .get("fallback_release_api")
            .and_then(|x| x.as_str())
            .map(Into::into),
        cache_epoch: v
            .get("cache_epoch")
            .or_else(|| v.get(native_setup::SHADER_EPOCH_FIELD))
            .and_then(|x| x.as_str())
            .map(Into::into),
        shader_hash: v
            .get("shader_hash")
            .and_then(|x| x.as_str())
            .map(Into::into),
    })
}

fn is_runtime_exe(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("larp") || lower == LEGACY_NATIVE_IMAGE
}

pub(crate) const LEGACY_NATIVE_IMAGE: &str = "native-vi.exe";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchTarget {
    Hosted,
    NativeDirect,
}

pub fn has_native_setup_payload(root: &Path) -> bool {
    let tools = root.join(native_setup::TOOLS_DIR);
    tools
        .join(native_setup::NativeNames::of_tools(&tools).converter)
        .is_file()
}

pub fn launch_target(root: &Path) -> LaunchTarget {
    use native_setup::JOURNAL_FILE;
    let has_native = native_setup::has_native_exe(root);
    let has_hosted = ["larp.exe", "larp-znver5.exe", "larp-alderlake.exe"]
        .into_iter()
        .any(|leaf| root.join("bin").join(leaf).is_file());
    let can_set_up = has_native_setup_payload(root) || root.join(JOURNAL_FILE).is_file();
    if has_hosted && crate::migrate::hosted_migration_pending(root) {
        return LaunchTarget::Hosted;
    }
    if has_native || (!has_hosted && can_set_up) {
        LaunchTarget::NativeDirect
    } else {
        LaunchTarget::Hosted
    }
}

fn is_target_exe(p: &Path) -> bool {
    p.is_absolute()
        && clean(p).is_ok()
        && p.is_file()
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        && p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| !is_runtime_exe(n))
}

pub const GAME_FILES: [&str; 5] = [
    "Bink2Scarlett.dll",
    "libHttpClient.GDK.dll",
    "XboxBvhBuilder.dll",
    "amd_fidelityfx_loader_xbox.dll",
    "MicrosoftGame.Config",
];
pub const TTPF: &str = "data/ttdb/graphics/ttdb_graphics.ttpf";
pub const TTPF_BYTES: u64 = 34_411_776;
pub const APPDATA_RPF: &str = "appdata0.rpf";

/// What a game folder holds of the files the title cannot start without, and of its build markers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameFiles {
    pub missing: Vec<&'static str>,
    pub ttpf_bytes: Option<u64>,
    pub appdata: bool,
}

/// Inspects `dir`, matching the required file names without regard to case.
pub fn game_files(dir: &Path) -> GameFiles {
    let present: std::collections::HashSet<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_file())
        .filter_map(|entry| entry.file_name().to_str().map(str::to_ascii_lowercase))
        .collect();
    GameFiles {
        missing: GAME_FILES
            .into_iter()
            .filter(|name| !present.contains(&name.to_ascii_lowercase()))
            .collect(),
        ttpf_bytes: fs::metadata(dir.join(TTPF))
            .ok()
            .filter(|meta| meta.is_file())
            .map(|meta| meta.len()),
        appdata: dir.join(APPDATA_RPF).is_file(),
    }
}

fn manifest_text(dir: &Path) -> Option<String> {
    let config = dir.join("MicrosoftGame.config");
    let raw = read(&config, 256 << 10).ok()?;
    let text = String::from_utf8_lossy(&raw);
    static COMMENTS: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?s)<!--.*?(?:-->|$)").unwrap());
    Some(COMMENTS.replace_all(&text, "").into_owned())
}

fn manifest_executable(dir: &Path) -> Option<PathBuf> {
    let text = manifest_text(dir)?;
    let re = regex::Regex::new(r#"(?i)<Executable\b[^>]*\bName\s*=\s*"([^"]+\.exe)""#).ok()?;
    for cap in re.captures_iter(&text) {
        let rel = Path::new(cap[1].trim());
        if let Ok(candidate) = inside(dir, rel)
            && is_target_exe(&candidate)
        {
            return Some(candidate);
        }
    }
    None
}

pub fn resolve_executable(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() || clean(path).is_err() {
        return None;
    }
    if is_target_exe(path) {
        return Some(path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    if let Some(exe) = manifest_executable(path) {
        return Some(exe);
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(path).ok()?.flatten() {
        let p = entry.path();
        if is_target_exe(&p) {
            found.push(p);
        }
    }
    (found.len() == 1).then(|| found.pop().unwrap())
}

pub fn steam_roots() -> Vec<PathBuf> {
    let mut roots = vec![];
    #[cfg(windows)]
    unsafe {
        use windows::{Win32::System::Registry::*, core::w};
        let mut buf = [0u16; 32768];
        let mut size = std::mem::size_of_val(&buf) as u32;
        if RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Valve\\Steam"),
            w!("SteamPath"),
            RRF_RT_REG_SZ,
            None,
            Some(buf.as_mut_ptr().cast()),
            Some(&mut size),
        )
        .is_ok()
        {
            roots.push(PathBuf::from(String::from_utf16_lossy(
                &buf[..(size as usize / 2).saturating_sub(1)],
            )))
        }
    }
    #[cfg(not(windows))]
    if let Some(home) = std::env::var_os("HOME") {
        for sub in [
            ".local/share/Steam",
            ".steam/steam",
            ".var/app/com.valvesoftware.Steam/.local/share/Steam",
        ] {
            roots.push(PathBuf::from(&home).join(sub))
        }
    }
    roots.retain(|p| p.is_dir());
    roots
}

pub fn xbox_roots() -> Vec<PathBuf> {
    if cfg!(windows) {
        ('C'..='G')
            .map(|drive| PathBuf::from(format!("{drive}:\\XboxGames")))
            .collect()
    } else {
        Vec::new()
    }
}

fn parse_steam_library_folders(steam_root: &Path) -> Vec<PathBuf> {
    let mut libs = vec![steam_root.to_path_buf()];
    let vdf = steam_root.join("steamapps/libraryfolders.vdf");
    if let Ok(bytes) = read(&vdf, 1 << 20)
        && let Ok(text) = std::str::from_utf8(&bytes)
    {
        static PATH_RE: std::sync::LazyLock<regex::Regex> =
            std::sync::LazyLock::new(|| regex::Regex::new(r#"(?i)"path"\s+"([^"]+)""#).unwrap());
        for cap in PATH_RE.captures_iter(text) {
            let p = PathBuf::from(cap[1].replace("\\\\", "\\"));
            if p.is_dir() && !libs.contains(&p) {
                libs.push(p);
            }
        }
    }
    libs
}

fn hints(root: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![];
    // 1. lmb.toml [meta] game_dir takes top priority
    if let Ok(cfg) = store::load_lmb(root)
        && !cfg.meta.game_dir.trim().is_empty()
    {
        let p = PathBuf::from(cfg.meta.game_dir.trim());
        if p.is_absolute() {
            candidates.push(p);
        }
    }
    // 2. Legacy game-dir.txt in root or parent
    for base in [root, root.parent().unwrap_or(root)] {
        if let Ok(b) = read(&base.join("game-dir.txt"), 65536)
            && let Some(line) = b.split(|b| matches!(b, 10 | 13)).next()
            && let Ok(t) = std::str::from_utf8(line)
        {
            let p = PathBuf::from(t.trim_start_matches('\u{feff}').trim().trim_matches('"'));
            if p.is_absolute() && !candidates.contains(&p) {
                candidates.push(p)
            }
        }
    }
    if let Some(source) = native_setup::recorded_source(root)
        && !candidates.contains(&source)
    {
        candidates.push(source);
    }
    candidates
}

fn scan_xbox_games_root(base: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(base) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let content = p.join("Content");
        let dir = if content.is_dir() { content } else { p };
        if dir.join("MicrosoftGame.config").is_file()
            && manifest_executable(&dir).is_some()
            && !out.contains(&dir)
        {
            out.push(dir);
        }
    }
}

fn push_valid_title_dir(dir: PathBuf, found: &mut Vec<PathBuf>) {
    if dir.is_dir()
        && dir.join("MicrosoftGame.config").is_file()
        && manifest_executable(&dir).is_some()
        && !found.contains(&dir)
    {
        found.push(dir);
    }
}

/// Auto-discover GDK title directories containing `MicrosoftGame.config` across:
/// 1. Configured `lmb.toml` `meta.game_dir` and `game-dir.txt`
/// 2. `root` and sibling folders under `root.parent()`
/// 3. `XboxGames\*\Content` on common drives (`C:`..`G:` on Windows) + `root/XboxGames`
/// 4. Steam library `steamapps/common/*` folders
pub fn auto_discover_titles(root: &Path, steam: &[PathBuf], xbox: &[PathBuf]) -> Vec<PathBuf> {
    let mut found = Vec::new();

    for h in hints(root) {
        let dir = if h.is_file() {
            h.parent().unwrap_or(&h).to_path_buf()
        } else {
            h
        };
        push_valid_title_dir(dir, &mut found);
    }
    push_valid_title_dir(root.to_path_buf(), &mut found);

    // Sibling folders next to launcher root
    if let Some(parent) = root.parent()
        && let Ok(entries) = fs::read_dir(parent)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p == root || !p.is_dir() {
                continue;
            }
            if p.join("MicrosoftGame.config").is_file() {
                push_valid_title_dir(p, &mut found);
            } else if p.join("Content/MicrosoftGame.config").is_file() {
                push_valid_title_dir(p.join("Content"), &mut found);
            } else if p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("XboxGames"))
            {
                scan_xbox_games_root(&p, &mut found);
            }
        }
    }

    for base in xbox {
        scan_xbox_games_root(base, &mut found);
    }

    // Steam libraries
    for sroot in steam {
        for lib in parse_steam_library_folders(sroot) {
            let common = lib.join("steamapps/common");
            if let Ok(entries) = fs::read_dir(common) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        if p.join("MicrosoftGame.config").is_file() {
                            push_valid_title_dir(p, &mut found);
                        } else if p.join("Content/MicrosoftGame.config").is_file() {
                            push_valid_title_dir(p.join("Content"), &mut found);
                        }
                    }
                }
            }
        }
    }

    found
}

pub fn game(root: &Path, steam: &[PathBuf], xbox: &[PathBuf]) -> Option<PathBuf> {
    let mut candidates = hints(root);
    candidates.push(root.into());
    let mut resolved: Vec<_> = candidates
        .iter()
        .filter_map(|p| resolve_executable(p))
        .collect();
    if let Some(at) = resolved.iter().position(|exe| is_in_game_folder(exe)) {
        return Some(resolved.swap_remove(at));
    }
    auto_discover_titles(root, steam, xbox)
        .into_iter()
        .find_map(|dir| resolve_executable(&dir))
        .or_else(|| resolved.into_iter().next())
}

/// Whether a folder above `exe` holds any of [`GAME_FILES`]; a folder that cannot be listed counts.
pub fn is_in_game_folder(exe: &Path) -> bool {
    exe.ancestors()
        .skip(1)
        .take(3)
        .any(|dir| fs::read_dir(dir).is_err() || game_files(dir).missing.len() < GAME_FILES.len())
}

/// No usable game folder: `lmb.toml` names none, or one that is not on this PC or has no game in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameFolderMissing {
    pub configured: bool,
}

impl std::fmt::Display for GameFolderMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.configured {
            "The game folder in lmb.toml is not on this PC or has no game in it. Choose your game folder; your other settings are kept."
        } else {
            "No game folder is set. Choose your game folder; your other settings are kept."
        })
    }
}

impl std::error::Error for GameFolderMissing {}

/// The executable to start, or [`GameFolderMissing`] when only the player can say where the game is.
pub fn game_to_launch(
    root: &Path,
    steam: &[PathBuf],
    xbox: &[PathBuf],
) -> std::result::Result<PathBuf, GameFolderMissing> {
    game(root, steam, xbox)
        .filter(|exe| is_in_game_folder(exe))
        .ok_or_else(|| GameFolderMissing {
            configured: store::load_lmb(root).is_ok_and(|cfg| !cfg.meta.game_dir.trim().is_empty()),
        })
}

pub(crate) const UNSET_TITLE_ID: &str = "00000000";

pub(crate) fn valid_title_id(id: &str) -> bool {
    id.len() == 8 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn title_id(root: &Path, game_dir: Option<&Path>) -> String {
    let hint = game_dir
        .map(Path::to_owned)
        .or_else(|| hints(root).into_iter().find(|p| p.exists()));
    let path = hint.as_deref().unwrap_or(root);
    let dir = if path.is_file() {
        path.parent().unwrap_or(root)
    } else {
        path
    };
    if let Some(text) = manifest_text(dir)
        && let Some(id) = regex::Regex::new(r"(?i)<TitleId>\s*([0-9a-f]{8})\s*</TitleId>")
            .unwrap()
            .captures(&text)
    {
        return id[1].to_ascii_uppercase();
    }
    inside(root, Path::new("data"))
        .ok()
        .and_then(|data| fs::read_dir(data).ok())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            (valid_title_id(&name)
                && !name.eq_ignore_ascii_case(UNSET_TITLE_ID)
                && entry.file_type().ok()?.is_dir())
            .then_some(name)
        })
        .min()
        .map(|id| id.to_ascii_uppercase())
        .unwrap_or_else(|| UNSET_TITLE_ID.into())
}

pub fn settings_rel(title_id: &str) -> String {
    format!("data/{title_id}/settings.ini")
}

pub fn profile_applied_rel(title_id: &str) -> String {
    format!("data/{title_id}/profile-applied.txt")
}

pub fn saves_rel(title_id: &str) -> String {
    format!("data/{title_id}/saves/0009000000000001")
}

pub fn scid(title_id: &str) -> String {
    format!(
        "00000000-0000-0000-0000-{:0>12}",
        title_id.to_ascii_lowercase()
    )
}

pub fn sha(p: &Path) -> Result<String> {
    clean(p)?;
    ensure!(p.is_file());
    let mut f = fs::File::open(p)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq)]
pub struct MonitorInfo {
    /// 1-based display index (`"1"`, `"2"`, ...).
    pub index: u32,
    /// OS device identifier (e.g. `\\.\DISPLAY1`).
    pub device: String,
    /// Human-readable display label (e.g. `Generic PnP Monitor` or `DISPLAY1`).
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub refresh: u32,
    pub primary: bool,
    pub hdr_capable: Option<bool>,
}

impl MonitorInfo {
    pub fn resolution_string(&self) -> String {
        format!("{}x{}", self.width, self.height)
    }

    pub fn display_label(&self) -> String {
        let hdr = if self.hdr_capable == Some(true) {
            " HDR"
        } else {
            ""
        };
        format!(
            "{}: {} ({}x{} @ {}Hz{})",
            self.index, self.name, self.width, self.height, self.refresh, hdr
        )
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize, Clone)]
pub struct Hardware {
    #[serde(default)]
    pub ram_mib: u64,
    pub gpu: Option<String>,
    pub vendor: Option<u32>,
    pub dedicated_mib: Option<usize>,
    #[serde(default)]
    pub vram_budget_mib: Option<usize>,
    pub monitor: Option<String>,
    pub refresh: Option<u32>,
    pub resolution: Option<String>,
    #[serde(default)]
    pub monitors: Vec<MonitorInfo>,
    #[serde(default)]
    pub driver_version: Option<String>,
    #[serde(default)]
    pub gpu_arch: Option<String>,
    #[serde(default)]
    pub pagefile_mib: Option<u64>,
    #[serde(default)]
    pub hags_enabled: Option<bool>,
    #[serde(default)]
    pub is_windows_11_or_newer: bool,
    #[serde(default)]
    pub vrr_supported: Option<bool>,
    #[serde(default)]
    pub developer_mode: Option<bool>,
    #[serde(default)]
    pub hvci_enabled: Option<bool>,
    #[serde(default)]
    pub vbs_enabled: Option<bool>,
    #[serde(default)]
    pub power_saver_active: Option<bool>,
    #[serde(default)]
    pub dualsense_connected: bool,
}

impl Hardware {
    /// Resolve the selected monitor from `lmb.toml` `[display] monitor` (`"primary"`, `"1"`..`"9"`,
    /// or `"\\.\DISPLAYx"`), falling back to primary or first available monitor.
    pub fn selected_monitor(&self, selector: &str) -> Option<&MonitorInfo> {
        let s = selector.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("primary") || s.eq_ignore_ascii_case("default") {
            return self
                .monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| self.monitors.first());
        }
        if let Ok(idx) = s.parse::<u32>()
            && let Some(m) = self.monitors.iter().find(|m| m.index == idx)
        {
            return Some(m);
        }
        self.monitors
            .iter()
            .find(|m| m.device.eq_ignore_ascii_case(s))
            .or_else(|| self.monitors.iter().find(|m| m.primary))
            .or_else(|| self.monitors.first())
    }

    pub fn selected_resolution(&self, selector: &str) -> Option<String> {
        self.selected_monitor(selector)
            .map(MonitorInfo::resolution_string)
            .or_else(|| self.resolution.clone())
    }

    pub fn selected_refresh(&self, selector: &str) -> Option<u32> {
        self.selected_monitor(selector)
            .map(|m| m.refresh)
            .or(self.refresh)
    }

    pub fn selected_hdr_capable(&self, selector: &str) -> Option<bool> {
        self.selected_monitor(selector).and_then(|m| m.hdr_capable)
    }

    pub fn vendor_name(&self) -> &'static str {
        gpu_vendor_name(self.vendor, self.gpu.as_deref())
    }

    pub fn arch_name(&self) -> &'static str {
        let gtx = self.gpu.as_deref().is_some_and(is_gtx);
        if let Some(a) = self.gpu_arch.as_deref().filter(|_| !gtx) {
            match a {
                "blackwell" => return "blackwell",
                "ada" => return "ada",
                "ampere" => return "ampere",
                "turing" => return "turing",
                "rdna4" => return "rdna4",
                "rdna3" => return "rdna3",
                "rdna2" => return "rdna2",
                "arc" => return "arc",
                _ => {}
            }
        }
        detect_gpu_arch(self.vendor, self.gpu.as_deref()).unwrap_or("unknown")
    }
}

pub fn gpu_vendor_name(vendor: Option<u32>, gpu_name: Option<&str>) -> &'static str {
    match vendor {
        Some(0x10de) => return "nvidia",
        Some(0x1002) => return "amd",
        Some(0x8086) => return "intel",
        _ => {}
    }
    let name = gpu_name.unwrap_or_default().to_ascii_lowercase();
    if name.contains("nvidia") || name.contains("geforce") || name.contains("rtx") {
        "nvidia"
    } else if name.contains("amd") || name.contains("radeon") {
        "amd"
    } else if name.contains("intel") || name.contains("arc") {
        "intel"
    } else {
        "unknown"
    }
}

fn is_gtx(gpu_name: &str) -> bool {
    gpu_name.to_ascii_lowercase().contains("gtx")
}

pub fn detect_gpu_arch(vendor: Option<u32>, gpu_name: Option<&str>) -> Option<&'static str> {
    let name = gpu_name?.to_ascii_lowercase();
    let v = gpu_vendor_name(vendor, Some(&name));
    if v == "nvidia" {
        if is_gtx(&name) {
            return None;
        }
        if name.contains("rtx 50")
            || name.contains("rtx50")
            || name.contains("blackwell")
            || name.contains("rtx pro 6000")
            || name.contains("rtx pro 5000")
            || name.contains("rtx pro 4500")
            || name.contains("rtx pro 4000")
        {
            return Some("blackwell");
        }
        if name.contains("rtx 40") || name.contains("rtx40") || name.contains("ada") {
            return Some("ada");
        }
        if name.contains("rtx 30") || name.contains("rtx30") || name.contains("ampere") {
            return Some("ampere");
        }
        if name.contains("rtx 20") || name.contains("rtx20") || name.contains("turing") {
            return Some("turing");
        }
    } else if v == "amd" {
        if name.contains("rx 90") || name.contains("rdna 4") {
            return Some("rdna4");
        }
        if name.contains("rx 7") || name.contains("rdna 3") {
            return Some("rdna3");
        }
        if name.contains("rx 6") || name.contains("rdna 2") {
            return Some("rdna2");
        }
    } else if v == "intel" && name.contains("arc") {
        return Some("arc");
    }
    None
}

/// Convert a Windows WDDM driver version string (e.g., `"32.0.15.7242"` or `"32.0.16.2101"`)
/// into the user-facing NVIDIA driver version (`"572.42"` or `"621.01"`).
pub fn parse_wddm_nvidia_driver(raw: &str) -> Option<String> {
    let parts: Vec<u32> = raw
        .trim()
        .split('.')
        .map(|p| p.parse::<u32>().ok())
        .collect::<Option<Vec<_>>>()?;
    if parts.len() == 4 {
        let major = (parts[2] % 10) * 100 + (parts[3] / 100);
        let minor = parts[3] % 100;
        if major >= 300 {
            return Some(format!("{major}.{minor:02}"));
        }
    } else if parts.len() == 2 && parts[0] >= 300 {
        return Some(format!("{}.{:02}", parts[0], parts[1]));
    }
    None
}

/// The user-facing NVIDIA version of a DXGI user-mode driver version (`a.b.c.d`, 16 bits each).
/// `None` for what no NVIDIA driver reports, such as the all-ones placeholder of a DXGI that
/// has no version to give.
#[cfg(any(windows, test))]
fn nvidia_driver_from_umd(umd: u64) -> Option<String> {
    let [a, b, c, d] = [48, 32, 16, 0].map(|shift| (umd >> shift) & 0xffff);
    if d > 9999 {
        return None;
    }
    parse_wddm_nvidia_driver(&format!("{a}.{b}.{c}.{d}"))
}

/// Parse a dotted driver version like `"621.01"` or `"572.42"` (or raw WDDM `"32.0.15.7242"`)
/// into `(major, minor)` for threshold comparisons.
pub fn parse_driver_version(s: &str) -> Option<(u32, u32)> {
    let normalized = parse_wddm_nvidia_driver(s).unwrap_or_else(|| s.trim().to_string());
    let (maj, min) = normalized.split_once('.')?;
    let major = maj.parse::<u32>().ok()?;
    let minor = min
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse::<u32>()
        .ok()?;
    Some((major, minor))
}

fn memory_mib() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.total_memory() >> 20
}

fn pagefile_mib() -> Option<u64> {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::SystemInformation::*;
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        if GlobalMemoryStatusEx(&mut status).is_ok() {
            return Some(status.ullTotalPageFile >> 20);
        }
        None
    }
    #[cfg(not(windows))]
    {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        Some((sys.total_memory().saturating_add(sys.total_swap())) >> 20)
    }
}

/// The driver version of the first NVIDIA entry in the display class key. Entries outlive the
/// card or driver they were made for, so this may not be the one in use: ask the adapter first.
#[cfg(windows)]
fn registry_nvidia_driver_version() -> Option<String> {
    use windows::{Win32::System::Registry::*, core::HSTRING};
    const CLASS_KEY: &str =
        "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let read_sz = |subkey: &str, name: &str| -> Option<String> {
        let mut buf = [0u16; 512];
        let mut size = std::mem::size_of_val(&buf) as u32;
        let ok = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                &HSTRING::from(subkey),
                &HSTRING::from(name),
                RRF_RT_REG_SZ,
                None,
                Some(buf.as_mut_ptr().cast()),
                Some(&mut size),
            )
            .is_ok()
        };
        ok.then(|| String::from_utf16_lossy(&buf[..(size as usize / 2).saturating_sub(1)]))
    };
    for idx in 0..16 {
        let sub = format!("{CLASS_KEY}\\{idx:04}");
        let provider = read_sz(&sub, "ProviderName").unwrap_or_default();
        let match_id = read_sz(&sub, "MatchingDeviceId").unwrap_or_default();
        if provider.to_ascii_lowercase().contains("nvidia")
            || match_id.to_ascii_lowercase().contains("ven_10de")
        {
            if let Some(raw) = read_sz(&sub, "DriverVersion") {
                return parse_wddm_nvidia_driver(&raw).or(Some(raw));
            }
        }
    }
    None
}

#[cfg(windows)]
fn query_hags_enabled() -> Option<bool> {
    use windows::{Win32::System::Registry::*, core::w};
    let mut val = 0u32;
    let mut size = std::mem::size_of::<u32>() as u32;
    let ok = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            w!("SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers"),
            w!("HwSchMode"),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut val as *mut u32).cast()),
            Some(&mut size),
        )
        .is_ok()
    };
    match val {
        2 if ok => Some(true),
        0 | 1 if ok => Some(false),
        _ => None,
    }
}

#[cfg(windows)]
fn is_windows_11_or_newer() -> bool {
    use windows::{
        Wdk::System::SystemServices::RtlGetVersion,
        Win32::System::SystemInformation::OSVERSIONINFOW,
    };
    let mut info = OSVERSIONINFOW {
        dwOSVersionInfoSize: std::mem::size_of::<OSVERSIONINFOW>() as u32,
        ..Default::default()
    };
    unsafe { RtlGetVersion(&mut info).is_ok() && info.dwBuildNumber >= 22000 }
}

#[cfg(windows)]
fn query_developer_mode() -> Option<bool> {
    use windows::{
        Win32::{
            Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS},
            System::Registry::*,
        },
        core::w,
    };
    let mut val = 0u32;
    let mut size = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            w!("SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock"),
            w!("AllowDevelopmentWithoutDevLicense"),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut val as *mut u32).cast()),
            Some(&mut size),
        )
    };
    match status {
        ERROR_SUCCESS => Some(val == 1),
        ERROR_FILE_NOT_FOUND => Some(false),
        _ => None,
    }
}

#[cfg(any(windows, test))]
fn hvci_from_code_integrity_options(options: u32) -> bool {
    const CODEINTEGRITY_OPTION_HVCI_KMCI_ENABLED: u32 = 0x0000_0400;
    options & CODEINTEGRITY_OPTION_HVCI_KMCI_ENABLED != 0
}

#[cfg(windows)]
fn read_hklm_dword(subkey: windows::core::PCWSTR, name: windows::core::PCWSTR) -> Option<u32> {
    use windows::Win32::System::Registry::*;

    let mut value = 0u32;
    let mut size = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            subkey,
            name,
            RRF_RT_REG_DWORD,
            None,
            Some((&mut value as *mut u32).cast()),
            Some(&mut size),
        )
    };
    status.is_ok().then_some(value)
}

#[cfg(windows)]
fn query_hvci_enabled() -> Option<bool> {
    use windows::{
        Wdk::System::SystemInformation::{
            NtQuerySystemInformation, SystemCodeIntegrityInformation,
        },
        core::w,
    };

    #[repr(C)]
    struct SystemCodeIntegrityInfo {
        length: u32,
        code_integrity_options: u32,
    }

    let mut info = SystemCodeIntegrityInfo {
        length: std::mem::size_of::<SystemCodeIntegrityInfo>() as u32,
        code_integrity_options: 0,
    };
    let status = unsafe {
        NtQuerySystemInformation(
            SystemCodeIntegrityInformation,
            (&mut info as *mut SystemCodeIntegrityInfo).cast(),
            info.length,
            std::ptr::null_mut(),
        )
    };
    if status.0 >= 0 {
        return Some(hvci_from_code_integrity_options(
            info.code_integrity_options,
        ));
    }
    read_hklm_dword(
        w!(r"SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity"),
        w!("Enabled"),
    )
    .map(|value| value == 1)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn hypervisor_present() -> bool {
    const CPUID_1_ECX_HYPERVISOR_PRESENT: u32 = 1 << 31;
    core::arch::x86_64::__cpuid(1).ecx & CPUID_1_ECX_HYPERVISOR_PRESENT != 0
}

#[cfg(all(windows, not(target_arch = "x86_64")))]
fn hypervisor_present() -> bool {
    true
}

#[cfg(any(windows, test))]
fn resolve_vbs_state(
    hvci: Option<bool>,
    reg_vbs: Option<bool>,
    hypervisor_present: bool,
) -> Option<bool> {
    if hvci == Some(true) {
        Some(true)
    } else if !hypervisor_present {
        Some(false)
    } else {
        reg_vbs
    }
}

#[cfg(windows)]
fn query_vbs_enabled(hvci_enabled: Option<bool>) -> Option<bool> {
    use windows::core::w;

    let reg_vbs = read_hklm_dword(
        w!(r"SYSTEM\CurrentControlSet\Control\DeviceGuard"),
        w!("EnableVirtualizationBasedSecurity"),
    )
    .map(|value| value == 1);
    resolve_vbs_state(hvci_enabled, reg_vbs, hypervisor_present())
}

#[cfg(any(windows, test))]
fn is_power_saver_guid(guid: u128) -> bool {
    const GUID_MAX_POWER_SAVINGS: u128 = 0xa1841308_3541_4fab_bc81_f71556f20b4a;
    guid == GUID_MAX_POWER_SAVINGS
}

#[cfg(windows)]
fn query_power_saver_active() -> Option<bool> {
    use windows::{
        Win32::{
            Foundation::{HLOCAL, LocalFree},
            System::Power::PowerGetActiveScheme,
        },
        core::GUID,
    };

    struct ActiveScheme(*mut GUID);
    impl Drop for ActiveScheme {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = LocalFree(Some(HLOCAL(self.0.cast())));
                }
            }
        }
    }

    let mut scheme = ActiveScheme(std::ptr::null_mut());
    let status = unsafe { PowerGetActiveScheme(None, &mut scheme.0) };
    if !status.is_ok() {
        return None;
    }
    // On success, a non-null pointer refers to a GUID that the guard will free.
    unsafe { scheme.0.as_ref() }.map(|guid| is_power_saver_guid(guid.to_u128()))
}

#[cfg(windows)]
pub fn hardware() -> Hardware {
    use windows::{
        Win32::{
            Foundation::{LPARAM, RECT},
            Graphics::{Dxgi::Common::*, Dxgi::*, Gdi::*},
        },
        core::{BOOL, Interface, PCWSTR},
    };
    fn name(w: &[u16]) -> String {
        String::from_utf16_lossy(&w[..w.iter().position(|x| *x == 0).unwrap_or(w.len())])
    }
    let hvci_enabled = query_hvci_enabled();
    let mut hw = Hardware {
        ram_mib: memory_mib(),
        pagefile_mib: pagefile_mib(),
        hags_enabled: query_hags_enabled(),
        is_windows_11_or_newer: is_windows_11_or_newer(),
        developer_mode: query_developer_mode(),
        hvci_enabled,
        vbs_enabled: query_vbs_enabled(hvci_enabled),
        power_saver_active: query_power_saver_active(),
        dualsense_connected: query_dualsense_connected(),
        ..Default::default()
    };

    // Map device name (e.g. \\.\DISPLAY1) -> HDR capability from DXGI Output6
    let mut hdr_by_device: Map<bool> = Map::new();
    unsafe {
        if let Ok(f) = CreateDXGIFactory1::<IDXGIFactory6>() {
            // Platform support for variable-refresh presentation. DXGI does not
            // expose a per-monitor VRR range through the output descriptor.
            let mut tearing = BOOL(0);
            hw.vrr_supported = f
                .CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&mut tearing as *mut BOOL).cast(),
                    std::mem::size_of::<BOOL>() as u32,
                )
                .ok()
                .map(|()| tearing.as_bool());
            if let Ok(a) = f.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                0,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) && let Ok(d) = a.GetDesc1()
                && d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0
            {
                let gpu_name = name(&d.Description);
                hw.vendor = Some(d.VendorId);
                hw.dedicated_mib = Some(d.DedicatedVideoMemory >> 20);
                hw.vram_budget_mib = a.cast::<IDXGIAdapter3>().ok().and_then(|a3| {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                        .ok()
                        .map(|()| (info.Budget >> 20) as usize)
                        .filter(|&mib| mib > 0)
                });
                hw.gpu_arch = detect_gpu_arch(Some(d.VendorId), Some(&gpu_name)).map(Into::into);
                hw.gpu = Some(gpu_name);
                if hw.vendor == Some(0x10de) {
                    // The version the adapter itself runs, as the engine reads it.
                    hw.driver_version = a
                        .CheckInterfaceSupport(&IDXGIDevice::IID)
                        .ok()
                        .and_then(|umd| nvidia_driver_from_umd(umd as u64));
                }
            }
            for i in 0..16 {
                let Ok(a) = f.EnumAdapters1(i) else { break };
                for j in 0..16 {
                    let Ok(o) = a.EnumOutputs(j) else { break };
                    if let Ok(d) = o.GetDesc()
                        && d.AttachedToDesktop.as_bool()
                    {
                        let dev = name(&d.DeviceName).to_ascii_uppercase();
                        let hdr = o
                            .cast::<IDXGIOutput6>()
                            .ok()
                            .and_then(|o6| o6.GetDesc1().ok())
                            .map(|d1| d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
                        if let Some(hdr) = hdr {
                            hdr_by_device.insert(dev, hdr);
                        }
                    }
                }
            }
        }
    }
    if hw.vendor == Some(0x10de) && hw.driver_version.is_none() {
        hw.driver_version = registry_nvidia_driver_version();
    }

    // Enumerate ALL monitors via EnumDisplayMonitors + EnumDisplaySettingsW
    unsafe extern "system" fn enum_proc(
        hmon: HMONITOR,
        _: HDC,
        _: *mut RECT,
        data: LPARAM,
    ) -> BOOL {
        let list = unsafe { &mut *(data.0 as *mut Vec<(String, String, bool, u32, u32, u32)>) };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        if unsafe { GetMonitorInfoW(hmon, &mut info.monitorInfo as *mut MONITORINFO).as_bool() } {
            let dev_len = info
                .szDevice
                .iter()
                .position(|c| *c == 0)
                .unwrap_or(info.szDevice.len());
            let device = String::from_utf16_lossy(&info.szDevice[..dev_len]);
            let primary = (info.monitorInfo.dwFlags & 1) != 0; // MONITORINFOF_PRIMARY
            let mut mode = DEVMODEW {
                dmSize: std::mem::size_of::<DEVMODEW>() as u32 as u16,
                ..Default::default()
            };
            if unsafe {
                EnumDisplaySettingsW(
                    PCWSTR(info.szDevice.as_ptr()),
                    ENUM_CURRENT_SETTINGS,
                    &mut mode,
                )
                .as_bool()
            } && mode.dmPelsWidth > 0
                && mode.dmPelsHeight > 0
            {
                let mut disp = DISPLAY_DEVICEW {
                    cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32,
                    ..Default::default()
                };
                let friendly = if unsafe {
                    EnumDisplayDevicesW(PCWSTR(info.szDevice.as_ptr()), 0, &mut disp, 0).as_bool()
                } {
                    let len = disp
                        .DeviceString
                        .iter()
                        .position(|c| *c == 0)
                        .unwrap_or(disp.DeviceString.len());
                    let s = String::from_utf16_lossy(&disp.DeviceString[..len]);
                    if s.trim().is_empty() {
                        device.clone()
                    } else {
                        s
                    }
                } else {
                    device.clone()
                };
                list.push((
                    device,
                    friendly,
                    primary,
                    mode.dmPelsWidth,
                    mode.dmPelsHeight,
                    mode.dmDisplayFrequency.max(1),
                ));
            }
        }
        BOOL(1)
    }

    let mut raw_monitors: Vec<(String, String, bool, u32, u32, u32)> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(enum_proc),
            LPARAM((&mut raw_monitors as *mut Vec<_>) as isize),
        );
    }
    // Sort primary first, then by device name for deterministic 1..N indexing.
    raw_monitors.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    for (idx, (device, friendly, primary, width, height, refresh)) in
        raw_monitors.into_iter().enumerate()
    {
        let hdr_capable = hdr_by_device.get(&device.to_ascii_uppercase()).copied();
        let mon = MonitorInfo {
            index: (idx + 1) as u32,
            device: device.clone(),
            name: friendly,
            width,
            height,
            refresh,
            primary,
            hdr_capable,
        };
        if primary || hw.monitor.is_none() {
            hw.monitor = Some(device);
            hw.resolution = Some(mon.resolution_string());
            if refresh > 1 {
                hw.refresh = Some(refresh);
            }
        }
        hw.monitors.push(mon);
    }
    hw
}

#[cfg(not(windows))]
pub fn hardware() -> Hardware {
    let mut h = Hardware {
        ram_mib: memory_mib(),
        pagefile_mib: pagefile_mib(),
        ..Default::default()
    };
    for i in 0..16 {
        let d = PathBuf::from(format!("/sys/class/drm/card{i}/device"));
        if let Ok(s) = fs::read_to_string(d.join("vendor")) {
            let mib = fs::read_to_string(d.join("mem_info_vram_total"))
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|b| b >> 20);
            if h.vendor.is_none() || mib > h.dedicated_mib {
                h.vendor = u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
                h.dedicated_mib = mib;
                h.gpu = fs::read_to_string(d.join("product_name"))
                    .ok()
                    .map(|s| s.trim().to_owned());
                h.gpu_arch = detect_gpu_arch(h.vendor, h.gpu.as_deref()).map(Into::into);
            }
        }
    }
    if let Ok(nodes) = fs::read_dir("/sys/class/drm") {
        for n in nodes.flatten() {
            if fs::read_to_string(n.path().join("status")).is_ok_and(|v| v.trim() == "connected") {
                h.monitor = Some(n.file_name().to_string_lossy().into_owned());
                break;
            }
        }
    }
    h
}

#[derive(Debug, PartialEq)]
struct MetadataStamp {
    id: (u64, u64),
    size: u64,
    modified: std::time::SystemTime,
}
fn stamp(path: &Path) -> Result<Option<MetadataStamp>> {
    clean(path)?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let md = path.metadata()?;
    #[cfg(unix)]
    let id = {
        use std::os::unix::fs::MetadataExt;
        (md.dev(), md.ino())
    };
    #[cfg(windows)]
    let id = {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
        let f = fs::File::open(path)?;
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        unsafe {
            GetFileInformationByHandle(HANDLE(f.as_raw_handle()), &mut info)?;
        }
        (
            info.dwVolumeSerialNumber as u64,
            ((info.nFileIndexHigh as u64) << 32) | info.nFileIndexLow as u64,
        )
    };
    Ok(Some(MetadataStamp {
        id,
        size: md.len(),
        modified: md.modified()?,
    }))
}
#[derive(Default)]
pub struct InstallStamp(Vec<(PathBuf, Option<MetadataStamp>)>);
impl InstallStamp {
    fn capture(root: &Path, files: &Map<String>, extra: &[&str]) -> Result<Self> {
        let mut paths = std::collections::BTreeSet::new();
        for name in files
            .keys()
            .map(String::as_str)
            .chain(extra.iter().copied())
        {
            paths.insert(inside(root, Path::new(name))?);
        }
        let mut files = Vec::new();
        for p in paths {
            files.push((p.clone(), stamp(&p)?));
        }
        Ok(Self(files))
    }
    pub fn unchanged(&self) -> Result<bool> {
        for (p, old) in &self.0 {
            if stamp(p)? != *old {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
pub struct Release {
    pub stamp: InstallStamp,
    pub image: Option<fs::File>,
    pub profile_image: Option<fs::File>,
    pub exe: PathBuf,
    pub hash: String,
    pub version: String,
    pub catalog: Catalog,
    pub rules: Conflicts,
    pub paths: Map<String>,
    pub console: String,
    pub legacy: bool,
    pub is_v07: bool,
    pub cpu_variant: String,
    pub version_info: Option<VersionManifest>,
    pub custom_binary_bypass: bool,
    pub target: LaunchTarget,
}
impl Release {
    pub fn launch_target(&self) -> LaunchTarget {
        self.target
    }
}
pub enum Inventory {
    Verified(Box<Release>),
    ReadOnly(String),
}
pub fn discover(root: &Path) -> Inventory {
    match verify(root) {
        Ok(v) => Inventory::Verified(Box::new(v)),
        Err(e) => Inventory::ReadOnly(format!("{e:#}")),
    }
}

/// Resolve the CPU binary leaf (`larp-znver5.exe`, `larp-alderlake.exe`, or `larp.exe`)
/// and variant name (`"znver5"`, `"alderlake"`, `"x86-64-v3"`).
pub fn resolve_cpu_variant_choice(
    override_val: Option<&str>,
    probed: Option<&str>,
    has_znver5: bool,
    has_alderlake: bool,
    force_v3: bool,
) -> (&'static str, &'static str) {
    if force_v3 {
        return ("larp.exe", "x86-64-v3");
    }
    let choice = override_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| probed.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or("x86-64-v3")
        .to_ascii_lowercase();
    match choice.as_str() {
        "znver5" if has_znver5 => ("larp-znver5.exe", "znver5"),
        "alderlake" if has_alderlake => ("larp-alderlake.exe", "alderlake"),
        _ => ("larp.exe", "x86-64-v3"),
    }
}

/// Probe `bin/larp.exe cpu-variant` (bounded timeout) to pick among `znver5`, `alderlake`, `x86-64-v3`.
/// Safely returns `None` on non-Windows or if the probe fails/times out (falling back to `larp.exe`).
pub fn probe_cpu_variant_from_binary(root: &Path) -> Option<String> {
    let tool = root.join("bin/larp.exe");
    if !tool.is_file() {
        return None;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = std::process::Command::new(&tool);
        cmd.current_dir(root)
            .arg("cpu-variant")
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let Ok(mut child) = cmd.spawn() else {
            return None;
        };
        let Ok(status) = crate::nv_heap::bounded(&mut child, std::time::Duration::from_secs(5))
        else {
            return None;
        };
        if !status.success() {
            return None;
        }
        let mut text = String::new();
        if let Some(out) = child.stdout.take() {
            let _ = out.take(1024).read_to_string(&mut text);
        }
        parse_cpu_variant_output(&text)
    }
    #[cfg(not(windows))]
    {
        let _ = (root, tool);
        None
    }
}

pub fn parse_cpu_variant_output(output: &str) -> Option<String> {
    let token = output.lines().find_map(|l| {
        let t = l.trim().to_ascii_lowercase();
        (!t.is_empty()).then_some(t)
    })?;
    match token.as_str() {
        "znver5" | "alderlake" | "x86-64-v3" => Some(token),
        _ => None,
    }
}

fn cpu_variant_override(root: &Path) -> Option<String> {
    if let Ok(cfg) = store::load_lmb(root)
        && let Some(v) = cfg
            .overrides
            .get("LARP_CPU_VARIANT")
            .filter(|s| !s.trim().is_empty())
    {
        return Some(v.trim().to_string());
    }
    if let Ok(env) = frontier::env_file(root)
        && let Some(v) = env.get("LARP_CPU_VARIANT").filter(|s| !s.trim().is_empty())
    {
        return Some(v.trim().to_string());
    }
    std::env::var("LARP_CPU_VARIANT")
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub(crate) fn amd_display_family(vendor: &[u8; 12], signature: u32) -> Option<u32> {
    if vendor != b"AuthenticAMD" {
        return None;
    }
    let base = (signature >> 8) & 0xf;
    Some(if base == 0xf {
        base + ((signature >> 20) & 0xff)
    } else {
        base
    })
}

/// Pure CPUID check for the hosted Zen 5 or newer binary fallback.
pub fn is_amd_zen5_signature(vendor: &[u8; 12], leaf1_eax: u32, avx512_supported: bool) -> bool {
    avx512_supported && amd_display_family(vendor, leaf1_eax).is_some_and(|family| family >= 0x1a)
}

#[cfg(target_arch = "x86_64")]
pub fn zen() -> bool {
    let cpu = crate::cpu_features::CpuFeatures::detect();
    cpu.amd_family().is_some_and(|family| family >= 0x1a) && cpu.runs_znver5_code()
}

#[cfg(not(target_arch = "x86_64"))]
pub fn zen() -> bool {
    false
}

pub fn select_cpu_binary(root: &Path, force_v3: bool) -> (PathBuf, &'static str, &'static str) {
    let has_znver5 = root.join("bin/larp-znver5.exe").is_file();
    let has_alderlake = root.join("bin/larp-alderlake.exe").is_file();
    let ovr = cpu_variant_override(root);
    let probed = if force_v3 || ovr.is_some() || (!has_znver5 && !has_alderlake) {
        None
    } else {
        probe_cpu_variant_from_binary(root)
            .or_else(|| (has_znver5 && zen()).then(|| "znver5".into()))
    };
    let (leaf, variant) = resolve_cpu_variant_choice(
        ovr.as_deref(),
        probed.as_deref(),
        has_znver5,
        has_alderlake,
        force_v3,
    );
    (root.join("bin").join(leaf), leaf, variant)
}

#[cfg(test)]
fn prefer_zen(ini: &Map<String>, process: Option<String>, detected: bool) -> bool {
    let ovr = ini.get("LARP_CPU_VARIANT").cloned().or(process);
    let probed = if detected { Some("znver5") } else { None };
    resolve_cpu_variant_choice(ovr.as_deref(), probed, true, false, false).1 == "znver5"
}

fn open_read_guard(path: &Path) -> Result<(fs::File, String)> {
    clean(path)?;
    ensure!(path.is_file(), "Missing {}", path.display());
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1);
    }
    let mut f = options.open(path)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok((f, format!("{:x}", h.finalize())))
}

pub fn verify(root: &Path) -> Result<Release> {
    verify_with_options(root, false)
}

pub fn verify_with_options(root: &Path, force_v3: bool) -> Result<Release> {
    let mut r = verify_for_launch_with_options(root, force_v3)?;
    r.image.take();
    r.profile_image.take();
    Ok(r)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn verify_for_launch(root: &Path) -> Result<Release> {
    verify_for_launch_with_options(root, false)
}

fn parse_env_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Returns `true` ONLY when the user explicitly opted into custom/patched `larp.exe` bypass
/// via `LARP_ALLOW_CUSTOM_EXE=1` or `[launcher] allow_custom_binary = true` in `lmb.toml`.
pub fn allow_custom_binary(root: &Path) -> bool {
    if std::env::var("LARP_ALLOW_CUSTOM_EXE")
        .ok()
        .is_some_and(|v| parse_env_truthy(&v))
    {
        return true;
    }
    if let Ok(cfg) = store::load_lmb(root) {
        if cfg.launcher.allow_custom_binary {
            return true;
        }
        if cfg
            .overrides
            .get("LARP_ALLOW_CUSTOM_EXE")
            .is_some_and(|v| parse_env_truthy(v))
        {
            return true;
        }
    }
    false
}

pub(crate) fn verify_for_launch_with_options(root: &Path, force_v3: bool) -> Result<Release> {
    let base = resolved_root(root)?;
    let root = base.as_path();
    inside(root, Path::new("bin"))?;
    if launch_target(root) == LaunchTarget::NativeDirect {
        return verify_native(root);
    }
    let allow_custom = allow_custom_binary(root);
    let mut custom_binary_bypass = false;
    let manifest = root.join("launcher-manifest.json");
    if manifest.try_exists()? {
        let signed = option_env!("LARP_RELEASE_KEY_HEX").and_then(|key| {
            if !larp_settings::hash(key) {
                return None;
            }
            let mut pin = [0u8; 32];
            for (i, k) in pin.iter_mut().enumerate() {
                *k = u8::from_str_radix(&key[2 * i..2 * i + 2], 16).ok()?;
            }
            Some(verify_signed(root, &pin))
        });
        match signed {
            Some(Ok(rel)) => return Ok(rel),
            Some(Err(_)) | None if allow_custom => {
                custom_binary_bypass = true;
            }
            Some(Err(e)) => return Err(e),
            None => bail!("no production release key configured"),
        }
    }
    let version_info = match read_version_manifest(root) {
        Ok(v) => v,
        Err(_) if allow_custom => {
            custom_binary_bypass = true;
            VersionManifest {
                version: "v0.8.0-custom".into(),
                ..Default::default()
            }
        }
        Err(e) => return Err(e),
    };
    let compat = legacy::check_engine_version(&version_info.version);
    let is_v07 = match compat {
        EngineCompat::V09(_) | EngineCompat::V08(_) | EngineCompat::V07(_) => true,
        EngineCompat::V06Legacy(_) => false,
        EngineCompat::Unsupported(_) if allow_custom => {
            custom_binary_bypass = true;
            true
        }
        EngineCompat::Unsupported(_) => bail!("{}", legacy::REQUIREMENT),
    };
    let l = legacy::load_for(&version_info.version)?;
    let (exe, leaf, variant) = select_cpu_binary(root, force_v3);
    let stamp = InstallStamp::capture(
        root,
        &Map::new(),
        &[
            "launcher-manifest.json",
            "bin/version.json",
            "bin/larp.exe",
            "bin/larp-znver5.exe",
            "bin/larp-alderlake.exe",
            "lmb.toml",
            "env.ini",
        ],
    )?;
    let (image_file, hash) =
        open_read_guard(&exe).with_context(|| format!("Cannot verify bin/{leaf}"))?;
    let profile_image = if leaf != "larp.exe" && root.join("bin/larp.exe").is_file() {
        Some(open_read_guard(&root.join("bin/larp.exe"))?.0)
    } else {
        None
    };
    ensure!(stamp.unchanged()?, "Build changed during verification");
    Ok(Release {
        stamp,
        image: Some(image_file),
        profile_image,
        exe,
        hash,
        version: version_info.version.clone(),
        catalog: l.catalog,
        rules: l.rules,
        paths: l.plan.paths,
        console: "series-x".into(),
        legacy: true,
        is_v07,
        cpu_variant: variant.into(),
        version_info: Some(version_info),
        custom_binary_bypass,
        target: LaunchTarget::Hosted,
    })
}

fn verify_native(root: &Path) -> Result<Release> {
    use native_setup::{GENERATIONS, JOURNAL_FILE, NativeNames, TOOLS_DIR};
    let names = NativeNames::of_install(root);
    let exe = root.join(names.exe);
    ensure!(
        exe.is_file(),
        "The game has not been set up yet. Open the launcher and run setup"
    );
    let version_info = if root.join(native_setup::RELEASE_MANIFEST).try_exists()?
        || root.join("bin/version.json").try_exists()?
    {
        read_version_manifest(root)?
    } else {
        VersionManifest {
            version: concat!("v", env!("CARGO_PKG_VERSION")).into(),
            ..Default::default()
        }
    };
    ensure!(
        legacy::check_engine_version(&version_info.version).is_native(),
        "{}",
        legacy::REQUIREMENT
    );
    let staged: Vec<String> = GENERATIONS
        .into_iter()
        .flat_map(|names| [names.hal, names.runtime, names.znver5_runtime])
        .map(|name| format!("{TOOLS_DIR}/{name}"))
        .collect();
    let mut watched = vec![
        names.exe,
        names.hal,
        names.runtime,
        names.manifest,
        names.manifest_sha,
        JOURNAL_FILE,
        native_setup::RELEASE_MANIFEST,
        "bin/version.json",
        "lmb.toml",
        "env.ini",
    ];
    watched.extend(staged.iter().map(String::as_str));
    let stamp = InstallStamp::capture(root, &Map::new(), &watched)?;
    native_setup::check_ready(root)?;
    let (image, hash) =
        open_read_guard(&exe).with_context(|| format!("Cannot verify {}", names.exe))?;
    let l = legacy::load_for(&version_info.version)?;
    ensure!(stamp.unchanged()?, "Build changed during verification");
    Ok(Release {
        stamp,
        image: Some(image),
        profile_image: None,
        exe,
        hash,
        version: version_info.version.clone(),
        catalog: l.catalog,
        rules: l.rules,
        paths: l.plan.paths,
        console: "series-x".into(),
        legacy: true,
        is_v07: true,
        cpu_variant: "native".into(),
        version_info: Some(version_info),
        custom_binary_bypass: false,
        target: LaunchTarget::NativeDirect,
    })
}

pub fn verify_signed(root: &Path, pin: &[u8; 32]) -> Result<Release> {
    let m = Manifest::signed(
        &read(&root.join("launcher-manifest.json"), 4 << 20)?,
        &read(&root.join("launcher-manifest.json.sig"), 64)?,
        pin,
        &["run-v1"],
    )?;
    let is_v07 = match legacy::check_engine_version(&m.release) {
        EngineCompat::V09(_) | EngineCompat::V08(_) | EngineCompat::V07(_) => true,
        EngineCompat::V06Legacy(_) => false,
        EngineCompat::Unsupported(_) => bail!("{}", legacy::REQUIREMENT),
    };
    let stamp = InstallStamp::capture(
        root,
        &m.files,
        &[
            "launcher-manifest.json",
            "launcher-manifest.json.sig",
            "lmb.toml",
            "env.ini",
        ],
    )?;
    let (_, _, detected_variant) = select_cpu_binary(root, false);
    let variant = if m.binaries.contains_key(detected_variant) {
        detected_variant
    } else {
        "x86-64-v3"
    };
    let b = m.binaries.get(variant).context("unsupported CPU")?;
    ensure!(
        m.files.get(&b.path) == Some(&b.sha256),
        "missing binary pin"
    );
    let image = Some(pinned(&inside(root, Path::new(&b.path))?, &b.sha256)?);
    for (p, h) in &m.files {
        if p != &b.path {
            ensure!(sha(&inside(root, Path::new(p))?)? == *h, "changed {p}")
        }
    }
    let sidecar = |s: &str| read(&inside(root, Path::new(s))?, 4 << 20);
    let catalog: Catalog = parse(&sidecar(&m.catalog.schema)?)?;
    let rules: Conflicts = parse(&sidecar(&m.catalog.conflicts)?)?;
    ensure!(catalog.release == m.release && catalog.commit == m.commit);
    catalog.validate()?;
    catalog.rules(&rules)?;
    for p in m.catalog.presets {
        catalog.preset(&parse::<Preset>(&sidecar(&p)?)?)?
    }
    ensure!(stamp.unchanged()?, "Build changed during verification");
    let mut paths = legacy::load()?.plan.paths;
    paths.remove("LARP_SCREENSHOTS");
    paths.insert("LARP_DATA_DIR".into(), m.paths.data);
    paths.insert("LARP_CACHE_DIR".into(), m.paths.cache_default);
    Ok(Release {
        stamp,
        image,
        profile_image: None,
        exe: root.join(&b.path),
        hash: b.sha256.clone(),
        version: m.release,
        catalog,
        rules,
        paths,
        console: m.launch.console,
        legacy: false,
        is_v07,
        cpu_variant: variant.into(),
        version_info: None,
        custom_binary_bypass: false,
        target: LaunchTarget::Hosted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gtx_16_series_is_never_classified_as_an_rtx_architecture() {
        for gpu in [
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1650 Ti with Max-Q Design",
            "NVIDIA GeForce GTX 1650 SUPER",
            "NVIDIA GeForce GTX 1660",
            "NVIDIA GeForce GTX 1660 Ti",
            "NVIDIA GeForce GTX 1660 SUPER",
            "NVIDIA GeForce GTX 1080 Ti",
        ] {
            assert_eq!(detect_gpu_arch(Some(0x10de), Some(gpu)), None, "{gpu}");
            let hw = Hardware {
                vendor: Some(0x10de),
                gpu: Some(gpu.into()),
                ..Default::default()
            };
            assert_eq!(hw.vendor_name(), "nvidia", "{gpu}");
            assert_eq!(hw.arch_name(), "unknown", "{gpu}");
            for stale in ["turing", "ampere", "ada", "blackwell"] {
                let recorded = Hardware {
                    gpu_arch: Some(stale.into()),
                    ..hw.clone()
                };
                assert_eq!(recorded.arch_name(), "unknown", "{gpu} {stale}");
            }
        }
        assert_eq!(
            detect_gpu_arch(Some(0x10de), Some("NVIDIA GeForce GTX 1650 (Turing)")),
            None
        );
        let nameless = Hardware {
            vendor: Some(0x10de),
            gpu_arch: Some("turing".into()),
            ..Default::default()
        };
        assert_eq!(nameless.arch_name(), "turing");
        for (gpu, arch) in [
            ("NVIDIA GeForce RTX 2060", "turing"),
            ("NVIDIA GeForce RTX 2080 Ti", "turing"),
            ("NVIDIA GeForce RTX 3080", "ampere"),
            ("NVIDIA GeForce RTX 4070", "ada"),
            ("NVIDIA GeForce RTX 5090", "blackwell"),
        ] {
            assert_eq!(
                detect_gpu_arch(Some(0x10de), Some(gpu)),
                Some(arch),
                "{gpu}"
            );
        }
    }

    #[test]
    fn hvci_code_integrity_options_require_the_kernel_enforcement_bit() {
        assert!(hvci_from_code_integrity_options(0x0400));
        assert!(hvci_from_code_integrity_options(0x0c01));
        assert!(!hvci_from_code_integrity_options(0));
        assert!(!hvci_from_code_integrity_options(0x0801));
    }

    #[test]
    fn vbs_registry_policy_is_ignored_while_no_hypervisor_is_running() {
        assert_eq!(
            resolve_vbs_state(Some(false), Some(true), false),
            Some(false)
        );
        assert_eq!(resolve_vbs_state(None, Some(true), false), Some(false));
        assert_eq!(resolve_vbs_state(None, None, false), Some(false));
    }

    #[test]
    fn vbs_follows_the_registry_policy_under_a_running_hypervisor() {
        assert_eq!(resolve_vbs_state(Some(false), Some(true), true), Some(true));
        assert_eq!(resolve_vbs_state(None, Some(true), true), Some(true));
        assert_eq!(
            resolve_vbs_state(Some(false), Some(false), true),
            Some(false)
        );
        assert_eq!(resolve_vbs_state(Some(false), None, true), None);
    }

    #[test]
    fn running_hvci_reports_vbs_whatever_the_registry_and_cpuid_say() {
        for reg_vbs in [None, Some(false), Some(true)] {
            for hypervisor_present in [false, true] {
                assert_eq!(
                    resolve_vbs_state(Some(true), reg_vbs, hypervisor_present),
                    Some(true),
                    "reg_vbs={reg_vbs:?} hypervisor_present={hypervisor_present}"
                );
            }
        }
    }

    #[test]
    fn only_the_power_saver_scheme_guid_matches() {
        assert!(is_power_saver_guid(0xa1841308_3541_4fab_bc81_f71556f20b4a));
        assert!(!is_power_saver_guid(0x381b4222_f694_41f0_9685_ff5bb260df2e));
        assert!(!is_power_saver_guid(0x8c5e7fda_e8bf_4a96_9a85_a6e23a8c635c));
    }

    #[test]
    fn title_manifest_beats_existing_data_and_accepts_exe_hints() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let game = d.path().join("title");
        fs::create_dir_all(root.join("data/1234ABCD"))?;
        fs::create_dir(&game)?;
        let exe = game.join("title.exe");
        fs::write(&exe, [])?;
        let config = game.join("MicrosoftGame.config");
        fs::write(&config, "<Game><TitleId>1a2b3c4d</TitleId></Game>")?;
        assert_eq!(title_id(&root, Some(&game)), "1A2B3C4D");
        fs::write(
            d.path().join("game-dir.txt"),
            exe.to_string_lossy().as_bytes(),
        )?;
        assert_eq!(title_id(&root, None), "1A2B3C4D");
        fs::write(&config, "<TITLEID>  abcd1234\n</titleid>")?;
        fs::write(root.join("game-dir.txt"), game.to_string_lossy().as_bytes())?;
        assert_eq!(title_id(&root, None), "ABCD1234");
        fs::write(config, "<TitleId>123456789</TitleId>")?;
        assert_eq!(title_id(&root, Some(&exe)), "1234ABCD");
        Ok(())
    }

    #[test]
    fn data_fallback_only_considers_eight_hex_directories() -> Result<()> {
        let d = tempfile::tempdir()?;
        let data = d.path().join("data");
        for name in ["cache", "logs", "1234567", "123456789", "GGGGGGGG"] {
            fs::create_dir_all(data.join(name))?;
        }
        fs::write(data.join("00000001"), [])?;
        assert_eq!(title_id(d.path(), None), "00000000");
        fs::create_dir(data.join("deadbeef"))?;
        assert_eq!(title_id(d.path(), None), "DEADBEEF");
        fs::create_dir(data.join("1234abcd"))?;
        assert_eq!(title_id(d.path(), None), "1234ABCD");
        Ok(())
    }

    #[test]
    fn target_selection() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        let dir = r.join("gdk-title");
        let exe = dir.join("title.exe");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&exe, b"x").unwrap();
        fs::write(r.join("game-dir.txt"), exe.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(game(r, &[], &[]), Some(exe.clone()));

        fs::write(dir.join("LarpHelper.exe"), []).unwrap();
        assert_eq!(resolve_executable(&dir), Some(exe.clone()));
        fs::write(dir.join("helper.exe"), b"y").unwrap();
        assert_eq!(resolve_executable(&dir), None);
        fs::write(
            dir.join("MicrosoftGame.config"),
            r#"<Game><ExecutableList><Executable Name="title.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();
        fs::write(r.join("game-dir.txt"), dir.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(game(r, &[], &[]), Some(exe));
    }

    #[test]
    fn a_missing_or_foreign_game_dir_asks_for_the_folder_or_uses_the_real_game() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("launcher");
        fs::create_dir(&root)?;
        fs::write(root.join("larp-launcher.exe"), [])?;
        fs::write(root.join("unins000.exe"), [])?;
        let unrelated = d.path().join("unrelated");
        fs::create_dir(&unrelated)?;
        fs::write(unrelated.join("tool.exe"), [])?;
        let absent = d.path().join("not on this pc");
        let configs = [
            (None, false),
            (Some(""), false),
            (absent.to_str(), true),
            (unrelated.to_str(), true),
        ];
        let write = |game_dir: Option<&str>| -> Result<()> {
            let line = game_dir.map_or(String::new(), |dir| format!("game_dir = '{dir}'\n"));
            Ok(fs::write(
                root.join("lmb.toml"),
                format!("[meta]\nsetup_done = true\n{line}"),
            )?)
        };
        for (game_dir, configured) in configs {
            write(game_dir)?;
            assert_eq!(
                game_to_launch(&root, &[], &[]),
                Err(GameFolderMissing { configured }),
                "{game_dir:?}"
            );
        }

        let xbox = d.path().join("drive/XboxGames");
        let content = xbox.join("Title/Content");
        fs::create_dir_all(&content)?;
        let exe = content.join("title.exe");
        fs::write(&exe, [])?;
        fs::write(
            content.join("MicrosoftGame.config"),
            r#"<Game><ExecutableList><Executable Name="title.exe"/></ExecutableList></Game>"#,
        )?;
        for (game_dir, _) in configs {
            write(game_dir)?;
            assert_eq!(
                game_to_launch(&root, &[], std::slice::from_ref(&xbox)),
                Ok(exe.clone()),
                "{game_dir:?}"
            );
        }
        write(content.to_str())?;
        assert_eq!(game_to_launch(&root, &[], &[]), Ok(exe));
        Ok(())
    }

    #[test]
    fn auto_discovers_sibling_xbox_and_steam_gdk_titles() -> Result<()> {
        let d = tempfile::tempdir()?;
        let launcher_root = d.path().join("lmb-v070");
        let xbox_content = d.path().join("XboxGames/MyGame/Content");
        fs::create_dir_all(&launcher_root)?;
        fs::create_dir_all(&xbox_content)?;
        let exe = xbox_content.join("MyGame.exe");
        fs::write(&exe, b"pe")?;
        fs::write(
            xbox_content.join("MicrosoftGame.config"),
            r#"<Game><TitleId>AABBCCDD</TitleId><ExecutableList><Executable Name="MyGame.exe"/></ExecutableList></Game>"#,
        )?;
        let discovered = auto_discover_titles(&launcher_root, &[], &[]);
        assert_eq!(discovered, vec![xbox_content.clone()]);
        assert_eq!(game(&launcher_root, &[], &[]), Some(exe));
        Ok(())
    }

    #[test]
    fn discovers_titles_under_supplied_xbox_roots_only() -> Result<()> {
        let d = tempfile::tempdir()?;
        let launcher_root = d.path().join("install/lmb-v070");
        fs::create_dir_all(&launcher_root)?;
        let title = |base: &str| -> Result<PathBuf> {
            let content = d.path().join(base).join("XboxGames/Title/Content");
            fs::create_dir_all(&content)?;
            fs::write(content.join("Title.exe"), b"pe")?;
            fs::write(
                content.join("MicrosoftGame.config"),
                r#"<Game><ExecutableList><Executable Name="Title.exe"/></ExecutableList></Game>"#,
            )?;
            Ok(content)
        };
        let listed = title("drive-d")?;
        title("drive-e")?;
        let xbox = [
            d.path().join("drive-d/XboxGames"),
            d.path().join("drive-missing/XboxGames"),
        ];
        assert_eq!(
            auto_discover_titles(&launcher_root, &[], &[]),
            Vec::<PathBuf>::new()
        );
        assert_eq!(game(&launcher_root, &[], &[]), None);
        assert_eq!(
            auto_discover_titles(&launcher_root, &[], &xbox),
            vec![listed.clone()]
        );
        assert_eq!(
            game(&launcher_root, &[], &xbox),
            Some(listed.join("Title.exe"))
        );
        Ok(())
    }

    #[test]
    fn xbox_roots_cover_common_windows_drives_only() {
        let roots = xbox_roots();
        if cfg!(windows) {
            assert_eq!(roots.len(), 5);
            assert_eq!(roots[0], PathBuf::from(r"C:\XboxGames"));
            assert_eq!(roots[4], PathBuf::from(r"G:\XboxGames"));
        } else {
            assert!(roots.is_empty());
        }
    }

    #[test]
    fn v07_unlocked_without_sha_pins_and_old_v05_rejected() -> Result<()> {
        let d = tempfile::tempdir()?;
        fs::create_dir(d.path().join("bin"))?;
        fs::write(
            d.path().join("bin/version.json"),
            br#"{"version":"v0.5.3"}"#,
        )?;
        let Inventory::ReadOnly(reason) = discover(d.path()) else {
            panic!("unsupported runtime accepted")
        };
        assert!(reason.contains(legacy::REQUIREMENT), "{reason}");

        // Any v0.7.* rebuilt binary is accepted without hardcoded SHA-256 pin!
        fs::write(
            d.path().join("bin/version.json"),
            br#"{"version":"v0.7.0","config_schema":1}"#,
        )?;
        fs::write(d.path().join("bin/larp.exe"), b"rebuilt-v070-binary")?;
        let Inventory::Verified(rel) = discover(d.path()) else {
            panic!("v0.7.0 runtime should verify cleanly");
        };
        assert!(rel.is_v07);
        assert_eq!(rel.version, "v0.7.0");
        assert_eq!(rel.cpu_variant, "x86-64-v3");
        Ok(())
    }

    #[test]
    fn v09_and_v08_runtimes_verify_natively_and_future_series_are_refused() -> Result<()> {
        for version in ["v0.8.0", "v0.8.1", "v0.9.0"] {
            let d = tempfile::tempdir()?;
            fs::create_dir(d.path().join("bin"))?;
            let manifest = serde_json::json!({
                "version": version,
                "compat_version": version,
                "min_launcher": "0.8.0",
                "config_schema": 1,
                "cache_epoch": "v080-a",
                "shader_hash": "370024dc",
            });
            fs::write(
                d.path().join("bin/version.json"),
                serde_json::to_vec(&manifest)?,
            )?;
            fs::write(d.path().join("bin/larp.exe"), b"rebuilt-v080-binary")?;
            let rel = match discover(d.path()) {
                Inventory::Verified(rel) => rel,
                Inventory::ReadOnly(reason) => panic!("{version} refused: {reason}"),
            };
            assert!(rel.is_v07, "{version}");
            assert!(!rel.custom_binary_bypass, "{version}");
            assert_eq!(rel.version, version);
            assert_eq!(rel.cpu_variant, "x86-64-v3");
            assert_eq!(
                rel.version_info
                    .as_ref()
                    .and_then(|v| v.min_launcher.as_deref()),
                Some("0.8.0")
            );
            assert!(verify_for_launch_with_options(d.path(), false)?.is_v07);
        }
        for version in ["v0.10.0", "v1.0.0", "v0.5.0"] {
            let d = tempfile::tempdir()?;
            fs::create_dir(d.path().join("bin"))?;
            fs::write(
                d.path().join("bin/version.json"),
                format!(r#"{{"version":"{version}","config_schema":1}}"#),
            )?;
            fs::write(d.path().join("bin/larp.exe"), b"future-binary")?;
            let Inventory::ReadOnly(reason) = discover(d.path()) else {
                panic!("{version} runtime accepted")
            };
            assert!(reason.contains(legacy::REQUIREMENT), "{version}: {reason}");
            assert!(reason.contains("v0.9.x"), "{reason}");
        }
        Ok(())
    }

    #[test]
    fn version_manifest_reads_optional_cache_epoch_and_shader_hash() -> Result<()> {
        let d = tempfile::tempdir()?;
        fs::create_dir(d.path().join("bin"))?;
        fs::write(
            d.path().join("bin/version.json"),
            br#"{"version":"v0.7.0","config_schema":1}"#,
        )?;
        let plain = read_version_manifest(d.path())?;
        assert_eq!((plain.cache_epoch, plain.shader_hash), (None, None));
        fs::write(
            d.path().join("bin/version.json"),
            br#"{"version":"v0.7.0","cache_epoch":"v070-a","shader_hash":"370024dc"}"#,
        )?;
        fs::write(d.path().join("bin/larp.exe"), b"rebuilt-v070-binary")?;
        let Inventory::Verified(rel) = discover(d.path()) else {
            panic!("v0.7.0 runtime should verify cleanly");
        };
        let shaders = frontier::ReleaseShaders::of(&rel);
        assert_eq!(shaders.epoch(), "v070-a");
        assert_eq!(shaders.shader_hash, Some("370024dc"));
        assert_eq!(shaders.version, "v0.7.0");
        Ok(())
    }

    #[test]
    fn cpu_variant_supports_alderlake_znver5_and_force_v3() {
        assert_eq!(
            resolve_cpu_variant_choice(None, Some("alderlake"), true, true, false),
            ("larp-alderlake.exe", "alderlake")
        );
        assert_eq!(
            resolve_cpu_variant_choice(None, Some("znver5"), true, true, false),
            ("larp-znver5.exe", "znver5")
        );
        // Force v3 overrides probed znver5/alderlake (e.g. after 0xC000001D crash)
        assert_eq!(
            resolve_cpu_variant_choice(Some("znver5"), Some("znver5"), true, true, true),
            ("larp.exe", "x86-64-v3")
        );
        // Missing optimized binary falls back safely to larp.exe
        assert_eq!(
            resolve_cpu_variant_choice(None, Some("alderlake"), false, false, false),
            ("larp.exe", "x86-64-v3")
        );
    }

    #[test]
    fn custom_binary_bypass_is_opt_in_and_allows_unpinned_custom_exe() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("bin/larp.exe"), b"custom-dev-build-bytes")?;
        fs::write(root.join("launcher-manifest.json"), b"{}")?;

        assert!(!allow_custom_binary(root));
        assert!(verify(root).is_err());

        let mut cfg = larp_settings::lmb_config::LmbConfig::default();
        cfg.launcher.allow_custom_binary = true;
        fs::write(root.join("lmb.toml"), cfg.serialize())?;
        assert!(allow_custom_binary(root));
        let rel = verify(root)?;
        assert!(rel.custom_binary_bypass);
        assert!(rel.is_v07);
        assert_eq!(
            rel.exe.file_name().and_then(|n| n.to_str()),
            Some("larp.exe")
        );
        Ok(())
    }

    /// #478: the version comes from the adapter in use, packed 16 bits a part.
    #[test]
    fn adapter_driver_versions_read_as_nvidia_versions() {
        let umd = |a: u64, b: u64, c: u64, d: u64| a << 48 | b << 32 | c << 16 | d;
        let read = |v| nvidia_driver_from_umd(v);
        assert_eq!(read(umd(32, 0, 16, 2147)).as_deref(), Some("621.47"));
        assert_eq!(read(umd(32, 0, 16, 2101)).as_deref(), Some("621.01"));
        assert_eq!(read(umd(32, 0, 15, 6636)).as_deref(), Some("566.36"));
        // No version: the caller falls back to the registry.
        assert_eq!(read(0), None);
        assert_eq!(read(u64::MAX), None);
    }

    #[test]
    fn driver_version_and_dualsense_psvr2_filter() {
        assert_eq!(
            parse_wddm_nvidia_driver("32.0.15.7242").as_deref(),
            Some("572.42")
        );
        assert_eq!(
            parse_wddm_nvidia_driver("32.0.16.2101").as_deref(),
            Some("621.01")
        );
        assert_eq!(parse_driver_version("621.01"), Some((621, 1)));
        assert_eq!(parse_driver_version("32.0.15.7242"), Some((572, 42)));

        assert!(is_dualsense_hid(SONY_VID, DUALSENSE_PID));
        assert!(is_dualsense_hid(SONY_VID, DUALSENSE_EDGE_PID));
        assert!(!is_dualsense_hid(SONY_VID, 0x0E45)); // PSVR2 Sense Left
        assert!(!is_dualsense_hid(SONY_VID, 0x0E46)); // PSVR2 Sense Right

        // Real Windows USB & Bluetooth HID device paths (GitHub #140)
        assert!(is_dualsense_hid_path(
            r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&12345678&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}"
        ));
        assert!(is_dualsense_hid_path(
            r"\\?\HID#{00001124-0000-1000-8000-00805f9b34fb}_VID&0002054C_PID&0DF2#9&abcdef&0&0000"
        ));
        assert!(!is_dualsense_hid_path(
            r"\\?\HID#{00001124-0000-1000-8000-00805f9b34fb}_VID&0002054C_PID&0E45#9&abcdef&0&0000"
        ));
        assert!(!is_dualsense_hid_path(
            r"\\?\HID#VID_054C&PID_0E46#8&12345678&0&0000"
        ));
    }

    #[test]
    fn zen_cpuid_check_requires_authentic_amd_vendor() {
        const ZEN5_9800X3D_EAX: u32 = 0x00B4_0F40; // Family 0x1A
        const ZEN4_7800X3D_EAX: u32 = 0x00A6_0F12; // Family 0x19
        assert!(is_amd_zen5_signature(
            b"AuthenticAMD",
            ZEN5_9800X3D_EAX,
            true
        ));
        assert!(!is_amd_zen5_signature(
            b"AuthenticAMD",
            ZEN5_9800X3D_EAX,
            false
        ));
        assert!(!is_amd_zen5_signature(
            b"AuthenticAMD",
            ZEN4_7800X3D_EAX,
            true
        ));
        // Intel / Hygon CPUs must NEVER match even if Family ID collides or is spoofed!
        assert!(!is_amd_zen5_signature(
            b"GenuineIntel",
            ZEN5_9800X3D_EAX,
            true
        ));
        assert!(!is_amd_zen5_signature(
            b"HygonGenuine",
            ZEN5_9800X3D_EAX,
            true
        ));
    }

    #[test]
    fn first_line_and_uncommented_manifest_entries_win() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let dir = root.join("content");
        fs::create_dir(&dir)?;
        fs::write(dir.join("title.exe"), [])?;
        fs::write(dir.join("helper.exe"), [])?;
        fs::write(
            dir.join("MicrosoftGame.config"),
            r#"<Game><!-- <TitleId>87654321</TitleId>
            <Executable Name="helper.exe"/> --><TitleId>1234abcd</TitleId><Executable Name="title.exe"/></Game>"#,
        )?;
        fs::write(
            root.join("game-dir.txt"),
            format!("\u{feff}\"{}\"\r\nignored", dir.display()),
        )?;
        assert_eq!(title_id(root, None), "1234ABCD");
        assert_eq!(game(root, &[], &[]), Some(dir.join("title.exe")));
        Ok(())
    }

    #[test]
    fn fork_readonly() {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        fs::create_dir(r.join("bin")).unwrap();
        fs::write(r.join("bin/version.json"), br#"{"version":"v0.5.1"}"#).unwrap();
        fs::write(r.join("bin/larp.exe"), b"fork").unwrap();
        assert!(matches!(discover(r), Inventory::ReadOnly(_)));
        assert!(!r.join("logs").exists());
    }
}

#[test]
fn cpu_precedence() {
    let mut ini = Map::new();
    assert!(prefer_zen(&ini, None, true));
    assert!(!prefer_zen(&ini, Some("x86-64-v3".into()), true));
    ini.insert("LARP_CPU_VARIANT".into(), "znver5".into());
    assert!(prefer_zen(&ini, Some("x86-64-v3".into()), false));
}

#[cfg(test)]
mod native_tests {
    use super::*;
    use native_setup::{
        CONVERTER, GENERATIONS, HAL_DLL, LEGACY, MANIFEST_FILE, NATIVE_EXE, TOOLS_DIR,
        testing::{Install, put, settled},
    };

    #[test]
    fn the_launch_target_follows_the_installed_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert_eq!(launch_target(root), LaunchTarget::Hosted);
        put(&root.join(TOOLS_DIR).join(CONVERTER), "tool");
        assert_eq!(launch_target(root), LaunchTarget::NativeDirect);
        put(&root.join("bin/larp.exe"), "engine");
        assert_eq!(launch_target(root), LaunchTarget::Hosted);
        put(&root.join(NATIVE_EXE), "another hosted engine");
        assert_eq!(launch_target(root), LaunchTarget::Hosted);
        put(&root.join(MANIFEST_FILE), "{}");
        assert_eq!(launch_target(root), LaunchTarget::NativeDirect);
        fs::remove_file(root.join(NATIVE_EXE)).unwrap();
        fs::remove_file(root.join(MANIFEST_FILE)).unwrap();
        assert_eq!(launch_target(root), LaunchTarget::Hosted);
        put(&root.join(LEGACY.exe), "game converted by an older release");
        assert_eq!(launch_target(root), LaunchTarget::NativeDirect);
    }

    #[test]
    fn a_game_converted_under_either_name_is_verified() {
        for names in GENERATIONS {
            let install = Install::named(names);
            let root = &install.root;
            install.set_up();
            put(&root.join("bin/larp.exe"), "engine");
            put(&root.join("bin/version.json"), r#"{"version":"v0.9.0"}"#);
            let release = verify(root).unwrap();
            assert_eq!(release.launch_target(), LaunchTarget::NativeDirect);
            assert_eq!(release.exe, root.join(names.exe));
            assert!(release.stamp.unchanged().unwrap());
            drop(release);
            put(&root.join(names.runtime), "replaced");
            let message = format!("{:#}", verify(root).err().unwrap());
            assert!(message.contains(names.runtime), "{message}");
        }
    }

    #[test]
    fn a_converted_game_is_verified_against_its_manifest() {
        let install = Install::new();
        let root = &install.root;
        assert!(
            verify(root)
                .err()
                .unwrap()
                .to_string()
                .contains("run setup")
        );
        install.set_up();
        put(&root.join("bin/larp.exe"), "engine");
        put(&root.join("bin/version.json"), r#"{"version":"v0.8.3"}"#);
        let release = verify(root).unwrap();
        assert_eq!(release.launch_target(), LaunchTarget::NativeDirect);
        assert_eq!(release.exe, root.join(NATIVE_EXE));
        assert_eq!(release.hash, sha(&release.exe).unwrap());
        assert_eq!(release.version, "v0.8.3");
        assert!(release.stamp.unchanged().unwrap() && !release.custom_binary_bypass);
        drop(release);

        put(&root.join(HAL_DLL), "replaced");
        let message = format!("{:#}", verify(root).err().unwrap());
        assert!(message.contains(HAL_DLL), "{message}");
        let mut cfg = larp_settings::lmb_config::LmbConfig::default();
        cfg.launcher.allow_custom_binary = true;
        settled(|| store::save_lmb(root, &cfg, "test")).unwrap();
        assert!(allow_custom_binary(root));
        let message = format!("{:#}", verify(root).err().unwrap());
        assert!(message.contains(HAL_DLL), "{message}");
        fs::remove_file(root.join(HAL_DLL)).unwrap();
        assert!(verify(root).is_err());
    }

    #[test]
    fn a_carried_over_hosted_bypass_never_relaxes_a_native_launch() {
        for changed in [NATIVE_EXE, HAL_DLL, native_setup::RUNTIME_DLL] {
            let install = Install::new();
            let root = &install.root;
            install.set_up();
            put(&root.join("bin/version.json"), r#"{"version":"v0.8.3"}"#);
            let mut cfg = larp_settings::lmb_config::LmbConfig::default();
            cfg.launcher.allow_custom_binary = true;
            settled(|| store::save_lmb(root, &cfg, "test")).unwrap();
            assert!(!verify_for_launch(root).unwrap().custom_binary_bypass);

            put(&root.join(changed), "tampered");
            let message = format!("{:#}", verify_for_launch(root).err().unwrap());
            assert!(message.contains(changed), "{message}");
        }
    }

    #[test]
    fn the_converted_image_is_never_taken_for_the_source_game() {
        let install = Install::new();
        install.set_up();
        assert!(!is_target_exe(&install.root.join(NATIVE_EXE)));
        let source_exe = install.source.join(native_setup::SOURCE_EXE);
        assert!(is_target_exe(&source_exe));
        assert!(hints(&install.root).contains(&install.source));
    }
}
