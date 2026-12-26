//! Built-in mod management engine for `larp-launcher`:
//! PE validation, official VISE runner bundle installer/updater/rollback,
//! universal drag-and-drop auto-router, inventory & conflict guardrails,
//! and crash-safe Clean Session proxy stashing.

pub mod inventory;
pub mod pe;
pub mod router;
pub mod vise;

use crate::{clean, inside, no_link};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModKind {
    Trainer,
    LuauScript,
    AsiPlugin,
    StreamAsset,
    VisualAddon,
    NativeDll,
    ProxyDll,
}

impl ModKind {
    pub fn pill(self) -> &'static str {
        match self {
            ModKind::Trainer => "Trainer",
            ModKind::LuauScript => "Luau Script",
            ModKind::AsiPlugin => "ASI Plugin",
            ModKind::StreamAsset => "Stream Asset",
            ModKind::VisualAddon => "Visual",
            ModKind::NativeDll => "Native DLL",
            ModKind::ProxyDll => "Proxy DLL",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            ModKind::Trainer => "trainer",
            ModKind::LuauScript => "luau",
            ModKind::AsiPlugin => "asi",
            ModKind::StreamAsset => "stream",
            ModKind::VisualAddon => "visual",
            ModKind::NativeDll => "dll",
            ModKind::ProxyDll => "proxy",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViseStatus {
    #[default]
    NotInstalled,
    Active {
        version: String,
    },
    Paused {
        version: String,
    },
    ForeignProxy,
}

impl ViseStatus {
    pub fn version(&self) -> Option<&str> {
        match self {
            ViseStatus::Active { version } | ViseStatus::Paused { version } => Some(version),
            _ => None,
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            ViseStatus::NotInstalled => "not_installed",
            ViseStatus::Active { .. } => "active",
            ViseStatus::Paused { .. } => "paused",
            ViseStatus::ForeignProxy => "foreign_proxy",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViseReleaseInfo {
    pub tag: String,
    pub version: String,
    pub asset_name: String,
    pub asset_url: String,
    pub asset_sha256: Option<String>,
    pub checksums_url: Option<String>,
    pub html_url: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViseInstallResult {
    pub version: String,
    pub backed_up_foreign_xinput: Option<PathBuf>,
    pub disabled_mnk: bool,
    pub rollback_saved_version: Option<String>,
    pub files_installed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModEntry {
    pub id: String,
    pub name: String,
    pub kind: ModKind,
    pub enabled: bool,
    pub path: PathBuf,
    pub display_dir: String,
    pub loader: String,
    pub size_bytes: u64,
    pub file_count: usize,
    pub description: String,
    pub sha256_prefix: Option<String>,
    pub protected: bool,
    pub shadowed_by: Option<String>,
    pub dual_copy: bool,
    pub is_dir: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictKind {
    ViseMnkCollision,
    ExternalViceHook,
    DuplicatePlugin,
    ProxySlotConflict,
    ForeignXinput,
    DualCopy,
    NeedsVise,
    AddonNeedsReShade,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictFix {
    DisableViseMnk,
    DisableMod { path: PathBuf, name: String },
    DisableExternalViceHook(PathBuf),
    RemoveDuplicatePlugin(PathBuf),
    MoveReShadeToD3d12,
    DisableWinmmProxy,
    RemoveDisabledTwin(PathBuf),
    EnableVise,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModConflict {
    pub id: String,
    pub kind: ConflictKind,
    pub severity: ConflictSeverity,
    pub title: String,
    pub detail: String,
    pub fix_label: Option<String>,
    pub fix: Option<ConflictFix>,
    pub related_mod_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModInventory {
    pub vise: ViseStatus,
    pub vise_menu_enabled: Option<bool>,
    pub vise_rollback_version: Option<String>,
    pub mods: Vec<ModEntry>,
    pub conflicts: Vec<ModConflict>,
    pub has_reshade: bool,
    pub has_stashed_proxies: bool,
}

impl ModInventory {
    pub fn active_count(&self) -> usize {
        self.mods.iter().filter(|m| m.enabled).count()
    }

    pub fn vise_active(&self) -> bool {
        matches!(self.vise, ViseStatus::Active { .. })
    }

    pub fn vise_installed(&self) -> bool {
        matches!(
            self.vise,
            ViseStatus::Active { .. } | ViseStatus::Paused { .. }
        )
    }

    /// True if any mod or active VISE proxy would load during launch (when Clean Session is OFF).
    pub fn mods_active(&self, clean_launch: bool) -> bool {
        if clean_launch {
            return false;
        }
        self.vise_active()
            || matches!(self.vise, ViseStatus::ForeignProxy)
            || self.mods.iter().any(|m| m.enabled)
    }

    /// True if a trainer, script, ASI plugin, or native mod DLL is enabled.
    pub fn has_trainer_or_mod_active(&self) -> bool {
        self.vise_active()
            || self.mods.iter().any(|m| {
                m.enabled
                    && matches!(
                        m.kind,
                        ModKind::Trainer
                            | ModKind::LuauScript
                            | ModKind::AsiPlugin
                            | ModKind::NativeDll
                            | ModKind::StreamAsset
                    )
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledItem {
    pub name: String,
    pub kind: ModKind,
    pub dest_rel: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportSummary {
    pub installed: Vec<InstalledItem>,
    pub warnings: Vec<String>,
    pub vise_installed_version: Option<String>,
    pub needs_vise_hint: bool,
}

/// Validate a single file or directory name for safe cross-platform & Windows filesystem placement.
///
/// Rejects empty names, `.`/`..`, path separators, `:`, wildcards, control chars,
/// trailing dots or spaces, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`,
/// `COM1`-`COM9`, `LPT1`-`LPT9`, with or without extensions).
pub fn safe_name(name: &str) -> Result<&str> {
    ensure!(!name.is_empty(), "Empty filename");
    ensure!(name != "." && name != "..", "Invalid relative path segment");
    ensure!(
        !name.contains(['/', '\\', '\0', ':', '?', '*', '"', '<', '>', '|']),
        "Filename '{name}' contains forbidden characters"
    );
    ensure!(
        !name.chars().any(|c| c.is_control()),
        "Filename '{name}' contains control characters"
    );
    ensure!(
        !name.ends_with('.') && !name.ends_with(' '),
        "Filename '{name}' cannot end with a dot or space"
    );
    let stem = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end()
        .to_ascii_uppercase();
    let reserved = matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
        .is_some_and(|n| n.chars().count() == 1 && "123456789¹²³".contains(n));
    ensure!(
        !reserved,
        "Filename '{name}' uses a reserved Windows device name"
    );
    Ok(name)
}

/// Validate every segment of a relative path with `safe_name()`.
pub fn safe_rel_path(rel: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(os) => {
                let s = os.to_str().context("Non-UTF-8 path segment")?;
                safe_name(s)?;
                out.push(s);
            }
            _ => bail!("Unsafe path component in '{}'", rel.display()),
        }
    }
    ensure!(!out.as_os_str().is_empty(), "Empty relative path");
    Ok(out)
}

/// Move a file or directory atomically without replacing any existing destination.
pub fn move_no_replace(src: &Path, dst: &Path) -> Result<()> {
    clean(src)?;
    clean(dst)?;
    ensure!(src.try_exists()?, "Source path does not exist");
    ensure!(
        !dst.try_exists()?,
        "Destination already exists ({})",
        dst.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    );
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
        no_link(parent)?;
    }

    #[cfg(windows)]
    {
        use windows::{Win32::Storage::FileSystem::*, core::HSTRING};
        unsafe { MoveFileExW(&HSTRING::from(src), &HSTRING::from(dst), MOVE_FILE_FLAGS(0)) }
            .with_context(|| {
                format!(
                    "Could not move '{}' without overwriting",
                    src.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                )
            })?;
        Ok(())
    }

    #[cfg(not(windows))]
    {
        let md = fs::symlink_metadata(src)?;
        ensure!(!md.is_symlink(), "Refusing to move symlink");
        if md.is_file() {
            // Hard-link + unlink guarantees atomic no-clobber on POSIX filesystems.
            match fs::hard_link(src, dst) {
                Ok(()) => {
                    fs::remove_file(src)?;
                    return Ok(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    bail!("Destination already exists");
                }
                Err(_) => {
                    // Fallback for cross-device / unsupported hard_link filesystems.
                    ensure!(!dst.try_exists()?, "Destination already exists");
                    fs::rename(src, dst)?;
                    return Ok(());
                }
            }
        }
        ensure!(!dst.try_exists()?, "Destination already exists");
        fs::rename(src, dst)?;
        Ok(())
    }
}

/// Ensure `<root>\mods\` exists safely without traversing reparse points.
pub fn ensure_mods_dirs(root: &Path) -> Result<PathBuf> {
    let dir = inside(root, Path::new("mods"))?;
    fs::create_dir_all(&dir)?;
    no_link(&dir)?;
    Ok(dir)
}

pub fn root_mods(root: &Path) -> PathBuf {
    root.join("mods")
}

pub fn bin_dir(root: &Path) -> PathBuf {
    root.join("bin")
}

pub fn bin_scripts(root: &Path) -> PathBuf {
    root.join("bin").join("scripts")
}

pub fn bin_plugins(root: &Path) -> PathBuf {
    root.join("bin").join("plugins")
}

pub fn bin_mods(root: &Path) -> PathBuf {
    root.join("bin").join("mods")
}

pub fn bin_stream(root: &Path) -> PathBuf {
    root.join("bin").join("mods").join("stream")
}

pub fn bin_reshade_presets(root: &Path) -> PathBuf {
    root.join("bin").join("reshade-presets")
}

pub fn vise_rollback_dir(root: &Path) -> PathBuf {
    root.join("mods")
        .join(".versions")
        .join("vise")
        .join("previous")
}

pub fn clean_stash_dir(root: &Path) -> PathBuf {
    root.join("mods").join(".clean-session-stash")
}

pub fn local_appdata_mods(local: Option<&Path>) -> Option<PathBuf> {
    local
        .filter(|p| p.is_absolute())
        .map(|l| l.join("larp").join("mods"))
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    clean(path)?;
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn sha256_prefix_12(path: &Path) -> Option<String> {
    sha256_file_hex(path)
        .ok()
        .map(|h| h.chars().take(12).collect())
}

/// Remove a file or directory safely, verifying zero symlinks/reparse points before deletion.
pub fn remove_path_safe(path: &Path) -> Result<()> {
    clean(path)?;
    let md = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    no_link(path)?;
    if md.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            remove_path_safe(&entry.path())?;
        }
        fs::remove_dir(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// Recursively compute total byte size and regular file count of a file or directory (skipping links).
pub fn measure_path(path: &Path) -> (u64, usize) {
    let Ok(md) = fs::symlink_metadata(path) else {
        return (0, 0);
    };
    if md.is_symlink() {
        return (0, 0);
    }
    if md.is_file() {
        return (md.len(), 1);
    }
    if !md.is_dir() {
        return (0, 0);
    }
    let mut bytes = 0u64;
    let mut files = 0usize;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let (b, f) = measure_path(&entry.path());
            bytes = bytes.saturating_add(b);
            files = files.saturating_add(f);
        }
    }
    (bytes, files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_name_rejects_bad_and_device_names() {
        for ok in [
            "cool_mod.luau",
            "vise-menu.asi",
            "hdr-larp.addon64",
            "dxgi.dll.disabled",
            "com10.dll",
            "console.asi",
        ] {
            assert!(safe_name(ok).is_ok(), "should accept {ok}");
        }
        for bad in [
            "",
            ".",
            "..",
            "a/b.dll",
            r"a\b.dll",
            "foo:stream.dll",
            "bad\0name",
            "trailing.",
            "trailing ",
            "CON",
            "con.asi",
            "NUL.luau",
            "PRN.dll",
            "AUX.ini",
            "COM1.dll",
            "lpt9.asi",
            "bad*name.dll",
        ] {
            assert!(safe_name(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn move_no_replace_refuses_clobber() -> Result<()> {
        let d = tempfile::tempdir()?;
        let a = d.path().join("a.asi");
        let b = d.path().join("b.asi");
        fs::write(&a, b"first")?;
        fs::write(&b, b"existing")?;
        assert!(move_no_replace(&a, &b).is_err());
        assert_eq!(fs::read(&a)?, b"first");
        assert_eq!(fs::read(&b)?, b"existing");

        let c = d.path().join("sub/c.asi");
        move_no_replace(&a, &c)?;
        assert!(!a.exists());
        assert_eq!(fs::read(&c)?, b"first");
        Ok(())
    }
}
