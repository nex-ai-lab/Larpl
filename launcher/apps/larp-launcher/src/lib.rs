use anyhow::{Context, Result, bail, ensure};
use larp_settings::{Map, canonical, digest, parse};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
pub mod store;
pub fn nonce() -> String {
    format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    )
}
pub mod frontier;
pub fn state_dir() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_STATE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .context("local state directory")?;
    ensure!(base.is_absolute());
    Ok(base.join("LarpLauncher"))
}
fn no_cache(p: &Path) -> Result<()> {
    ensure!(
        !p.components()
            .any(|c| c.as_os_str().eq_ignore_ascii_case("cache")
                || matches!(c, std::path::Component::ParentDir)),
        "excluded directory"
    );
    Ok(())
}
// Canonicalization produces extended paths on Windows. Keep the extended
// namespace whenever the ordinary Win32 spelling would change its meaning.
#[cfg(windows)]
fn launch_path(path: PathBuf) -> PathBuf {
    let Some(s) = path.to_str() else { return path };
    let Some(tail) = s.strip_prefix(r"\\?\") else {
        return path;
    };
    let plain = if let Some(unc) = tail.strip_prefix(r"UNC\") {
        format!(r"\\{unc}")
    } else if tail.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && tail.as_bytes().get(1..3) == Some(br":\")
    {
        tail.to_owned()
    } else {
        return path;
    };
    if plain.encode_utf16().count() >= 260 {
        return path;
    }
    for name in tail.split('\\').skip(1) {
        let stem = name
            .split('.')
            .next()
            .unwrap()
            .trim_end()
            .to_ascii_uppercase();
        if name.ends_with([' ', '.'])
            || name.contains(['/', ':', '?', '*', '"', '<', '>', '|'])
            || name.chars().any(|c| c.is_ascii_control())
            || matches!(
                stem.as_str(),
                "AUX" | "CON" | "PRN" | "NUL" | "CONIN$" | "CONOUT$"
            )
            || stem
                .strip_prefix("COM")
                .or_else(|| stem.strip_prefix("LPT"))
                .is_some_and(|n| n.chars().count() == 1 && "123456789¹²³".contains(n))
        {
            return path;
        }
    }
    plain.into()
}
#[cfg(windows)]
#[test]
fn windows_launch_paths() {
    for (input, expected) in [
        (r"\\?\C:\Title Folder", r"C:\Title Folder"),
        (
            r"\\?\UNC\server\share\Title Folder",
            r"\\server\share\Title Folder",
        ),
        (r"\\?\Volume{abc}\game", r"\\?\Volume{abc}\game"),
        (r"\\?\C:\aux.txt", r"\\?\C:\aux.txt"),
        (r"\\?\C:\trailing.", r"\\?\C:\trailing."),
    ] {
        assert_eq!(launch_path(input.into()), Path::new(expected));
    }
    for len in [259, 260] {
        let plain = format!(r"C:\a\{}", "é".repeat(len - 5));
        let verbatim = format!(r"\\?\{plain}");
        assert_eq!(
            launch_path(verbatim.clone().into()),
            Path::new(if len < 260 { &plain } else { &verbatim })
        );
    }
}
fn canonical_path(root: &Path) -> Result<PathBuf> {
    no_cache(root)?;
    let p = root.canonicalize()?;
    no_cache(&p)?;
    Ok(p)
}
pub fn resolved_root(root: &Path) -> Result<PathBuf> {
    let p = canonical_path(root)?;
    #[cfg(windows)]
    let p = launch_path(p);
    Ok(p)
}
pub fn no_link(p: &Path) -> Result<()> {
    match fs::symlink_metadata(p) {
        Ok(md) => {
            ensure!(!md.is_symlink(), "link");
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                ensure!(md.file_attributes() & 0x400 == 0, "reparse point")
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}
fn is_directory_link(path: &Path) -> bool {
    let Ok(sym) = fs::symlink_metadata(path) else {
        return false;
    };
    let is_link = sym.is_symlink() || {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            sym.file_attributes() & 0x400 != 0
        }
        #[cfg(not(windows))]
        {
            false
        }
    };
    is_link && fs::metadata(path).is_ok_and(|md| md.is_dir())
}

pub fn inside(root: &Path, relative: &Path) -> Result<PathBuf> {
    // Compare canonical paths in the same namespace even when only the
    // child crosses MAX_PATH.
    let base = canonical_path(root)?;
    #[cfg(windows)]
    let mut p = launch_path(base.clone());
    #[cfg(not(windows))]
    let mut p = base.clone();
    no_cache(relative)?;
    let mut parts = relative.components().peekable();
    let mut boundary = base;
    // Allow a safely symlinked/junctioned top-level `data/` directory (#185)
    // so users can share saves/settings across installs, while still rejecting
    // broken links, file symlinks, cache targets, and any symlinked children
    // inside `data/` or anywhere else under `root`.
    if let Some(std::path::Component::Normal(first)) = parts.peek().copied()
        && first.eq_ignore_ascii_case("data")
    {
        let data_candidate = p.join(first);
        if is_directory_link(&data_candidate) {
            parts.next();
            let resolved_data = canonical_path(&data_candidate)?;
            ensure!(
                resolved_data.is_dir(),
                "symlinked data target is not a directory"
            );
            boundary = resolved_data.clone();
            #[cfg(windows)]
            {
                p = launch_path(resolved_data);
            }
            #[cfg(not(windows))]
            {
                p = resolved_data;
            }
        }
    }
    for part in parts {
        ensure!(matches!(part, std::path::Component::Normal(_)));
        p.push(part);
        no_link(&p)?;
    }
    if p.try_exists()? {
        ensure!(
            canonical_path(&p)?.starts_with(&boundary),
            "outside release"
        )
    }
    Ok(p)
}
pub fn clean(path: &Path) -> Result<()> {
    no_cache(path)?;
    for p in path.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        if p.try_exists()? {
            resolved_root(p)?;
            break;
        }
    }
    no_link(path)
}
pub fn pinned(path: &Path, expected: &str) -> Result<fs::File> {
    use sha2::{Digest, Sha256};
    clean(path)?;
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
    ensure!(format!("{:x}", h.finalize()) == expected, "image changed");
    Ok(f)
}
#[cfg(all(test, unix))]
#[test]
fn links() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("root");
    fs::create_dir(&root).unwrap();
    let alias = d.path().join("alias");
    std::os::unix::fs::symlink(&root, &alias).unwrap();
    assert!(inside(&alias, Path::new("game")).is_ok());
    std::os::unix::fs::symlink(d.path(), root.join("bin")).unwrap();
    assert!(inside(&alias, Path::new("bin/game")).is_err());

    // Symlinked top-level `data/` directory is allowed (#185), while symlinked
    // files inside `data/` remain rejected.
    let shared_data = d.path().join("shared-data");
    fs::create_dir_all(shared_data.join("1234ABCD")).unwrap();
    fs::write(
        shared_data.join("1234ABCD/settings.ini"),
        b"[picture]
",
    )
    .unwrap();
    std::os::unix::fs::symlink(&shared_data, root.join("data")).unwrap();
    let settings = inside(&root, Path::new("data/1234ABCD/settings.ini")).unwrap();
    assert_eq!(
        read(&settings, 1024).unwrap(),
        b"[picture]
"
    );

    let outside_file = d.path().join("secret.ini");
    fs::write(&outside_file, b"nope").unwrap();
    std::os::unix::fs::symlink(&outside_file, shared_data.join("1234ABCD/evil.ini")).unwrap();
    assert!(inside(&root, Path::new("data/1234ABCD/evil.ini")).is_err());
}
pub fn read(path: &Path, max: u64) -> Result<Vec<u8>> {
    clean(path)?;
    let mut b = Vec::new();
    let f = fs::File::open(path)?;
    ensure!(f.metadata()?.is_file());
    f.take(max + 1).read_to_end(&mut b)?;
    ensure!(b.len() as u64 <= max);
    Ok(b)
}
pub fn atomic(path: &Path, data: &[u8]) -> Result<()> {
    clean(path)?;
    let dir = path.parent().context("parent")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(data)?;
    if path.try_exists()? {
        let md = path.metadata()?;
        ensure!(!md.permissions().readonly());
        tmp.as_file().set_permissions(md.permissions())?
    }
    tmp.as_file().sync_all()?;
    #[cfg(windows)]
    if path.try_exists()? {
        let temp = tmp.into_temp_path();
        return replace_existing(path, &temp, replace_file);
    }
    tmp.persist(path)?;
    #[cfg(unix)]
    fs::File::open(dir)?.sync_all()?;
    Ok(())
}
#[cfg(windows)]
fn replace_file(path: &Path, temp: &Path) -> windows::core::Result<()> {
    use windows::{
        Win32::Storage::FileSystem::*,
        core::{HSTRING, PCWSTR},
    };
    unsafe {
        ReplaceFileW(
            &HSTRING::from(path),
            &HSTRING::from(temp),
            PCWSTR::null(),
            REPLACE_FILE_FLAGS(0),
            None,
            None,
        )
    }
}
#[cfg(windows)]
fn replace_existing(
    path: &Path,
    temp: &Path,
    replace: impl FnOnce(&Path, &Path) -> windows::core::Result<()>,
) -> Result<()> {
    use windows::{Win32::Storage::FileSystem::*, core::HSTRING};
    if let Err(error) = replace(path, temp) {
        unsafe {
            MoveFileExW(
                &HSTRING::from(temp),
                &HSTRING::from(path),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        }
        .with_context(|| format!("ReplaceFileW failed ({error}), then MoveFileExW failed"))?;
    }
    Ok(())
}
#[cfg(all(test, windows))]
#[test]
fn move_file_ex_fallback_replaces_existing_file() -> Result<()> {
    let d = tempfile::tempdir()?;
    let path = d.path().join("options.ini");
    let temp = d.path().join("replacement");
    fs::write(&path, b"old")?;
    fs::write(&temp, b"new")?;
    replace_existing(&path, &temp, |_, temp| {
        replace_file(&d.path().join("missing"), temp)
    })?;
    assert_eq!(fs::read(path)?, b"new");
    assert!(!temp.exists());
    Ok(())
}
pub fn lock(dir: &Path, name: &str) -> Result<fs::File> {
    let p = dir.join(name);
    clean(&p)?;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(p)?;
    file.try_lock()?;
    Ok(file)
}
pub mod achievements;
pub mod art;
mod cpu_features;
pub mod discover;
pub mod large_pages;
pub mod launch;
pub mod mfg_unlocker;
pub mod migrate;
pub mod mods;
pub mod native_preflight;
pub mod native_setup;
pub mod nv_heap;
pub mod pagefile;
pub mod preflight;
pub mod preset_library;
pub mod report;
pub mod saves;
pub mod sm86_fg;
pub mod steam_shortcut;
pub mod updater;

mod nvidia;

/// Return the active launcher executable path under `root`, supporting renamed binaries
/// (e.g. `Play the Game.exe`) while falling back to `root/larp-launcher.exe` when running
/// from a test harness outside `root`.
pub fn current_launcher_exe(root: &Path) -> PathBuf {
    if let Ok(cur) = std::env::current_exe()
        && cur.is_file()
        && cur
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        && let (Ok(canon_root), Ok(canon_cur)) = (root.canonicalize(), cur.canonicalize())
        && canon_cur.parent() == Some(canon_root.as_path())
    {
        return root.join(cur.file_name().unwrap());
    }
    root.join("larp-launcher.exe")
}
