use super::publish::STAGING_DIR;
use super::*;
use tempfile::{Builder, TempDir};

pub const LAUNCHER_EXE: &str = "larp-launcher.exe";
pub const SUGGESTED_INSTALL: &str = "LarpMoreBetter-Native";
const SUGGESTION_LIMIT: u32 = 20;

fn comparable(path: &Path) -> PathBuf {
    let resolved = path.canonicalize().or_else(|error| {
        let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
            return Err(error);
        };
        Ok(parent.canonicalize()?.join(name))
    });
    let resolved = resolved.unwrap_or_else(|_| path.to_path_buf());
    if cfg!(windows) {
        PathBuf::from(resolved.to_string_lossy().to_lowercase())
    } else {
        resolved
    }
}

pub fn install_is_inside_source(install: &Path, source: &Path) -> bool {
    comparable(install).starts_with(comparable(source))
}

fn package_files(root: &Path) -> Result<Vec<String>> {
    let raw = read(&root.join(RELEASE_MANIFEST), 4 << 20)
        .with_context(|| format!("Cannot read {RELEASE_MANIFEST}"))?;
    let manifest: serde_json::Value = serde_json::from_slice(&raw)
        .with_context(|| format!("Cannot understand {RELEASE_MANIFEST}"))?;
    let mut files: Vec<String> = manifest["files"]
        .as_object()
        .with_context(|| format!("{RELEASE_MANIFEST} has no file list"))?
        .keys()
        .cloned()
        .collect();
    ensure!(
        files.iter().all(|name| is_published_name(name))
            && files.iter().any(|name| name == LAUNCHER_EXE),
        "{RELEASE_MANIFEST} has an invalid file list"
    );
    if !files.iter().any(|name| name == RELEASE_MANIFEST) {
        files.push(RELEASE_MANIFEST.into());
    }
    let missing: Vec<_> = files
        .iter()
        .filter(|name| !root.join(name).is_file())
        .map(String::as_str)
        .collect();
    ensure!(
        missing.is_empty(),
        "The launcher package is missing {}. Extract it again",
        missing.join(", ")
    );
    Ok(files)
}

fn is_unused(dir: &Path) -> bool {
    match fs::read_dir(dir) {
        Ok(mut entries) => entries.next().is_none(),
        Err(error) => error.kind() == std::io::ErrorKind::NotFound,
    }
}

pub fn suggested_install(root: &Path, source: &Path) -> Option<PathBuf> {
    package_files(root).ok()?;
    let parent = source.parent()?;
    std::iter::once(SUGGESTED_INSTALL.to_owned())
        .chain((2..=SUGGESTION_LIMIT).map(|n| format!("{SUGGESTED_INSTALL}-{n}")))
        .map(|name| parent.join(name))
        .find(|dir| !install_is_inside_source(dir, source) && is_unused(dir))
}

fn create_staging(target: &Path) -> Result<TempDir> {
    let mut prefix = target
        .file_name()
        .context("Choose a folder, not a whole drive")?
        .to_os_string();
    prefix.push(STAGING_DIR);
    prefix.push("-");
    let parent = target
        .parent()
        .context("Choose a folder, not a whole drive")?;
    fs::create_dir_all(parent).with_context(|| format!("Cannot create {}", parent.display()))?;
    Builder::new()
        .prefix(&prefix)
        .tempdir_in(parent)
        .with_context(|| format!("Cannot create a temporary folder in {}", parent.display()))
}

pub fn copy_install(
    root: &Path,
    source: &Path,
    target: &Path,
    on_file: &mut dyn FnMut(usize),
) -> Result<PathBuf> {
    ensure!(
        !install_is_inside_source(target, source),
        "Choose an install folder outside the source game folder"
    );
    ensure!(
        is_unused(target),
        "{} already has files in it. Choose an empty folder",
        target.display()
    );
    let staging = create_staging(target)?;
    copy_package(root, source, staging.path(), on_file)?;
    if target.is_dir() {
        fs::remove_dir(target)?;
    }
    fs::rename(staging.path(), target)
        .with_context(|| format!("Cannot create {}", target.display()))?;
    let _ = staging.keep();
    Ok(resolved_root(target)?.join(LAUNCHER_EXE))
}

fn copy_package(
    root: &Path,
    source: &Path,
    staging: &Path,
    on_file: &mut dyn FnMut(usize),
) -> Result<()> {
    for (at, name) in package_files(root)?.iter().enumerate() {
        let copy = staging.join(name);
        if let Some(parent) = copy.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(root.join(name), &copy).with_context(|| format!("Cannot copy {name}"))?;
        on_file(at + 1);
    }
    let mut settings = store::load_lmb(root)?;
    settings.meta.game_dir = source.to_string_lossy().into_owned();
    store::save_lmb(staging, &settings, "Moved the install folder")?;
    Ok(())
}
