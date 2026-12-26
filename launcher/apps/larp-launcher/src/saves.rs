//! Safe save discovery, NTFS junction/symlink deduplication, automatic timestamped backups,
//! and folder / `.zip` save import without clobbering `lmb.toml`.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};

mod transaction;
pub(crate) use transaction::recover_interrupted_locked;

const MAX_ZIP_SAVE_BYTES: u64 = 64 << 20;
const MAX_ZIP_TOTAL_BYTES: u64 = 256 << 20;
const MAX_ZIP_ENTRIES: usize = 4096;
const LAUNCH_IN_PROGRESS: &str = "Another launch or save is in progress";
const PICK_GAME_FIRST: &str = "Select your game folder first, then import saves";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveSource {
    pub path: PathBuf,
    pub label: String,
    pub slot_count: usize,
    pub total_bytes: u64,
    pub modified_unix: u64,
    pub is_zip: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportResult {
    pub backup_dir: Option<PathBuf>,
    pub copied_files: usize,
    pub skipped_existing: usize,
    pub total_bytes: u64,
}

fn timestamp_slug() -> String {
    let now = time::OffsetDateTime::now_utc();
    let fmt =
        time::format_description::parse_borrowed::<2>("[year][month][day]-[hour][minute][second]")
            .unwrap();
    now.format(&fmt)
        .unwrap_or_else(|_| now.unix_timestamp().to_string())
}

/// Compute a canonical filesystem identity string to deduplicate NTFS junctions,
/// symlinks, and duplicate paths pointing to the same real directory.
pub fn canonical_identity(path: &Path) -> Result<String> {
    let canon = path.canonicalize()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let md = fs::metadata(&canon)?;
        Ok(format!("unix:{}:{}", md.dev(), md.ino()))
    }
    #[cfg(windows)]
    {
        use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
        use windows::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        let mut opts = fs::OpenOptions::new();
        opts.read(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
        if let Ok(f) = opts.open(&canon) {
            let mut info = BY_HANDLE_FILE_INFORMATION::default();
            if unsafe { GetFileInformationByHandle(HANDLE(f.as_raw_handle()), &mut info).is_ok() } {
                return Ok(format!(
                    "win:{}:{}:{}",
                    info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow
                ));
            }
        }
        Ok(canon.to_string_lossy().to_ascii_lowercase())
    }
}

fn summarize_dir(dir: &Path) -> (usize, u64, u64) {
    let mut count = 0usize;
    let mut bytes = 0u64;
    let mut newest = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file()
                && let Ok(md) = entry.metadata()
            {
                count += 1;
                bytes = bytes.saturating_add(md.len());
                if let Ok(mtime) = md.modified()
                    && let Ok(d) = mtime.duration_since(std::time::UNIX_EPOCH)
                {
                    newest = newest.max(d.as_secs());
                }
            }
        }
    }
    (count, bytes, newest)
}

fn summarize_zip(path: &Path) -> Option<(usize, u64, u64)> {
    let f = fs::File::open(path).ok()?;
    let md = f.metadata().ok()?;
    let modified = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut archive = zip::ZipArchive::new(f).ok()?;
    let mut count = 0usize;
    let mut bytes = 0u64;
    for i in 0..archive.len() {
        let Ok(entry) = archive.by_index(i) else {
            continue;
        };
        if entry.is_file() {
            count += 1;
            bytes = bytes.saturating_add(entry.size());
        }
    }
    (count > 0).then_some((count, bytes, modified))
}

fn push_candidate(
    path: PathBuf,
    label: String,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<SaveSource>,
) {
    let Ok(ident) = canonical_identity(&path) else {
        return;
    };
    if !seen.insert(ident) {
        return;
    }
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        if let Some((slot_count, total_bytes, modified_unix)) = summarize_zip(&path) {
            out.push(SaveSource {
                path,
                label,
                slot_count,
                total_bytes,
                modified_unix,
                is_zip: true,
            });
        }
    } else if path.is_dir() {
        let (slot_count, total_bytes, modified_unix) = summarize_dir(&path);
        if slot_count > 0 {
            out.push(SaveSource {
                path,
                label,
                slot_count,
                total_bytes,
                modified_unix,
                is_zip: false,
            });
        }
    }
}

/// Discover save sources across sibling LMB/runner installs (`../larp-*`, etc.),
/// `%LOCALAPPDATA%`, and caller-supplied extra folders or `.zip` archives.
/// Strictly deduplicates NTFS junctions and symlinks and excludes `root`'s own active saves.
pub fn discover_save_sources(
    root: &Path,
    title_id: &str,
    extra_roots: &[PathBuf],
) -> Result<Vec<SaveSource>> {
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    discover_save_sources_in(root, title_id, extra_roots, local.as_deref())
}

fn discover_save_sources_in(
    root: &Path,
    title_id: &str,
    extra_roots: &[PathBuf],
    local: Option<&Path>,
) -> Result<Vec<SaveSource>> {
    let mut seen = BTreeSet::new();
    // Exclude active save folder (and its canonical target) from discovery results
    let active_saves = root.join(format!("data/{title_id}/saves"));
    if active_saves.exists()
        && let Ok(id) = canonical_identity(&active_saves)
    {
        seen.insert(id);
    }
    let active_slot = root.join(discover::saves_rel(title_id));
    if active_slot.exists()
        && let Ok(id) = canonical_identity(&active_slot)
    {
        seen.insert(id);
    }

    let mut out = Vec::new();

    let collect_runner_saves = |runner_root: &Path,
                                label: String,
                                seen: &mut BTreeSet<String>,
                                out: &mut Vec<SaveSource>| {
        if title_id != discover::UNSET_TITLE_ID {
            let candidate = runner_root.join(format!("data/{title_id}/saves"));
            if candidate.is_dir() {
                push_candidate(candidate, label, seen, out);
                return;
            }
        }
        let data_dir = runner_root.join("data");
        if data_dir.is_dir() {
            for (tid, saves_dir) in titled_saves(&data_dir) {
                if (title_id == discover::UNSET_TITLE_ID && tid != discover::UNSET_TITLE_ID)
                    || tid.eq_ignore_ascii_case(title_id)
                {
                    push_candidate(saves_dir, label.clone(), seen, out);
                }
            }
        }
    };

    // 1. Sibling installs under root.parent()
    if let Some(parent) = root.parent()
        && let Ok(entries) = fs::read_dir(parent)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p == root || !p.is_dir() {
                continue;
            }
            let folder_name = entry.file_name().to_string_lossy().into_owned();
            collect_runner_saves(
                &p,
                format!("Sibling install ({folder_name})"),
                &mut seen,
                &mut out,
            );
        }
    }

    // 2. %LOCALAPPDATA% known runner locations
    if let Some(local) = local {
        for sub in [
            "larp",
            "larp-more-better",
            "LarpMoreBetter",
            "larp-epoch3-frontier",
            "larp-vodka",
            "Dilih",
        ] {
            collect_runner_saves(
                &local.join(sub),
                format!("AppData ({sub})"),
                &mut seen,
                &mut out,
            );
        }
    }

    // 3. Explicit user-chosen folders or .zip archives
    for extra in extra_roots {
        let label = extra
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| extra.display().to_string());
        if extra.is_dir() {
            let nested = extra.join(format!("data/{title_id}/saves"));
            if nested.is_dir() {
                push_candidate(nested, label, &mut seen, &mut out);
                continue;
            }
        }
        push_candidate(extra.clone(), label, &mut seen, &mut out);
    }

    out.sort_by(|a, b| {
        b.modified_unix
            .cmp(&a.modified_unix)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(out)
}

fn save_files(dir: &Path) -> Result<Vec<PathBuf>> {
    fn collect(base: &Path, rel: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
        for entry in fs::read_dir(base.join(rel))? {
            let entry = entry?;
            let name = entry.file_name();
            if is_protected_name(&name) {
                continue;
            }
            let rel = rel.join(name);
            no_save_link(&entry.path())?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                collect(base, &rel, files)?;
            } else {
                ensure!(
                    kind.is_file(),
                    "{} is not a save file",
                    entry.path().display()
                );
                files.push(rel);
            }
        }
        Ok(())
    }

    no_save_link(dir)?;
    let mut files = Vec::new();
    if dir.try_exists()? {
        collect(dir, Path::new(""), &mut files)?;
    }
    files.sort();
    Ok(files)
}

fn no_save_link(path: &Path) -> Result<()> {
    no_link(path).with_context(|| {
        format!(
            "{} is a link to another folder. Save folders have to hold the real files",
            path.display()
        )
    })
}

fn ensure_plain_path(base: &Path, rel: &Path) -> Result<()> {
    no_save_link(base)?;
    let mut path = base.to_path_buf();
    for part in rel.components() {
        ensure!(
            matches!(part, std::path::Component::Normal(name) if !is_protected_name(name)),
            "{} is not a save path",
            rel.display()
        );
        path.push(part);
        no_save_link(&path)?;
    }
    Ok(())
}

fn copy_save(from: &Path, to: &mut fs::File) -> Result<u64> {
    let mut source =
        fs::File::open(from).with_context(|| format!("Cannot read {}", from.display()))?;
    let expected = source.metadata()?;
    let copied = std::io::copy(&mut source, to)?;
    ensure!(
        copied == expected.len(),
        "{} changed while it was being copied",
        from.display()
    );
    if let Ok(modified) = expected.modified() {
        let _ = to.set_modified(modified);
    }
    to.sync_all()?;
    Ok(copied)
}

/// Create an automatic timestamped backup under `data/<title_id>/save-backups/<YYYYMMDD-HHMMSS>/`
/// before any save import or merge.
pub fn backup_saves(root: &Path, title_id: &str) -> Result<Option<PathBuf>> {
    backup_saves_with_prefix(root, title_id, "")
}

/// Create a timestamped backup under `data/<title_id>/save-backups/<prefix><YYYYMMDD-HHMMSS>/`.
pub fn backup_saves_with_prefix(
    root: &Path,
    title_id: &str,
    prefix: &str,
) -> Result<Option<PathBuf>> {
    ensure!(discover::valid_title_id(title_id), "Invalid title ID");
    let saves_dir = inside(root, Path::new(&format!("data/{title_id}/saves")))?;
    let files = save_files(&saves_dir)?;
    if files.is_empty() {
        return Ok(None);
    }
    let backups_root = inside(root, Path::new(&format!("data/{title_id}/save-backups")))?;
    fs::create_dir_all(&backups_root)?;
    let slug = format!("{prefix}{}", timestamp_slug());
    let mut dst = backups_root.join(&slug);
    let mut n = 1u32;
    while dst.exists() {
        dst = backups_root.join(format!("{slug}-{n}"));
        n += 1;
    }
    for rel in &files {
        let target = dst.join(rel);
        fs::create_dir_all(target.parent().context("Save has no folder")?)?;
        copy_save(&saves_dir.join(rel), &mut fs::File::create_new(&target)?)?;
    }
    Ok(Some(dst))
}

/// Take the launch lock, finish any interrupted save replacement, then back up the saves.
pub fn backup_saves_now(root: &Path, title_id: &str) -> Result<Option<PathBuf>> {
    let _lock = lock(root, ".launcher-start.lock").context(LAUNCH_IN_PROGRESS)?;
    transaction::recover_interrupted_locked(root)?;
    backup_saves(root, title_id)
}

/// Returns `true` if a backup directory starting with `prefix` already exists for `title_id`.
pub fn has_backup_with_prefix(root: &Path, title_id: &str, prefix: &str) -> bool {
    list_backups(root, title_id).is_ok_and(|dirs| {
        dirs.iter().any(|d| {
            d.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(prefix))
        })
    })
}

/// Safely import saves from either a directory or a `.zip` archive into `data/<title_id>/saves/`.
/// Always creates an automatic timestamped backup first and NEVER touches `lmb.toml`.
pub fn import_saves(
    root: &Path,
    title_id: &str,
    source: &Path,
    merge: bool,
) -> Result<ImportResult> {
    let saves_rel = import_destination(title_id)?;
    let dst_saves = inside(root, &saves_rel)?;
    if is_zip(source) {
        let mut archive = zip::ZipArchive::new(fs::File::open(source)?)?;
        let plan = plan_zip(&mut archive, title_id)?;
        let _lock = lock_saves(root)?;
        let mut incoming = Incoming::new(root, title_id, merge)?;
        incoming.stage_zip(&mut archive, &plan)?;
        return incoming.publish(root, title_id, Replace::SameNames);
    }
    ensure!(
        source.is_dir(),
        "Save source must be a directory or .zip archive"
    );
    let picked = source.canonicalize()?;
    let layout = dir_layout(&picked, title_id)?;
    let inner = layout.from.strip_prefix(&picked)?;
    for path in inner.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        ensure!(
            no_link(&picked.join(path)).is_ok(),
            "Saves in this folder link outside it. Select the real saves folder"
        );
    }
    let keep = layout
        .keep
        .as_deref()
        .map(Path::new)
        .unwrap_or(Path::new(""));
    ensure_apart(&layout.from, &inside(root, &saves_rel.join(keep))?)?;
    let files = save_files(&layout.from)?;
    for rel in &files {
        ensure_plain_path(&dst_saves, &keep.join(rel))?;
    }
    let _lock = lock_saves(root)?;
    let mut incoming = Incoming::new(root, title_id, merge)?;
    incoming.stage_folder(&layout.from, keep, &files)?;
    incoming.publish(root, title_id, Replace::SameNames)
}

fn lock_saves(root: &Path) -> Result<fs::File> {
    let guard = lock(root, ".launcher-start.lock").context(LAUNCH_IN_PROGRESS)?;
    launch::ensure_idle(root)?;
    transaction::recover_interrupted_locked(root)?;
    Ok(guard)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Replace {
    SameNames,
    Everything,
}

struct Incoming {
    staging: transaction::Staging,
    saves: PathBuf,
    merge: bool,
    result: ImportResult,
}

impl Incoming {
    fn new(root: &Path, title_id: &str, merge: bool) -> Result<Self> {
        let title_dir = inside(root, Path::new(&format!("data/{title_id}")))?;
        let saves = title_dir.join("saves");
        save_files(&saves)?;
        Ok(Self {
            saves,
            staging: transaction::Staging::new(&title_dir)?,
            merge,
            result: ImportResult::default(),
        })
    }

    fn skips(&mut self, rel: &Path) -> Result<bool> {
        let skip = self.merge && self.saves.join(rel).try_exists()?;
        self.result.skipped_existing += usize::from(skip);
        Ok(skip)
    }

    fn stage_folder(&mut self, from: &Path, keep: &Path, files: &[PathBuf]) -> Result<()> {
        for file in files {
            let rel = keep.join(file);
            if self.skips(&rel)? {
                continue;
            }
            self.result.total_bytes +=
                copy_save(&from.join(file), &mut self.staging.create(&rel)?)?;
            self.result.copied_files += 1;
        }
        Ok(())
    }

    fn stage_zip(
        &mut self,
        archive: &mut zip::ZipArchive<fs::File>,
        plan: &[ZipSave],
    ) -> Result<()> {
        let mut left = MAX_ZIP_TOTAL_BYTES;
        for save in plan {
            if self.skips(&save.rel)? {
                continue;
            }
            let entry = archive.by_index(save.index)?;
            let limit = save.bytes.min(left);
            let mut file = self.staging.create(&save.rel)?;
            let written = std::io::copy(&mut entry.take(limit + 1), &mut file)
                .with_context(|| format!("Cannot read {} in this .zip", save.rel.display()))?;
            ensure!(
                written == save.bytes && written <= left,
                "{} in this .zip is not the size the .zip says it is",
                save.rel.display()
            );
            file.sync_all()?;
            left -= written;
            self.result.total_bytes += written;
            self.result.copied_files += 1;
        }
        Ok(())
    }

    fn publish(mut self, root: &Path, title_id: &str, replace: Replace) -> Result<ImportResult> {
        if self.staging.is_empty() {
            return Ok(self.result);
        }
        self.result.backup_dir = backup_saves(root, title_id)?;
        let displaced = match replace {
            Replace::Everything => save_files(&self.saves)?,
            Replace::SameNames => {
                let mut same = Vec::new();
                for rel in self.staging.files() {
                    if self.saves.join(rel).is_file() {
                        same.push(rel.clone());
                    }
                }
                same
            }
        };
        self.staging.publish(displaced)?;
        Ok(self.result)
    }
}

struct ZipSave {
    index: usize,
    rel: PathBuf,
    bytes: u64,
}

fn plan_zip(archive: &mut zip::ZipArchive<fs::File>, title_id: &str) -> Result<Vec<ZipSave>> {
    ensure!(
        archive.len() <= MAX_ZIP_ENTRIES,
        "This .zip holds {} files. A save .zip has at most {MAX_ZIP_ENTRIES}",
        archive.len()
    );
    let mut plan = Vec::new();
    let mut names = ZipNames::default();
    let mut total = 0u64;
    for index in 0..archive.len() {
        let entry = archive.by_index_raw(index)?;
        let rel = zip_entry_path(entry.name())?;
        ensure!(
            !entry.is_symlink(),
            "{} in this .zip is a link. Remove it from the .zip and import again",
            rel.display()
        );
        if entry.is_dir() || rel.iter().any(is_protected_name) {
            continue;
        }
        ensure!(entry.size() <= MAX_ZIP_SAVE_BYTES, zip_save_too_large(&rel));
        total = total
            .checked_add(entry.size())
            .filter(|total| *total <= MAX_ZIP_TOTAL_BYTES)
            .with_context(|| {
                format!(
                    "The saves in this .zip add up to more than {} MB. Import a smaller .zip",
                    MAX_ZIP_TOTAL_BYTES >> 20
                )
            })?;
        let rel = strip_save_prefix(&rel, title_id);
        names.claim(&rel)?;
        plan.push(ZipSave {
            index,
            rel,
            bytes: entry.size(),
        });
    }
    ensure!(!plan.is_empty(), "This .zip has no save files");
    Ok(plan)
}

#[derive(Default)]
struct ZipNames {
    files: BTreeSet<String>,
    folders: BTreeSet<String>,
}

impl ZipNames {
    fn claim(&mut self, rel: &Path) -> Result<()> {
        let folded = |path: &Path| path.to_string_lossy().to_lowercase();
        let file = folded(rel);
        let folders: Vec<_> = rel
            .ancestors()
            .skip(1)
            .filter(|folder| !folder.as_os_str().is_empty())
            .map(folded)
            .collect();
        let taken = self.folders.contains(&file)
            || folders.iter().any(|folder| self.files.contains(folder))
            || !self.files.insert(file);
        ensure!(
            !taken,
            "This .zip has more than one save for {}",
            rel.display()
        );
        self.folders.extend(folders);
        Ok(())
    }
}

fn zip_entry_path(name: &str) -> Result<PathBuf> {
    let unsafe_path = || format!("Refusing unsafe zip entry path {name:?}");
    let name = name.replace('\\', "/");
    ensure!(!name.starts_with('/'), unsafe_path());
    let parts = name
        .trim_end_matches('/')
        .split('/')
        .filter(|part| *part != ".");
    mods::safe_rel_path(&parts.collect::<PathBuf>()).with_context(unsafe_path)
}

fn is_protected_name(name: &OsStr) -> bool {
    name.eq_ignore_ascii_case("lmb.toml") || name.eq_ignore_ascii_case("cache")
}

fn zip_save_too_large(rel: &Path) -> String {
    format!(
        "{} in this .zip is larger than {} MB, so it is not a save file. Remove it from the .zip and import again",
        rel.display(),
        MAX_ZIP_SAVE_BYTES >> 20
    )
}

fn import_destination(title_id: &str) -> Result<PathBuf> {
    ensure!(discover::valid_title_id(title_id), "Invalid title ID");
    ensure!(title_id != discover::UNSET_TITLE_ID, PICK_GAME_FIRST);
    Ok(PathBuf::from(format!("data/{title_id}/saves")))
}

fn ensure_apart(from: &Path, target: &Path) -> Result<()> {
    let existing = target
        .ancestors()
        .find(|p| p.exists())
        .context("Save destination is unavailable")?;
    let anchor = existing.canonicalize()?;
    let target_exists = existing == target;
    ensure!(
        !(target_exists && canonical_identity(&anchor)? == canonical_identity(from)?),
        "Source and destination save folders are the same directory"
    );
    ensure!(
        !anchor.starts_with(from),
        "This folder contains the launcher's own saves. Select the folder that holds the saves to import"
    );
    ensure!(
        !(target_exists && from.starts_with(&anchor)),
        "These saves are already in the launcher's save folder"
    );
    Ok(())
}

struct DirLayout {
    from: PathBuf,
    keep: Option<OsString>,
    title: Option<String>,
}

fn is_zip(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

fn named(path: &Path, name: &str) -> bool {
    path.file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case(name))
}

fn hex_name(path: &Path, len: usize) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    (name.len() == len && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_uppercase())
}

fn child_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs
}

fn child_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    child_dirs(dir).into_iter().find(|path| named(path, name))
}

fn titled_saves(dir: &Path) -> Vec<(String, PathBuf)> {
    child_dirs(dir)
        .into_iter()
        .filter_map(|path| Some((hex_name(&path, 8)?, child_dir(&path, "saves")?)))
        .collect()
}

fn pick_title(
    mut found: Vec<(String, PathBuf)>,
    wanted: &str,
) -> Result<Option<(String, PathBuf)>> {
    if let Some(i) = found
        .iter()
        .position(|(id, _)| id.eq_ignore_ascii_case(wanted))
    {
        return Ok(Some(found.swap_remove(i)));
    }
    ensure!(
        found.len() <= 1,
        "This folder has saves for more than one game. Select one data\\<TitleId> folder"
    );
    Ok(found.pop())
}

fn title_above(saves: &Path) -> Option<String> {
    hex_name(saves.parent()?, 8)
}

fn dir_layout(picked: &Path, wanted: &str) -> Result<DirLayout> {
    let data = child_dir(picked, "data");
    let titled = titled_saves(data.as_deref().unwrap_or(picked));
    if let Some((id, from)) = pick_title(titled, wanted)? {
        return Ok(DirLayout {
            from,
            keep: None,
            title: Some(id),
        });
    }
    ensure!(data.is_none(), "No saves found under data in this folder");
    if let Some(from) = child_dir(picked, "saves") {
        return Ok(DirLayout {
            from,
            keep: None,
            title: hex_name(picked, 8).filter(|id| id != discover::UNSET_TITLE_ID),
        });
    }
    // Unwrap a single outer archive/backup wrapper folder (e.g., `backup/LMB-v0.6.3/data/<ID>/saves/...`)
    // so picking an extracted archive root never double-nests `data/<ID>/saves/...`.
    let dirs = child_dirs(picked);
    if dirs.len() == 1
        && fs::read_dir(picked)
            .into_iter()
            .flatten()
            .flatten()
            .all(|e| e.file_type().is_ok_and(|ft| ft.is_dir()))
    {
        let only = &dirs[0];
        if child_dir(only, "data").is_some()
            || child_dir(only, "saves").is_some()
            || !titled_saves(only).is_empty()
        {
            return dir_layout(only, wanted);
        }
    }
    let saves_above = picked.parent().filter(|parent| named(parent, "saves"));
    let holds_slots = child_dirs(picked)
        .iter()
        .any(|path| hex_name(path, 16).is_some());
    if hex_name(picked, 16).is_some() || (saves_above.is_some() && !holds_slots) {
        return Ok(DirLayout {
            from: picked.to_path_buf(),
            keep: picked.file_name().map(OsStr::to_os_string),
            title: saves_above.and_then(title_above),
        });
    }
    Ok(DirLayout {
        from: picked.to_path_buf(),
        keep: None,
        title: if named(picked, "saves") {
            title_above(picked)
        } else {
            None
        },
    })
}

fn zip_title_ids(path: &Path) -> Option<BTreeSet<String>> {
    let mut archive = zip::ZipArchive::new(fs::File::open(path).ok()?).ok()?;
    let mut ids = BTreeSet::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).ok()?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let parts = normal_parts(&rel);
        for idx in 0..parts.len() {
            if idx + 3 < parts.len()
                && parts[idx].eq_ignore_ascii_case("data")
                && parts[idx + 2].eq_ignore_ascii_case("saves")
                && let Some(id) = hex_name(Path::new(parts[idx + 1]), 8)
            {
                ids.insert(id);
                break;
            }
            if idx + 2 < parts.len()
                && parts[idx + 1].eq_ignore_ascii_case("saves")
                && let Some(id) = hex_name(Path::new(parts[idx]), 8)
            {
                ids.insert(id);
                break;
            }
        }
    }
    Some(ids)
}

pub fn infer_title_id(source: &Path) -> Option<String> {
    let title = if is_zip(source) {
        let mut ids = zip_title_ids(source)?;
        (ids.len() == 1).then(|| ids.pop_first()).flatten()
    } else {
        let picked = source.canonicalize().ok()?;
        dir_layout(&picked, discover::UNSET_TITLE_ID).ok()?.title
    };
    title.filter(|id| id != discover::UNSET_TITLE_ID)
}

pub fn import_title_id(current: &str, source: &Path) -> Result<String> {
    if current != discover::UNSET_TITLE_ID {
        return Ok(current.to_owned());
    }
    infer_title_id(source).context(PICK_GAME_FIRST)
}

fn normal_parts(rel: &Path) -> Vec<&OsStr> {
    rel.components()
        .filter_map(|c| match c {
            std::path::Component::Normal(os) => Some(os),
            _ => None,
        })
        .collect()
}

fn strip_save_prefix(rel: &Path, _title_id: &str) -> PathBuf {
    let parts = normal_parts(rel);
    // Unwrap `<optional-wrapper>/data/<8-hex>/saves/...`, `<optional-wrapper>/<8-hex>/saves/...`,
    // or `<optional-wrapper>/saves/...` so zip imports never double-nest `data/<ID>/saves/...`.
    for idx in (0..parts.len()).rev() {
        if parts[idx].eq_ignore_ascii_case("saves") && idx + 1 < parts.len() {
            return parts[idx + 1..].iter().collect();
        }
    }
    parts.iter().collect()
}

pub fn list_backups(root: &Path, title_id: &str) -> Result<Vec<PathBuf>> {
    ensure!(discover::valid_title_id(title_id), "Invalid title ID");
    let backups_root = inside(root, Path::new(&format!("data/{title_id}/save-backups")))?;
    if !backups_root.try_exists()? {
        return Ok(Vec::new());
    }
    let mut dirs = Vec::new();
    for entry in fs::read_dir(&backups_root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            dirs.push(entry.path());
        }
    }
    dirs.sort();
    dirs.reverse();
    Ok(dirs)
}

pub fn restore_backup(root: &Path, title_id: &str, backup_dir: &Path) -> Result<ImportResult> {
    ensure!(discover::valid_title_id(title_id), "Invalid title ID");
    let backups_root =
        inside(root, Path::new(&format!("data/{title_id}/save-backups")))?.canonicalize()?;
    let canon_b = backup_dir.canonicalize()?;
    ensure!(
        canon_b.parent() == Some(backups_root.as_path()),
        "Backup must reside under data/{title_id}/save-backups"
    );
    let dst_saves = inside(root, &import_destination(title_id)?)?;
    ensure_apart(&canon_b, &dst_saves)?;
    let files = save_files(&canon_b).context("Cannot read this backup")?;
    ensure!(!files.is_empty(), "This backup has no save files");
    let _lock = lock_saves(root)?;
    let mut incoming = Incoming::new(root, title_id, false)?;
    incoming
        .stage_folder(&canon_b, Path::new(""), &files)
        .context("Cannot read this backup")?;
    incoming.publish(root, title_id, Replace::Everything)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    pub(super) const TID: &str = "1234ABCD";
    const XUID: &str = "0009000000000001";

    pub(super) fn seed(saves: &Path) -> Result<()> {
        fs::create_dir_all(saves.join(XUID).join("default"))?;
        fs::write(saves.join(XUID).join("slot1.sav"), b"slot-one")?;
        fs::write(saves.join(XUID).join("default/blob.bin"), b"blob")?;
        Ok(())
    }

    pub(super) fn files(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut found = BTreeMap::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(current) = pending.pop() {
            for entry in fs::read_dir(&current)? {
                let path = entry?.path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    let rel = path.strip_prefix(dir)?.components();
                    let name: Vec<_> = rel
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect();
                    found.insert(name.join("/"), fs::read(&path)?);
                }
            }
        }
        Ok(found)
    }

    fn seeded(title_id: &str) -> BTreeMap<String, Vec<u8>> {
        BTreeMap::from([
            (
                format!("{title_id}/saves/{XUID}/default/blob.bin"),
                b"blob".to_vec(),
            ),
            (
                format!("{title_id}/saves/{XUID}/slot1.sav"),
                b"slot-one".to_vec(),
            ),
        ])
    }

    fn old_install(dir: &Path, title_dir: &str) -> Result<PathBuf> {
        let old = dir.join("LarpMoreBetter-v0.6.3");
        seed(&old.join("data").join(title_dir).join("saves"))?;
        fs::create_dir_all(old.join("bin"))?;
        fs::write(old.join("bin/larp.exe"), b"runner")?;
        fs::write(old.join("lmb.toml"), "[meta]\n")?;
        fs::write(
            old.join("data").join(title_dir).join("settings.ini"),
            b"[picture]\n",
        )?;
        Ok(old)
    }

    fn fresh_root(dir: &Path, name: &str) -> Result<PathBuf> {
        let root = dir.join(name);
        fs::create_dir_all(&root)?;
        Ok(root)
    }

    #[test]
    fn folder_import_unwraps_every_parent_shape_into_the_saves_folder() -> Result<()> {
        let d = tempfile::tempdir()?;
        let old = old_install(d.path(), "1234abcd")?;
        for (shape, picked) in [
            ("install root", old.clone()),
            ("data", old.join("data")),
            ("title", old.join("data/1234abcd")),
            ("saves", old.join("data/1234abcd/saves")),
            ("xuid", old.join("data/1234abcd/saves").join(XUID)),
        ] {
            let root = fresh_root(d.path(), &format!("new-{}", shape.replace(' ', "-")))?;
            let res = import_saves(&root, TID, &picked, true)?;
            assert_eq!(res.copied_files, 2, "{shape}");
            assert_eq!(files(&root.join("data"))?, seeded(TID), "{shape}");
        }
        Ok(())
    }

    #[test]
    fn folder_import_keeps_a_loose_folder_that_sits_under_saves() -> Result<()> {
        let d = tempfile::tempdir()?;
        let profile = d.path().join("backup/saves/my-profile");
        fs::create_dir_all(&profile)?;
        fs::write(profile.join("slot1.sav"), b"loose")?;
        let root = fresh_root(d.path(), "new")?;
        import_saves(&root, TID, &profile, true)?;
        assert_eq!(
            files(&root.join("data"))?,
            BTreeMap::from([(
                format!("{TID}/saves/my-profile/slot1.sav"),
                b"loose".to_vec()
            )])
        );
        Ok(())
    }

    #[test]
    fn folder_import_takes_a_single_other_title_and_refuses_several() -> Result<()> {
        let d = tempfile::tempdir()?;
        let other = old_install(&d.path().join("other"), "AAAA1111")?;
        let root = fresh_root(d.path(), "new-other")?;
        import_saves(&root, TID, &other, true)?;
        assert_eq!(files(&root.join("data"))?, seeded(TID));

        let placeholder = old_install(&d.path().join("placeholder"), "00000000")?;
        for picked in [placeholder.clone(), placeholder.join("data/00000000")] {
            let root = fresh_root(d.path(), "new-placeholder")?;
            import_saves(&root, TID, &picked, true)?;
            assert_eq!(files(&root.join("data"))?, seeded(TID));
            fs::remove_dir_all(&root)?;
        }

        let several = old_install(&d.path().join("several"), "AAAA1111")?;
        seed(&several.join("data/BBBB2222/saves"))?;
        for picked in [several.clone(), several.join("data")] {
            let root = fresh_root(d.path(), "new-several")?;
            let refused = import_saves(&root, TID, &picked, true).unwrap_err();
            assert!(format!("{refused:#}").contains("more than one game"));
            assert!(!root.join("data").exists());
        }

        let mine = several.join("data").join(TID).join("saves").join(XUID);
        fs::create_dir_all(&mine)?;
        fs::write(mine.join("mine.sav"), b"mine")?;
        let root = fresh_root(d.path(), "new-matching")?;
        import_saves(&root, TID, &several, true)?;
        assert_eq!(
            files(&root.join("data"))?,
            BTreeMap::from([(format!("{TID}/saves/{XUID}/mine.sav"), b"mine".to_vec())])
        );
        Ok(())
    }

    #[test]
    fn folder_import_refuses_self_copy_overlap_and_folders_without_saves() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "lmb-v070")?;
        let saves = root.join("data").join(TID).join("saves");
        seed(&saves)?;
        for picked in [
            root.clone(),
            root.join("data"),
            root.join("data").join(TID),
            saves.clone(),
            saves.join(XUID),
            saves.join(XUID).join("default"),
            d.path().to_path_buf(),
        ] {
            assert!(
                import_saves(&root, TID, &picked, true).is_err(),
                "{}",
                picked.display()
            );
        }
        assert_eq!(files(&root.join("data"))?, seeded(TID));
        assert!(list_backups(&root, TID)?.is_empty());

        let empty_root = fresh_root(d.path(), "lmb-empty")?;
        assert!(import_saves(&empty_root, TID, &empty_root, true).is_err());
        let no_saves = d.path().join("larp-no-saves");
        fs::create_dir_all(no_saves.join("data"))?;
        fs::create_dir_all(no_saves.join("bin"))?;
        fs::write(no_saves.join("bin/larp.exe"), b"runner")?;
        let refused = import_saves(&empty_root, TID, &no_saves, true).unwrap_err();
        assert!(format!("{refused:#}").contains("No saves found"));
        assert!(!empty_root.join("data").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn folder_import_refuses_saves_linked_from_outside_the_selected_folder() -> Result<()> {
        let d = tempfile::tempdir()?;
        let elsewhere = d.path().join("elsewhere");
        seed(&elsewhere.join("data").join(TID).join("saves"))?;
        let picked = d.path().join("picked");
        fs::create_dir_all(&picked)?;
        std::os::unix::fs::symlink(elsewhere.join("data"), picked.join("data"))?;
        let root = fresh_root(d.path(), "new")?;
        let refused = import_saves(&root, TID, &picked, true).unwrap_err();
        assert!(format!("{refused:#}").contains("link outside"));
        assert!(!root.join("data").exists());

        fs::remove_file(picked.join("data"))?;
        seed(&picked.join("data").join(TID).join("saves"))?;
        import_saves(&root, TID, &picked, true)?;
        assert_eq!(files(&root.join("data"))?, seeded(TID));
        Ok(())
    }

    #[test]
    fn restore_brings_a_backup_back_without_reshaping_it() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "lmb-v070")?;
        let saves = root.join("data").join(TID).join("saves");
        seed(&saves)?;
        fs::create_dir_all(saves.join("saves"))?;
        fs::write(saves.join("saves/nested.sav"), b"nested")?;
        let before = files(&saves)?;
        assert_eq!(before.len(), 3);
        let backup = backup_saves(&root, TID)?.context("backup")?;
        fs::remove_dir_all(&saves)?;
        let res = restore_backup(&root, TID, &backup)?;
        assert_eq!(res.copied_files, 3);
        assert_eq!(files(&saves)?, before);
        Ok(())
    }

    #[test]
    fn appdata_larp_saves_from_an_earlier_boot_are_discovered() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "lmb-v070")?;
        let local = d.path().join("AppData/Local");
        seed(&local.join("larp/data").join(TID).join("saves"))?;
        seed(&local.join("unrelated/data").join(TID).join("saves"))?;

        assert!(discover_save_sources_in(&root, TID, &[], None)?.is_empty());
        let found = discover_save_sources_in(&root, TID, &[], Some(&local))?;
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].label, "AppData (larp)");
        assert_eq!(found[0].slot_count, 2);
        assert_eq!(
            found[0].path,
            local.join("larp/data").join(TID).join("saves")
        );

        import_saves(&root, TID, &found[0].path, true)?;
        assert_eq!(files(&root.join("data"))?, seeded(TID));
        Ok(())
    }

    fn zip_with(path: &Path, names: &[&str]) -> Result<()> {
        let mut zw = zip::ZipWriter::new(fs::File::create(path)?);
        for name in names {
            zw.start_file(*name, zip::write::SimpleFileOptions::default())?;
            zw.write_all(b"zip-save-data")?;
        }
        zw.finish()?;
        Ok(())
    }

    #[test]
    fn unset_title_id_is_inferred_from_the_source_layout() -> Result<()> {
        let d = tempfile::tempdir()?;
        let old = old_install(d.path(), "1234abcd")?;
        for picked in [
            old.clone(),
            old.join("data"),
            old.join("data/1234abcd"),
            old.join("data/1234abcd/saves"),
            old.join("data/1234abcd/saves").join(XUID),
        ] {
            assert_eq!(
                infer_title_id(&picked).as_deref(),
                Some(TID),
                "{}",
                picked.display()
            );
        }

        let loose = d.path().join("loose");
        seed(&loose)?;
        let placeholder = old_install(&d.path().join("placeholder"), "00000000")?;
        let several = old_install(&d.path().join("several"), "AAAA1111")?;
        seed(&several.join("data/BBBB2222/saves"))?;
        for picked in [
            loose.clone(),
            loose.join(XUID),
            placeholder.clone(),
            placeholder.join("data/00000000/saves"),
            several.clone(),
            several.join("data"),
            d.path().join("missing"),
        ] {
            assert_eq!(infer_title_id(&picked), None, "{}", picked.display());
        }

        let slot = format!("saves/{XUID}/slot0.sav");
        for (name, entries, expected) in [
            (
                "titled.zip",
                vec![format!("data/1234abcd/{slot}")],
                Some(TID),
            ),
            ("bare.zip", vec![slot.clone()], None),
            (
                "placeholder.zip",
                vec![format!("data/00000000/{slot}")],
                None,
            ),
            (
                "several.zip",
                vec![
                    format!("data/AAAA1111/{slot}"),
                    format!("data/BBBB2222/{slot}"),
                ],
                None,
            ),
            (
                "mixed.zip",
                vec![
                    format!("data/00000000/{slot}"),
                    format!("data/AAAA1111/{slot}"),
                ],
                None,
            ),
        ] {
            let path = d.path().join(name);
            let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
            zip_with(&path, &entries)?;
            assert_eq!(infer_title_id(&path).as_deref(), expected, "{name}");
        }
        Ok(())
    }

    #[test]
    fn import_never_writes_under_the_unset_title_id() -> Result<()> {
        let d = tempfile::tempdir()?;
        let old = old_install(d.path(), "1234abcd")?;
        let loose = d.path().join("loose");
        seed(&loose)?;
        let bare_zip = d.path().join("bare.zip");
        zip_with(&bare_zip, &[&format!("saves/{XUID}/slot0.sav")])?;
        let root = fresh_root(d.path(), "lmb-v070")?;
        let unset = discover::UNSET_TITLE_ID;

        for source in [&old, &loose, &bare_zip] {
            let refused = import_saves(&root, unset, source, true).unwrap_err();
            assert_eq!(format!("{refused:#}"), PICK_GAME_FIRST);
        }
        for source in [&loose, &bare_zip] {
            let refused = import_title_id(unset, source).unwrap_err();
            assert_eq!(format!("{refused:#}"), PICK_GAME_FIRST);
        }
        assert!(restore_backup(&root, unset, &loose).is_err());
        assert!(!root.join("data").exists());

        assert_eq!(import_title_id("DEADBEEF", &loose)?, "DEADBEEF");
        assert_eq!(import_title_id("DEADBEEF", &old)?, "DEADBEEF");
        let inferred = import_title_id(unset, &old)?;
        assert_eq!(inferred, TID);
        import_saves(&root, &inferred, &old, true)?;
        assert_eq!(files(&root.join("data"))?, seeded(TID));
        Ok(())
    }

    #[test]
    fn backup_import_merge_and_lmb_toml_preservation() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("lmb-v070");
        let sibling = d.path().join("larp-v063");
        let tid = "1234ABCD";
        fs::create_dir_all(root.join(format!("data/{tid}/saves/0009000000000001")))?;
        fs::write(root.join("lmb.toml"), "[meta]\nprofile = \"ps5-pro\"\n")?;
        fs::write(
            root.join(format!("data/{tid}/saves/0009000000000001/existing.sav")),
            b"old-save",
        )?;
        fs::create_dir_all(sibling.join(format!("data/{tid}/saves/0009000000000001")))?;
        fs::write(
            sibling.join(format!("data/{tid}/saves/0009000000000001/existing.sav")),
            b"sibling-override",
        )?;
        fs::write(
            sibling.join(format!("data/{tid}/saves/0009000000000001/slot2.sav")),
            b"new-slot",
        )?;

        let found = discover_save_sources(&root, tid, &[])?;
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].slot_count, 2);

        // Merge preserves existing.sav, imports slot2.sav, and creates timestamped backup first
        let res = import_saves(&root, tid, &found[0].path, true)?;
        assert!(res.backup_dir.as_ref().is_some_and(|p| p.is_dir()));
        assert_eq!(res.copied_files, 1);
        assert_eq!(res.skipped_existing, 1);
        assert_eq!(
            fs::read(root.join(format!("data/{tid}/saves/0009000000000001/existing.sav")))?,
            b"old-save"
        );
        assert_eq!(
            fs::read(root.join(format!("data/{tid}/saves/0009000000000001/slot2.sav")))?,
            b"new-slot"
        );
        // lmb.toml strictly untouched
        assert_eq!(
            fs::read_to_string(root.join("lmb.toml"))?,
            "[meta]\nprofile = \"ps5-pro\"\n"
        );
        assert_eq!(list_backups(&root, tid)?.len(), 1);
        Ok(())
    }

    #[test]
    fn restore_replaces_newer_saves_and_keeps_them_in_the_safety_backup() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let saves = root.join(format!("data/{TID}/saves"));
        seed(&saves)?;
        let original = files(&saves)?;
        let backup = backup_saves(&root, TID)?.context("backup")?;

        fs::write(saves.join(XUID).join("slot1.sav"), b"slot-one-newer")?;
        fs::create_dir_all(saves.join(XUID).join("extra"))?;
        fs::write(saves.join(XUID).join("extra/slot9.sav"), b"newer extra")?;
        let newer = files(&saves)?;

        let restored = restore_backup(&root, TID, &backup)?;
        let safety = restored.backup_dir.context("safety backup")?;
        assert_eq!(files(&saves)?, original);
        assert!(!saves.join(XUID).join("extra").exists());
        assert_eq!(files(&safety)?, newer);
        assert_eq!(files(&backup)?, original);
        assert_eq!(restored.copied_files, original.len());
        let leftovers: Vec<_> = fs::read_dir(root.join(format!("data/{TID}")))?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<std::io::Result<_>>()?;
        assert_eq!(leftovers.len(), 2, "{leftovers:?}");
        Ok(())
    }

    #[test]
    fn restore_leaves_files_a_backup_never_holds() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let saves = root.join(format!("data/{TID}/saves"));
        seed(&saves)?;
        let backup = backup_saves(&root, TID)?.context("backup")?;
        fs::create_dir_all(saves.join("cache"))?;
        fs::write(saves.join("cache/entry.bin"), b"cached")?;
        fs::write(saves.join("lmb.toml"), b"kept = true")?;
        restore_backup(&root, TID, &backup)?;
        assert_eq!(fs::read(saves.join("cache/entry.bin"))?, b"cached");
        assert_eq!(fs::read(saves.join("lmb.toml"))?, b"kept = true");
        Ok(())
    }

    #[test]
    fn empty_backup_never_clears_the_current_saves() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let saves = root.join(format!("data/{TID}/saves"));
        seed(&saves)?;
        let before = files(&saves)?;
        let empty = root.join(format!("data/{TID}/save-backups/20260101-000000"));
        fs::create_dir_all(&empty)?;
        assert!(restore_backup(&root, TID, &empty).is_err());
        assert_eq!(files(&saves)?, before);
        Ok(())
    }

    #[cfg(unix)]
    fn assert_refused_link(result: Result<ImportResult>, case: &str) {
        let reason = format!("{:#}", result.expect_err(case));
        assert!(reason.contains("is a link"), "{case}: {reason}");
    }

    #[cfg(unix)]
    #[test]
    fn a_shared_data_folder_works_but_no_link_below_it_is_followed() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        let shared = fresh_root(d.path(), "shared")?;
        std::os::unix::fs::symlink(&shared, &root.join("data"))?;
        let source = d.path().join("source");
        seed(&source)?;
        let zip = d.path().join("saves.zip");
        zip_with(&zip, &[&format!("saves/{XUID}/slot1.sav")])?;

        import_saves(&root, TID, &source, false)?;
        import_saves(&root, TID, &zip, false)?;
        let backup = backup_saves(&root, TID)?.context("backup")?;
        restore_backup(&root, TID, &backup)?;
        let saves = shared.join(TID).join("saves");
        assert_eq!(
            fs::read(saves.join(XUID).join("slot1.sav"))?,
            b"zip-save-data"
        );
        let before = files(&shared)?;

        let outside = d.path().join("outside");
        seed(&outside)?;
        let untouched = files(&outside)?;
        for (link, place) in [
            (saves.join(XUID), "account"),
            (saves.join(XUID).join("default"), "container"),
            (saves.join("unrelated"), "sibling"),
        ] {
            let parked = d.path().join("parked");
            let existed = link.exists();
            if existed {
                fs::rename(&link, &parked)?;
            }
            std::os::unix::fs::symlink(&outside, &link)?;
            assert_refused_link(import_saves(&root, TID, &source, false), place);
            assert_refused_link(import_saves(&root, TID, &source, true), place);
            assert_refused_link(import_saves(&root, TID, &zip, false), place);
            assert_refused_link(restore_backup(&root, TID, &backup), place);
            assert!(backup_saves(&root, TID).is_err(), "{place}");
            fs::remove_file(&link)?;
            if existed {
                fs::rename(&parked, &link)?;
            }
            assert_eq!(files(&shared)?, before, "{place}");
            assert_eq!(files(&outside)?, untouched, "{place}");
        }
        import_saves(&root, TID, &source, false)?;
        assert_eq!(fs::read(saves.join(XUID).join("slot1.sav"))?, b"slot-one");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_link_inside_an_import_or_backup_is_refused_before_anything_changes() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        let saves = root.join("data").join(TID).join("saves");
        seed(&saves)?;
        let backup = backup_saves(&root, TID)?.context("backup")?;
        let source = d.path().join("source");
        seed(&source)?;
        let outside = d.path().join("outside");
        seed(&outside)?;

        std::os::unix::fs::symlink(&outside, &source.join(XUID).join("linked"))?;
        std::os::unix::fs::symlink(&outside, &backup.join(XUID).join("linked"))?;
        let before = files(&root)?;
        assert_refused_link(import_saves(&root, TID, &source, false), "import");
        assert_refused_link(restore_backup(&root, TID, &backup), "restore");
        assert_eq!(files(&root)?, before);
        assert_eq!(list_backups(&root, TID)?.len(), 1);
        Ok(())
    }

    #[test]
    fn a_backup_with_only_protected_files_never_replaces_saves() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        let title = root.join("data").join(TID);
        seed(&title.join("saves"))?;
        let protected = title.join("save-backups/20260101-000000");
        fs::create_dir_all(protected.join("cache"))?;
        fs::write(protected.join("lmb.toml"), b"[meta]")?;
        fs::write(protected.join("cache/entry.bin"), b"cached")?;
        let before = files(&root)?;
        let refused = restore_backup(&root, TID, &protected).unwrap_err();
        assert!(format!("{refused:#}").contains("no save files"));
        assert_eq!(files(&root)?, before);

        fs::write(protected.join("slot1.sav"), b"real")?;
        restore_backup(&root, TID, &protected)?;
        assert_eq!(
            files(&title.join("saves"))?,
            BTreeMap::from([("slot1.sav".into(), b"real".to_vec())])
        );
        Ok(())
    }

    #[test]
    fn a_launch_in_progress_blocks_every_save_change() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        let saves = root.join("data").join(TID).join("saves");
        seed(&saves)?;
        let backup = backup_saves(&root, TID)?.context("backup")?;
        fs::write(saves.join(XUID).join("slot1.sav"), b"newer")?;
        let source = d.path().join("source");
        seed(&source)?;
        let zip = d.path().join("saves.zip");
        zip_with(&zip, &[&format!("saves/{XUID}/slot1.sav")])?;
        let before = files(&root.join("data"))?;
        let launch = lock(&root, ".launcher-start.lock")?;
        for refused in [
            restore_backup(&root, TID, &backup).unwrap_err(),
            import_saves(&root, TID, &source, false).unwrap_err(),
            import_saves(&root, TID, &zip, false).unwrap_err(),
        ] {
            let reason = format!("{refused:#}");
            assert!(reason.contains(LAUNCH_IN_PROGRESS), "{reason}");
        }
        assert!(backup_saves_now(&root, TID).is_err());
        assert_eq!(files(&root.join("data"))?, before);
        drop(launch);

        restore_backup(&root, TID, &backup)?;
        assert_eq!(fs::read(saves.join(XUID).join("slot1.sav"))?, b"slot-one");
        Ok(())
    }

    #[test]
    fn a_zip_over_the_total_or_entry_budget_changes_nothing() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        seed(&root.join("data").join(TID).join("saves"))?;
        let before = files(&root.join("data"))?;
        let zip = d.path().join("saves.zip");
        let names: Vec<_> = (0..5)
            .map(|n| format!("saves/{XUID}/slot{n}.sav"))
            .collect();
        let sized = |last: u64| -> Vec<(&str, u64)> {
            names
                .iter()
                .enumerate()
                .map(|(n, name)| (name.as_str(), if n < 4 { MAX_ZIP_SAVE_BYTES } else { last }))
                .collect()
        };
        zip_sized(&zip, &sized(1))?;
        let refused = import_saves(&root, TID, &zip, false).unwrap_err();
        assert!(format!("{refused:#}").contains("256 MB"), "{refused:#}");
        assert_eq!(files(&root.join("data"))?, before);

        zip_sized(&zip, &sized(0))?;
        assert_eq!(import_saves(&root, TID, &zip, false)?.copied_files, 5);

        let root = fresh_root(d.path(), "entries")?;
        let many = |count: usize| -> Result<()> {
            let names: Vec<_> = (0..count).map(|n| format!("saves/{n}.sav")).collect();
            zip_with(&zip, &names.iter().map(String::as_str).collect::<Vec<_>>())
        };
        many(MAX_ZIP_ENTRIES + 1)?;
        let refused = import_saves(&root, TID, &zip, false).unwrap_err();
        assert!(format!("{refused:#}").contains("4097 files"), "{refused:#}");
        assert!(!root.join("data").exists());
        many(MAX_ZIP_ENTRIES)?;
        assert_eq!(
            import_saves(&root, TID, &zip, false)?.copied_files,
            MAX_ZIP_ENTRIES
        );
        Ok(())
    }

    #[test]
    fn a_zip_that_breaks_partway_changes_nothing() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        seed(&root.join("data").join(TID).join("saves"))?;
        let before = files(&root.join("data"))?;
        let path = d.path().join("saves.zip");
        let mut zip = zip::ZipWriter::new(fs::File::create(&path)?);
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, body) in [("slot1.sav", b"first-save"), ("slot2.sav", b"other-save")] {
            zip.start_file(format!("saves/{XUID}/{name}"), stored)?;
            zip.write_all(body)?;
        }
        zip.finish()?;
        let good = fs::read(&path)?;
        let at = good
            .windows(10)
            .position(|bytes| bytes == b"other-save")
            .context("second save")?;

        let mut corrupt = good.clone();
        corrupt[at] ^= 1;
        fs::write(&path, &corrupt)?;
        let refused = import_saves(&root, TID, &path, false).unwrap_err();
        assert!(format!("{refused:#}").contains("slot2.sav"), "{refused:#}");
        assert_eq!(files(&root.join("data"))?, before);

        fs::write(&path, &good)?;
        assert_eq!(import_saves(&root, TID, &path, false)?.copied_files, 2);
        Ok(())
    }

    #[test]
    fn a_zip_with_unsafe_or_clashing_names_changes_nothing() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = fresh_root(d.path(), "install")?;
        let zip = d.path().join("saves.zip");
        for names in [
            vec!["saves/ok.sav", "saves/../../../escape.sav"],
            vec!["saves/ok.sav", "saves\\..\\..\\escape.sav"],
            vec!["saves/ok.sav", "/etc/escape.sav"],
            vec!["saves/ok.sav", "C:/escape.sav"],
            vec!["saves/ok.sav", "saves/ok.sav:stream"],
            vec!["saves/ok.sav", "saves/nul"],
            vec!["saves/ok.sav", "saves/ok2.sav."],
            vec!["saves/slot.sav", "saves/SLOT.sav"],
            vec!["saves/slot.sav", "wrapper/saves/slot.sav"],
            vec!["saves/slot", "saves/Slot/inner.sav"],
            vec!["saves/slot/inner.sav", "saves/SLOT"],
            vec!["lmb.toml"],
        ] {
            zip_with(&zip, &names)?;
            assert!(import_saves(&root, TID, &zip, false).is_err(), "{names:?}");
            assert!(!root.join("data").exists(), "{names:?}");
        }
        assert!(!d.path().join("escape.sav").exists());

        let mut linked = zip::ZipWriter::new(fs::File::create(&zip)?);
        let options = zip::write::SimpleFileOptions::default();
        linked.add_symlink("saves/link.sav", "/etc/passwd", options)?;
        linked.start_file("saves/ok.sav", options)?;
        linked.finish()?;
        let refused = import_saves(&root, TID, &zip, false).unwrap_err();
        assert!(format!("{refused:#}").contains("is a link"));
        assert!(!root.join("data").exists());

        zip_with(&zip, &["saves\\slot\\one.sav", "saves/slot/two.sav"])?;
        assert_eq!(import_saves(&root, TID, &zip, false)?.copied_files, 2);
        assert!(
            root.join("data")
                .join(TID)
                .join("saves/slot/one.sav")
                .is_file()
        );
        Ok(())
    }

    fn zip_sized(path: &Path, entries: &[(&str, u64)]) -> Result<()> {
        let mut zip = zip::ZipWriter::new(fs::File::create(path)?);
        for (name, size) in entries {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())?;
            std::io::copy(&mut std::io::repeat(7).take(*size), &mut zip)?;
        }
        zip.finish()?;
        Ok(())
    }

    #[test]
    fn oversized_zip_save_is_refused_before_anything_changes() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        let saves = root.join(format!("data/{TID}/saves"));
        seed(&saves)?;
        let before = files(&saves)?;
        let zip = d.path().join("saves.zip");
        let small = format!("saves/{XUID}/slot1.sav");
        let large = format!("saves/{XUID}/movie.bin");

        zip_sized(&zip, &[(&small, 9), (&large, MAX_ZIP_SAVE_BYTES + 1)])?;
        let error = import_saves(&root, TID, &zip, false).unwrap_err();
        let reason = format!("{error:#}");
        assert!(
            reason.contains("movie.bin") && reason.contains("64 MB"),
            "{reason}"
        );
        assert_eq!(files(&saves)?, before);
        assert!(list_backups(&root, TID)?.is_empty());

        zip_sized(&zip, &[(&small, 9), (&large, MAX_ZIP_SAVE_BYTES)])?;
        let imported = import_saves(&root, TID, &zip, false)?;
        assert_eq!(imported.copied_files, 2);
        assert_eq!(
            fs::metadata(saves.join(XUID).join("movie.bin"))?.len(),
            MAX_ZIP_SAVE_BYTES
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn junction_symlink_dedup_prevents_duplicates() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("lmb-v070");
        let real_sib = d.path().join("larp-real");
        let link_sib = d.path().join("larp-link");
        let tid = "AABBCCDD";
        fs::create_dir_all(&root)?;
        fs::create_dir_all(real_sib.join(format!("data/{tid}/saves/0009000000000001")))?;
        fs::write(
            real_sib.join(format!("data/{tid}/saves/0009000000000001/slot1.sav")),
            b"data",
        )?;
        std::os::unix::fs::symlink(&real_sib, &link_sib)?;

        let found = discover_save_sources(&root, tid, &[])?;
        assert_eq!(found.len(), 1, "Symlinked sibling must be deduplicated");
        Ok(())
    }

    #[test]
    fn zip_save_import_strips_prefix_and_ignores_lmb_toml() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("lmb-v070");
        let tid = "DEADBEEF";
        fs::create_dir_all(&root)?;
        fs::write(root.join("lmb.toml"), "[meta]\nprofile = \"custom\"\n")?;

        let zip_path = d.path().join("my-saves.zip");
        {
            let f = fs::File::create(&zip_path)?;
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("saves/0009000000000001/slot0.sav", opts)?;
            zw.write_all(b"zip-save-data")?;
            zw.start_file("lmb.toml", opts)?;
            zw.write_all(b"evil-overwrite")?;
            zw.finish()?;
        }

        let res = import_saves(&root, tid, &zip_path, false)?;
        assert_eq!(res.copied_files, 1);
        assert_eq!(
            fs::read(root.join(format!("data/{tid}/saves/0009000000000001/slot0.sav")))?,
            b"zip-save-data"
        );
        assert_eq!(
            fs::read_to_string(root.join("lmb.toml"))?,
            "[meta]\nprofile = \"custom\"\n"
        );
        Ok(())
    }

    #[test]
    fn nested_wrapper_folder_and_zip_never_double_nest_or_pick_zero_title_id() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("install");
        // Stale bogus data/00000000 must never poison title_id or save import
        fs::create_dir_all(root.join("data/00000000/saves"))?;
        fs::create_dir_all(root.join("data/1234ABCD"))?;
        assert_eq!(discover::title_id(&root, None), "1234ABCD");

        // Extracted backup folder with an extra outer wrapper: wrapper/LMB-0.6.3/data/1234ABCD/saves/...
        let wrapper = d.path().join("backup-wrapper");
        seed(&wrapper.join("LMB-0.6.3/data/1234ABCD/saves"))?;
        assert_eq!(infer_title_id(&wrapper).as_deref(), Some("1234ABCD"));
        let res = import_saves(&root, "1234ABCD", &wrapper, false)?;
        assert_eq!(res.copied_files, 2);
        assert!(
            root.join("data/1234ABCD/saves/0009000000000001/slot1.sav")
                .is_file()
        );
        assert!(!root.join("data/1234ABCD/saves/LMB-0.6.3").exists());
        assert!(!root.join("data/1234ABCD/saves/data").exists());

        // Zip with outer wrapper prefix: my-backup/data/1234ABCD/saves/0009000000000001/slot2.sav
        let zip_path = d.path().join("wrapped-saves.zip");
        {
            let f = fs::File::create(&zip_path)?;
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file(
                "my-backup/data/1234ABCD/saves/0009000000000001/slot2.sav",
                opts,
            )?;
            zw.write_all(b"wrapped-zip-save")?;
            zw.finish()?;
        }
        assert_eq!(infer_title_id(&zip_path).as_deref(), Some("1234ABCD"));
        let zres = import_saves(&root, "1234ABCD", &zip_path, false)?;
        assert_eq!(zres.copied_files, 1);
        assert_eq!(
            fs::read(root.join("data/1234ABCD/saves/0009000000000001/slot2.sav"))?,
            b"wrapped-zip-save"
        );
        assert!(!root.join("data/1234ABCD/saves/my-backup").exists());
        Ok(())
    }
}
