use super::*;
use larp_settings::{lmb_config::LmbConfig, store::Ini};
use larp_settings_core::toml::{LmbDoc, migrate_in_place};
use serde::{Deserialize, Serialize};
const MAX_RECORDS: usize = 3;
const LAST_GOOD: &str = "settings-backup/last-good.toml";

fn allowed(path: &str) -> bool {
    matches!(path, "lmb.toml" | "options.ini" | "env.ini")
        || path
            .strip_prefix("data/")
            .and_then(|tail| tail.strip_suffix("/settings.ini"))
            .is_some_and(discover::valid_title_id)
}

const LIMIT: u64 = 4 << 20;
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Stamp {
    hash: String,
    identity: String,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Record {
    path: String,
    old: Option<Stamp>,
    new: String,
    #[serde(default)]
    remove: bool,
}
#[derive(Serialize, Deserialize)]
struct Journal {
    id: String,
    records: Vec<Record>,
    written: usize,
    #[serde(default)]
    created_at: Option<i64>,
    #[serde(default)]
    summary: Option<String>,
}
pub struct Edit {
    record: Record,
    before: Vec<u8>,
    after: Vec<u8>,
}

/// Human-readable snapshot entry for the Restore History UI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotInfo {
    pub id: String,
    pub timestamp_utc: Option<i64>,
    pub display_time: String,
    pub summary: String,
    pub pinned: bool,
}

fn format_timestamp_utc(unix_secs: i64) -> String {
    let Ok(dt) = time::OffsetDateTime::from_unix_timestamp(unix_secs) else {
        return "Unknown time".into();
    };
    let Ok(fmt) = time::format_description::parse_borrowed::<2>(
        "[year]-[month]-[day] [hour]:[minute]:[second] UTC",
    ) else {
        return unix_secs.to_string();
    };
    dt.format(&fmt).unwrap_or_else(|_| unix_secs.to_string())
}

fn timestamp_from_id(id: &str) -> Option<i64> {
    let nanos = id.split('-').next_back()?.parse::<u128>().ok()?;
    let secs = (nanos / 1_000_000_000) as i64;
    (secs > 1_500_000_000).then_some(secs)
}

fn snapshot(path: &Path) -> Result<(Option<Stamp>, Vec<u8>)> {
    clean(path)?;
    if !path.try_exists()? {
        return Ok((None, vec![]));
    }
    let md = path.metadata()?;
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        ensure!(md.nlink() == 1);
        format!("{}:{}:{:?}", md.dev(), md.ino(), md.modified()?)
    };
    #[cfg(windows)]
    let identity = format!("{:?}:{:?}", md.created()?, md.modified()?);
    let b = read(path, LIMIT)?;
    Ok((
        Some(Stamp {
            hash: digest(&b),
            identity,
        }),
        b,
    ))
}

fn validate_payload(path: &str, bytes: &[u8]) -> Result<()> {
    if path == "lmb.toml" {
        if !bytes.is_empty() {
            let text = std::str::from_utf8(bytes).context("lmb.toml must be valid UTF-8")?;
            parse_lmb(text)?;
        }
    } else {
        Ini::decode(bytes)?;
    }
    Ok(())
}

fn parse_lmb(text: &str) -> Result<LmbDoc> {
    let (doc, issues) = LmbDoc::parse_with_issues(text);
    if let Some(issue) = issues
        .iter()
        .find(|issue| issue.message != "Duplicate key (last value used)")
    {
        bail!("lmb.toml:{}: {}", issue.line, issue.message);
    }
    Ok(doc)
}

fn read_lmb(root: &Path) -> Result<Option<(Vec<u8>, LmbDoc)>> {
    let path = inside(root, Path::new("lmb.toml"))?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let bytes = read(&path, LIMIT)?;
    let text = std::str::from_utf8(&bytes).context("lmb.toml is not valid UTF-8")?;
    let doc = parse_lmb(text)?;
    Ok(Some((bytes, doc)))
}

/// Read settings while the game may own writes.
pub fn load_lmb(root: &Path) -> Result<LmbConfig> {
    Ok(read_lmb(root)?.map_or_else(LmbConfig::default, |(_, doc)| {
        LmbConfig::from_document(migrated_document(&doc).0)
    }))
}

fn migrated_document(original: &LmbDoc) -> (LmbDoc, bool) {
    let mut doc = original.clone();
    migrate_in_place(&mut doc);
    let changed = doc != *original;
    if changed && preset_library::preset_stamp(original) == preset_library::PresetStamp::Legacy {
        preset_library::stamp_settings(&mut doc);
    }
    (doc, changed)
}

fn canonical_lmb_locked(root: &Path) -> Result<Option<(LmbDoc, bool)>> {
    let Some((bytes, original)) = read_lmb(root)? else {
        return Ok(None);
    };
    let (doc, changed) = migrated_document(&original);
    if changed {
        let backup = inside(root, Path::new("lmb.toml.bak"))?;
        if !backup.try_exists()? {
            atomic(&backup, &bytes)?;
        }
    }
    Ok(Some((doc, changed)))
}

/// Reload after the engine releases the settings file. A legacy file written
/// by an older engine is migrated under the same guard as a normal save.
pub fn reload_after_game(root: &Path) -> Result<LmbConfig> {
    let _lock = lock(root, ".launcher-start.lock")?;
    crate::launch::ensure_settings_idle(root, false)?;
    recover_locked(root)?;
    migrate_lmb_locked(root)
}

pub(crate) fn migrate_lmb_locked(root: &Path) -> Result<LmbConfig> {
    let Some((doc, changed)) = canonical_lmb_locked(root)? else {
        return Ok(LmbConfig::default());
    };
    if changed {
        atomic(
            &inside(root, Path::new("lmb.toml"))?,
            doc.to_toml().as_bytes(),
        )?;
    }
    Ok(LmbConfig::from_document(doc))
}

/// Keeps a copy of the current `lmb.toml` for recovery. Does nothing when it does not parse.
pub fn remember_last_good(root: &Path) -> Result<()> {
    let Some((bytes, _)) = read_lmb(root)? else {
        return Ok(());
    };
    let path = inside(root, Path::new(LAST_GOOD))?;
    if path.try_exists()? && read(&path, LIMIT)? == bytes {
        return Ok(());
    }
    fs::create_dir_all(path.parent().context("Missing backup folder")?)?;
    atomic(&path, &bytes)
}

fn snapshot_settings(root: &Path, id: &str) -> Option<Vec<u8>> {
    let dir = inside(root, &Path::new("settings-backup").join(id)).ok()?;
    let journal: Journal = parse(&read(&dir.join("applied.json"), LIMIT).ok()?).ok()?;
    let index = journal.records.iter().position(|r| r.path == "lmb.toml")?;
    read(&dir.join(format!("{index}.bak")), LIMIT).ok()
}

fn last_good(root: &Path) -> Option<Vec<u8>> {
    let usable = |bytes: &Vec<u8>| !bytes.is_empty() && validate_payload("lmb.toml", bytes).is_ok();
    inside(root, Path::new(LAST_GOOD))
        .and_then(|path| read(&path, LIMIT))
        .ok()
        .filter(usable)
        .or_else(|| {
            snapshots(root)
                .ok()?
                .iter()
                .find_map(|id| snapshot_settings(root, id).filter(usable))
        })
}

pub fn has_last_good(root: &Path) -> bool {
    last_good(root).is_some()
}

/// Replaces `lmb.toml` with its last readable version. The replaced file stays in `settings-backup`.
pub fn restore_last_good(root: &Path) -> Result<()> {
    let _lock = lock(root, ".launcher-start.lock")?;
    crate::launch::ensure_idle(root)?;
    recover_locked(root)?;
    let after = last_good(root).context("No good copy of lmb.toml to restore")?;
    let path = "lmb.toml";
    let (old, before) = snapshot(&inside(root, Path::new(path))?)?;
    if before == after {
        return Ok(());
    }
    let edit = Edit {
        record: Record {
            path: path.into(),
            old,
            new: digest(&after),
            remove: false,
        },
        before,
        after,
    };
    save_locked_with_summary(
        root,
        &[edit],
        Some("Restored the last good lmb.toml".into()),
    )?;
    Ok(())
}

/// Prepare an atomic journaled edit for `lmb.toml`.
pub fn preview_lmb(root: &Path, cfg: &LmbConfig) -> Result<Option<Edit>> {
    let path = "lmb.toml";
    let (old, before) = snapshot(&inside(root, Path::new(path))?)?;
    let serialized = cfg.document().to_toml();
    // Round-trip sanity check before writing.
    parse_lmb(&serialized)?;
    let after = serialized.into_bytes();
    ensure!(after.len() as u64 <= LIMIT);
    Ok((old.is_none() || before != after).then(|| Edit {
        record: Record {
            path: path.into(),
            old,
            new: digest(&after),
            remove: false,
        },
        before,
        after,
    }))
}

/// Atomically save `lmb.toml` through the crash-safe journal with a human-readable summary.
pub fn save_lmb(root: &Path, cfg: &LmbConfig, summary: &str) -> Result<Option<String>> {
    save_lmb_checked(root, cfg, summary, None, || Ok(()))
}

pub fn save_lmb_checked(
    root: &Path,
    cfg: &LmbConfig,
    summary: &str,
    cached_running: Option<bool>,
    check: impl FnOnce() -> Result<()>,
) -> Result<Option<String>> {
    let _lock = lock(root, ".launcher-start.lock")?;
    match cached_running {
        Some(running) => crate::launch::ensure_settings_idle(root, running)?,
        None => crate::launch::ensure_idle(root)?,
    }
    recover_locked(root)?;
    check()?;
    let previous = canonical_lmb_locked(root)?;
    let summary = if summary.trim().is_empty() {
        let prev =
            previous.map_or_else(LmbConfig::default, |(doc, _)| LmbConfig::from_document(doc));
        cfg.diff_summary(&prev)
    } else {
        summary.trim().to_string()
    };
    let Some(edit) = preview_lmb(root, cfg)? else {
        return Ok(None);
    };
    save_locked_with_summary(root, &[edit], Some(summary))
}

pub fn preview(
    root: &Path,
    path: &str,
    change: impl FnOnce(&mut Ini) -> Result<()>,
) -> Result<Option<Edit>> {
    ensure!(allowed(path) && path != "lmb.toml");
    let (old, before) = snapshot(&inside(root, Path::new(path))?)?;
    let mut i = Ini::decode(&before)?;
    change(&mut i)?;
    let after = i.encode();
    ensure!(after.len() as u64 <= LIMIT && Ini::decode(&after)?.encode() == after);
    Ok((before != after).then(|| Edit {
        record: Record {
            path: path.into(),
            old,
            new: digest(&after),
            remove: false,
        },
        before,
        after,
    }))
}
pub fn archive_legacy(root: &Path) -> Result<Vec<Edit>> {
    let mut edits = vec![];
    for name in [
        "options.ini",
        "env.ini",
        &discover::settings_rel(&discover::title_id(root, None)),
    ] {
        if let Some(e) = preview(root, name, |i| {
            i.migrate();
            Ok(())
        })? {
            edits.push(e)
        }
    }
    Ok(edits)
}
fn journal(root: &Path) -> PathBuf {
    root.join("settings-backup/pending.json")
}
fn recover_locked(root: &Path) -> Result<()> {
    let path = inside(root, Path::new("settings-backup/pending.json"))?;
    clean(&path)?;
    if !path.try_exists()? {
        return Ok(());
    }
    let j: Journal = parse(&read(&path, LIMIT)?)?;
    ensure!(
        !j.id.is_empty()
            && j.id.bytes().all(|b| b.is_ascii_digit() || b == b'-')
            && j.records.len() <= MAX_RECORDS
    );
    let dir = inside(root, &Path::new("settings-backup").join(&j.id))?;
    for (n, e) in j.records.iter().enumerate().rev() {
        ensure!(allowed(&e.path));
        let p = inside(root, Path::new(&e.path))?;
        let (now, _) = snapshot(&p)?;
        let hash = now.as_ref().map(|x| &x.hash);
        if hash == e.old.as_ref().map(|x| &x.hash) {
            continue;
        }
        ensure!(
            hash == if e.remove { None } else { Some(&e.new) },
            "external edit during recovery"
        );
        if let Some(old) = &e.old {
            let b = read(&dir.join(format!("{n}.bak")), LIMIT)?;
            ensure!(digest(&b) == old.hash);
            atomic(&p, &b)?
        } else {
            fs::remove_file(&p)?
        }
    }
    atomic(&dir.join("rolled-back.json"), &canonical(&j)?)?;
    remove_pending(root)
}
fn remove_pending(root: &Path) -> Result<()> {
    fs::remove_file(journal(root))?;
    #[cfg(unix)]
    fs::File::open(root.join("settings-backup"))?.sync_all()?;
    Ok(())
}
pub(crate) fn recover_for_play(root: &Path) -> Result<()> {
    recover_locked(root)
}
pub fn apply(root: &Path, edits: &[Edit]) -> Result<()> {
    save(root, edits).map(|_| ())
}
pub fn save(root: &Path, edits: &[Edit]) -> Result<Option<String>> {
    save_with_summary(root, edits, None)
}
pub fn save_with_summary(
    root: &Path,
    edits: &[Edit],
    summary: Option<String>,
) -> Result<Option<String>> {
    let _lock = lock(root, ".launcher-start.lock")?;
    crate::launch::ensure_idle(root)?;
    recover_locked(root)?;
    save_locked_with_summary(root, edits, summary)
}
pub(crate) fn save_locked(root: &Path, edits: &[Edit]) -> Result<Option<String>> {
    save_locked_with_summary(root, edits, None)
}
pub(crate) fn save_locked_with_summary(
    root: &Path,
    edits: &[Edit],
    summary: Option<String>,
) -> Result<Option<String>> {
    if edits.is_empty() {
        return Ok(None);
    }
    let result = commit_with_summary(root, edits, usize::MAX, summary);
    if result.is_err() {
        recover_locked(root)?
    }
    let id = result?;
    if let Err(e) = prune(root) {
        eprintln!("Backup cleanup: {e:#}");
    }
    Ok(Some(id))
}

// Delete only files we own. Never recurse into unexpected subdirectories.
fn prune(root: &Path) -> Result<()> {
    for id in snapshots(root)?.into_iter().skip(50) {
        let dir = inside(root, &Path::new("settings-backup").join(&id))?;
        if dir.join("pinned").try_exists()? || dir.join(".pinned").try_exists()? {
            continue;
        }
        let applied = dir.join("applied.json");
        let Ok(j) = read(&applied, LIMIT).and_then(|bytes| parse::<Journal>(&bytes)) else {
            continue;
        };
        if j.id != id || j.written != j.records.len() || j.written > MAX_RECORDS {
            continue;
        }
        for name in (0..j.written)
            .map(|i| format!("{i}.bak"))
            .chain(["journal.json".into(), "applied.json".into()])
        {
            let p = inside(&dir, Path::new(&name))?;
            if p.is_file() {
                fs::remove_file(p)?;
            }
        }
        let _ = fs::remove_dir(&dir);
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}
pub fn snapshots(root: &Path) -> Result<Vec<String>> {
    let dir = inside(root, Path::new("settings-backup"))?;
    clean(&dir)?;
    let mut ids = vec![];
    if dir.try_exists()? {
        for item in fs::read_dir(dir)? {
            let item = item?;
            let id = item.file_name().to_string_lossy().into_owned();
            if valid_id(&id)
                && clean(&item.path()).is_ok()
                && item.path().join("applied.json").is_file()
            {
                ids.push(id)
            }
        }
    }
    ids.sort_by_key(|id| {
        std::cmp::Reverse(
            id.split('-')
                .next_back()
                .and_then(|s| s.parse::<u128>().ok()),
        )
    });
    Ok(ids)
}

/// List snapshots with human-readable timestamps and change summaries (replacing raw nonce IDs).
pub fn list_snapshots(root: &Path) -> Result<Vec<SnapshotInfo>> {
    let mut out = Vec::new();
    for id in snapshots(root)? {
        let dir = inside(root, &Path::new("settings-backup").join(&id))?;
        let applied = dir.join("applied.json");
        let Ok(j) = read(&applied, LIMIT).and_then(|bytes| parse::<Journal>(&bytes)) else {
            continue;
        };
        let ts = j.created_at.or_else(|| timestamp_from_id(&id));
        let display_time = ts
            .map(format_timestamp_utc)
            .unwrap_or_else(|| "Earlier snapshot".into());
        let summary = j
            .summary
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                let names: Vec<&str> = j.records.iter().map(|r| r.path.as_str()).collect();
                if names.is_empty() {
                    "Settings snapshot".into()
                } else {
                    format!("Updated {}", names.join(", "))
                }
            });
        let pinned = dir.join("pinned").try_exists().unwrap_or(false)
            || dir.join(".pinned").try_exists().unwrap_or(false);
        out.push(SnapshotInfo {
            id,
            timestamp_utc: ts,
            display_time,
            summary,
            pinned,
        });
    }
    Ok(out)
}

pub fn restore(root: &Path, id: &str, undo: bool) -> Result<Option<String>> {
    ensure!(valid_id(id));
    let dir = inside(root, &Path::new("settings-backup").join(id))?;
    let j: Journal = parse(&read(&dir.join("applied.json"), LIMIT)?)?;
    ensure!(j.id == id && j.records.len() == j.written && j.written <= MAX_RECORDS);
    let mut edits = vec![];
    for (n, e) in j.records.iter().enumerate() {
        ensure!(allowed(&e.path));
        let (old, before) = snapshot(&inside(root, Path::new(&e.path))?)?;
        if undo {
            ensure!(
                old.as_ref().map(|s| &s.hash) == if e.remove { None } else { Some(&e.new) },
                "Settings changed since save"
            );
        }
        let after = read(&dir.join(format!("{n}.bak")), LIMIT)?;
        let new = digest(&after);
        ensure!(e.old.as_ref().map_or(after.is_empty(), |s| s.hash == new));
        validate_payload(&e.path, &after)?;
        if before != after || old.is_some() != e.old.is_some() {
            edits.push(Edit {
                record: Record {
                    path: e.path.clone(),
                    old,
                    new,
                    remove: e.old.is_none(),
                },
                before,
                after,
            });
        }
    }
    save_with_summary(root, &edits, Some(format!("Restored snapshot {id}")))
}

#[cfg(test)]
fn commit(root: &Path, edits: &[Edit], interrupt_at: usize) -> Result<String> {
    commit_with_summary(root, edits, interrupt_at, None)
}

fn commit_with_summary(
    root: &Path,
    edits: &[Edit],
    interrupt_at: usize,
    summary: Option<String>,
) -> Result<String> {
    let mut j = Journal {
        id: nonce(),
        records: edits.iter().map(|e| e.record.clone()).collect(),
        written: 0,
        created_at: Some(time::OffsetDateTime::now_utc().unix_timestamp()),
        summary,
    };
    let dir = inside(root, &Path::new("settings-backup").join(&j.id))?;
    clean(&dir)?;
    fs::create_dir_all(&dir)?;
    let mut paths = std::collections::BTreeSet::new();
    for (n, e) in edits.iter().enumerate() {
        let p = inside(root, Path::new(&e.record.path))?;
        ensure!(
            paths.insert(p.clone()) && snapshot(&p)?.0 == e.record.old,
            "stale edit"
        );
        atomic(&dir.join(format!("{n}.bak")), &e.before)?
    }
    atomic(&dir.join("journal.json"), &canonical(&j)?)?;
    atomic(&journal(root), &canonical(&j)?)?;
    for (n, e) in edits.iter().enumerate() {
        let p = inside(root, Path::new(&e.record.path))?;
        ensure!(snapshot(&p)?.0 == e.record.old, "changed since preview");
        fs::create_dir_all(p.parent().unwrap())?;
        if e.record.remove {
            fs::remove_file(&p)?
        } else {
            atomic(&p, &e.after)?;
        }
        ensure!(n != interrupt_at, "interrupt");
        if !e.record.remove {
            let written = read(&p, LIMIT)?;
            if e.record.path == "lmb.toml" {
                validate_payload(&e.record.path, &written)?;
                ensure!(written == e.after);
            } else {
                ensure!(Ini::decode(&written)?.encode() == e.after);
            }
        }
        j.written += 1;
        atomic(&journal(root), &canonical(&j)?)?
    }
    atomic(&dir.join("applied.json"), &canonical(&j)?)?;
    remove_pending(root)?;
    Ok(j.id)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crash_recover_and_retry() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let orig = b"frame_cap=auto\r\n; keep\r\n";
        fs::write(root.join("options.ini"), orig).unwrap();
        fs::write(root.join("env.ini"), b"LARP_FRAME_PACING=1").unwrap();
        for at in 0..2 {
            let edits = archive_legacy(root).unwrap();
            assert!(commit(root, &edits, at).is_err());
            recover_locked(root).unwrap();
            assert_eq!(fs::read(root.join("options.ini")).unwrap(), orig)
        }
        apply(root, &archive_legacy(root).unwrap()).unwrap();
        assert!(archive_legacy(root).unwrap().is_empty());
    }
    #[test]
    fn changed_and_excluded() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        assert!(preview(root, "saves/config", |_| Ok(())).is_err());
        let edit = preview(root, "options.ini", |i| i.set("", "vsync", "off"))
            .unwrap()
            .unwrap();
        fs::write(root.join("options.ini"), "external").unwrap();
        assert!(apply(root, &[edit]).is_err());
        assert_eq!(fs::read(root.join("options.ini")).unwrap(), b"external")
    }
    #[test]
    fn lmb_atomic_save_and_human_readable_snapshots() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut cfg = LmbConfig::default();
        cfg.meta.profile = "ps5-pro".into();
        cfg.display.hdr = true;
        let id1 = save_lmb(root, &cfg, "Applied PS5 Pro")?.unwrap();
        assert_eq!(
            load_lmb(root)?.document().to_toml(),
            cfg.document().to_toml()
        );

        cfg.display.resolution = "3840x2160".into();
        let _id2 = save_lmb(root, &cfg, "")?.unwrap();
        let list = list_snapshots(root)?;
        assert_eq!(list.len(), 2);
        assert!(list[0].display_time.contains("UTC"));
        assert!(list[0].summary.contains("resolution -> 3840x2160"));
        assert_eq!(list[1].summary, "Applied PS5 Pro");

        restore(root, &id1, false)?;
        assert!(!root.join("lmb.toml").exists());
        Ok(())
    }
}

#[test]
fn bounded_history_preserves_pins() -> Result<()> {
    let d = tempfile::tempdir()?;
    for i in 0..54 {
        let dir = d.path().join(format!("settings-backup/1-{i}"));
        fs::create_dir_all(&dir)?;
        let j = Journal {
            id: format!("1-{i}"),
            records: vec![],
            written: 0,
            created_at: None,
            summary: None,
        };
        fs::write(dir.join("applied.json"), canonical(&j)?)?;
        if i == 1 {
            fs::write(dir.join("pinned"), [])?;
        }
    }
    prune(d.path())?;
    let left = snapshots(d.path())?;
    ensure!(left.len() == 51 && left.contains(&"1-1".into()) && left[0] == "1-53");
    Ok(())
}

#[test]
fn journal_accepts_only_canonical_settings_paths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let valid = "data/1234ABCD/settings.ini";
    fs::create_dir_all(root.join("data/1234ABCD"))?;
    let edit = preview(root, valid, |i| i.set_game("frame_rate", "60"))?.unwrap();
    let id = save(root, &[edit])?.unwrap();
    assert!(root.join(valid).is_file());
    restore(root, &id, true)?;
    assert!(!root.join(valid).exists());
    for name in [
        "data/../settings.ini",
        "data/ZZZZZZZZ/settings.ini",
        "data/1234ABCD/../settings.ini",
        "data/1234567/settings.ini",
        "data/123456789/settings.ini",
        "data/1234ABCD/settings.ini.bak",
        "controls.ini",
    ] {
        assert!(preview(root, name, |_| Ok(())).is_err());
    }
    Ok(())
}
