use super::*;

pub(crate) const STAGING_DIR: &str = ".moonshot-staging";
const NEW: &str = "new";
const OLD: &str = "old";

pub(crate) fn staged_output(staging: &Path) -> PathBuf {
    staging.join(NEW)
}

pub(crate) fn remove_tree(path: &Path) -> Result<()> {
    match fs::remove_dir_all(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(error).with_context(|| format!("Cannot clear {}", path.display()))
        }
        _ => Ok(()),
    }
}

pub(crate) fn fresh_staging(staging: &Path) -> Result<()> {
    remove_tree(staging)?;
    fs::create_dir_all(staging).with_context(|| format!("Cannot create {}", staging.display()))
}

fn move_file(from: &Path, to: &Path) -> Result<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(from, to)
        .with_context(|| format!("Cannot move {} to {}", from.display(), to.display()))
}

pub(crate) fn undo_pending(root: &Path, journal: &mut SetupJournal) -> Result<()> {
    let Some(pending) = journal.pending.clone() else {
        return Ok(());
    };
    let staging = root.join(&pending.staging);
    let target = root.join(&pending.target);
    for file in pending.files.iter().rev() {
        let previous = staging.join(OLD).join(&file.name);
        let published = target.join(&file.name);
        if previous.try_exists()? {
            move_file(&previous, &published)?;
        } else if !file.replaces && published.try_exists()? {
            fs::remove_file(&published)
                .with_context(|| format!("Cannot remove {}", published.display()))?;
        }
    }
    journal.pending = None;
    journal.save(root)?;
    remove_tree(&staging)
}

pub(crate) struct Publication<'a> {
    pub(crate) staging: &'a str,
    pub(crate) target: &'a str,
    pub(crate) files: Vec<String>,
}

pub(crate) fn publish(
    root: &Path,
    journal: &mut SetupJournal,
    publication: Publication<'_>,
    verify: impl FnOnce() -> Result<()>,
    record: impl FnOnce(&mut SetupJournal),
) -> Result<()> {
    let staging = root.join(publication.staging);
    let target = root.join(publication.target);
    let files = publication
        .files
        .into_iter()
        .map(|name| {
            ensure!(
                staging.join(NEW).join(&name).is_file(),
                "The setup tool did not produce {name}"
            );
            Ok(PendingFile {
                replaces: target.join(&name).try_exists()?,
                name,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    journal.pending = Some(PendingPublish {
        staging: publication.staging.into(),
        target: publication.target.into(),
        files: files.clone(),
    });
    journal.save(root)?;
    let published = files
        .iter()
        .try_for_each(|file| {
            let destination = target.join(&file.name);
            if file.replaces {
                move_file(&destination, &staging.join(OLD).join(&file.name))?;
            }
            move_file(&staging.join(NEW).join(&file.name), &destination)
        })
        .and_then(|()| verify());
    if let Err(error) = published {
        return Err(match undo_pending(root, journal) {
            Ok(()) => error,
            Err(undo) => error.context(format!(
                "The previous files could not be restored yet ({undo:#}). Run setup again to finish restoring them"
            )),
        });
    }
    let mut committed = journal.clone();
    committed.pending = None;
    record(&mut committed);
    committed.save(root)?;
    *journal = committed;
    let _ = remove_tree(&staging);
    Ok(())
}
