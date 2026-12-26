use super::*;

const PENDING: &str = ".save-transaction";
const STAGING_PREFIX: &str = ".save-staging-";
const JOURNAL: &str = "journal.json";
const COMMITTED: &str = "committed";
const NEW: &str = "new";
const OLD: &str = "old";
const MAX_JOURNAL_BYTES: u64 = 64 << 20;

#[derive(Debug, Default, Serialize, Deserialize)]
struct Journal {
    displaced: Vec<PathBuf>,
    installed: Vec<PathBuf>,
    created_dirs: Vec<PathBuf>,
}

pub(super) struct Staging {
    dir: tempfile::TempDir,
    title_dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Staging {
    pub(super) fn new(title_dir: &Path) -> Result<Self> {
        fs::create_dir_all(title_dir)?;
        let dir = tempfile::Builder::new()
            .prefix(STAGING_PREFIX)
            .tempdir_in(title_dir)
            .context("Cannot prepare the new saves")?;
        fs::create_dir(dir.path().join(NEW))?;
        fs::create_dir(dir.path().join(OLD))?;
        Ok(Self {
            dir,
            title_dir: title_dir.to_path_buf(),
            files: Vec::new(),
        })
    }

    pub(super) fn create(&mut self, rel: &Path) -> Result<fs::File> {
        let path = self.dir.path().join(NEW).join(rel);
        fs::create_dir_all(path.parent().context("Save has no folder")?)?;
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("Cannot prepare {}", rel.display()))?;
        self.files.push(rel.to_path_buf());
        Ok(file)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub(super) fn files(&self) -> &[PathBuf] {
        &self.files
    }

    pub(super) fn publish(self, displaced: Vec<PathBuf>) -> Result<()> {
        let transaction = self.begin(displaced)?;
        if let Err(error) = transaction.apply(|_| Ok(())) {
            return Err(match transaction.roll_back() {
                Ok(()) => error.context("Cannot replace your saves. Your saves are unchanged"),
                Err(undo) => error.context(format!(
                    "Replacing your saves stopped partway ({undo:#}). The next launch finishes putting them back from {}",
                    transaction.dir.join(OLD).display()
                )),
            });
        }
        Ok(())
    }

    fn begin(self, displaced: Vec<PathBuf>) -> Result<Transaction> {
        let saves = self.title_dir.join("saves");
        for rel in displaced.iter().chain(&self.files) {
            ensure_plain_path(&saves, rel)?;
        }
        let journal = Journal {
            created_dirs: missing_dirs(&saves, &self.files)?,
            displaced,
            installed: self.files,
        };
        atomic(
            &self.dir.path().join(JOURNAL),
            &serde_json::to_vec(&journal)?,
        )?;
        let pending = self.title_dir.join(PENDING);
        fs::rename(self.dir.path(), &pending).context("Cannot start replacing your saves")?;
        let _ = self.dir.keep();
        Ok(Transaction {
            dir: pending,
            saves,
            journal,
        })
    }
}

struct Transaction {
    dir: PathBuf,
    saves: PathBuf,
    journal: Journal,
}

impl Transaction {
    fn open(title_dir: &Path) -> Result<Option<Self>> {
        let dir = title_dir.join(PENDING);
        no_link(&dir)?;
        if !dir.try_exists()? {
            return Ok(None);
        }
        let raw = read(&dir.join(JOURNAL), MAX_JOURNAL_BYTES)?;
        let journal: Journal = serde_json::from_slice(&raw)?;
        let saves = title_dir.join("saves");
        let paths = journal.displaced.iter().chain(&journal.installed);
        for rel in paths.chain(&journal.created_dirs) {
            ensure_plain_path(&saves, rel)?;
        }
        Ok(Some(Self {
            dir,
            saves,
            journal,
        }))
    }

    fn apply(&self, mut before_step: impl FnMut(&Path) -> Result<()>) -> Result<()> {
        for rel in &self.journal.displaced {
            before_step(rel)?;
            move_file(&self.saves.join(rel), &self.dir.join(OLD).join(rel))?;
        }
        remove_empty_parents(&self.saves, &self.journal.displaced);
        for rel in &self.journal.installed {
            before_step(rel)?;
            move_file(&self.dir.join(NEW).join(rel), &self.saves.join(rel))?;
        }
        before_step(Path::new(COMMITTED))?;
        atomic(&self.dir.join(COMMITTED), b"1")?;
        let _ = self.discard();
        Ok(())
    }

    fn discard(&self) -> Result<()> {
        let title_dir = self.dir.parent().context("Save has no folder")?;
        let finished = title_dir.join(format!("{STAGING_PREFIX}{}", nonce()));
        fs::rename(&self.dir, &finished)?;
        let _ = fs::remove_dir_all(finished);
        Ok(())
    }

    fn roll_back(&self) -> Result<()> {
        match fs::remove_file(self.dir.join(COMMITTED)) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
        for rel in &self.journal.installed {
            let staged = self.dir.join(NEW).join(rel);
            let live = self.saves.join(rel);
            if !staged.try_exists()? && live.try_exists()? {
                move_file(&live, &staged)?;
            }
        }
        for dir in self.journal.created_dirs.iter().rev() {
            let _ = fs::remove_dir(self.saves.join(dir));
        }
        for rel in &self.journal.displaced {
            let kept = self.dir.join(OLD).join(rel);
            if kept.try_exists()? {
                move_file(&kept, &self.saves.join(rel))?;
            }
        }
        self.discard()
    }

    fn settle(&self) -> Result<bool> {
        if self.dir.join(COMMITTED).try_exists()? {
            self.discard()?;
            return Ok(false);
        }
        self.roll_back()?;
        Ok(true)
    }
}

pub(crate) fn recover_interrupted_locked(root: &Path) -> Result<usize> {
    let data = inside(root, Path::new("data"))?;
    let mut recovered = 0;
    for title_dir in child_dirs(&data) {
        if hex_name(&title_dir, 8).is_none() || no_link(&title_dir).is_err() {
            continue;
        }
        let pending = Transaction::open(&title_dir)
            .and_then(|pending| pending.map_or(Ok(false), |pending| pending.settle()))
            .with_context(|| {
                format!(
                    "A save import or restore was interrupted and could not be undone. Your previous saves are in {}",
                    title_dir.join(PENDING).join(OLD).display()
                )
            })?;
        recovered += usize::from(pending);
        for leftover in child_dirs(&title_dir) {
            let name = leftover.file_name().unwrap_or_default().to_string_lossy();
            if name.starts_with(STAGING_PREFIX) && no_link(&leftover).is_ok() {
                let _ = fs::remove_dir_all(&leftover);
            }
        }
    }
    Ok(recovered)
}

fn move_file(from: &Path, to: &Path) -> Result<()> {
    ensure!(!to.try_exists()?, "{} already exists", to.display());
    fs::create_dir_all(to.parent().context("Save has no folder")?)?;
    fs::rename(from, to).with_context(|| format!("Cannot move {}", from.display()))
}

fn missing_dirs(saves: &Path, files: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut missing = BTreeSet::new();
    for dir in files.iter().flat_map(|rel| rel.ancestors().skip(1)) {
        if !saves.join(dir).try_exists()? {
            missing.insert(dir.to_path_buf());
        }
    }
    Ok(missing.into_iter().collect())
}

fn remove_empty_parents(saves: &Path, files: &[PathBuf]) {
    let parents: BTreeSet<&Path> = files
        .iter()
        .flat_map(|rel| rel.ancestors().skip(1))
        .filter(|dir| !dir.as_os_str().is_empty())
        .collect();
    for dir in parents.into_iter().rev() {
        let _ = fs::remove_dir(saves.join(dir));
    }
}

#[cfg(test)]
#[path = "transaction_tests.rs"]
mod tests;
