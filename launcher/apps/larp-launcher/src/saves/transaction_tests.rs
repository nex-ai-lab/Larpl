use super::super::tests::{TID, files, seed};
use super::*;
use std::collections::BTreeMap;

type Files = BTreeMap<String, Vec<u8>>;

struct Fixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    title: PathBuf,
    before: Files,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("install");
        let title = root.join("data").join(TID);
        let saves = title.join("saves");
        seed(&saves)?;
        fs::create_dir_all(saves.join("cache"))?;
        fs::write(saves.join("cache/entry.bin"), b"cached")?;
        fs::write(saves.join("lmb.toml"), b"kept = true")?;
        fs::create_dir_all(saves.join("old-only"))?;
        fs::write(saves.join("old-only/slot9.sav"), b"old only")?;
        Ok(Self {
            before: files(&saves)?,
            _dir: dir,
            root,
            title,
        })
    }

    fn saves(&self) -> PathBuf {
        self.title.join("saves")
    }

    fn incoming(&self) -> [(PathBuf, &'static [u8]); 3] {
        let account = Path::new("0009000000000001");
        [
            (account.join("slot1.sav"), b"replaced"),
            (account.join("fresh/slot2.sav"), b"added"),
            (PathBuf::from("new-account/slot3.sav"), b"new account"),
        ]
    }

    fn after(&self) -> Files {
        let mut after: Files = [
            ("cache/entry.bin", &b"cached"[..]),
            ("lmb.toml", b"kept = true"),
        ]
        .map(|(name, bytes)| (name.to_owned(), bytes.to_vec()))
        .into();
        for (rel, bytes) in self.incoming() {
            after.insert(rel.to_string_lossy().replace('\\', "/"), bytes.to_vec());
        }
        after
    }

    fn begin(&self) -> Result<Transaction> {
        let mut staging = Staging::new(&self.title)?;
        for (rel, bytes) in self.incoming() {
            staging.create(&rel)?.write_all(bytes)?;
        }
        staging.begin(save_files(&self.saves())?)
    }

    fn assert_clean(&self) -> Result<()> {
        let names: Vec<_> = fs::read_dir(&self.title)?
            .map(|entry| Ok(entry?.file_name()))
            .collect::<Result<_>>()?;
        assert_eq!(names, ["saves"]);
        Ok(())
    }
}

fn stop_at(step: usize) -> impl FnMut(&Path) -> Result<()> {
    let mut seen = 0;
    move |_| {
        seen += 1;
        ensure!(seen <= step, "stopped");
        Ok(())
    }
}

#[test]
fn stopping_at_any_step_recovers_the_exact_earlier_saves() -> Result<()> {
    let steps = {
        let fixture = Fixture::new()?;
        let mut steps = 0;
        fixture.begin()?.apply(|_| {
            steps += 1;
            Ok(())
        })?;
        assert_eq!(files(&fixture.saves())?, fixture.after());
        assert!(!fixture.saves().join("old-only").exists());
        fixture.assert_clean()?;
        steps
    };
    assert_eq!(steps, 7);

    for step in 0..steps {
        let fixture = Fixture::new()?;
        assert!(fixture.begin()?.apply(stop_at(step)).is_err());
        assert!(fixture.title.join(PENDING).is_dir());
        assert_eq!(
            files(&fixture.saves())? == fixture.before,
            step == 0,
            "{step}"
        );

        assert_eq!(recover_interrupted_locked(&fixture.root)?, 1);
        assert_eq!(files(&fixture.saves())?, fixture.before, "step {step}");
        assert!(!fixture.saves().join("new-account").exists());
        fixture.assert_clean()?;
        assert_eq!(recover_interrupted_locked(&fixture.root)?, 0);
        assert_eq!(files(&fixture.saves())?, fixture.before);
    }
    Ok(())
}

#[test]
fn a_recovery_that_is_itself_interrupted_can_run_again() -> Result<()> {
    let fixture = Fixture::new()?;
    let transaction = fixture.begin()?;
    assert!(transaction.apply(stop_at(6)).is_err());
    let blocked = fixture.saves().join("old-only");
    fs::write(&blocked, b"in the way")?;
    let stuck = recover_interrupted_locked(&fixture.root).unwrap_err();
    assert!(format!("{stuck:#}").contains(".save-transaction"));
    assert!(fixture.title.join(PENDING).is_dir());

    fs::remove_file(&blocked)?;
    assert_eq!(recover_interrupted_locked(&fixture.root)?, 1);
    assert_eq!(files(&fixture.saves())?, fixture.before);
    fixture.assert_clean()
}

#[test]
fn a_finished_replacement_is_only_cleaned_up() -> Result<()> {
    let fixture = Fixture::new()?;
    let transaction = fixture.begin()?;
    assert!(transaction.apply(stop_at(6)).is_err());
    fs::write(transaction.dir.join(COMMITTED), b"1")?;
    assert_eq!(recover_interrupted_locked(&fixture.root)?, 0);
    assert_eq!(files(&fixture.saves())?, fixture.after());
    fixture.assert_clean()
}

#[test]
fn a_failed_restore_puts_every_save_back_at_once() -> Result<()> {
    let fixture = Fixture::new()?;
    let backup = fixture.title.join("save-backups/20260101-000000");
    fs::create_dir_all(&backup)?;
    fs::write(backup.join("a.sav"), b"a")?;
    fs::write(backup.join("blocked"), b"a folder is in the way")?;
    let blocked = fixture.saves().join("blocked/cache");
    fs::create_dir_all(&blocked)?;
    fs::write(blocked.join("entry.bin"), b"cached")?;
    let before = files(&fixture.saves())?;

    let refused = restore_backup(&fixture.root, TID, &backup).unwrap_err();
    assert!(
        format!("{refused:#}").contains("Your saves are unchanged"),
        "{refused:#}"
    );
    assert_eq!(files(&fixture.saves())?, before);
    assert!(!fixture.title.join(PENDING).exists());

    fs::remove_dir_all(fixture.saves().join("blocked"))?;
    restore_backup(&fixture.root, TID, &backup)?;
    assert_eq!(fs::read(fixture.saves().join("a.sav"))?, b"a");
    assert!(!fixture.saves().join("old-only").exists());
    assert_eq!(fs::read(fixture.saves().join("lmb.toml"))?, b"kept = true");
    Ok(())
}
