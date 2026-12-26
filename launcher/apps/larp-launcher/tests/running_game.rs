#![cfg(unix)]

use anyhow::Result;
use larp_launcher::saves;
use std::{
    fs,
    process::{Command, Stdio},
};

#[test]
fn saves_never_change_while_the_game_runs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("install");
    let slot = root.join("data/1234ABCD/saves/account/slot1.sav");
    fs::create_dir_all(slot.parent().unwrap())?;
    fs::write(&slot, b"earlier")?;
    let backup = saves::backup_saves(&root, "1234ABCD")?.unwrap();
    fs::write(&slot, b"latest")?;
    let source = dir.path().join("source");
    fs::create_dir_all(source.join("account"))?;
    fs::write(source.join("account/slot1.sav"), b"imported")?;

    let game = root.join("bin/larp");
    fs::create_dir_all(root.join("bin"))?;
    fs::copy("/bin/sh", &game)?;
    let mut running = Command::new(&game)
        .args(["-c", "read line"])
        .stdin(Stdio::piped())
        .spawn()?;
    let restored = saves::restore_backup(&root, "1234ABCD", &backup);
    let imported = saves::import_saves(&root, "1234ABCD", &source, false);
    running.kill()?;
    running.wait()?;
    for refused in [restored.unwrap_err(), imported.unwrap_err()] {
        assert!(format!("{refused:#}").contains("running"), "{refused:#}");
    }
    assert_eq!(fs::read(&slot)?, b"latest");

    saves::restore_backup(&root, "1234ABCD", &backup)?;
    assert_eq!(fs::read(&slot)?, b"earlier");
    Ok(())
}
