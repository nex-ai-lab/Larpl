use super::*;
use feedback_tests::all_pages;

fn write(root: &Path, rel: &str, bytes: &[u8]) -> Result<PathBuf> {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(&path, bytes)?;
    Ok(path)
}

fn mod_id(a: &AppState, path: &Path) -> Result<u32> {
    let entry = a.mod_inv.mods.iter().find(|entry| entry.path == path);
    a.mod_hit(&entry.context("Mod not found")?.id)
        .context("Mod has no hit")
}

fn arm(a: &mut AppState, id: u32) -> Result<Destructive> {
    let action = a.destructive_action(id).context("No confirmation needed")?;
    assert_eq!(click(a, id)?, Action::None);
    assert!(a.armed(&action));
    a.confirm.as_mut().unwrap().armed = Instant::now() - feedback::confirm_dwell();
    Ok(action)
}

#[test]
fn native_installs_never_offer_show_or_save_the_custom_binary_bypass() -> Result<()> {
    let hosted = tempfile::tempdir()?;
    let mut a = app(hosted.path())?;
    a.goto(Page::Tools);
    frame(&mut a)?;
    assert!(!parts(&a, ALLOW_CUSTOM_EXE).is_empty());
    click(&mut a, ALLOW_CUSTOM_EXE)?;
    assert!(saved(&a)?.launcher.allow_custom_binary);
    let shown = |a: &AppState| a.banners().iter().any(|b| b.text.contains("bypass"));
    assert!(shown(&a));

    let fixture = NativeFixture::new(true)?;
    let mut a = fixture.set_up()?;
    assert!(a.native_install() && a.cfg.launcher.allow_custom_binary);
    for page in all_pages() {
        a.goto(page);
        frame(&mut a)?;
        assert!(parts(&a, ALLOW_CUSTOM_EXE).is_empty(), "{page:?}");
        assert!(!shown(&a), "{page:?}");
    }
    let before = fs::read(fixture.root.join("lmb.toml"))?;
    for _ in 0..2 {
        assert!(a.activate(ALLOW_CUSTOM_EXE, 1, None).is_err());
        assert!(a.toggle_allow_custom_binary().is_err());
    }
    assert!(a.cfg.launcher.allow_custom_binary);
    assert_eq!(fs::read(fixture.root.join("lmb.toml"))?, before);
    Ok(())
}

#[test]
fn painted_mod_rows_keep_acting_on_their_own_mod_after_a_reorder() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let target = write(d.path(), "bin/scripts/m.luau", b"m")?;
    let other = write(d.path(), "bin/scripts/n.luau", b"n")?;
    a.refresh_mods();
    a.goto(Page::Mods);
    frame(&mut a)?;
    let (row, neighbor) = (mod_id(&a, &target)?, mod_id(&a, &other)?);
    let action = arm(&mut a, row + 3)?;
    frame(&mut a)?;

    let earlier = write(d.path(), "bin/scripts/a.luau", b"a")?;
    a.refresh_mods();
    assert_eq!(a.mod_index(row), Some(1));
    assert_ne!(mod_id(&a, &earlier)?, row);
    assert!(a.armed(&action));
    assert_eq!(click(&mut a, row + 2)?, Action::Reveal(target.clone()));
    assert!(a.confirm.is_none(), "another control disarms the deletion");

    arm(&mut a, row + 3)?;
    click(&mut a, row + 3)?;
    assert!(!target.exists());
    assert!(other.is_file() && earlier.is_file());

    assert!(click(&mut a, row + 1).is_err());
    assert!(click(&mut a, row + 2).is_err());
    assert_eq!(a.destructive_action(row + 3), None);
    assert!(other.is_file() && earlier.is_file());

    click(&mut a, neighbor + 1)?;
    assert!(!other.exists() && earlier.is_file());
    assert!(d.path().join("bin/scripts/disabled/n.luau").is_file());
    Ok(())
}

#[test]
fn a_refresh_drops_the_deletion_of_a_mod_that_moved_or_vanished() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let target = write(d.path(), "bin/scripts/m.luau", b"m")?;
    let other = write(d.path(), "bin/scripts/n.luau", b"n")?;
    a.refresh_mods();
    a.goto(Page::Mods);
    frame(&mut a)?;
    let row = mod_id(&a, &target)?;

    arm(&mut a, row + 3)?;
    a.refresh_mods();
    assert!(a.confirm.is_some());
    let moved = d.path().join("bin/scripts/disabled/m.luau");
    fs::create_dir_all(moved.parent().unwrap())?;
    fs::rename(&target, &moved)?;
    a.refresh_mods();
    assert!(a.confirm.is_none());
    click(&mut a, row + 3)?;
    assert!(moved.is_file() && a.confirm.is_some());

    fs::remove_file(&moved)?;
    a.refresh_mods();
    assert!(a.confirm.is_none());
    assert!(click(&mut a, row + 3).is_err());
    assert!(other.is_file());
    Ok(())
}

#[test]
fn deleting_the_focused_mod_moves_focus_to_its_neighbor() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for name in ["a", "b", "c"] {
        write(d.path(), &format!("bin/scripts/{name}.luau"), b"x")?;
    }
    a.refresh_mods();
    a.goto(Page::Mods);
    frame(&mut a)?;
    let middle = mod_id(&a, &d.path().join("bin/scripts/b.luau"))?;
    confirm_click(&mut a, middle + 3)?;
    frame(&mut a)?;
    let last = mod_id(&a, &d.path().join("bin/scripts/c.luau"))?;
    assert_eq!((a.focus, a.mod_selected), (last + 3, 1));
    a.input(Input::Key(38))?;
    assert_eq!(a.mod_selected, 0);
    Ok(())
}

#[test]
fn cleaning_a_duplicate_needs_confirmation_and_deletes_only_that_copy() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let live = write(d.path(), "bin/scripts/m.luau", b"live")?;
    let twin = write(d.path(), "bin/scripts/disabled/m.luau", b"twin")?;
    a.refresh_mods();
    a.goto(Page::Mods);
    frame(&mut a)?;
    let fix = |a: &AppState| {
        let ids: Vec<u32> = a
            .hits
            .iter()
            .map(|hit| hit.node)
            .filter(|id| (MOD_CONFLICT_FIX..MOD_CONFLICT_END).contains(id))
            .filter(|id| a.conflict_for(*id).is_some())
            .collect();
        ids.into_iter().next().context("No conflict fix")
    };
    let id = fix(&a)?;
    click(&mut a, id)?;
    frame(&mut a)?;
    click(&mut a, id)?;
    assert!(twin.is_file(), "a double click cleaned the duplicate");
    a.input(Input::Key(27))?;
    assert!(a.confirm.is_none() && twin.is_file());

    let first = write(d.path(), "bin/plugins/a.asi", b"live")?;
    let first_twin = write(d.path(), "bin/plugins/.disabled/a.asi", b"twin")?;
    frame(&mut a)?;
    arm(&mut a, id)?;
    a.refresh_mods();
    assert!(a.mod_inv.conflicts.iter().any(|c| c.id.contains("a.asi")));
    click(&mut a, id)?;
    assert!(live.is_file() && !twin.exists());
    assert!(first.is_file() && first_twin.is_file());

    frame(&mut a)?;
    let id = fix(&a)?;
    arm(&mut a, id)?;
    fs::remove_file(&first)?;
    assert!(click(&mut a, id).is_err());
    assert!(first_twin.is_file(), "the only remaining copy was deleted");
    Ok(())
}

#[test]
fn a_settings_warning_that_deletes_a_duplicate_also_needs_confirmation() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let live = write(d.path(), "bin/scripts/m.luau", b"live")?;
    let twin = write(d.path(), "bin/scripts/disabled/m.luau", b"twin")?;
    a.refresh_mods();
    a.recheck();
    let guard = a
        .guardrails
        .iter()
        .position(|guard| guard.id.starts_with("mods.dual_copy"))
        .context("No duplicate warning")?;
    let id = GUARD + guard as u32 * 4;
    a.activate(id, 1, None)?;
    assert!(twin.is_file() && a.confirm.is_some());
    a.activate(id, 1, None)?;
    assert!(twin.is_file(), "a double click cleaned the duplicate");
    a.confirm.as_mut().unwrap().armed = Instant::now() - feedback::confirm_dwell();
    a.activate(id, 1, None)?;
    assert!(live.is_file() && !twin.exists());
    Ok(())
}

#[test]
fn switching_installs_opens_the_other_launcher_only_after_running_work_settles() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut a = fixture.open()?;
    let other = tempfile::tempdir()?;
    let dir = other.path().canonicalize()?;
    assert!(a.open_native_install(&dir).is_err());
    write(&dir, "larp-launcher.exe", b"launcher")?;
    assert!(a.open_native_install(&dir).is_err());
    write(&dir, "larp.exe", b"native")?;
    assert!(a.open_native_install(&dir).is_err());
    write(&dir, "larp-manifest.json", b"{}")?;
    assert_eq!(a.open_native_install(&a.root.clone())?, Action::None);
    let act = a.open_native_install(&dir)?;
    let exe = core::resolved_root(&dir)?.join("larp-launcher.exe");
    assert_eq!(act, Action::Restart(exe.clone()));

    let (finish, finished) = mpsc::channel::<()>();
    let working = Arc::new(AtomicBool::new(true));
    let state = working.clone();
    a.start("Backing up saves", move |_| {
        finished.recv()?;
        state.store(false, Ordering::SeqCst);
        Ok(Job::Backup(None))
    })?;
    let opened = std::cell::RefCell::new(Vec::new());
    let relaunch = |exe: &Path| -> Result<()> {
        assert!(!working.load(Ordering::SeqCst), "work was still running");
        opened.borrow_mut().push(exe.to_owned());
        Ok(())
    };
    let mut gate = CloseGate::default();
    assert!(!gate.request(&mut a, act, relaunch));
    assert!(!gate.settle(&mut a, relaunch) && gate.closing());
    assert!(opened.borrow().is_empty());
    finish.send(())?;
    finish_task(&mut a)?;
    assert!(gate.settle(&mut a, relaunch));
    assert_eq!(*opened.borrow(), [exe]);
    Ok(())
}
