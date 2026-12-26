#[path = "combinatorial_tests.rs"]
mod combinatorial_tests;

use super::*;
use smoke::{click, fixture, frame};
use std::sync::{Mutex, atomic::AtomicBool};

fn app(dir: &Path) -> Result<AppState> {
    let mut a = fixture(dir, None, dir.join("art"))?;
    a.save_now("Setup complete", |c| {
        c.meta.setup_done = true;
        Ok(())
    })?;
    a.goto(Page::Home);
    a.until = 0.;
    frame(&mut a)?;
    Ok(a)
}

#[test]
fn first_person_fov_row_is_marked_experimental() {
    assert_eq!(
        ROWS[key("first_person_fov")].title,
        "First-person FOV (Experimental)"
    );
}

fn key(name: &str) -> usize {
    rows::index(name)
}

fn row_id(name: &str) -> u32 {
    ROW + key(name) as u32
}

fn show(a: &mut AppState, name: &str) -> Result<()> {
    a.focus = row_id(name);
    a.reveal = true;
    frame(a)?;
    frame(a)
}

fn parts(a: &AppState, id: u32) -> Vec<Part> {
    a.hits
        .iter()
        .filter(|h| h.node == id)
        .map(|h| h.part)
        .collect()
}

fn saved(a: &AppState) -> Result<LmbConfig> {
    store::load_lmb(&a.root)
}

fn pixel(a: &AppState, x: f32, y: f32) -> [u8; 4] {
    let img = a.software();
    let i = ((y as u32 * img.width + x as u32) * 4) as usize;
    [
        img.rgba[i],
        img.rgba[i + 1],
        img.rgba[i + 2],
        img.rgba[i + 3],
    ]
}

fn tab_active(a: &AppState, i: usize) -> bool {
    let r = paint::tab_rects(0., 0.)[i];
    let [red, green, _, _] = pixel(a, r.x + 8., r.y + r.h * 0.5);
    green > 200 && red < 160
}

struct Fake {
    code: Arc<Mutex<Option<i32>>>,
    killed: Arc<AtomicBool>,
}

impl GameProcess for Fake {
    fn try_wait(&mut self) -> Result<Option<i32>> {
        Ok(*self.code.lock().unwrap())
    }
    fn kill(&mut self) -> Result<()> {
        self.killed.store(true, Ordering::SeqCst);
        *self.code.lock().unwrap() = Some(1);
        Ok(())
    }
}

fn launch(a: &mut AppState) -> (Arc<Mutex<Option<i32>>>, Arc<AtomicBool>) {
    let code = Arc::new(Mutex::new(None));
    let killed = Arc::new(AtomicBool::new(false));
    a.begin_launch(Box::new(Fake {
        code: code.clone(),
        killed: killed.clone(),
    }));
    (code, killed)
}

fn poll_now(a: &mut AppState) -> Result<Action> {
    if let Some(l) = &mut a.launch {
        l.next_read = Instant::now();
    }
    a.poll()
}

fn finish_task(a: &mut AppState) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    while a.busy() {
        ensure!(Instant::now() < deadline, "Task did not finish");
        poll_now(a)?;
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

fn files_under(dir: &Path) -> Result<Vec<(PathBuf, Vec<u8>)>> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        for entry in fs::read_dir(&current)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.push((path.strip_prefix(dir)?.to_path_buf(), fs::read(&path)?));
            }
        }
    }
    found.sort();
    Ok(found)
}

#[test]
fn save_import_before_a_game_folder_infers_the_title_or_asks_for_the_game() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("install");
    fs::create_dir_all(&root)?;
    let mut a = app(&root)?;
    fs::remove_dir_all(root.join("data"))?;
    assert_eq!(a.title_id(), "00000000");

    let loose = d.path().join("loose");
    fs::create_dir_all(&loose)?;
    fs::write(loose.join("slot1.sav"), b"loose")?;
    let refused = a.import_saves_from(loose).unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "Select your game folder first, then import saves"
    );
    assert!(!a.busy());
    assert!(!root.join("data").exists());

    let old = d.path().join("LarpMoreBetter-v0.6.3");
    let slot = old.join("data/1234abcd/saves/0009000000000001");
    fs::create_dir_all(&slot)?;
    fs::write(slot.join("slot1.sav"), b"old-install")?;
    a.import_saves_from(old)?;
    finish_task(&mut a)?;
    assert_eq!(
        files_under(&root.join("data"))?,
        [(
            PathBuf::from("1234ABCD/saves/0009000000000001/slot1.sav"),
            b"old-install".to_vec()
        )]
    );
    assert_eq!(a.title_id(), "1234ABCD");
    Ok(())
}

fn write_logs(root: &Path, name: &str, body: &str) -> Result<()> {
    fs::create_dir_all(root.join("logs"))?;
    fs::write(root.join("logs").join(name), body)?;
    Ok(())
}

#[test]
fn settings_tabs_and_tools_highlight_on_each_view() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(TABS.len(), 9);
    for i in 0..9 {
        assert!(!parts(&a, NAV + i).is_empty(), "tab {i} missing");
    }
    assert!(parts(&a, NAV + 9).is_empty());
    assert!(tab_active(&a, 0) && !tab_active(&a, 7) && !tab_active(&a, 8));
    click(&mut a, NAV + 7)?;
    assert_eq!(a.page, Page::Mods);
    frame(&mut a)?;
    assert!(tab_active(&a, 7) && !tab_active(&a, 8));
    for (id, page) in [
        (NAV + 8, Page::Tools),
        (SHADERS, Page::Shader),
        (BACK, Page::Tools),
        (SAVES, Page::Saves),
        (BACK, Page::Tools),
        (HISTORY, Page::Snapshots),
        (BACK, Page::Tools),
    ] {
        click(&mut a, id)?;
        assert_eq!(a.page, page);
        frame(&mut a)?;
        assert!(tab_active(&a, 8), "Tools tab dark on {page:?}");
        assert!(!tab_active(&a, 0) && !tab_active(&a, 1) && !tab_active(&a, 7));
    }
    for (i, page) in PAGES.iter().enumerate() {
        click(&mut a, NAV + i as u32)?;
        assert_eq!(a.page, *page);
        frame(&mut a)?;
        assert!(tab_active(&a, i));
    }
    Ok(())
}

const HASH_A: &str = "370024dc8f908449370c7dc41b9eb4fa7d3202002e6cbc29071bcbb5be347ecc";
const HASH_B: &str = "b1946ac92492d2347c6235b4d2611184b1946ac92492d2347c6235b4d2611184";

fn ship(a: &mut AppState, version: &str, epoch: Option<&str>, hash: Option<&str>) {
    let r = a.release.as_mut().unwrap();
    r.is_v07 = true;
    r.version = version.into();
    r.version_info = Some(discover::VersionManifest {
        version: version.into(),
        cache_epoch: epoch.map(Into::into),
        shader_hash: hash.map(Into::into),
        ..Default::default()
    });
    a.load_config();
    a.until = 0.;
}

fn notices(a: &AppState) -> Vec<String> {
    a.banners()
        .into_iter()
        .filter(|b| b.buttons.iter().any(|(id, _)| *id == UPDATE_DISMISS))
        .map(|b| b.text)
        .collect()
}

fn pack(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    Ok(fs::write(dir.join("pack.data"), b"cached")?)
}

#[test]
fn same_cache_epoch_or_shader_hash_keeps_the_cache_and_says_so_once() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let cache = a
        .local_app_data
        .as_ref()
        .unwrap()
        .join("larp-more-better/cache-v07");
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert!(notices(&a).is_empty() && a.writable() && !a.external);
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.shader_hash.as_str(),
            meta.last_version.as_str()
        ),
        ("v070-a", HASH_A, "v0.7.0")
    );
    assert_eq!(
        (meta.cache_slot.as_str(), meta.old_cache_dir.as_str()),
        ("", "")
    );
    assert_eq!(a.cache_dir(), cache);
    pack(&cache)?;

    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert!(notices(&a).is_empty());

    ship(&mut a, "v0.7.1", Some("v070-a"), Some(HASH_B));
    let kept = "Updated to v0.7.1 — saves, settings, and shader cache kept (no recompile needed).";
    assert_eq!(notices(&a), [kept]);
    assert!(a.writable() && a.cache_dir() == cache);
    assert_eq!(saved(&a)?.meta.last_version, "v0.7.0");
    a.load_config();
    a.until = 0.;
    assert_eq!(notices(&a), [kept]);
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert!(notices(&a).is_empty() && !a.external);
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.shader_hash.as_str(),
            meta.last_version.as_str()
        ),
        ("v070-a", HASH_B, "v0.7.1")
    );
    a.load_config();
    assert!(notices(&a).is_empty());

    ship(&mut a, "v0.7.2", Some("v070-b"), Some(HASH_B));
    assert_eq!(
        notices(&a),
        ["Updated to v0.7.2 — saves, settings, and shader cache kept (no recompile needed)."]
    );
    assert_eq!(a.cache_dir(), cache);
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    let meta = saved(&a)?.meta;
    assert_eq!(
        (meta.cache_epoch.as_str(), meta.cache_slot.as_str()),
        ("v070-b", "")
    );
    assert!(cache.join("pack.data").is_file() && a.old_cache().is_none());
    Ok(())
}

#[test]
fn memory_and_prewarm_rows_persist_all_engine_choices() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut app = app(d.path())?;
    for memory in ["on", "auto", "off"] {
        for tier in ["full", "fast", "off"] {
            app.save_now("Memory and shader prewarm", |cfg| {
                ROWS[key("low_memory")].set(cfg, memory);
                ROWS[key("prewarm_tier")].set(cfg, tier);
                Ok(())
            })?;
            let cfg = saved(&app)?;
            assert_eq!(cfg.graphics.low_memory, memory);
            assert_eq!(cfg.graphics.prewarm_tier, tier);
        }
    }
    Ok(())
}

#[test]
fn new_cache_epoch_rotates_the_default_cache_and_offers_one_click_cleanup() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let managed = a.local_app_data.as_ref().unwrap().join("larp-more-better");
    let old = managed.join("cache-v07");
    let fresh = managed.join("cache-v070-b");
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    pack(&old)?;
    assert_eq!(a.cache_dir(), old);

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    let rotated = "New shader version (v070-b) — started a fresh shader cache; old cache can be cleaned up in Tools.";
    assert_eq!(notices(&a), [rotated]);
    assert!(a.writable() && !a.external);
    assert_eq!(a.cache_dir(), fresh);
    assert_eq!(a.old_cache(), Some(old.clone()));
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_slot.as_str(),
            Path::new(&meta.old_cache_dir),
            meta.cache_epoch.as_str()
        ),
        ("v070-b", old.as_path(), "v070-a")
    );
    assert_eq!(
        frontier::resolved_cache_dir(&a.root, &saved(&a)?, a.local_app_data.as_deref()),
        fresh
    );
    a.load_config();
    a.until = 0.;
    assert_eq!(notices(&a), [rotated]);
    assert_eq!(a.cache_dir(), fresh);
    pack(&fresh)?;
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert!(notices(&a).is_empty());
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.last_version.as_str(),
            meta.cache_slot.as_str()
        ),
        ("v070-b", "v0.7.1", "v070-b")
    );
    a.load_config();
    a.until = 0.;
    assert!(notices(&a).is_empty() && a.cache_dir() == fresh);
    finish_carry(&mut a)?;

    frame(&mut a)?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    click(&mut a, OLD_CACHE)?;
    smoke::wait(&mut a)?;
    assert!(!old.exists(), "old cache left behind");
    assert!(fresh.join("pack.data").is_file(), "active cache touched");
    assert!(saved(&a)?.meta.old_cache_dir.is_empty() && a.old_cache().is_none() && !a.external);
    frame(&mut a)?;
    assert!(parts(&a, OLD_CACHE).is_empty());
    Ok(())
}

fn rotated_slot_with_a_catalog_to_carry(a: &mut AppState) -> Result<(PathBuf, PathBuf, Vec<u8>)> {
    let managed = a.local_app_data.as_ref().unwrap().join("larp-more-better");
    let old = managed.join("cache-v07");
    ship(a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    pack(&old)?;
    fs::create_dir_all(old.join("pipelines"))?;
    let catalog = vec![0x5a; 3 << 20];
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        fs::write(old.join("pipelines").join(name), &catalog)?;
    }
    Ok((old, managed.join("cache-v070-b"), catalog))
}

fn slot_lock(slot: &Path) -> Result<fs::File> {
    let name = slot.file_name().unwrap().to_str().unwrap();
    Ok(fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(slot.with_file_name(format!(".{name}.catalog.lock")))?)
}

fn finish_carry(a: &mut AppState) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while a.carry_status().is_some() {
        ensure!(Instant::now() < deadline, "carry never finished");
        a.poll()?;
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

fn carried(slot: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = match fs::read_dir(slot.join("pipelines")) {
        Ok(entries) => entries
            .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
            .collect::<Result<_>>()?,
        Err(_) => Vec::new(),
    };
    names.sort();
    Ok(names)
}

#[test]
fn rotation_carries_the_pipeline_catalog_in_the_background_and_reports_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (old, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    assert!(a.carry_status().is_none() && !a.finishing());

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(saved(&a)?.meta.cache_slot, "v070-b");
    assert_eq!(a.cache_dir(), fresh);
    let status = a.carry_status().context("carry not reported")?;
    assert!(
        status.starts_with("Carrying compiled pipelines"),
        "{status}"
    );
    assert!(a.polling() && !a.busy());
    assert!(a.banners().iter().any(|b| b.text == status));
    for tool in [OLD_CACHE, CACHE_CLEAR] {
        assert_eq!(
            a.activate(tool, 1, None).unwrap_err().to_string(),
            "Wait for the shader cache carry-over to finish"
        );
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while !a.carry_status().is_some_and(|status| status.ends_with('%')) {
        ensure!(Instant::now() < deadline, "the carry never took the slot");
        std::thread::sleep(Duration::from_millis(5));
    }
    let lock = slot_lock(&fresh)?;
    assert!(
        lock.try_lock().is_err(),
        "the rotated slot was saved without its carry holding the slot"
    );

    finish_carry(&mut a)?;
    assert!(a.banners().iter().all(|b| !b.text.starts_with("Carrying")));
    lock.try_lock()
        .map_err(|_| anyhow::anyhow!("the finished carry kept the slot"))?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
        assert_eq!(fs::read(old.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(fs::read_dir(fresh.join("pipelines"))?.count(), 2);
    Ok(())
}

#[test]
fn a_carry_that_could_not_take_the_slot_runs_on_the_next_open() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    let playing = slot_lock(&fresh)?;
    playing.lock()?;

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(saved(&a)?.meta.cache_slot, "v070-b");
    finish_carry(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    drop(a);

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    assert_eq!(
        carried(&fresh)?,
        [String::new(); 0],
        "a carry ran under a running game"
    );
    drop(reopened);
    playing.unlock()?;

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert!(reopened.carry_status().is_some());
    finish_carry(&mut reopened)?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }

    let playing = slot_lock(&fresh)?;
    playing.lock()?;
    let mut settled = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut settled, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut settled)?;
    playing.unlock()?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(carried(&fresh)?.len(), 2);
    Ok(())
}

#[test]
fn quitting_stops_the_carry_at_once_and_the_next_open_finishes_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert!(a.carry_status().is_some());

    a.prepare_close();
    assert!(a.carry_status().is_none() && !a.finishing());
    let published = |slot: &Path| -> Result<Vec<String>> {
        Ok(carried(slot)?
            .into_iter()
            .filter(|name| !name.ends_with(".carrying"))
            .collect())
    };
    let at_quit = published(&fresh)?;
    slot_lock(&fresh)?
        .try_lock()
        .map_err(|_| anyhow::anyhow!("quitting kept the slot"))?;
    drop(a);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        published(&fresh)?,
        at_quit,
        "a stopped carry published after the launcher quit"
    );

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(carried(&fresh)?.len(), 2);
    Ok(())
}

#[test]
fn quitting_keeps_a_stalled_carry_and_its_slot_until_the_worker_exits() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, _) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    let playing = slot_lock(&fresh)?;
    playing.lock()?;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut a)?;
    playing.unlock()?;
    let carry = frontier::CatalogCarry::pending(&a.root, &a.cfg, a.local_app_data.as_deref())
        .context("carry still pending")?;
    let (job, resume) = frontier::CarryJob::stalled(carry, Duration::from_secs(60))?;
    a.carry_job = Some(job);

    a.prepare_close();
    assert!(
        a.carry_status().is_some(),
        "quitting dropped a carry whose worker still owns the slot"
    );
    for tool in [OLD_CACHE, CACHE_CLEAR] {
        assert_eq!(
            a.activate(tool, 1, None).unwrap_err().to_string(),
            "Wait for the shader cache carry-over to finish"
        );
    }
    assert!(
        slot_lock(&fresh)?.try_lock().is_err(),
        "the slot was free while the stopped carry still ran"
    );

    resume.send(())?;
    finish_carry(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    slot_lock(&fresh)?
        .try_lock()
        .map_err(|_| anyhow::anyhow!("the finished carry kept the slot"))?;
    Ok(())
}

#[test]
fn quit_and_restart_wait_for_a_stalled_carry_to_release_the_slot() -> Result<()> {
    for restart in [false, true] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        let (_, fresh, _) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
        let playing = slot_lock(&fresh)?;
        playing.lock()?;
        ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
        finish_carry(&mut a)?;
        playing.unlock()?;
        let carry = frontier::CatalogCarry::pending(&a.root, &a.cfg, a.local_app_data.as_deref())
            .context("carry still pending")?;
        let (job, resume) = frontier::CarryJob::stalled(carry, Duration::from_secs(60))?;
        a.carry_job = Some(job);

        let exe = d.path().join("larp-launcher.exe");
        let act = if restart {
            Action::Restart(exe.clone())
        } else {
            Action::Quit
        };
        let relaunched = std::cell::RefCell::new(Vec::new());
        let relaunch = |exe: &Path| -> Result<()> {
            let free = slot_lock(&fresh)?.try_lock().is_ok();
            relaunched.borrow_mut().push((exe.to_owned(), free));
            Ok(())
        };
        let mut gate = CloseGate::default();
        assert!(
            !gate.request(&mut a, act, relaunch),
            "the window closed while a stalled carry owned the slot"
        );
        assert!(gate.closing() && a.finishing());
        assert!(!gate.settle(&mut a, relaunch));
        assert!(
            relaunched.borrow().is_empty(),
            "the replacement started before the carry settled"
        );
        assert!(slot_lock(&fresh)?.try_lock().is_err());

        resume.send(())?;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            a.poll()?;
            if gate.settle(&mut a, relaunch) {
                break;
            }
            ensure!(Instant::now() < deadline, "the window never closed");
            std::thread::sleep(Duration::from_millis(10));
        }
        let expected = if restart { vec![(exe, true)] } else { vec![] };
        assert_eq!(*relaunched.borrow(), expected);
    }
    Ok(())
}

#[test]
fn an_idle_window_closes_at_once_and_a_failed_restart_keeps_it_open() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let exe = d.path().join("larp-launcher.exe");

    let mut gate = CloseGate::default();
    assert!(!gate.request(&mut a, Action::Restart(exe.clone()), |exe| {
        bail!("Updated launcher missing at {}", exe.display())
    }));
    assert!(!gate.closing());

    let mut spawned = None;
    assert!(
        CloseGate::default().request(&mut a, Action::Restart(exe.clone()), |exe| {
            spawned = Some(exe.to_owned());
            Ok(())
        })
    );
    assert_eq!(spawned, Some(exe));
    assert!(CloseGate::default().request(&mut a, Action::Quit, |_| bail!("Quit relaunched")));
    Ok(())
}

#[test]
fn clearing_the_cache_never_brings_back_a_carried_legacy_catalog() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let legacy = a
        .local_app_data
        .as_ref()
        .unwrap()
        .join("larp-epoch3-frontier/cache-v06");
    pack(&legacy)?;
    fs::create_dir_all(legacy.join("pipelines"))?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        fs::write(legacy.join("pipelines").join(name), b"v06 catalog")?;
    }
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert_eq!(a.cache_dir(), legacy);
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut a)?;
    let fresh = a.cache_dir();
    assert_ne!(fresh, legacy);
    assert_eq!(carried(&fresh)?.len(), 2);
    assert!(
        a.old_cache().is_none(),
        "a v06 cache was offered for deletion"
    );

    a.activate(CACHE_CLEAR, 1, None)?;
    smoke::wait(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    assert!(saved(&a)?.meta.old_cache_dir.is_empty());
    drop(a);

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    assert_eq!(
        carried(&fresh)?,
        [String::new(); 0],
        "a cleared cache got the legacy catalog back"
    );
    assert!(legacy.join("pipelines/created-shaders.bin").is_file());
    Ok(())
}

#[test]
fn new_cache_epoch_never_moves_a_custom_cache_folder() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let custom = a.root.join("my shaders");
    fs::create_dir_all(&custom)?;
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    a.choose_cache_dir(custom.clone())?;
    a.until = 0.;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(
        notices(&a),
        [
            "New shader version (v070-b) — custom shader cache folder kept; shaders recompile on next launch."
        ]
    );
    assert_eq!(a.cache_dir(), custom);
    assert_eq!(saved(&a)?.meta.cache_dir, custom.to_str().unwrap());
    assert!(a.old_cache().is_none());
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert_eq!(saved(&a)?.meta.cache_dir, custom.to_str().unwrap());
    a.save_now("Default cache", |c| {
        c.meta.cache_dir.clear();
        Ok(())
    })?;
    assert_eq!(
        a.cache_dir(),
        a.local_app_data
            .as_ref()
            .unwrap()
            .join("larp-more-better/cache-v070-b")
    );
    Ok(())
}

#[test]
fn old_cache_cleanup_refuses_paths_the_launcher_does_not_own() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    let active = a.cache_dir();
    pack(&active)?;
    let outside = tempfile::tempdir()?;
    pack(&outside.path().join("cache-v07"))?;
    pack(&a.root.join("cache-v06"))?;
    pack(&a.root.join("saves"))?;
    pack(&a.root.join("nested/cache-v07"))?;
    for target in [
        active.clone(),
        outside.path().join("cache-v07"),
        a.root.join("cache-v06"),
        a.root.join("saves"),
        a.root.join("nested/cache-v07"),
        a.root.clone(),
    ] {
        let raw = target.to_str().unwrap().to_owned();
        a.save_now("Hand edit", |c| {
            c.meta.old_cache_dir = raw;
            Ok(())
        })?;
        assert!(
            a.old_cache().is_none(),
            "{} offered for deletion",
            target.display()
        );
        assert!(a.activate(OLD_CACHE, 0, None).is_err());
        assert!(target.join("pack.data").is_file() || target == a.root);
    }
    Ok(())
}

#[test]
fn dlc_dualsense_vodka_and_hdr_steps() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 6)?;
    frame(&mut a)?;
    for name in ["ultimate_edition", "vice_city_pack"] {
        show(&mut a, name)?;
        click(&mut a, row_id(name))?;
    }
    a.flush()?;
    let s = saved(&a)?;
    assert!(s.addons.ultimate_edition && s.addons.vice_city_pack);
    click(&mut a, NAV + 3)?;
    frame(&mut a)?;
    show(&mut a, "preset")?;
    a.activate(row_id("preset"), 1, None)?;
    a.activate(row_id("preset"), 1, None)?;
    show(&mut a, "ds_speaker")?;
    let speaker = a.cfg.controls.ds_speaker;
    click(&mut a, row_id("ds_speaker"))?;
    a.flush()?;
    let s = saved(&a)?;
    assert_eq!(s.controls.preset, "vodka");
    assert_eq!(
        s.controls.bindings.get("enter_vehicle").map(String::as_str),
        Some("F")
    );
    assert_eq!(
        s.controls.bindings.get("jump").map(String::as_str),
        Some("E")
    );
    assert_eq!(
        s.controls
            .bindings
            .get("partial_trigger")
            .map(String::as_str),
        Some("ALT")
    );
    assert_eq!(s.controls.ds_speaker, !speaker);
    click(&mut a, NAV + 2)?;
    a.save_now("HDR off", |c| {
        c.display.hdr = false;
        Ok(())
    })?;
    show(&mut a, "hdr_peak_nits")?;
    assert!(parts(&a, row_id("hdr_peak_nits")).contains(&Part::SliderTrack));
    show(&mut a, "hdr_brightness")?;
    assert_eq!(a.value_label(key("hdr_brightness")), "1.00×");
    a.activate(row_id("hdr_brightness"), 1, None)?;
    assert_eq!(a.value_label(key("hdr_brightness")), "1.05×");
    Ok(())
}

struct CountingHttp(Arc<AtomicUsize>);

impl updater::HttpClient for CountingHttp {
    fn get_bytes(&self, _url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        bail!("offline")
    }
}

#[test]
fn recomplauncher_suppresses_the_startup_update_check() -> Result<()> {
    use std::ffi::OsStr;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let calls = Arc::new(AtomicUsize::new(0));
    a.http = Arc::new(CountingHttp(calls.clone()));
    a.smoke = false;
    assert!(a.cfg.ui.check_updates && a.release.is_some() && a.update_job.is_none());
    a.passive_update_check(Some(OsStr::new("1")));
    assert!(a.update_job.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    for allowed in [Some(OsStr::new("0")), None] {
        a.passive_update_check(allowed);
        let job = a.update_job.take().context("update check did not start")?;
        assert!(job.join().unwrap().is_err());
    }
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    Ok(())
}

#[test]
fn wheel_scrolls_without_leaving_pointer_mode() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 1)?;
    frame(&mut a)?;
    assert!(a.scroll_max > 132.);
    a.input(Input::Move(600., 300.))?;
    let focus = a.focus;
    a.input(Input::Wheel(-1.))?;
    assert_eq!(a.mode, InputMode::Pointer);
    assert_eq!(a.scroll, 132.);
    assert_eq!(a.focus, focus);
    a.input(Input::Wheel(3.))?;
    assert_eq!(a.scroll, 0.);
    assert_eq!(a.mode, InputMode::Pointer);
    Ok(())
}

#[test]
fn focus_reloads_external_edits_or_asks() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let outside = |heatwave: bool| -> Result<()> {
        let mut c = store::load_lmb(d.path())?;
        c.graphics.heatwave = heatwave;
        c.ui.hud_specs = !c.ui.hud_specs;
        store::save_lmb(d.path(), &c, "outside")?;
        Ok(())
    };
    let outside_vignette = |vignette: bool, heatwave: bool| -> Result<()> {
        let mut c = store::load_lmb(d.path())?;
        c.graphics.vignette = vignette;
        c.graphics.heatwave = heatwave;
        store::save_lmb(d.path(), &c, "outside conflict")?;
        Ok(())
    };
    // 1. Idle external edit reloads cleanly.
    let before = a.cfg.graphics.heatwave;
    outside(!before)?;
    a.check_external();
    assert_eq!(a.cfg.graphics.heatwave, !before);
    assert!(!a.external);

    // 2. Non-conflicting external edit rebases cleanly without forcing discard/overwrite.
    a.edit("Vignette", |c| c.graphics.vignette = !c.graphics.vignette)?;
    let mine = a.cfg.graphics.vignette;
    outside(before)?;
    a.check_external();
    assert!(
        !a.external,
        "non-conflicting external edit must rebase cleanly"
    );
    assert_eq!(a.cfg.graphics.vignette, mine);
    assert_eq!(a.cfg.graphics.heatwave, before);
    a.flush()?;
    let merged = saved(&a)?;
    assert_eq!(merged.graphics.vignette, mine);
    assert_eq!(merged.graphics.heatwave, before);

    // 3. Conflicting external edit on the SAME key still shows Reload / Keep mine banner.
    a.edit("Frame rate", |c| c.display.frame_rate = 120)?;
    let mut disk = store::load_lmb(d.path())?;
    disk.display.frame_rate = 90;
    store::save_lmb(d.path(), &disk, "outside conflict")?;
    a.check_external();
    assert!(
        a.external
            && a.banners()
                .iter()
                .any(|b| b.buttons.iter().any(|(id, _)| *id == EXT_RELOAD))
    );
    assert!(a.flush().is_err());
    a.activate(EXT_KEEP, 1, None)?;
    assert!(!a.external);
    assert_eq!(saved(&a)?.display.frame_rate, 120);

    a.edit("Frame rate", |c| c.display.frame_rate = 144)?;
    outside_vignette(!mine, !before)?;
    let mut disk = store::load_lmb(d.path())?;
    disk.display.frame_rate = 60;
    store::save_lmb(d.path(), &disk, "outside conflict 2")?;
    a.check_external();
    assert!(a.external);
    frame(&mut a)?;
    click(&mut a, EXT_RELOAD)?;
    assert!(!a.external && a.pending.is_none());
    assert_eq!(a.cfg.display.frame_rate, 60);
    assert_eq!(a.cfg.graphics.vignette, !mine);
    assert_eq!(a.cfg.graphics.heatwave, !before);
    Ok(())
}

#[test]
fn typed_values_commit_on_blur_tab_switch_and_play() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 2)?;
    frame(&mut a)?;
    let rate = key("frame_rate");
    a.typing = Some((rate, "144".into()));
    click(&mut a, NAV + 3)?;
    a.flush()?;
    assert_eq!(saved(&a)?.display.frame_rate, 144);
    a.typing = Some((rate, "0".into()));
    a.goto(Page::Home);
    assert_eq!(a.cfg.display.frame_rate, 0);
    frame(&mut a)?;
    click(&mut a, NAV + 1)?;
    a.typing = Some((key("extra_ids"), "ABCD1234,WXYZ9876".into()));
    frame(&mut a)?;
    click(&mut a, NAV + 0)?;
    frame(&mut a)?;
    a.typing = Some((rate, "200".into()));
    assert_eq!(click(&mut a, PLAY)?, Action::Play);
    let s = saved(&a)?;
    assert_eq!(s.display.frame_rate, 200);
    assert_eq!(s.addons.extra_ids, vec!["ABCD1234", "WXYZ9876"]);
    Ok(())
}

#[test]
fn close_flush_logs_and_never_traps() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.edit("Vignette", |c| c.graphics.vignette = !c.graphics.vignette)?;
    let mut c = store::load_lmb(d.path())?;
    c.ui.hud_specs = !c.ui.hud_specs;
    store::save_lmb(d.path(), &c, "outside")?;
    a.prepare_close();
    assert!(a.save_error.is_some());
    assert!(
        fs::read_to_string(d.path().join("logs/launcher.log"))
            .is_ok_and(|l| l.contains("Close: unsaved changes dropped"))
    );
    Ok(())
}

#[test]
fn launching_hides_on_window_ready_and_restores_on_exit() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (code, _) = launch(&mut a);
    assert_eq!(a.page, Page::Launching);
    frame(&mut a)?;
    assert!(parts(&a, NAV).is_empty() && !parts(&a, CANCEL).is_empty());
    assert!(a.edit("Blocked", |c| c.graphics.vignette = false).is_err());
    write_logs(
        d.path(),
        "prewarm-progress.json",
        r#"{"phase":"compiling_shaders","done":5,"total":10,"message":"Pipelines"}"#,
    )?;
    assert_eq!(poll_now(&mut a)?, Action::None);
    let l = a.launch.as_ref().unwrap();
    assert_eq!(l.fraction(), Some(0.5));
    assert_eq!(l.phase(), "Compiling shaders");
    frame(&mut a)?;
    write_logs(
        d.path(),
        "prewarm-progress.json",
        r#"{"phase":"window_ready","done":10,"total":10}"#,
    )?;
    assert_eq!(poll_now(&mut a)?, Action::Hide);
    assert_eq!(poll_now(&mut a)?, Action::None);
    let mut c = store::load_lmb(d.path())?;
    c.graphics.heatwave = !a.cfg.graphics.heatwave;
    store::save_lmb(d.path(), &c, "in game")?;
    *code.lock().unwrap() = Some(0);
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Home);
    assert!(a.launch.is_none());
    assert_eq!(a.cfg.graphics.heatwave, c.graphics.heatwave);
    assert!(!a.external);
    Ok(())
}

#[test]
fn cancel_stops_the_supervisor() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, killed) = launch(&mut a);
    frame(&mut a)?;
    click(&mut a, CANCEL)?;
    assert!(killed.load(Ordering::SeqCst));
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Home);
    assert!(a.crash.is_none() && a.launch_error.is_none());
    Ok(())
}

#[test]
fn crash_page_decodes_device_removed_with_hashes() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (code, _) = launch(&mut a);
    let exit = 0x887A0005_u32 as i32;
    write_logs(
        d.path(),
        "session.json",
        &format!(
            r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
            unix_now()
        ),
    )?;
    write_logs(
        d.path(),
        "pipelines-in-flight.txt",
        "0123456789abcdef\nfedcba9876543210\n",
    )?;
    *code.lock().unwrap() = Some(exit);
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Crash);
    let diag = a.crash.clone().unwrap();
    assert_eq!(diag.code_hex, "0x887A0005");
    assert_eq!(diag.faulting_pipelines.len(), 2);
    let fixes = a.crash_fixes();
    assert_eq!(
        fixes.iter().map(Fix::label).collect::<Vec<_>>(),
        [
            "Fix NVIDIA Shader Heap",
            "Skip Faulting Shader(s)",
            "Switch to x86-64-v3",
            "Clear Shader Cache",
            "Restore Last Working Settings",
            "Create Bug Report Zip",
            "Dismiss"
        ]
    );
    assert!(fixes[0].recommended(&diag) && fixes[1].recommended(&diag));
    assert!(!fixes[2].recommended(&diag));
    frame(&mut a)?;
    for i in 0..fixes.len() as u32 {
        assert!(!parts(&a, CRASH + i).is_empty());
    }
    click(&mut a, CRASH + 1)?;
    assert!(a.message.contains("2 shader pipeline"), "{}", a.message);
    frame(&mut a)?;
    click(&mut a, CRASH + 6)?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

#[test]
fn crash_page_offers_v3_for_illegal_instruction() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (code, _) = launch(&mut a);
    let exit = 0xC000001D_u32 as i32;
    write_logs(
        d.path(),
        "session.json",
        &format!(
            r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
            unix_now()
        ),
    )?;
    *code.lock().unwrap() = Some(exit);
    poll_now(&mut a)?;
    assert_eq!(a.page, Page::Crash);
    let diag = a.crash.clone().unwrap();
    let fixes = a.crash_fixes();
    assert!(!fixes.iter().any(|f| matches!(f, Fix::Skip(_))));
    let v3 = fixes.iter().position(|f| *f == Fix::V3).unwrap();
    assert!(fixes[v3].recommended(&diag) && !fixes[0].recommended(&diag));
    frame(&mut a)?;
    click(&mut a, CRASH + v3 as u32)?;
    assert!(a.message.contains("x86-64-v3"));
    a.input(Input::Key(27))?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

#[test]
fn launcher_failure_without_receipt_shows_banner() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    write_logs(
        d.path(),
        "session.json",
        r#"{"start":1,"exit_code":1,"pending":false}"#,
    )?;
    write_logs(
        d.path(),
        "play.log.err",
        "old\nCould not start the game: Select target executable\n\n",
    )?;
    let (code, _) = launch(&mut a);
    *code.lock().unwrap() = Some(1);
    poll_now(&mut a)?;
    assert_eq!(a.page, Page::Home);
    assert!(a.crash.is_none());
    let reason = a.launch_error.clone().unwrap();
    assert_eq!(reason, "Could not start the game: Select target executable");
    frame(&mut a)?;
    click(&mut a, LAUNCH_DISMISS)?;
    assert!(a.launch_error.is_none());
    Ok(())
}

#[test]
fn migration_tree_and_quarantine_banners() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("Tree", |c| {
        c.graphics.tree_tessellation_enabled = true;
        Ok(())
    })?;
    a.migration = Some(migrate::MigrationReport {
        migrated: true,
        tree_tess_carryover: true,
        ..Default::default()
    });
    frame(&mut a)?;
    let texts: Vec<_> = a
        .banners()
        .iter()
        .flat_map(|b| b.buttons.iter().map(|(_, t)| *t))
        .collect();
    assert!(texts.contains(&"Reset tree_tessellation_enabled to Off"));
    click(&mut a, TREE_FIX)?;
    assert!(!saved(&a)?.graphics.tree_tessellation_enabled);
    frame(&mut a)?;
    click(&mut a, MIG_DISMISS)?;
    assert!(a.banners().is_empty());
    let sr = d.path().join("bin/shader-replace");
    fs::create_dir_all(&sr)?;
    fs::write(sr.join("b1.dxil"), b"old")?;
    let release = a.release.as_mut().unwrap();
    release.is_v07 = true;
    release.version = "v0.7.0-ux-preview".into();
    fs::write(
        sr.join("MANIFEST.json"),
        r#"{"release":"v0.7.0-ux-preview","version":"v0.7.0-ux-preview","compat_version":"v0.7.0","files":{"b1.dxil":"fixture"}}"#,
    )?;
    a.load_config();
    assert!(a.quarantine.is_none() && sr.join("b1.dxil").is_file());
    fs::write(
        sr.join("MANIFEST.json"),
        r#"{"release":"v0.6.3","files":{"b1.dxil":"fixture"}}"#,
    )?;
    a.load_config();
    assert_eq!(a.page, Page::Home);
    let notice = a.quarantine.clone().context("quarantine banner")?;
    assert!(!sr.join("b1.dxil").exists());
    let banner = &a.banners()[0];
    assert!(
        banner
            .text
            .contains(&notice.quarantined_to.display().to_string())
    );
    a.until = 0.;
    frame(&mut a)?;
    click(&mut a, QUAR_RESTORE)?;
    assert!(sr.join("b1.dxil").is_file() && a.quarantine.is_none());
    Ok(())
}

#[test]
fn update_banner_offers_preserving_update_or_download() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.version = "v0.7.0".into();
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "- Auto-updater with SHA-256 verification".into(),
        prerelease: false,
        html_url: None,
        asset_name: None,
        asset_url: None,
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: None,
        total_bytes: None,
        source: Some("github".into()),
    });
    frame(&mut a)?;
    assert_eq!(
        click(&mut a, UPDATE_OPEN)?,
        Action::Draft(format!("{RELEASES}/tag/v0.7.1"))
    );
    assert!(a.banners().iter().any(|b| {
        b.text.contains("v0.7.0 → v0.7.1 available")
            && b.text.contains("Auto-updater")
            && b.buttons == vec![(UPDATE_OPEN, "Release Notes"), (UPDATE_LATER, "Later")]
    }));

    a.update.as_mut().unwrap().asset_url = Some("https://example.invalid/lmb.zip".into());
    frame(&mut a)?;
    assert!(a.banners().iter().any(|b| {
        b.buttons
            == vec![
                (UPDATE_APPLY, "Update & Restart"),
                (UPDATE_OPEN, "Release Notes"),
                (UPDATE_LATER, "Later"),
            ]
    }));

    // Clicking Later hides the Home banner for this session.
    click(&mut a, UPDATE_LATER)?;
    frame(&mut a)?;
    assert!(
        !a.banners()
            .iter()
            .any(|b| b.buttons.iter().any(|(id, _)| *id == UPDATE_APPLY))
    );
    Ok(())
}

#[test]
fn setup_lists_titles_and_recommends_for_vram() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.goto(Page::Setup(1));
    a.hw.dedicated_mib = Some(8 * 1024);
    frame(&mut a)?;
    assert!(!parts(&a, BROWSE).is_empty());
    click(&mut a, NEXT)?;
    assert_eq!(a.page, Page::Setup(2));
    assert_eq!(a.focus, PRESET + a.recommended() as u32);
    frame(&mut a)?;
    click(&mut a, NEXT)?;
    assert_eq!(a.page, Page::Setup(3));
    assert_eq!(a.selected(), Some(a.recommended()));
    frame(&mut a)?;
    click(&mut a, DONE)?;
    assert!(saved(&a)?.meta.setup_done && a.page == Page::Home);
    Ok(())
}

#[test]
fn tools_open_files_and_folders() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    let Action::Open(path) = click(&mut a, LMB_FILE)? else {
        bail!("lmb.toml not opened")
    };
    assert!(path.ends_with("lmb.toml") && path.is_file());
    assert!(matches!(click(&mut a, LOGS)?, Action::Open(p) if p.ends_with("logs")));
    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    let Action::Open(cache) = click(&mut a, CACHE_OPEN)? else {
        bail!("cache folder not opened")
    };
    assert_eq!(cache, a.cache_dir());
    Ok(())
}

#[test]
fn snapshots_show_time_and_summary_not_ids() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.preset(0)?;
    a.preset(4)?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    click(&mut a, HISTORY)?;
    assert!(!a.snapshots.is_empty());
    frame(&mut a)?;
    let snap = a.snapshots[0].clone();
    assert!(!snap.display_time.is_empty() && !snap.display_time.contains(&snap.id));
    click(&mut a, RESTORE)?;
    assert!(a.message.contains("restored"));
    Ok(())
}

fn on_graphics(dir: &Path) -> Result<AppState> {
    let mut a = app(dir)?;
    click(&mut a, NAV + 1)?;
    frame(&mut a)?;
    Ok(a)
}

fn first_row_rect(a: &AppState) -> Result<(u32, Rect)> {
    let id = a.first_row();
    let r = a
        .hits
        .iter()
        .find(|h| h.node == id && h.part != Part::Label)
        .context("first row hit")?
        .rect;
    Ok((id, r))
}

#[test]
fn disabled_row_click_only_focuses_and_stale_frame_is_rejected() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("HDR override", |c| {
        c.overrides
            .insert("LARP_HDR_PAPER_WHITE".into(), "203".into());
        Ok(())
    })?;
    click(&mut a, NAV + 2)?;
    let name = "hdr_paper_white";
    show(&mut a, name)?;
    let id = row_id(name);
    let r = a
        .hits
        .iter()
        .find(|h| h.node == id && h.part == Part::Label)
        .context("dimmed row label")?
        .rect;
    let (x, y) = (r.x + r.w / 2., r.y + r.h / 2.);
    let bytes = fs::read(d.path().join("lmb.toml"))?;
    let snapshots = store::snapshots(d.path())?;
    let value = ROWS[key(name)].get(&a.cfg);
    a.input(Input::Down(x, y))?;
    a.input(Input::Up(x, y))?;
    assert_eq!(a.focus, id);
    assert_eq!(ROWS[key(name)].get(&a.cfg), value);
    assert!(a.pending.is_none());
    assert_eq!(fs::read(d.path().join("lmb.toml"))?, bytes);
    assert_eq!(store::snapshots(d.path())?, snapshots);
    a.focus = NAV;
    a.hits.restamp(Default::default());
    a.input(Input::Move(x + 1., y))?;
    assert_eq!(a.focus, NAV);
    Ok(())
}

#[test]
fn stationary_mouse_does_not_steal_focus() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let (_, r) = first_row_rect(&a)?;
    let still = Input::Move(r.x + 3., r.y + 3.);
    a.input(still.clone())?;
    for input in [Input::Key(40), Input::Pad(2)] {
        a.input(input)?;
        let previous = (a.mode, a.focus, a.hover);
        assert_ne!(a.mode, InputMode::Pointer);
        a.input(still.clone())?;
        assert_eq!(previous, (a.mode, a.focus, a.hover));
    }
    Ok(())
}

#[test]
fn first_move_after_leave_preserves_keyboard_and_pad() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let (id, r) = first_row_rect(&a)?;
    let (x, y) = (r.x + 5., r.y + 5.);
    for input in [Input::Pad(2), Input::Key(40)] {
        a.clear_pointer(true);
        a.input(input.clone())?;
        let before = (a.mode, a.focus, a.hover);
        a.input(Input::Move(x, y))?;
        assert_eq!(a.pointer, Some((x, y)));
        assert_eq!((a.mode, a.focus, a.hover), before);
        a.input(Input::Move(x + 1., y))?;
        assert_eq!((a.mode, a.focus), (InputMode::Pointer, id));
        a.clear_pointer(true);
        a.input(input)?;
        a.input(Input::Down(x, y))?;
        assert_eq!(a.mode, InputMode::Pointer);
        a.input(Input::Up(x, y))?;
        frame(&mut a)?;
    }
    Ok(())
}

#[test]
fn fork_without_release_is_read_only() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = AppState::open(d.path(), d.path().join("art"), true)?;
    frame(&mut a)?;
    assert!(!a.writable());
    assert!(!a.hits.iter().any(|h| (PRESET..NAV).contains(&h.node)));
    assert!(a.preset(3).is_err());
    assert!(!d.path().join("lmb.toml").exists());
    Ok(())
}

#[test]
fn coalesced_edits_write_one_snapshot_and_undo_restores_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let before = fs::read(d.path().join("lmb.toml"))?;
    let count = store::snapshots(d.path())?.len();
    show(&mut a, "ray_reconstruction")?;
    let id = row_id("ray_reconstruction");
    for _ in 0..3 {
        click(&mut a, id)?;
        frame(&mut a)?;
    }
    assert_eq!(store::snapshots(d.path())?.len(), count);
    a.pending = Some(Instant::now());
    a.poll()?;
    assert_eq!(store::snapshots(d.path())?.len(), count + 1);
    assert_ne!(fs::read(d.path().join("lmb.toml"))?, before);
    a.activate(UNDO, 1, None)?;
    assert_eq!(fs::read(d.path().join("lmb.toml"))?, before);
    Ok(())
}

#[test]
fn probe_failure_and_steam_consent_never_block_play() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.probe = Some(std::thread::spawn(|| bail!("Driver unavailable")));
    assert!(!a.busy());
    a.first_steam = false;
    a.goto(Page::Setup(3));
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    while !a.probe.as_ref().unwrap().is_finished() {
        std::thread::yield_now()
    }
    a.poll()?;
    assert!(a.heap_status.contains("Driver unavailable"));
    assert!(!a.close_steam);
    a.activate(CONSENT, 1, None)?;
    assert!(a.close_steam);
    a.steam.clear();
    a.first_steam = true;
    a.goto(Page::Setup(3));
    a.activate(PLAY, 1, None)?;
    assert!(a.message.contains("Tools") && !a.first_steam && !a.close_steam);
    Ok(())
}

#[test]
fn setup_saves_resolvable_folder_or_exact_exe() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let mut a = fixture(root, None, root.join("art"))?;
    let dir = root.join("title");
    fs::create_dir(&dir)?;
    let exe = dir.join("selected.exe");
    fs::write(&exe, [])?;
    for mode in ["single", "ambiguous", "manifest"] {
        if mode == "ambiguous" {
            fs::write(dir.join("helper.exe"), [])?;
        }
        if mode == "manifest" {
            fs::write(
                dir.join("MicrosoftGame.config"),
                r#"<Game><Executable Name="selected.exe"/></Game>"#,
            )?;
        }
        let expected = if mode == "ambiguous" { &exe } else { &dir };
        a.goto(Page::Setup(1));
        a.choose(exe.clone())?;
        assert_eq!(PathBuf::from(saved(&a)?.meta.game_dir), *expected, "{mode}");
        assert_eq!(a.game.as_ref(), Some(&exe), "{mode}");
        a.activate(NEXT, 1, None)?;
        assert_eq!(a.page, Page::Setup(2));
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn open_lmb_rejects_links() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let real = d.path().join("elsewhere.toml");
    fs::rename(d.path().join("lmb.toml"), &real)?;
    std::os::unix::fs::symlink(&real, d.path().join("lmb.toml"))?;
    a.goto(Page::Tools);
    assert!(a.activate(LMB_FILE, 1, None).is_err());
    Ok(())
}

#[test]
fn developer_mode_probe_is_read_only() {
    let mode = developer_mode();
    assert_eq!(mode, developer_mode());
    #[cfg(not(windows))]
    assert_eq!(mode, None);
}

#[test]
#[ignore = "requires verified runtime in LARP_V06_ROOT"]
fn verified_runtime_edits_and_preflight() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let source = PathBuf::from(std::env::var_os("LARP_V06_ROOT").context("v0.6.0 root")?);
    drop(fixture(root, Some(&source), root.join("art"))?);
    let mut a = AppState::open(root, root.join("art"), false)?;
    assert!(a.writable() && !a.smoke);
    a.goto(Page::Display);
    frame(&mut a)?;
    let slider = key("hdr_paper_white");
    a.save_now("HDR on", |c| {
        c.display.hdr = true;
        Ok(())
    })?;
    for _ in 0..10 {
        a.activate(ROW + slider as u32, 1, None)?;
    }
    a.flush()?;
    a.preflight()?;
    let lock = core::lock(root, ".launcher-start.lock")?;
    assert!(a.preflight().is_err());
    drop(lock);
    fs::remove_file(root.join("title.exe"))?;
    assert!(a.preflight().is_err() && a.page == Page::Setup(1));
    Ok(())
}

#[test]
fn mods_tab_dnd_gamepad_home_pill_and_crash_clean_launch() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    frame(&mut a)?;

    // Drop a .luau script from Home -> switches to Page::Mods and installs it asynchronously
    let dropped = d.path().join("incoming_script.luau");
    fs::write(&dropped, b"print('dropped')\n")?;
    a.input(Input::DropFiles(vec![dropped]))?;
    assert_eq!(a.page, Page::Mods);
    smoke::wait(&mut a)?;
    assert!(d.path().join("bin/scripts/incoming_script.luau").is_file());
    assert_eq!(a.mod_inv.mods.len(), 1);

    // Gamepad Y opens Add Mod picker; LB/RB wraps across all 6 tabs
    assert_eq!(a.input(Input::Pad(32768))?, Action::PickModFiles);
    a.input(Input::Pad(512))?;
    assert_eq!(a.page, Page::Tools);
    a.input(Input::Pad(512))?;
    assert_eq!(a.page, Page::Home);
    a.input(Input::Pad(256))?;
    assert_eq!(a.page, Page::Tools);
    a.input(Input::Pad(256))?;
    assert_eq!(a.page, Page::Mods);

    // Home Clean Session pill toggles clean_launch when mods are active
    a.goto(Page::Home);
    frame(&mut a)?;
    click(&mut a, HOME_MODS_PILL)?;
    assert!(saved(&a)?.mods.clean_launch);
    frame(&mut a)?;
    click(&mut a, HOME_MODS_PILL)?;
    assert!(!saved(&a)?.mods.clean_launch);

    // Crash screen recommends & executes Fix::CleanLaunch when session had mods_active
    fs::create_dir_all(d.path().join("logs"))?;
    fs::write(
        d.path().join("logs/session.json"),
        r#"{"mods_active":true,"clean_launch":false,"exit_code":-1073741819}"#,
    )?;
    a.crash = Some(preflight::decode_crash(0xC0000005u32 as i32, d.path()));
    a.goto(Page::Crash);
    frame(&mut a)?;
    assert_eq!(a.crash_fixes()[0], Fix::CleanLaunch);
    assert_eq!(click(&mut a, CRASH)?, Action::Play);
    assert!(saved(&a)?.mods.clean_launch);
    Ok(())
}

#[test]
fn achievements_page_navigation_settings_import_reset_and_gamepad_parity() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("lmb");
    let local = d.path().join("localappdata");
    fs::create_dir_all(&root)?;
    fs::create_dir_all(&local)?;

    let mut a = app(&root)?;
    a.local_app_data = Some(local.clone());
    let tid = a.title_id();
    frame(&mut a)?;

    // Top bar stays strictly 6 tabs
    assert_eq!(TABS.len(), 9);

    // Home Trophy pill navigates directly to Page::Achievements
    click(&mut a, HOME_ACHIEVEMENTS_PILL)?;
    assert_eq!(a.page, Page::Achievements);
    frame(&mut a)?;

    // Back returns to Home; Tools button also opens Page::Achievements
    click(&mut a, BACK)?;
    assert_eq!(a.page, Page::Home);
    a.goto(Page::Tools);
    frame(&mut a)?;
    click(&mut a, TOOLS_ACHIEVEMENTS)?;
    assert_eq!(a.page, Page::Achievements);
    frame(&mut a)?;

    // Live [achievements] settings persist immediately to lmb.toml
    click(&mut a, ACH_SET_ENABLED)?;
    assert!(!saved(&a)?.achievements.enabled);
    click(&mut a, ACH_SET_ENABLED)?;
    assert!(saved(&a)?.achievements.enabled);

    // Keyboard & Gamepad Left/Right steppers adjust Toasts, Volume, and Position
    a.focus = ACH_SET_TOASTS;
    a.input(Input::Key(39))?; // auto -> on
    assert_eq!(saved(&a)?.achievements.toasts, "on");
    a.input(Input::Pad(4))?; // D-Pad Left: on -> auto
    assert_eq!(saved(&a)?.achievements.toasts, "auto");

    a.focus = ACH_SET_VOLUME;
    a.input(Input::Key(39))?; // 50 -> 60
    assert_eq!(saved(&a)?.achievements.volume, 60);
    a.input(Input::Key(37))?; // 60 -> 50
    a.input(Input::Key(37))?; // 50 -> 40
    assert_eq!(saved(&a)?.achievements.volume, 40);

    a.focus = ACH_SET_POSITION;
    a.input(Input::Pad(8))?; // D-Pad Right: top_center -> bottom_center
    assert_eq!(saved(&a)?.achievements.position, "bottom_center");

    click(&mut a, ACH_SET_SOUND)?;
    assert!(!saved(&a)?.achievements.sound);
    click(&mut a, ACH_SET_HIDE_SECRETS)?;
    assert!(!saved(&a)?.achievements.hide_secrets);
    click(&mut a, ACH_SET_PROGRESS_TOASTS)?;
    assert!(saved(&a)?.achievements.progress_toasts);

    // Seed external progress in LarpCity achievements.txt + %LOCALAPPDATA%\ViceTrack
    fs::create_dir_all(root.join(format!("data/{tid}")))?;
    fs::write(
        root.join(format!("data/{tid}/achievements.txt")),
        "1\t100\n14\t49\n",
    )?;
    let vt = local.join("ViceTrack");
    fs::create_dir_all(&vt)?;
    fs::write(
        vt.join("progress.json"),
        r#"{"achievements":[{"id":12,"percentComplete":100,"unlockedAt":1797494400}]}"#,
    )?;

    // Trigger Import Progress via Gamepad Y shortcut
    frame(&mut a)?;
    a.input(Input::Pad(32768))?;
    smoke::wait(&mut a)?;
    assert_eq!(a.achievements.summary.base_unlocked, 2);
    assert_eq!(a.achievements.summary.gamerscore, 110); // ID 1 (10G) + ID 12 (100G)

    // Filter pills + keyboard Up/Down list navigation
    frame(&mut a)?;
    click(&mut a, ACH_FILTER_BASE + 1)?; // Unlocked
    assert_eq!(a.ach_filter, AchievementFilter::Unlocked);
    assert_eq!(a.filtered_achievement_indices().len(), 2);
    click(&mut a, ACH_FILTER_BASE)?; // All
    assert_eq!(a.filtered_achievement_indices().len(), 55);
    frame(&mut a)?;
    a.focus = ACH_ITEM_BASE;
    a.input(Input::Key(40))?; // Down -> item 1
    assert_eq!(a.focus, ACH_ITEM_BASE + 1);
    assert_eq!(a.ach_selected, 1);

    // 2-step safe Reset Progress with Esc cancel, then confirm + backup file verification
    frame(&mut a)?;
    click(&mut a, ACH_RESET)?;
    assert!(a.ach_reset_armed());
    assert_eq!(a.achievements.summary.base_unlocked, 2); // not cleared yet
    a.input(Input::Key(27))?; // Esc disarms instead of leaving page
    assert!(!a.ach_reset_armed());
    assert_eq!(a.page, Page::Achievements);

    click(&mut a, ACH_RESET)?;
    assert!(a.ach_reset_armed());
    frame(&mut a)?;
    click(&mut a, ACH_RESET)?;
    assert!(!a.ach_reset_armed());
    assert_eq!(a.achievements.summary.base_unlocked, 0);
    let backups: Vec<_> = fs::read_dir(root.join(format!("data/{tid}")))?
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("achievements-backup-")
        })
        .collect();
    assert_eq!(backups.len(), 1, "Expected 1 backup JSON on reset");
    Ok(())
}

#[test]
fn settings_interface_achievements_toggle_persists_and_hides_home_trophy_badge() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    frame(&mut a)?;
    assert!(a.cfg.achievements.enabled);
    assert!(
        a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should be visible when achievements are enabled"
    );

    // Toggle off from Settings -> In-Game Overlay & UI ("Achievements" row)
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.activate(row_id("enabled"), 1, None)?;
    a.flush()?;
    assert!(!saved(&a)?.achievements.enabled);

    // Return to Home: trophy badge is hidden
    a.goto(Page::Home);
    frame(&mut a)?;
    assert!(
        !a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should be hidden when achievements are disabled"
    );

    // Toggle back on from Settings -> In-Game Overlay & UI: badge returns
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.activate(row_id("enabled"), 1, None)?;
    a.flush()?;
    assert!(saved(&a)?.achievements.enabled);

    a.goto(Page::Home);
    frame(&mut a)?;
    assert!(
        a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should reappear once achievements are re-enabled"
    );
    Ok(())
}

struct MapHttp(larp_settings::Map<Result<Vec<u8>, String>>);

impl updater::HttpClient for MapHttp {
    fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        match self.0.get(url) {
            Some(Ok(b)) => Ok(b.clone()),
            Some(Err(e)) => bail!("{e}"),
            None => bail!("404 {url}"),
        }
    }
}

fn finish_update_check(a: &mut AppState) -> Result<()> {
    while a.update_job.as_ref().is_some_and(|j| !j.is_finished()) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = a.poll()?;
    Ok(())
}

#[test]
fn startup_update_check_silent_offline_and_tools_overlay_controls() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.version = "v0.7.0".into();
    a.smoke = false;

    // 1. Offline startup check fails silently into subtle status text (no scary toast).
    a.message.clear();
    a.until = 0.;
    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (updater::DEFAULT_RELEASE_API.into(), Err("offline".into())),
        (
            updater::DEFAULT_FALLBACK_RELEASE_API.into(),
            Err("offline".into()),
        ),
    ])));
    a.passive_update_check(None);
    finish_update_check(&mut a)?;
    assert!(a.update.is_none());
    assert!(a.message.is_empty());
    assert_eq!(a.update_status_line(), "Offline · update check unavailable");

    // 2. Manual "Check for Updates" from Tools discovers v0.7.1 via GTA HUB fallback.
    let release_json = br#"[{
        "tag_name": "v0.7.1",
        "draft": false,
        "prerelease": false,
        "html_url": "https://git.gtahub.st/larp-more-better/larp-more-better/releases/tag/v0.7.1",
        "body": "Performance and auto-update fixes",
        "assets": [
            {"name": "LarpMoreBetter-v0.7.1.zip", "browser_download_url": "https://git.gtahub.st/dl/lmb-071.zip"},
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://git.gtahub.st/dl/SHA256SUMS.txt"}
        ]
    }]"#;
    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            updater::DEFAULT_RELEASE_API.into(),
            Err("HTTP 403 rate limit".into()),
        ),
        (
            updater::DEFAULT_FALLBACK_RELEASE_API.into(),
            Ok(release_json.to_vec()),
        ),
    ])));
    a.goto(Page::Tools);
    frame(&mut a)?;
    click(&mut a, UPDATE_CHECK)?;
    finish_update_check(&mut a)?;
    assert_eq!(a.update.as_ref().map(|u| u.tag.as_str()), Some("v0.7.1"));
    assert_eq!(a.update_status_line(), "Update available (v0.7.1)");

    // 3. Overlay & UI page shows Update channel + Check on startup + Skip this version.
    a.goto(Page::PreLaunch);
    frame(&mut a)?;
    click(&mut a, UPDATE_SKIP)?;
    a.flush()?;
    assert!(a.update.is_none());
    assert_eq!(saved(&a)?.updates.skipped_version, "v0.7.1");

    // Subsequent passive startup check suppresses the skipped version.
    a.passive_update_check(None);
    finish_update_check(&mut a)?;
    assert!(a.update.is_none());
    assert!(matches!(a.update_check_state, UpdateCheckState::Skipped(_)));

    // Toggle update channel -> persists to lmb.toml [updates].
    a.activate(row_id("channel"), 1, None)?;
    a.flush()?;
    assert_eq!(saved(&a)?.updates.channel, "stable");

    // Toggle check_updates off -> persists and disables startup check.
    a.activate(row_id("check_on_startup"), 1, None)?;
    a.flush()?;
    assert!(!saved(&a)?.updates.check_on_startup);
    assert!(!saved(&a)?.ui.check_updates);
    a.passive_update_check(None);
    assert!(a.update_job.is_none());
    Ok(())
}

#[test]
fn gui_update_apply_downloads_verifies_sha256_and_preserves_user_files() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::Write;

    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.version = "v0.7.0".into();
    fs::create_dir_all(d.path().join("saves"))?;
    fs::create_dir_all(d.path().join("bin/dlssnr"))?;
    fs::create_dir_all(d.path().join("mods"))?;
    fs::create_dir_all(d.path().join("logs"))?;
    fs::write(d.path().join("saves/slot0.sav"), b"precious-save")?;
    fs::write(d.path().join("bin/dlssnr/user.bin"), b"keep-dlssnr")?;
    fs::write(d.path().join("mods/my.asi"), b"keep-mod")?;
    fs::write(d.path().join("logs/launcher.log"), b"keep-log")?;
    let lmb_before = fs::read_to_string(d.path().join("lmb.toml"))?;

    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("LarpMoreBetter-v0.7.1/bin/version.json", opts)?;
        zw.write_all(br#"{"version":"v0.7.1"}"#)?;
        zw.start_file("LarpMoreBetter-v0.7.1/lmb.toml", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.start_file("LarpMoreBetter-v0.7.1/saves/slot0.sav", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.start_file("LarpMoreBetter-v0.7.1/bin/dlssnr/user.bin", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.finish()?;
    }
    let zip_bytes = zip_buf.into_inner();
    let sha = format!("{:x}", Sha256::digest(&zip_bytes));
    let sums = format!("{sha}  LarpMoreBetter-v0.7.1.zip\n");

    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            "https://example.test/LarpMoreBetter-v0.7.1.zip".into(),
            Ok(zip_bytes),
        ),
        (
            "https://example.test/SHA256SUMS.txt".into(),
            Ok(sums.into_bytes()),
        ),
    ])));
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "Fix crash".into(),
        prerelease: false,
        html_url: None,
        asset_name: Some("LarpMoreBetter-v0.7.1.zip".into()),
        asset_url: Some("https://example.test/LarpMoreBetter-v0.7.1.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("https://example.test/SHA256SUMS.txt".into()),
        total_bytes: None,
        source: Some("github".into()),
    });

    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    assert!(a.task.as_ref().is_some_and(|t| t.update_progress.is_some()));
    // Paint once while update progress bar is active to validate UI packet invariants.
    frame(&mut a)?;
    finish_task(&mut a)?;

    assert!(a.update.is_none());
    assert_eq!(
        fs::read_to_string(d.path().join("bin/version.json"))?,
        r#"{"version":"v0.7.1"}"#
    );
    assert_eq!(fs::read_to_string(d.path().join("lmb.toml"))?, lmb_before);
    assert_eq!(
        fs::read(d.path().join("saves/slot0.sav"))?,
        b"precious-save"
    );
    assert_eq!(
        fs::read(d.path().join("bin/dlssnr/user.bin"))?,
        b"keep-dlssnr"
    );
    assert_eq!(fs::read(d.path().join("mods/my.asi"))?, b"keep-mod");
    Ok(())
}

#[test]
fn hdr_defaults_display_auto_edid_and_vanilla_without_clamping_zero() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(a.cfg.display.hdr_tonemap, "vanilla");
    assert_eq!(a.cfg.display.hdr_peak_nits, 0);
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "Auto (EDID)");
    assert_eq!(a.value_label(key("hdr_tonemap")), "Vanilla (Game)");
    assert_eq!(a.value_label(key("hdr_paper_white")), "203 nits");

    // Legacy "game" value also renders cleanly as Vanilla (Game).
    a.cfg.display.hdr_tonemap = "game".into();
    assert_eq!(a.value_label(key("hdr_tonemap")), "Vanilla (Game)");

    // Enable HDR, step peak up to 100 and back down to 0, save, and verify 0 persists unclamped.
    a.cfg.display.hdr_tonemap = "vanilla".into();
    a.goto(Page::Display);
    show(&mut a, "hdr")?;
    click(&mut a, row_id("hdr"))?;
    show(&mut a, "hdr_peak_nits")?;
    a.activate(row_id("hdr_peak_nits"), 1, None)?;
    assert_eq!(a.cfg.display.hdr_peak_nits, 1);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "1 nits");
    a.activate(row_id("hdr_peak_nits"), -1, None)?;
    assert_eq!(a.cfg.display.hdr_peak_nits, 0);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "Auto (EDID)");
    a.flush()?;
    let disk = saved(&a)?;
    assert_eq!(disk.display.hdr_peak_nits, 0);
    assert_eq!(disk.display.hdr_tonemap, "vanilla");
    assert_eq!(disk.display.hdr_paper_white, 203);
    Ok(())
}

#[test]
fn preset_and_external_overrides_persist_across_reopen_setup_and_saves() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.dedicated_mib = Some(32 * 1024); // 5090 -> recommends High-End PC
    assert_eq!(a.recommended(), 4);

    // Template selection persists as a label while settings are copied into the document.
    click(&mut a, PRESET)?;
    assert_eq!(a.active_preset(), "ps5_pro");
    let mut reopened = AppState::open(d.path(), d.path().join("art"), true)?;
    reopened.release = a.release.take();
    reopened.version = a.version.clone();
    reopened.banner = None;
    reopened.hw.dedicated_mib = Some(32 * 1024);
    assert_eq!(reopened.selected(), Some(0));
    assert_eq!(reopened.active_preset(), "ps5_pro");

    // Re-entering Setup ("Change game" -> Next through Setup(2)) must NOT overwrite PS5 Pro with High-End PC.
    reopened.goto(Page::Setup(1));
    frame(&mut reopened)?;
    click(&mut reopened, NEXT)?;
    assert_eq!(reopened.page, Page::Setup(2));
    assert_eq!(reopened.focus, PRESET);
    frame(&mut reopened)?;
    click(&mut reopened, NEXT)?;
    assert_eq!(reopened.page, Page::Setup(3));
    assert_eq!(reopened.active_preset(), "ps5_pro");

    // Hand-edit [overrides] externally in lmb.toml, then edit a setting in launcher -> [overrides] MUST survive!
    let mut disk = store::load_lmb(d.path())?;
    disk.overrides
        .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
    disk.overrides
        .insert("LARP_LIGHTING_SPLIT".into(), "1".into());
    fs::write(d.path().join("lmb.toml"), disk.document().to_toml())?;

    reopened.goto(Page::Display);
    frame(&mut reopened)?;
    show(&mut reopened, "hdr")?;
    click(&mut reopened, row_id("hdr"))?;
    reopened.flush()?;
    let after = store::load_lmb(d.path())?;
    assert!(after.display.hdr);
    assert_eq!(
        after.overrides.get("LARP_TEXTURE_BIAS").map(String::as_str),
        Some("nvidia")
    );
    assert_eq!(
        after
            .overrides
            .get("LARP_LIGHTING_SPLIT")
            .map(String::as_str),
        Some("1")
    );
    Ok(())
}

#[test]
fn gui_vsync_survives_reopen_edits_presets_and_a_slider_back_to_zero() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Display);
    frame(&mut a)?;
    a.set_row(key("vsync"), "on")?;
    a.set_row(key("sync_interval"), "2")?;
    a.flush()?;
    assert_eq!(saved(&a)?.display.sync_interval, 2);
    a.set_row(key("sync_interval"), "0")?;
    a.flush()?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    assert!(saved(&a)?.display.vsync);

    let mut disk = store::load_lmb(d.path())?;
    disk.edit_document(|doc| {
        doc.set("graphics", "upscaler_mode", "balanced");
        doc.set("overrides", "LARP_TEXTURE_BIAS", "nvidia");
    });
    let damaged = format!(
        "{}\n[graphics.game]\nsync_interval = \"0\"\n",
        disk.document().to_toml()
    )
    .replace("vsync = true\n", "vsync = true\nsync_interval = 0\n");
    assert!(damaged.contains("sync_interval = 0\n"));
    fs::write(d.path().join("lmb.toml"), damaged)?;

    let mut reopened = AppState::open(d.path(), d.path().join("art"), true)?;
    reopened.release = a.release.take();
    reopened.version = a.version.clone();
    reopened.banner = None;
    assert_eq!(reopened.cfg.display.sync_interval, 0);

    reopened.goto(Page::Display);
    frame(&mut reopened)?;
    show(&mut reopened, "hdr")?;
    click(&mut reopened, row_id("hdr"))?;
    reopened.flush()?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    let after = saved(&reopened)?;
    assert!(after.display.vsync && after.display.hdr);
    assert_eq!(after.graphics.upscaler_mode, "balanced");
    assert_eq!(after.overrides["LARP_TEXTURE_BIAS"], "nvidia");

    reopened.save_now("PS5 Pro preset", |c| c.apply_profile("ps5-pro"))?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    let after = saved(&reopened)?;
    assert!(after.display.vsync);
    assert_eq!(after.overrides["LARP_TEXTURE_BIAS"], "nvidia");
    Ok(())
}

#[test]
fn gui_save_import_replaces_fresh_prologue_save_with_backup() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("install");
    let mut a = app(&root)?;
    let active = root.join("data/1234ABCD/saves/0009000000000001");
    fs::create_dir_all(&active)?;
    fs::write(active.join("slot0.sav"), b"fresh-prologue")?;

    let old = d
        .path()
        .join("old-install/data/1234ABCD/saves/0009000000000001");
    fs::create_dir_all(&old)?;
    fs::write(old.join("slot0.sav"), b"chapter-5-progress")?;

    a.import_saves_from(d.path().join("old-install"))?;
    finish_task(&mut a)?;
    assert_eq!(fs::read(active.join("slot0.sav"))?, b"chapter-5-progress");
    assert!(!saves::list_backups(&root, "1234ABCD")?.is_empty());
    Ok(())
}

#[test]
fn task4_sync_interval_hdr_1nit_tonemappers_and_classic_overlay_schema() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(a.cfg.display.sync_interval, 0);
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    assert_eq!(a.cfg.ui.perf_overlay_style, "modern");
    assert_eq!(a.cfg.ui.panel_corner, "top-right");
    assert!(a.cfg.ui.shader_toast);

    // 1. HDR 1-nit paper white stepping (203 -> 204 -> 203) and RenoDX / PsychoV choices visible.
    let tonemappers = ROWS[key("hdr_tonemap")].choices();
    for token in ["vanilla", "renodrt", "renodx", "psychov"] {
        assert!(tonemappers.iter().any(|(choice, _)| choice == token));
    }
    a.goto(Page::Display);
    frame(&mut a)?;
    show(&mut a, "hdr")?;
    click(&mut a, row_id("hdr"))?;
    a.activate(row_id("hdr_paper_white"), 1, None)?;
    assert_eq!(a.cfg.display.hdr_paper_white, 204);
    a.activate(row_id("hdr_paper_white"), -1, None)?;
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    a.set_row(key("hdr_tonemap"), "psychov")?;
    a.set_row(key("sync_interval"), "2")?;

    // 2. Classic FPS monitor style, top-center HUD corner, shader compile banner toggle.
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.set_row(key("perf_overlay_style"), "classic")?;
    a.set_row(key("panel_corner"), "top-center")?;
    a.set_row(key("shader_toast"), "off")?;

    // 3. DualSense +12 dB speaker gain and mute.
    a.goto(Page::Controls);
    frame(&mut a)?;
    a.set_row(key("ds_speaker_gain"), "12")?;
    a.set_row(key("ds_speaker"), "off")?;
    a.flush()?;

    let disk = saved(&a)?;
    assert_eq!(disk.display.sync_interval, 2);
    assert_eq!(disk.display.hdr_paper_white, 203);
    assert_eq!(disk.display.hdr_tonemap, "psychov");
    assert_eq!(disk.ui.perf_overlay_style, "classic");
    assert_eq!(disk.ui.panel_corner, "top-center");
    assert!(!disk.ui.shader_toast);
    assert_eq!(disk.controls.ds_speaker_gain, 12);
    assert!(!disk.controls.ds_speaker);

    let (env, _) = frontier::v07_env(&a.root, &disk, &frontier::Host::default())?;
    // Menu-owned settings persist via lmb.toml so F10 stays live and unlocked.
    assert!(!env.contains_key("LARP_SYNC_INTERVAL"));
    assert!(!env.contains_key("LARP_PERF_OVERLAY_STYLE"));
    assert!(!env.contains_key("LARP_PANEL_CORNER"));
    assert!(!env.contains_key("LARP_SHADER_TOAST"));
    assert!(!env.contains_key("LARP_DS_SPEAKER"));
    assert!(!env.contains_key("LARP_DS_SPEAKER_GAIN_DB"));
    Ok(())
}

fn override_keys_on_disk(a: &AppState) -> Result<Vec<String>> {
    let text = fs::read_to_string(a.root.join("lmb.toml"))?;
    Ok(larp_settings_core::toml::LmbDoc::parse(&text)
        .section("overrides")
        .map(|(key, _)| key.to_owned())
        .collect())
}

fn reopened_at_home(dir: &Path) -> Result<AppState> {
    let mut a = fixture(dir, None, dir.join("art"))?;
    a.goto(Page::Home);
    a.until = 0.;
    frame(&mut a)?;
    Ok(a)
}

#[test]
fn home_dlc_chip_click_folds_a_blocking_owned_override_into_addons() -> Result<()> {
    for (key, list, ultimate_shown, vice_city_shown, carried) in [
        (
            "LARP_OWNED",
            "9PN4LLBR8RCH, abcd1234",
            true,
            false,
            vec!["ABCD1234"],
        ),
        ("larp_owned", "", false, false, vec![]),
        ("larp_owned", "9PN4LLBR8RCH", true, false, vec![]),
        ("Larp_Owned", "9PLVSSH8849X", false, true, vec![]),
        ("LARP_OWNED", "9PLVSSH8849X,NONE", false, true, vec![]),
    ] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        a.save_now("Stale override", |c| {
            c.addons.ultimate_edition = !ultimate_shown;
            c.addons.vice_city_pack = !vice_city_shown;
            c.addons.extra_ids = vec!["KEEP5678".into()];
            c.overrides.insert(key.into(), list.into());
            c.overrides
                .insert("LARP_CUSTOM_FLAG".into(), "hello".into());
            Ok(())
        })?;
        assert_eq!(frontier::owned_override(&saved(&a)?), Some(list), "{key}");
        assert_eq!(override_keys_on_disk(&a)?, ["LARP_CUSTOM_FLAG", key]);
        drop(a);
        let mut a = reopened_at_home(d.path())?;
        assert_eq!(
            a.home_dlc_owned(HOME_DLC_ULTIMATE),
            ultimate_shown,
            "{list}"
        );
        assert_eq!(
            a.home_dlc_owned(HOME_DLC_VICE_CITY),
            vice_city_shown,
            "{list}"
        );

        click(&mut a, HOME_DLC_VICE_CITY)?;
        assert_eq!(override_keys_on_disk(&a)?, ["LARP_CUSTOM_FLAG"], "{key}");
        assert!(
            !fs::read_to_string(a.root.join("lmb.toml"))?
                .to_ascii_lowercase()
                .contains("larp_owned"),
            "{key}"
        );
        let disk = saved(&a)?;
        assert!(frontier::owned_override(&disk).is_none(), "{list}");
        assert_eq!(disk.overrides["LARP_CUSTOM_FLAG"], "hello");
        assert_eq!(disk.overrides.len(), 1, "{list}");
        assert_eq!(disk.addons.ultimate_edition, ultimate_shown, "{list}");
        assert_eq!(disk.addons.vice_city_pack, !vice_city_shown, "{list}");
        let mut extras = vec!["KEEP5678"];
        extras.extend(&carried);
        assert_eq!(disk.addons.extra_ids, extras, "{list}");
        assert_eq!(
            a.home_dlc_owned(HOME_DLC_ULTIMATE),
            ultimate_shown,
            "{list}"
        );
        assert_eq!(
            a.home_dlc_owned(HOME_DLC_VICE_CITY),
            !vice_city_shown,
            "{list}"
        );
        let state = if vice_city_shown {
            "disabled"
        } else {
            "enabled"
        };
        assert_eq!(
            a.message,
            format!(
                "Vice City Pack DLC {state} · removed the LARP_OWNED override that was blocking your DLC choices"
            )
        );
        let (env, _) = frontier::v07_env(&a.root, &disk, &frontier::Host::default())?;
        assert!(!env.contains_key("LARP_OWNED"), "{list}");

        frame(&mut a)?;
        click(&mut a, HOME_DLC_ULTIMATE)?;
        let disk = saved(&a)?;
        assert_eq!(disk.addons.ultimate_edition, !ultimate_shown, "{list}");
        assert_eq!(disk.addons.vice_city_pack, !vice_city_shown, "{list}");
        let state = if ultimate_shown {
            "disabled"
        } else {
            "enabled"
        };
        assert_eq!(a.message, format!("Ultimate Edition DLC {state}"));
    }
    Ok(())
}

#[test]
fn a_built_in_dlc_listed_in_extra_ids_turns_off_from_home_and_pre_launch() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("Listed DLC", |c| {
        c.addons.extra_ids = vec!["9PLVSSH8849X".into(), "CUSTOM77".into()];
        Ok(())
    })?;
    drop(a);
    let mut a = reopened_at_home(d.path())?;
    assert!(a.home_dlc_owned(HOME_DLC_VICE_CITY) && !a.cfg.addons.vice_city_pack);

    click(&mut a, HOME_DLC_VICE_CITY)?;
    assert_eq!(a.message, "Vice City Pack DLC disabled");
    assert!(!a.home_dlc_owned(HOME_DLC_VICE_CITY));
    let disk = saved(&a)?;
    assert!(!disk.addons.vice_city_pack && !disk.addons.ultimate_edition);
    assert_eq!(disk.addons.extra_ids, ["CUSTOM77"]);
    assert_eq!(disk.owned_addon_ids(), ["CUSTOM77"]);
    assert!(!fs::read_to_string(a.root.join("lmb.toml"))?.contains("9PLVSSH8849X"));

    frame(&mut a)?;
    click(&mut a, HOME_DLC_VICE_CITY)?;
    assert!(a.home_dlc_owned(HOME_DLC_VICE_CITY));
    let disk = saved(&a)?;
    assert!(disk.addons.vice_city_pack);
    assert_eq!(disk.addons.extra_ids, ["CUSTOM77"]);

    a.save_now("Listed DLC", |c| {
        c.addons.extra_ids = vec!["custom77, 9pn4llbr8rch".into()];
        Ok(())
    })?;
    drop(a);
    let mut a = reopened_at_home(d.path())?;
    assert!(a.home_dlc_owned(HOME_DLC_ULTIMATE) && !a.cfg.addons.ultimate_edition);
    click(&mut a, NAV + 6)?;
    frame(&mut a)?;
    show(&mut a, "ultimate_edition")?;
    click(&mut a, row_id("ultimate_edition"))?;
    a.flush()?;
    let disk = saved(&a)?;
    assert!(disk.addons.ultimate_edition && disk.addons.vice_city_pack);
    assert_eq!(disk.addons.extra_ids, ["CUSTOM77"]);
    show(&mut a, "ultimate_edition")?;
    click(&mut a, row_id("ultimate_edition"))?;
    a.flush()?;
    let disk = saved(&a)?;
    assert!(!disk.addons.ultimate_edition && disk.addons.vice_city_pack);
    assert_eq!(disk.owned_addon_ids(), ["9PLVSSH8849X", "CUSTOM77"]);
    assert!(
        !fs::read_to_string(a.root.join("lmb.toml"))?
            .to_ascii_uppercase()
            .contains("9PN4LLBR8RCH")
    );
    Ok(())
}

#[test]
fn home_dlc_chips_toggle_addons_and_recomplauncher_manifest_is_valid() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Home);
    frame(&mut a)?;

    assert!(!a.cfg.addons.ultimate_edition);
    assert!(!a.cfg.addons.vice_city_pack);
    click(&mut a, HOME_DLC_ULTIMATE)?;
    click(&mut a, HOME_DLC_VICE_CITY)?;
    let disk = saved(&a)?;
    assert!(disk.addons.ultimate_edition);
    assert!(disk.addons.vice_city_pack);
    let owned = disk.owned_addon_ids();
    assert!(owned.contains(&larp_settings::lmb_config::ADDON_ULTIMATE_EDITION.to_string()));
    assert!(owned.contains(&larp_settings::lmb_config::ADDON_VICE_CITY_PACK.to_string()));

    // Verify official recomplauncher.json at workspace root (#148)
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recomplauncher.json");
    let raw = fs::read(&manifest_path).context("recomplauncher.json missing at workspace root")?;
    let json: serde_json::Value = larp_settings::parse(&raw)?;
    assert_eq!(json["format"], 1);
    assert_eq!(json["repo"], "larp-more-better/larp-more-better");
    assert_eq!(json["start"]["program"][0], "larp-launcher.exe");
    assert_eq!(json["start"]["args"][0], "--play");
    assert!(json["saves"].as_array().is_some_and(|s| !s.is_empty()));
    Ok(())
}

#[test]
fn preset_import_export_custom_exe_bypass_and_portable_cache_work_end_to_end() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let local = d.path().join("local-appdata");
    a.local_app_data = Some(local.clone());

    let src_cache = a.cache_dir();
    fs::create_dir_all(&src_cache)?;
    fs::write(src_cache.join("pack.data"), vec![7u8; 4096])?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    assert_eq!(a.cache_bytes, 4096);

    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    click(&mut a, CACHE_PORTABLE)?;
    finish_task(&mut a)?;
    let port = frontier::portable_cache_dir(&a.root, &a.cfg);
    assert_eq!(a.cache_dir(), port);
    assert!(a.is_portable_cache());
    assert_eq!(a.cache_bytes, 4096);
    assert!(port.join("pack.data").is_file());

    click(&mut a, BACK)?;
    frame(&mut a)?;
    assert_eq!(click(&mut a, PRESET_IMPORT)?, Action::PickPresetImport);
    assert_eq!(click(&mut a, PRESET_EXPORT)?, Action::None);
    assert!(
        fs::read_dir(d.path())?
            .filter_map(std::result::Result::ok)
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("lmb-preset-")
            })
    );

    let preset_path = d.path().join("community.toml");
    fs::write(
        &preset_path,
        "
[meta]
name = 'Community'
[graphics]
upscaler = 'dlss'
ray_reconstruction = true
upscaler_mode = 'ultra-quality'
vignette = false
[raw_block]
bvh_quality = 'ultra'
",
    )?;
    a.import_preset_file(preset_path)?;
    assert_eq!(a.cfg.graphics.upscaler, "dlss-rr");
    assert_eq!(a.cfg.graphics.upscaler_mode, "ultra-quality");
    assert!(!a.cfg.graphics.vignette);
    assert_eq!(a.cfg.graphics.game["bvh_quality"], "ultra");

    let out_toml = d.path().join("exported-preset.toml");
    a.export_preset_file(out_toml.clone())?;
    let exported = fs::read_to_string(&out_toml)?;
    assert!(exported.contains("upscaler_mode = \"ultra-quality\""));
    assert!(exported.contains("bvh_quality = \"ultra\""));
    assert!(!exported.contains("cache_dir"));

    assert!(!a.cfg.launcher.allow_custom_binary);
    click(&mut a, ALLOW_CUSTOM_EXE)?;
    assert!(a.cfg.launcher.allow_custom_binary);
    assert!(saved(&a)?.launcher.allow_custom_binary);
    assert!(
        a.banners()
            .iter()
            .any(|b| b.text.contains("Custom larp.exe bypass"))
    );
    click(&mut a, ALLOW_CUSTOM_EXE)?;
    assert!(!a.cfg.launcher.allow_custom_binary);
    Ok(())
}

#[test]
fn settings_search_bar_filters_across_sections_by_label_key_help_and_clears() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.vendor = Some(0x10de);
    a.hw.gpu = Some("NVIDIA GeForce RTX 5090".into());
    click(&mut a, NAV + 1)?; // Graphics
    assert!(!a.raw_tweaks);
    frame(&mut a)?;

    // Zero-friction direct typing starts filtering and finds rows across sections (including collapsed Advanced & Display)
    for ch in "vsync".chars() {
        a.input(Input::Char(ch))?;
    }
    assert!(a.search_focused);
    assert_eq!(a.settings_search, "vsync");
    let vsync_rows: Vec<&str> = a
        .items()
        .into_iter()
        .filter_map(|item| match item {
            Item::Row(i) => Some(ROWS[i].key),
            _ => None,
        })
        .collect();
    assert!(vsync_rows.contains(&"vsync"), "got {vsync_rows:?}");
    frame(&mut a)?;

    // Clear via × button
    click(&mut a, SETTINGS_SEARCH_CLEAR)?;
    assert!(a.settings_search.is_empty());
    assert!(!a.search_focused);

    // Ctrl+F focuses search and filters by description/key inside collapsed Advanced
    a.input(Input::Search)?;
    assert!(a.search_focused);
    for ch in "stream_budget".chars() {
        a.input(Input::Char(ch))?;
    }
    let budget_rows: Vec<&str> = a
        .items()
        .into_iter()
        .filter_map(|item| match item {
            Item::Row(i) => Some(ROWS[i].key),
            _ => None,
        })
        .collect();
    assert_eq!(budget_rows, vec!["stream_budget"]);

    // Esc clears filter and unfocuses search without leaving Graphics
    a.input(Input::Key(27))?;
    assert_eq!(a.page, Page::Graphics);
    assert!(a.settings_search.is_empty());
    assert!(!a.search_focused);

    // Search by help text matches water_disturber_order (LARP_WATER_DISTURBER_ORDER)
    a.input(Input::Search)?;
    for ch in "water disturber".chars() {
        a.input(Input::Char(ch))?;
    }
    assert!(a.items().contains(&Item::Row(key("water_disturber_order"))));
    Ok(())
}

#[test]
fn gui_update_rollback_button_restores_previous_version_and_lmb_toml() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::Write;

    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    fs::create_dir_all(d.path().join("bin"))?;
    fs::write(
        d.path().join("bin/version.json"),
        br#"{"version":"v0.7.0"}"#,
    )?;
    fs::write(d.path().join("bin/larp.exe"), b"old-engine-bytes")?;
    let lmb_before = fs::read_to_string(d.path().join("lmb.toml"))?;

    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("LarpMoreBetter-v0.7.1/bin/version.json", opts)?;
        zw.write_all(br#"{"version":"v0.7.1"}"#)?;
        zw.start_file("LarpMoreBetter-v0.7.1/bin/larp.exe", opts)?;
        zw.write_all(b"new-engine-bytes")?;
        zw.finish()?;
    }
    let zip_bytes = zip_buf.into_inner();
    let sha = format!("{:x}", Sha256::digest(&zip_bytes));
    let sums = format!("{sha}  LarpMoreBetter-v0.7.1.zip\n");

    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            "https://example.test/LarpMoreBetter-v0.7.1.zip".into(),
            Ok(zip_bytes),
        ),
        (
            "https://example.test/SHA256SUMS.txt".into(),
            Ok(sums.into_bytes()),
        ),
    ])));
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "Test release".into(),
        prerelease: false,
        html_url: None,
        asset_name: Some("LarpMoreBetter-v0.7.1.zip".into()),
        asset_url: Some("https://example.test/LarpMoreBetter-v0.7.1.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("https://example.test/SHA256SUMS.txt".into()),
        total_bytes: None,
        source: Some("github".into()),
    });

    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    finish_task(&mut a)?;
    assert_eq!(
        fs::read(d.path().join("bin/larp.exe"))?,
        b"new-engine-bytes"
    );
    assert!(a.rollback.is_some());

    // Change a setting post-update, then click Roll back on Overlay page.
    a.save_now("Post-update tweak", |c| {
        c.display.sync_interval = 3;
        Ok(())
    })?;
    a.goto(Page::PreLaunch);
    frame(&mut a)?;
    click(&mut a, UPDATE_ROLLBACK)?;
    finish_task(&mut a)?;

    assert!(a.rollback.is_none());
    assert_eq!(
        fs::read(d.path().join("bin/larp.exe"))?,
        b"old-engine-bytes"
    );
    assert_eq!(
        fs::read_to_string(d.path().join("bin/version.json"))?,
        r#"{"version":"v0.7.0"}"#
    );
    assert_eq!(fs::read_to_string(d.path().join("lmb.toml"))?, lmb_before);
    assert_eq!(a.cfg.display.sync_interval, 0);
    Ok(())
}

#[test]
fn large_pages_ui_renders_active_button_and_post_uac_states() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;

    // Unknown status: no button clutter on Experimental or Tools.
    a.large_pages = large_pages::LargePageStatus::Unknown;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "Unknown status must not render LARGE_PAGES button on {page:?}"
        );
    }

    // Available status: subtle active status, no button.
    a.large_pages = large_pages::LargePageStatus::Available;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "Available status must not render LARGE_PAGES button on {page:?}"
        );
    }

    // NeedsPrivilege status: button is rendered and hit-testable on Experimental and Tools.
    a.large_pages = large_pages::LargePageStatus::NeedsPrivilege;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "NeedsPrivilege must render LARGE_PAGES button on {page:?}"
        );
    }

    // UAC canceled: keeps button visible and shows canceled notice.
    a.large_pages_note = Some(LargePageNotice::Canceled);
    a.goto(Page::Experimental);
    frame(&mut a)?;
    assert!(a.hits.iter().any(|h| h.node == LARGE_PAGES));

    // UAC succeeded (standard user): hides button and displays sign-out/reboot notice.
    a.large_pages_note = Some(LargePageNotice::EnabledNeedsSignOut);
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "EnabledNeedsSignOut must replace button with sign-out notice on {page:?}"
        );
    }

    // UAC-filtered local Administrator token: shows non-looping grant button before grant,
    // then replaces it with GrantedRebootAndRunAsAdmin after grant.
    a.large_pages = large_pages::LargePageStatus::FilteredAdminToken;
    a.large_pages_note = None;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "FilteredAdminToken must render Grant button before grant on {page:?}"
        );
    }
    a.large_pages_note = Some(LargePageNotice::GrantedRebootAndRunAsAdmin);
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "GrantedRebootAndRunAsAdmin must replace button with non-looping admin notice on {page:?}"
        );
    }
    Ok(())
}
