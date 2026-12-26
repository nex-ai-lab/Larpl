use super::*;
pub(super) const SPEC: OutputSpec = OutputSpec::new(1280, 800, 1);
pub(super) fn fixture(root: &Path, source: Option<&Path>, art: PathBuf) -> Result<AppState> {
    fs::create_dir_all(root.join("fake-steam/userdata/42/config"))?;
    fs::create_dir_all(root.join("bin"))?;
    fs::create_dir_all(root.join("data/1234ABCD"))?;
    fs::write(root.join("title.exe"), [])?;
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }
    fs::write(
        root.join("options.ini"),
        b"; preserved\r\nunknown = intact\r\n",
    )?;
    fs::write(
        root.join("data/1234ABCD/settings.ini"),
        b"\xef\xbb\xbf[picture]\r\n; keep me\r\ncustom_flag = 99\r\n",
    )?;
    let l = legacy::load_for(legacy::V06)?;
    if let Some(source) = source {
        let rel = discover::verify(source)?;
        ensure!(legacy::canonical(&rel.version) == legacy::V06);
        for name in l
            .index
            .files
            .keys()
            .chain(std::iter::once(&"bin/version.json".into()))
        {
            if name.starts_with("bin/streamline/") {
                continue;
            }
            let src = core::inside(source, Path::new(name))?;
            let dst = core::inside(root, Path::new(name))?;
            fs::create_dir_all(dst.parent().unwrap())?;
            fs::copy(src, dst)?;
        }
        fs::copy(
            source.join("larp-launcher.exe"),
            root.join("larp-launcher.exe"),
        )?;
    } else {
        fs::write(root.join("larp-launcher.exe"), b"fixture")?;
    }
    let mut app = AppState::open(root, art, true)?;
    if source.is_none() {
        app.version = legacy::V06.to_string();
        app.release = Some(discover::Release {
            exe: root.join("bin/larp.exe"),
            stamp: Default::default(),
            image: None,
            profile_image: None,
            hash: String::new(),
            version: app.version.clone(),
            catalog: l.catalog,
            rules: l.rules,
            paths: l.plan.paths,
            console: "series-x".into(),
            legacy: true,
            is_v07: false,
            cpu_variant: "x86-64-v3".into(),
            version_info: None,
            custom_binary_bypass: false,
            target: discover::LaunchTarget::Hosted,
        });
        app.banner = None;
        app.load_config();
    }
    ensure!(
        legacy::canonical(&app.version) == legacy::V06 && app.writable() && app.game.is_some(),
        "Fixture verification failed"
    );
    Ok(app)
}
#[cfg(test)]
pub(super) fn frame(a: &mut AppState) -> Result<()> {
    a.paint(SPEC)?;
    a.soft_publish();
    Ok(())
}
pub(super) fn click(a: &mut AppState, id: u32) -> Result<Action> {
    let r = a
        .hits
        .iter()
        .find(|h| h.node == id && h.part != Part::Label)
        .with_context(|| format!("Missing hit {id} on {:?}", a.page))?
        .rect;
    let (x, y) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
    ensure!(
        a.hits
            .test(x, y, a.displayed, a.mask)
            .is_some_and(|h| h.node == id),
        "Covered hit {id}"
    );
    a.input(Input::Move(x, y))?;
    a.input(Input::Down(x, y))?;
    a.input(Input::Up(x, y))
}
#[cfg(test)]
pub(super) fn confirm_click(a: &mut AppState, id: u32) -> Result<Action> {
    let action = a.destructive_action(id).context("No confirmation needed")?;
    ensure!(
        click(a, id)? == Action::None && a.armed(&action),
        "Not armed"
    );
    a.confirm.as_mut().unwrap().armed = Instant::now() - feedback::confirm_dwell();
    frame(a)?;
    click(a, id)
}
pub(super) fn wait(a: &mut AppState) -> Result<Action> {
    while a.task.as_ref().is_some_and(|t| !t.worker.is_finished()) {
        std::thread::sleep(std::time::Duration::from_millis(10))
    }
    a.poll()
}
fn smoke(source: &Path, out: &Path) -> Result<String> {
    let spec = if std::env::var("LARP_SMOKE_SIZE").as_deref() == Ok("1024x680") {
        OutputSpec::new(1024, 680, 1)
    } else {
        SPEC
    };
    let temp = tempfile::tempdir_in(out)?;
    let root = temp.path();
    let art = std::env::var_os("LARP_SMOKE_ART")
        .map(PathBuf::from)
        .unwrap_or(core::state_dir()?.join("art"));
    let dropin = source.join("bin/version.json").is_file();
    let mut a = fixture(root, dropin.then_some(source), art)?;
    if std::env::var_os("LARP_SMOKE_ART").is_some() {
        ensure!(a.art.join("launcher_hero.png").is_file() && a.art.join("logo.png").is_file());
    }
    #[cfg(windows)]
    let mut surface = crate::window::Surface::new(true)?;
    renderer_contracts()?;
    #[allow(unused_mut)]
    let mut draw = |a: &mut AppState, name: &str| -> Result<()> {
        a.paint(spec)?;
        #[cfg(windows)]
        let img = surface.draw(a, !name.is_empty())?;
        #[cfg(not(windows))]
        let img = {
            a.soft_publish();
            (!name.is_empty()).then(|| a.software())
        };
        ensure!(a.hits.stamp() == a.packet.stamp());
        if !name.is_empty() {
            let img = img.context("Missing frame")?;
            ensure!(
                img.rgba.as_chunks::<4>().0.iter().any(|p| p[1] > 200),
                "Blank output"
            );
            larp_ui::soft::write_png(&img, &out.join(format!("{name}.png")))?;
        }
        Ok(())
    };
    a.goto(Page::Setup(1));
    draw(&mut a, "01_firerun")?;
    if std::env::var_os("LARP_SMOKE_ART").is_some() {
        ensure!(a.custom_art && a.logo_art, "Art decoding failed")
    }
    a.input(Input::Pad(4096))?;
    ensure!(a.page == Page::Setup(2));
    draw(&mut a, "")?;
    click(&mut a, PRESET + 3)?;
    draw(&mut a, "")?;
    click(&mut a, NEXT)?;
    a.first_steam = true;
    draw(&mut a, "08_setup_tools")?;
    a.first_steam = false;
    click(&mut a, DONE)?;
    ensure!(a.page == Page::Home && a.cfg.meta.setup_done);
    draw(&mut a, "02_home")?;
    ensure!(a.input(Input::Key(13))? == Action::Play);
    click(&mut a, PRESET + 4)?;
    ensure!(store::load_lmb(root)?.graphics.frame_generation == "2x");
    draw(&mut a, "")?;
    click(&mut a, PRESET)?;
    ensure!(a.active_preset() == "ps5_pro");
    draw(&mut a, "")?;
    click(&mut a, NAV + 1)?;
    draw(&mut a, "03_graphics")?;
    click(&mut a, ADVANCED_TOGGLE)?;
    a.hw.vendor = Some(0x10de);
    a.hw.gpu_arch = Some("ada".into());
    a.save_now("Experimental latency", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "fg_backend", "fsr");
            doc.set("graphics", "fg_multiplier", "2x");
            doc.set("graphics", "latency_mode", "frame_warp");
        });
        Ok(())
    })?;
    let warp_guard = a
        .guardrails
        .iter()
        .position(|guard| guard.id == "frame_warp")
        .context("Frame Warp conflict missing")?;
    let button = GUARD + warp_guard as u32 * 4;
    a.reveal = true;
    a.focus = button;
    draw(&mut a, "04_graphics_warp")?;
    click(&mut a, button)?;
    ensure!(store::load_lmb(root)?.graphics.frame_generation == "off" && a.undo.is_some());
    draw(&mut a, "")?;
    click(&mut a, NAV + 5)?;
    a.focus = RAW_TOGGLE;
    a.reveal = true;
    draw(&mut a, "")?;
    click(&mut a, RAW_TOGGLE)?;
    draw(&mut a, "05_graphics_advanced")?;
    click(&mut a, NAV + 2)?;
    draw(&mut a, "06_display_hdr")?;
    let rate = rows::index("frame_rate");
    a.typing = Some((rate, "165".into()));
    a.focus = ROW + rate as u32;
    a.mode = InputMode::Keyboard;
    draw(&mut a, "09_custom_cap")?;
    a.input(Input::Key(13))?;
    a.flush()?;
    ensure!(store::load_lmb(root)?.display.frame_rate == 165);
    draw(&mut a, "")?;
    click(&mut a, NAV + 3)?;
    draw(&mut a, "")?;
    // Seed mock mod inventory and exercise Page::Mods (toggle + Clean Launch)
    fs::create_dir_all(root.join("bin/scripts"))?;
    fs::create_dir_all(root.join("bin/plugins"))?;
    fs::create_dir_all(root.join("bin/mods/stream"))?;
    fs::write(root.join("bin/scripts/sprint.luau"), b"print('sprint')\n")?;
    fs::write(root.join("bin/mods/stream/car.ztd"), b"STREAM_ASSET")?;
    click(&mut a, NAV + 7)?;
    ensure!(a.page == Page::Mods);
    a.until = 0.;
    draw(&mut a, "07_mods")?;
    click(&mut a, MOD_CLEAN_LAUNCH)?;
    ensure!(store::load_lmb(root)?.mods.clean_launch);
    click(&mut a, MOD_CLEAN_LAUNCH)?;
    ensure!(!store::load_lmb(root)?.mods.clean_launch);
    draw(&mut a, "")?;
    click(&mut a, MOD_ITEM_BASE + 1)?;
    ensure!(root.join("bin/scripts/disabled/sprint.luau").is_file());
    draw(&mut a, "")?;
    click(&mut a, NAV + 8)?;
    ensure!(a.page == Page::Tools);
    a.until = 0.;
    draw(&mut a, "08_tools")?;
    click(&mut a, STEAM)?;
    wait(&mut a)?;
    ensure!(a.installed, "VDF verification");
    let config_dir = root.join("fake-steam/userdata/42/config");
    let bytes = fs::read(config_dir.join("shortcuts.vdf"))?;
    ensure!(
        steam::VdfDoc::parse(&bytes)?.encode() == bytes && bytes.windows(6).any(|b| b == b"--play")
    );
    let grid = config_dir.join("grid");
    ensure!(fs::read_dir(&grid)?.count() == 5);
    for file in fs::read_dir(&grid)? {
        let file = file?.path();
        let dim = image::image_dimensions(&file)?;
        let (slot, _, _, _) = core::art::SLOTS
            .iter()
            .find(|(_, _, w, h)| (*w, *h) == dim)
            .context("Wrong Steam slot")?;
        if a.art.join(format!("{slot}.png")).is_file() {
            ensure!(
                core::read(&file, 32 << 20)?
                    == core::art::render(&[a.art.clone()], slot, dim.0, dim.1)?
            );
        }
    }
    draw(&mut a, "")?;
    click(&mut a, REPORT)?;
    let Action::Reveal(zip) = wait(&mut a)? else {
        bail!("Missing ZIP")
    };
    let archive = zip::ZipArchive::new(fs::File::open(&zip)?)?;
    ensure!(!archive.is_empty() && a.last_report.as_ref() == Some(&zip));
    // Seed offline achievements and exercise Tools -> Achievements -> Home -> Achievements flow
    let tid = a.title_id();
    let mut ach_store = achievements::AchievementStore::for_title(&tid);
    ach_store.merge_entry(1, 100, Some(1_797_494_400), false);
    ach_store.merge_entry(2, 100, None, true);
    ach_store.merge_entry(14, 49, None, false);
    achievements::save_store(root, &tid, &mut ach_store)?;
    a.refresh_achievements();
    draw(&mut a, "")?;
    click(&mut a, TOOLS_ACHIEVEMENTS)?;
    ensure!(a.page == Page::Achievements);
    a.until = 0.;
    draw(&mut a, "achievements")?;
    click(&mut a, ACH_SET_PROGRESS_TOASTS)?;
    ensure!(store::load_lmb(root)?.achievements.progress_toasts);
    click(&mut a, ACH_SET_PROGRESS_TOASTS)?;
    ensure!(!store::load_lmb(root)?.achievements.progress_toasts);
    draw(&mut a, "")?;
    click(&mut a, BACK)?;
    ensure!(a.page == Page::Home);
    draw(&mut a, "")?;
    click(&mut a, HOME_ACHIEVEMENTS_PILL)?;
    ensure!(a.page == Page::Achievements);
    a.crash = Some(preflight::decode_crash(
        0x887A0005_u32 as i32,
        root,
        a.hw.vendor_name(),
    ));
    a.goto(Page::Crash);
    draw(&mut a, "10_crash")?;
    if dropin {
        discover::verify(root)?;
    }
    #[cfg(windows)]
    let renderer = surface.name();
    #[cfg(not(windows))]
    let renderer = "soft";
    let result = format!(
        "PASS renderer={renderer} release={} verified_dropin={dropin} art={} logo={} frames={} presets=high-end,ps5-pro warp=fixed custom_cap=165 VDF={} slots=5 ZIP={} entries={} crash=0x887A0005 renderer_contracts=ok",
        a.version,
        a.custom_art,
        a.logo_art,
        a.seq,
        bytes.len(),
        zip.metadata()?.len(),
        archive.len()
    );
    drop(archive);
    drop(a);
    let location = root.to_owned();
    temp.close()?;
    ensure!(!location.exists());
    Ok(result)
}
pub fn run(source: &Path, out: &Path) -> Result<()> {
    core::clean(out)?;
    fs::create_dir_all(out)?;
    let result = smoke(source, out);
    let msg = match &result {
        Ok(s) => s.clone(),
        Err(e) => format!("FAIL {e:#}"),
    };
    core::atomic(&out.join("smoke.txt"), msg.as_bytes())?;
    println!("{msg}");
    result.map(|_| ())
}
#[cfg_attr(test, test)]
fn renderer_contracts() -> Result<()> {
    use larp_ui::{
        primitives::{PacketError, SLOT_ALL},
        views::{HUD_ALPHA, Scene, SceneState, build},
    };
    use larp_ui_d3d12::{
        constants::ResolveConstants,
        frame::FrameCore,
        ring::{TOTAL_BYTES, signal_after_execute},
    };
    let mut text = TextSystem::new();
    let spec = OutputSpec::new(1920, 1080, 1);
    let mut p = FramePacket::with_capacity();
    build(
        Scene::LauncherGraphics,
        &mut p,
        &mut text,
        spec,
        1,
        &SceneState::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        p.hits()
            .test(1159., 792., p.stamp(), SLOT_ALL)
            .is_some_and(|h| h.part == Part::StepLeft)
    );
    let mut core = FrameCore::new(spec);
    let mut ring = vec![0; TOTAL_BYTES];
    ensure!(core.begin(&p, 0, u64::MAX, &mut []).is_ok());
    ensure!(
        core.uploaded(p.atlas_generation(), p.atlas_revision() - 1)
            .is_ok()
    );
    ensure!(core.begin(&p, SLOT_ALL, 0, &mut ring) == Ok(None));
    ensure!(
        core.uploaded(p.atlas_generation(), p.atlas_revision())
            .is_ok()
    );
    ensure!(matches!(
        core.begin(&p, SLOT_ALL, 0, &mut ring),
        Ok(Some(_))
    ));
    let mut attempts = 0;
    signal_after_execute(
        || {
            attempts += 1;
            attempts == 2
        },
        || {
            ensure!(core.has_pending());
            Ok::<_, anyhow::Error>(())
        },
        || anyhow::anyhow!("Device lost"),
    )?;
    ensure!(core.commit(1).is_ok() && core.displayed_hits().unwrap().0.stamp() == p.stamp());
    let mut broken = FramePacket::with_capacity();
    broken.reset(spec, 2);
    let mut painter = Painter::new(&mut broken, &mut text);
    painter.begin_slot(SLOT_MIDDLE);
    painter.glass(
        Rect::new(2., 2., 40., 40.),
        vd::GLASS_TINT_SHEET,
        [4.; 4],
        0.,
    );
    ensure!(
        broken
            .push_quad(
                *p.quads()
                    .iter()
                    .find(|q| q.kind() == larp_ui::primitives::Kind::Glass)
                    .context("glass")?
            )
            .is_ok()
    );
    broken.finish();
    ensure!(matches!(
        broken.validate(spec),
        Err(PacketError::GlassOutside { .. })
    ));
    let c = ResolveConstants {
        mode: 0,
        paper_white_nits: 200.,
        origin: [u32::MAX, 1],
        size: [4, 4],
        pad: [0; 2],
    };
    ensure!(!c.fits([[4, 4], [16, 16], [16, 16]]));
    ensure!(
        HUD_ALPHA == 255
            && (vd::TEXT_SECONDARY.relative_luminance() + 0.05)
                / (vd::SURFACE_VOID.relative_luminance() + 0.05)
                >= 4.5
    );
    Ok(())
}
#[test]
fn smoke_exercises_all_destinations() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let out = dir.path().join("frames");
    run(dir.path(), &out)?;
    ensure!(
        out.join("achievements.png").is_file(),
        "Missing achievements.png"
    );
    ensure!(fs::read_dir(&out)?.count() == 13);
    Ok(())
}
#[test]
fn idle_title_fixture() {
    if std::env::var_os("LARP_IDLE_FIXTURE").is_some() {
        std::io::stdin().read_line(&mut String::new()).unwrap();
    }
}

#[test]
fn mods_page_smoke_1280_and_1024_has_zero_covered_hits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = fixture(root, None, root.join("art"))?;
    fs::create_dir_all(root.join("bin/scripts"))?;
    fs::create_dir_all(root.join("bin/plugins"))?;
    fs::create_dir_all(root.join("bin/mods/stream"))?;
    fs::write(root.join("bin/scripts/nofilter.luau"), b"print('ok')\n")?;
    fs::write(root.join("bin/mods/stream/custom.ztd"), b"STREAM")?;
    a.goto(Page::Mods);
    for (w, h) in [(1280, 800), (1024, 680)] {
        let spec = OutputSpec::new(w, h, 1);
        a.paint(spec)?;
        a.soft_publish();
        let hits: Vec<_> = a
            .hits
            .iter()
            .filter(|hit| hit.part != Part::Label && hit.slot & a.mask != 0)
            .copied()
            .collect();
        ensure!(!hits.is_empty(), "No hits on Page::Mods at {w}x{h}");
        for hit in hits {
            let cx = hit.rect.x + hit.rect.w * 0.5;
            let cy = hit.rect.y + hit.rect.h * 0.5;
            ensure!(
                hit.clip.contains(cx, cy),
                "Clipped hit {} ({:?}) at {w}x{h}",
                hit.node,
                hit.part
            );
            let got = a.hits.test(cx, cy, a.displayed, a.mask);
            ensure!(
                got.is_some_and(|g| g.node == hit.node && g.part == hit.part),
                "Covered or overlapping hit {} ({:?}) at {w}x{h}: got {:?}",
                hit.node,
                hit.part,
                got
            );
        }
    }
    // Now also verify active VISE state (Master toggle, Trainer Menu toggle, Rollback, Conflicts)
    a.mod_inv.vise = mods::ViseStatus::Active {
        version: "0.8.0".into(),
    };
    a.mod_inv.vise_menu_enabled = Some(true);
    a.mod_inv.vise_rollback_version = Some("0.7.1".into());
    a.mod_inv.conflicts.push(mods::ModConflict {
        id: "mods.vise_mnk_collision".into(),
        kind: mods::ConflictKind::ViseMnkCollision,
        severity: mods::ConflictSeverity::Warning,
        title: "vise-mnk.asi conflicts with LMB KB&M".into(),
        detail: "Disable vise-mnk.asi to avoid double input.".into(),
        fix_label: Some("Disable vise-mnk.asi".into()),
        fix: Some(mods::ConflictFix::DisableViseMnk),
        related_mod_id: None,
    });
    for (w, h) in [(1280, 800), (1024, 680)] {
        let spec = OutputSpec::new(w, h, 1);
        a.paint(spec)?;
        a.soft_publish();
        for hit in a
            .hits
            .iter()
            .filter(|hit| hit.part != Part::Label && hit.slot & a.mask != 0)
        {
            let cx = hit.rect.x + hit.rect.w * 0.5;
            let cy = hit.rect.y + hit.rect.h * 0.5;
            ensure!(
                hit.clip.contains(cx, cy),
                "Clipped hit {} at {w}x{h}",
                hit.node
            );
            let got = a.hits.test(cx, cy, a.displayed, a.mask);
            ensure!(
                got.is_some_and(|g| g.node == hit.node && g.part == hit.part),
                "Covered hit {} ({:?}) at {w}x{h}: got {:?}",
                hit.node,
                hit.part,
                got
            );
        }
    }
    Ok(())
}

#[test]
fn achievements_page_smoke_1280_and_1024_has_zero_covered_hits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = fixture(root, None, root.join("art"))?;
    let tid = a.title_id();

    let mut st = achievements::AchievementStore::for_title(&tid);
    st.merge_entry(1, 100, Some(1_797_494_400), false);
    st.merge_entry(2, 100, None, true);
    st.merge_entry(14, 49, None, false);
    st.merge_entry(41, 65, None, false);
    achievements::save_store(root, &tid, &mut st)?;

    // Also add an external achievement DLL so the Auto-yield status badge renders
    fs::create_dir_all(root.join("mods"))?;
    let mut pe = vec![0u8; 0x200];
    pe[0] = b'M';
    pe[1] = b'Z';
    pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");
    pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[0x96..0x98].copy_from_slice(&0x2000u16.to_le_bytes());
    fs::write(root.join("mods/Achievements.dll"), &pe)?;

    a.refresh_mods();
    a.refresh_achievements();
    assert!(achievements::detect_external_achievement_mod(&a.mod_inv).is_some());

    let verify_hits = |app: &mut AppState, w: u32, h: u32, png_path: Option<&Path>| -> Result<()> {
        let spec = OutputSpec::new(w, h, 1);
        app.paint(spec)?;
        app.soft_publish();
        if let Some(out) = png_path {
            let img = app.software();
            ensure!(img.width == w && img.height == h);
            image::RgbaImage::from_raw(img.width, img.height, img.rgba)
                .context("software image")?
                .save(out)?;
        }
        let hits: Vec<_> = app
            .hits
            .iter()
            .filter(|hit| hit.part != Part::Label && hit.slot & app.mask != 0)
            .copied()
            .collect();
        ensure!(!hits.is_empty(), "No hits on {:?} at {w}x{h}", app.page);
        for hit in hits {
            let cx = hit.rect.x + hit.rect.w * 0.5;
            let cy = hit.rect.y + hit.rect.h * 0.5;
            ensure!(
                hit.clip.contains(cx, cy),
                "Clipped hit {} ({:?}) on {:?} at {w}x{h}",
                hit.node,
                hit.part,
                app.page
            );
            let got = app.hits.test(cx, cy, app.displayed, app.mask);
            ensure!(
                got.is_some_and(|g| g.node == hit.node && g.part == hit.part),
                "Covered or overlapping hit {} ({:?}) on {:?} at {w}x{h}: got {:?}",
                hit.node,
                hit.part,
                app.page,
                got
            );
        }
        Ok(())
    };

    // Verify Home Trophy pill & Tools Achievements button at both 1280x800 and 1024x680
    for page in [Page::Home, Page::Tools] {
        a.goto(page);
        for (w, h) in [(1280, 800), (1024, 680)] {
            verify_hits(&mut a, w, h, None)?;
        }
    }

    // Verify Page::Achievements at 1280x800 & 1024x680 (and render achievements.png)
    let png_dir = tempfile::tempdir()?;
    a.goto(Page::Achievements);
    for (w, h) in [(1280, 800), (1024, 680)] {
        let out_png = png_dir.path().join(format!("{w}x{h}_achievements.png"));
        verify_hits(&mut a, w, h, Some(&out_png))?;
        ensure!(out_png.is_file() && fs::metadata(&out_png)?.len() > 1024);
    }

    // Verify scrolled mid-list, revealed secrets, Locked filter, and armed Reset confirm
    a.scroll = 265.;
    a.cfg.achievements.hide_secrets = false;
    a.confirm = Some(PendingConfirm::new(Destructive::ResetAchievements));
    for (w, h) in [(1280, 800), (1024, 680)] {
        verify_hits(&mut a, w, h, None)?;
    }
    a.ach_filter = AchievementFilter::Unlocked;
    a.scroll = 0.;
    for (w, h) in [(1280, 800), (1024, 680)] {
        verify_hits(&mut a, w, h, None)?;
    }
    Ok(())
}
