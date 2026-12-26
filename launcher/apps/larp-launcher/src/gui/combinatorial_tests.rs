use super::*;
use larp_settings_core::{
    pipeline::{FeatureStatus, FgBackend},
    registry::{self, RAW_BLOCK_REGISTRY, REGISTRY, SettingId},
    toml::LmbValue,
};

fn installation(root: &Path) -> Result<()> {
    fs::create_dir_all(root.join("bin"))?;
    fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
    fs::write(root.join("bin/larp.exe"), b"non-executable fixture")?;
    fs::write(root.join("title.exe"), [])?;
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }
    Ok(())
}

fn open(root: &Path) -> Result<AppState> {
    let app = AppState::open(root, root.join("art"), true)?;
    ensure!(app.writable(), "{:?}", app.banner);
    Ok(app)
}

#[test]
fn fluxer_quoted_paths_and_semicolon_comments_in_env_and_lmb_toml() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    fs::write(
        root.join("env.ini"),
        r#"LARP_CACHE_DIR = "E:\My Cache" ; user comment"#,
    )?;
    let a = open(root)?;
    let migrated = saved(&a)?;
    assert_eq!(migrated.meta.cache_dir, r"E:\My Cache");
    assert!(!migrated.overrides.contains_key("LARP_CACHE_DIR"));
    fs::write(
        root.join("lmb.toml"),
        "[meta]\ncache_dir = \"E:\\My Cache\" ; comment\n",
    )?;
    assert_eq!(open(root)?.cfg.meta.cache_dir, r"E:\My Cache");
    Ok(())
}

#[test]
fn fluxer_dirty_v053_v060_folder_migration_preserves_saves_and_quarantines_shaders() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    let stale_options = [
        ("_console", "x"),
        ("launcher_pacing", "manual"),
        ("dynamic_depth_bias", "on"),
        ("dlc_ultimate_edition", "on"),
        ("launcher_language", "en"),
        ("nv_vsync", "1"),
        ("vibrance", "0.5"),
        ("dark_edges", "off"),
        ("lumasharpen", "on"),
    ];
    let mut options = String::from("[launcher]\nlauncher_setup = 1\n");
    for (key, value) in stale_options {
        options.push_str(&format!("{key} = {value}\n"));
    }
    fs::write(root.join("options.ini"), &options)?;
    let data = root.join("data/7952987A");
    let saves = data.join("saves");
    fs::create_dir_all(&saves)?;
    let save_files: [(&str, &[u8]); 2] = [
        ("slot0.sav", b"\x00\xffslot0\r\n"),
        ("slot1.sav", b"\x01slot1\x00"),
    ];
    for (file, bytes) in save_files {
        fs::write(saves.join(file), bytes)?;
    }
    fs::write(
        data.join("settings.ini"),
        "[picture]\ntree_tessellation_enabled = on\n",
    )?;
    let shaders = root.join("bin/shader-replace");
    fs::create_dir(&shaders)?;
    fs::write(shaders.join("old.dxil"), b"stale shader override")?;

    let mut a = open(root)?;
    let report = a.migration.as_ref().context("migration notice")?;
    assert!(report.migrated && report.tree_tess_carryover);
    assert_eq!(report.dropped_dead_keys, 6); // Launcher pacing -> display.frame_pacing; dark_edges -> graphics.vignette.
    assert!(a.cfg.addons.ultimate_edition && !a.cfg.addons.vice_city_pack);
    let archive = report.archived_dir.as_ref().context("legacy archive")?;
    assert_eq!(fs::read_to_string(archive.join("options.ini"))?, options);
    assert!(!root.join("options.ini").exists());
    let text = fs::read_to_string(root.join("lmb.toml"))?;
    for (key, _) in stale_options {
        assert!(
            !text
                .lines()
                .any(|line| line.starts_with(&format!("{key} ="))),
            "{key} carried over"
        );
    }
    assert_eq!(a.cfg.display.frame_pacing, "manual");
    assert!(!a.cfg.graphics.vignette);
    assert!(a.cfg.graphics.tree_tessellation_enabled);

    let quarantine = a
        .quarantine
        .as_ref()
        .context("shader quarantine notice")?
        .quarantined_to
        .clone();
    assert!(!shaders.exists());
    assert_eq!(
        fs::read(quarantine.join("old.dxil"))?,
        b"stale shader override"
    );
    assert_eq!(a.page, Page::Home);
    frame(&mut a)?;
    click(&mut a, TREE_FIX)?;
    assert!(!saved(&a)?.graphics.tree_tessellation_enabled);
    assert!(
        !a.banners()
            .iter()
            .any(|b| b.buttons.iter().any(|&(id, _)| id == TREE_FIX))
    );
    frame(&mut a)?;
    click(&mut a, QUAR_RESTORE)?;
    assert!(!quarantine.exists() && a.quarantine.is_none());
    assert_eq!(
        fs::read(shaders.join("old.dxil"))?,
        b"stale shader override"
    );
    for (file, bytes) in save_files {
        assert_eq!(fs::read(saves.join(file))?, bytes);
    }
    Ok(())
}

#[test]
fn all_registry_rows_keep_their_canonical_locations_defaults_and_domains() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let default = LmbDoc::new();
    assert!(ROW + ROWS.len() as u32 <= TITLE);
    assert_eq!(ROWS.len(), REGISTRY.len() + RAW_BLOCK_REGISTRY.len());
    for def in REGISTRY {
        let row = ROWS.iter().enumerate().find(|(_, row)| {
            matches!(row.source, SearchHit::Setting(candidate) if candidate.id == def.id)
        });
        let (i, row) = row.with_context(|| format!("{} missing", def.key))?;
        assert_eq!(row.location(), (def.section, def.key));
        assert_eq!(row.value(&default), def.default);
        assert_eq!(row.title, def.label);
        let help = match def.when {
            registry::When::Live => "Can be changed in F10 during play.",
            registry::When::FrameReset => "Takes effect when the game resets the renderer.",
            registry::When::Restart => "Takes effect on game restart.",
        };
        assert_eq!(row.help, help, "{}", def.key);
        let page = PAGES
            .into_iter()
            .find(|p| p.section() == Some(row.section))
            .unwrap();
        a.goto(page);
        assert_eq!(
            a.items().contains(&Item::Row(i)),
            def.id != SettingId::RrRtBlend,
            "{} on {page:?}",
            def.key
        );
        let values = match def.kind {
            registry::Kind::Enum(choices) => {
                assert_eq!(
                    row.choices()
                        .iter()
                        .map(|(v, _)| v.as_str())
                        .collect::<Vec<_>>(),
                    choices.iter().map(|choice| choice.text).collect::<Vec<_>>()
                );
                choices
                    .iter()
                    .map(|choice| choice.text.to_owned())
                    .collect::<Vec<_>>()
            }
            registry::Kind::FloatStep { values } => values.iter().map(f64::to_string).collect(),
            registry::Kind::Bool => vec!["on".into(), "off".into()],
            registry::Kind::IntRange { min, max, .. } => vec![min.to_string(), max.to_string()],
            registry::Kind::Text if def.id == SettingId::ExtraIds => {
                vec!["ABCD1234, WXYZ9876".into()]
            }
            registry::Kind::Text => vec!["2".into()],
        };
        for value in values {
            let mut cfg = LmbConfig::default();
            assert!(row.accepts(&value), "{} rejected {value}", def.key);
            row.set(&mut cfg, &value);
            let doc = LmbDoc::parse(&cfg.document().to_toml());
            let follows_vsync = def.id == SettingId::SyncInterval && value == "0";
            assert_eq!(
                doc.get(def.section, def.key).is_some(),
                !follows_vsync,
                "{} stored {value}",
                def.key
            );
            assert_eq!(row.value(&doc), value, "{}", def.key);
        }
    }
    a.goto(Page::Experimental);
    assert!(
        !a.items()
            .iter()
            .any(|item| matches!(item, Item::Row(i) if ROWS[*i].section == Section::Raw))
    );
    a.activate(RAW_TOGGLE, 1, None)?;
    for raw in RAW_BLOCK_REGISTRY {
        let i = key(raw.key);
        assert!(a.items().contains(&Item::Row(i)), "{}", raw.key);
        assert_eq!(ROWS[i].help, "Takes effect on game restart.", "{}", raw.key);
        a.set_row(i, raw.choices[0].text)?;
        assert!(a.settings.get("raw_block", raw.key).is_some());
    }
    a.flush()?;
    let doc = store::load_lmb(dir.path())?.document();
    for raw in RAW_BLOCK_REGISTRY {
        assert!(doc.get("raw_block", raw.key).is_some(), "{}", raw.key);
    }
    Ok(())
}

#[test]
fn controls_follow_shared_search_and_unified_dropdowns() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.goto(Page::Home);
    a.input(Input::Char('/'))?;
    assert_eq!(a.page, Page::Graphics);
    assert!(a.search_focused);
    for c in "aim vignette".chars() {
        a.input(Input::Char(c))?;
    }
    assert!(a.items().contains(&Item::Row(key("aim_vignette"))));
    for legacy in [
        "frame_generator",
        "streamline",
        "xess_fg",
        "reflex",
        "frame_warp",
    ] {
        assert!(!ROWS.iter().any(|row| row.key == legacy));
    }
    for (name, value) in [
        ("fg_backend", "dlss_streamline"),
        ("fg_multiplier", "3x"),
        ("latency_mode", "frame_warp"),
    ] {
        a.settings_search = name.into();
        let i = key(name);
        a.row_activate(i, 1, None)?;
        let j = a
            .choices(i)
            .iter()
            .position(|(token, _)| token == value)
            .unwrap();
        assert!(a.items().contains(&Item::Choice(i, j)));
        a.activate(CHOICE + j as u32, 1, None)?;
        assert_eq!(ROWS[i].value(&a.settings), value);
    }
    a.flush()?;
    Ok(())
}

#[test]
fn templates_apply_detect_custom_and_round_trip_portably() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let default_export = dir.path().join("defaults.toml");
    a.export_preset_file(default_export.clone())?;
    assert!(
        presets::import_preset(&fs::read_to_string(default_export)?)?
            .stripped_keys
            .is_empty()
    );

    for (i, template) in BUILTIN_PRESETS.iter().enumerate() {
        a.preset(i)?;
        assert_eq!(a.active_preset(), template.name);
        assert_eq!(
            presets::detect_active_preset(&a.settings, &BUILTIN_PRESETS[..]),
            template.name
        );
        a.set_row(key("upscaler_mode"), "native")?;
        assert_eq!(a.active_preset(), "Custom");
        assert_eq!(
            presets::detect_active_preset(&a.settings, &BUILTIN_PRESETS[..]),
            "Custom"
        );
        a.flush()?;
    }
    a.preset(0)?;
    // Non-template-owned edits also update the label.
    a.set_row(key("boot_hint"), "off")?;
    assert_eq!(a.subtitle(), "Custom");
    a.flush()?;
    a.reload_cfg();
    assert_eq!(a.subtitle(), "Custom");

    a.save_now("Machine settings", |cfg| {
        cfg.meta.cache_dir = dir.path().join("my-cache").to_string_lossy().into_owned();
        cfg.display.monitor = "2".into();
        cfg.addons.extra_ids = vec!["PRIVATEID".into()];
        cfg.updates.channel = "experimental".into();
        cfg.overrides.insert("LARP_FG_BACKEND".into(), "off".into());
        Ok(())
    })?;
    let exported = dir.path().join("portable.toml");
    a.export_preset_file(exported.clone())?;
    let export = fs::read_to_string(&exported)?;
    for token in [
        "my-cache",
        "monitor =",
        "PRIVATEID",
        "[addons]",
        "[updates]",
        "[overrides]",
    ] {
        assert!(!export.contains(token), "{token}");
    }
    assert!(presets::import_preset(&export)?.stripped_keys.is_empty());
    let incoming = dir.path().join("incoming.toml");
    fs::write(
        &incoming,
        "[meta]\nname='Test preset'\ncache_dir='D:/private'\n[graphics]\ntexture_detail='2 levels down'\n[display]\nmonitor='3'\n[addons]\nextra_ids=['OTHERID']\n[updates]\nchannel='stable'\n[overrides]\nLARP_FG_BACKEND='fsr'\n",
    )?;
    a.input(Input::DropFiles(vec![incoming]))?;
    assert_eq!(a.active_preset(), "Test preset");
    assert_eq!(
        ROWS[key("texture_detail")].value(&a.settings),
        "2 levels down"
    );
    assert_eq!(a.cfg.display.monitor, "2");
    assert_eq!(a.cfg.addons.extra_ids, ["PRIVATEID"]);
    assert_eq!(a.cfg.updates.channel, "experimental");
    assert_eq!(a.cfg.overrides["LARP_FG_BACKEND"], "off");
    assert!(
        a.preset_notice
            .as_deref()
            .unwrap()
            .contains("overrides.LARP_FG_BACKEND")
    );
    let reopened = AppState::open(dir.path(), dir.path().join("art"), true)?;
    assert_eq!(reopened.active_preset(), "Test preset");
    assert!(
        preset_library::discover(dir.path())
            .iter()
            .any(|p| p.name == "Test preset")
    );
    Ok(())
}

fn ada() -> discover::Hardware {
    discover::Hardware {
        vendor: Some(0x10de),
        gpu: Some("GeForce RTX 4090".into()),
        gpu_arch: Some("ada".into()),
        hags_enabled: Some(true),
        dedicated_mib: Some(24 * 1024),
        ..Default::default()
    }
}

#[test]
fn shared_pipeline_blocks_requested_features_and_launcher_fixes_converge() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.hw = ada();
    for (file, bytes) in [
        ("bin/dlssnr/fp8/nvngx_dlssnr.dll", b"fp8".as_slice()),
        ("bin/dlss/nvngx_dlssg.dll", b"fg"),
        ("bin/mfg/MFGUnlocker.dll", b"mfg"),
    ] {
        let path = dir.path().join(file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, bytes)?;
    }
    a.save_now("Requested pipeline", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "dlss_nr", LmbValue::Bool(true));
            doc.set("graphics", "fg_backend", "dlss_streamline");
            doc.set("graphics", "fg_multiplier", "3x");
        });
        Ok(())
    })?;
    assert!(
        matches!(&a.pipeline.dlss5_nr.status, FeatureStatus::Blocked { reason, .. } if reason.contains("FP16"))
    );
    assert!(
        matches!(&a.pipeline.frame_gen.status, FeatureStatus::Blocked { reason, .. } if reason.contains("Streamline"))
    );
    assert_eq!(a.pipeline.fg_backend, FgBackend::Off);
    for id in ["dlss_nr", "fg"] {
        let i = a
            .guardrails
            .iter()
            .position(|guard| guard.id == id)
            .unwrap();
        a.activate(GUARD + i as u32 * 4, 1, None)?;
        assert!(a.guardrails.iter().all(|guard| guard.id != id));
    }
    assert!(!store::load_lmb(dir.path())?.graphics.dlss_nr);

    fs::create_dir_all(dir.path().join("bin/streamline"))?;
    for leaf in [
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss_g.dll",
        "sl.pcl.dll",
        "sl.reflex.dll",
    ] {
        fs::write(dir.path().join("bin/streamline").join(leaf), b"fixture")?;
    }
    a.hw.monitors.push(discover::MonitorInfo {
        hdr_capable: Some(false),
        ..Default::default()
    });
    a.save_now("Streamline with blocked HDR", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "fg_backend", "dlss_streamline");
            doc.set("graphics", "fg_multiplier", "3x");
            doc.set("graphics", "mfg_unlocker", "on");
            doc.set("display", "hdr", LmbValue::Bool(true));
        });
        Ok(())
    })?;
    assert_eq!(a.pipeline.fg_backend, FgBackend::DlssStreamline);
    assert_eq!(a.pipeline.mfg_unlocker.effective, "on");
    assert!(matches!(
        &a.pipeline.hdr.status,
        FeatureStatus::Blocked { .. }
    ));
    let i = a
        .guardrails
        .iter()
        .position(|guard| guard.id == "hdr")
        .unwrap();
    a.activate(GUARD + i as u32 * 4, 1, None)?;
    assert!(matches!(a.pipeline.hdr.status, FeatureStatus::Off));
    assert_eq!(a.pipeline.fg_backend, FgBackend::DlssStreamline);
    Ok(())
}

#[test]
fn overrides_are_resolved_and_the_row_is_read_only() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.hw = ada();
    a.save_now("Override", |cfg| {
        cfg.overrides
            .insert("LARP_LATENCY_MODE".into(), "ignored".into());
        cfg.overrides.insert("LARP_REFLEX".into(), "2".into());
        Ok(())
    })?;
    assert_eq!(a.pipeline.latency.effective, "reflex_boost");
    assert!(matches!(
        a.pipeline.latency.status,
        FeatureStatus::OverriddenByEnv { .. }
    ));
    assert!(a.overridden(key("latency_mode")));
    assert!(a.set_row(key("latency_mode"), "off").is_err());
    Ok(())
}

#[test]
fn game_owner_locks_all_saves_and_exit_reloads_f10_settings() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    a.goto(Page::Graphics);
    let path = root.join("lmb.toml");
    let marker = larp_settings_core::lock::lock_path(&path);
    let previous = fs::read(&path)?;
    // Use an executable outside the installation so only the marker can lock it.
    let engine = tempfile::tempdir()?;
    let exe = engine.path().join("larp.exe");
    let keep_alive = engine.path().join("keep-alive");
    fs::copy(std::env::current_exe()?, &exe)?;
    fs::write(&keep_alive, [])?;
    let (_, module) = module_path!()
        .split_once("::")
        .context("fixture module name")?;
    let mut child = std::process::Command::new(&exe)
        .arg("--exact")
        .arg(format!("{module}::settings_owner_fixture"))
        .env("LARP_TEST_SETTINGS_OWNER", engine.path())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .spawn()?;
    let ready = engine.path().join("ready");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready.try_exists()? {
        ensure!(
            child.try_wait()?.is_none(),
            "settings owner fixture exited during startup"
        );
        ensure!(
            Instant::now() < deadline,
            "settings owner fixture did not start"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = child.id();
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    fs::write(&marker, format!("pid = {pid}\nstarted_unix = 1\n"))?;
    launch::ensure_idle(root)?;
    assert!(!marker.exists());

    fs::write(&marker, format!("pid = {pid}\nstarted_unix = {started}\n"))?;
    assert!(launch::ensure_idle(root).is_err());
    assert!(marker.is_file());
    let i = key("texture_detail");
    assert!(a.set_row(i, "1 level down").is_err());
    a.next_game_probe = Instant::now();
    a.poll()?;
    assert!(!a.enabled(i));
    assert!(a.banners()[0].text.contains("edit settings in F10"));
    assert!(store::save_lmb(root, &a.cfg, "concurrent").is_err());
    assert_eq!(fs::read(&path)?, previous);
    let mut game_doc = LmbDoc::parse(std::str::from_utf8(&previous)?);
    game_doc.set("graphics", "texture_detail", "2 levels down");
    fs::write(&path, game_doc.to_toml())?;
    a.next_game_probe = Instant::now();
    a.poll()?;
    assert_eq!(a.value_label(i), "Full");
    fs::remove_file(keep_alive)?;
    assert!(child.wait()?.success());
    a.next_game_probe = Instant::now();
    a.poll()?;
    assert!(!marker.exists());
    assert_eq!(ROWS[i].value(&a.settings), "2 levels down");
    assert!(a.enabled(i));

    let (status, _) = launch(&mut a);
    assert!(!a.enabled(i));
    assert!(a.set_row(i, "1 level down").is_err());
    game_doc.set("graphics", "texture_detail", "1 level down");
    fs::write(path, game_doc.to_toml())?;
    *status.lock().unwrap() = Some(0);
    assert_eq!(a.poll()?, Action::Restore);
    assert_eq!(ROWS[i].value(&a.settings), "1 level down");
    Ok(())
}

#[test]
fn settings_owner_fixture() -> Result<()> {
    let Some(dir) = std::env::var_os("LARP_TEST_SETTINGS_OWNER") else {
        return Ok(());
    };
    let dir = Path::new(&dir);
    fs::write(dir.join("ready"), [])?;
    let keep_alive = dir.join("keep-alive");
    let deadline = Instant::now() + Duration::from_secs(30);
    while keep_alive.try_exists()? {
        ensure!(
            Instant::now() < deadline,
            "settings owner fixture timed out"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

#[test]
fn canonical_migration_backs_up_the_original_exactly_once() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    let before = b"[display]\nsync_interval=2\n[graphics]\nframe_generator='dlss'\nframe_generation='2x'\nstreamline='on'\n[graphics.game]\nsync_interval=4\naim_vignette=false\n[future.nested]\nfoo={ value=42 }\n";
    let path = root.join("lmb.toml");
    let bak = root.join("lmb.toml.bak");
    fs::write(&path, before)?;
    let mut a = open(root)?;
    assert_eq!(fs::read(&bak)?, before);
    assert_eq!(
        a.settings.get("display", "sync_interval"),
        Some(&LmbValue::Int(2))
    );
    assert_eq!(
        a.settings
            .get("graphics", "fg_backend")
            .and_then(LmbValue::as_str),
        Some("dlss_streamline")
    );
    assert_eq!(
        a.settings.get("graphics", "aim_vignette"),
        Some(&LmbValue::Bool(false))
    );
    assert_eq!(a.settings.section("graphics.game").count(), 0);
    a.set_row(key("boot_hint"), "off")?;
    a.flush()?;
    let current = fs::read_to_string(path)?;
    assert!(
        LmbDoc::parse(&current)
            .get("future.nested", "foo")
            .is_some()
    );
    assert_eq!(fs::read(bak)?, before);
    Ok(())
}

#[test]
fn legacy_skodar_fg_backend_silently_migrates_to_dlss_streamline_and_is_not_in_dropdown()
-> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    fs::write(
        root.join("lmb.toml"),
        "[graphics]\nfg_backend = \"skodar\"\nfg_multiplier = \"2x\"\n",
    )?;
    let mut a = open(root)?;
    let fg_row = key("fg_backend");
    let choices = a.choices(fg_row);
    assert!(
        choices.iter().all(|(token, _)| token != "skodar"),
        "retired skodar token must not appear in fg_backend dropdown: {choices:?}"
    );
    assert_eq!(
        choices
            .iter()
            .filter(|(token, _)| token == "dlss_streamline")
            .map(|(_, label)| label.as_str())
            .collect::<Vec<_>>(),
        ["Streamline (Skodar)"]
    );
    assert_eq!(
        choices
            .iter()
            .filter(|(_, label)| label.to_ascii_lowercase().contains("skodar"))
            .count(),
        1,
        "{choices:?}"
    );
    assert_eq!(ROWS[fg_row].value(&a.settings), "dlss_streamline");
    assert_eq!(
        store::load_lmb(root)?
            .document()
            .get("graphics", "fg_backend"),
        Some(&LmbValue::from("dlss_streamline"))
    );
    a.save_now("Confirm migrated fg_backend", |_| Ok(()))?;
    let on_disk = fs::read_to_string(root.join("lmb.toml"))?;
    assert!(
        on_disk.contains("fg_backend = \"dlss_streamline\""),
        "{on_disk}"
    );
    assert!(!on_disk.contains("skodar"), "{on_disk}");
    Ok(())
}

#[test]
fn dirty_config_preset_switch_wipes_quality_and_raw_keys_and_preserves_personal_keys() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    a.save_now("Seed dirty quality & personal settings", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "lod_scale", "4");
            doc.set("graphics", "view_distance", "1.5");
            doc.set("graphics", "rt_ultra", "max");
            doc.set("raw_block", "grass_lod", "ultra");
            doc.set("display", "frame_rate", LmbValue::Int(120));
            doc.set("display", "hdr_paper_white", LmbValue::Int(250));
            doc.set("graphics", "card_budget", LmbValue::Int(6144));
        });
        Ok(())
    })?;

    // Apply PS5 Pro preset (index 0) and verify save + reload cleanliness.
    a.preset(0)?;
    assert_eq!(a.active_preset(), "ps5_pro");
    let reloaded = store::load_lmb(root)?;
    let doc = reloaded.document();
    assert_eq!(doc.get("meta", "profile"), Some(&LmbValue::from("ps5_pro")));
    assert_eq!(
        presets::detect_active_preset(&doc, &BUILTIN_PRESETS[..]),
        "ps5_pro"
    );
    assert!(doc.get("graphics", "lod_scale").is_none());
    assert!(doc.get("graphics", "view_distance").is_none());
    assert_eq!(
        doc.get("graphics", "rt_ultra"),
        Some(&LmbValue::from("crisp"))
    );
    assert_eq!(doc.get("graphics", "rr_raw"), Some(&LmbValue::Bool(true)));
    assert!(doc.get("raw_block", "grass_lod").is_none());
    assert_eq!(reloaded.display.frame_rate, 120);
    assert_eq!(reloaded.display.hdr_paper_white, 250);
    assert_eq!(reloaded.graphics.card_budget, 6144);

    // PS5 Pro -> High End PC parity: all 11 RT/lighting keys remain at >= PS5 Pro quality.
    a.preset(4)?;
    assert_eq!(a.active_preset(), "high_end_pc");
    let reloaded = store::load_lmb(root)?;
    let doc = reloaded.document();
    assert_eq!(
        doc.get("meta", "profile"),
        Some(&LmbValue::from("high_end_pc"))
    );
    assert_eq!(reloaded.display.frame_rate, 120);
    assert_eq!(reloaded.display.hdr_paper_white, 250);
    assert_eq!(reloaded.graphics.card_budget, 6144);
    for (section, key, expected) in [
        ("raw_block", "lighting_quality", "ultra"),
        ("raw_block", "rt_directional_shadows", "low"),
        ("raw_block", "rt_lod_light_shadows", "true"),
        ("raw_block", "rt_dynamic_shadows", "true"),
        ("raw_block", "global_illumination_quality", "high"),
        ("graphics", "reflection_quality", "ultra"),
        ("raw_block", "mirror_quality", "ultra"),
        ("raw_block", "shadow_alpha_tinted_shadows", "true"),
        ("raw_block", "map_msaa", "true"),
        ("raw_block", "directional_screen_space_shadow_quality", "3"),
        ("raw_block", "decoration_resolution_shift", "0"),
    ] {
        assert_eq!(
            doc.get(section, key)
                .and_then(LmbValue::scalar_text)
                .as_deref(),
            Some(expected),
            "High-End PC parity mismatch on [{section}] {key}"
        );
    }
    Ok(())
}

#[test]
fn rr_raw_gui_row_roundtrips_through_save_lmb_checked_and_keeps_v07_env_minimal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    rtx(&mut a);
    let idx = key("rr_raw");
    let row = ROWS[idx];
    assert_eq!(row.title, "Beer RR (Raw Reflections)");
    assert_eq!(row.section, rows::Section::Core);
    assert!(matches!(row.kind, rows::Kind::Toggle));
    assert_eq!(row.default(), "off");
    assert_eq!(row.help, "Takes effect on game restart.");
    assert_eq!(row.value(&a.settings), "off");

    a.goto(Page::Graphics);
    assert!(a.items().contains(&Item::Row(idx)));
    a.set_row(idx, "on")?;
    a.flush()?;

    let reloaded = store::load_lmb(root)?;
    assert_eq!(
        reloaded.document().get("graphics", "rr_raw"),
        Some(&LmbValue::Bool(true))
    );
    assert_eq!(row.value(&reloaded.document()), "on");

    // v07_env stays minimal: rr_raw travels via lmb.toml, not LARP_RR_RAW env var.
    let (env, _) = frontier::v07_env(root, &reloaded, &frontier::Host::default())?;
    assert!(
        !env.contains_key("LARP_RR_RAW"),
        "v07_env must not leak LARP_RR_RAW: {env:?}"
    );
    Ok(())
}

fn rtx(a: &mut AppState) {
    a.hw.vendor = Some(0x10de);
    a.hw.gpu = Some("NVIDIA GeForce RTX 4090".into());
}

fn seed(a: &mut AppState, graphics: &[(&str, LmbValue)]) -> Result<()> {
    a.save_now("Seed", |cfg| {
        cfg.edit_document(|doc| {
            for (name, value) in graphics {
                doc.set("graphics", name, value.clone());
            }
        });
        Ok(())
    })
}

fn graphics(root: &Path, name: &str) -> Result<Option<String>> {
    Ok(store::load_lmb(root)?
        .document()
        .get("graphics", name)
        .and_then(LmbValue::scalar_text))
}

const BEER_RR_COMBO: [&str; 5] = [
    "upscaler",
    "ray_reconstruction",
    "rt_ultra",
    "rr_rt_blend",
    "rr_raw",
];

fn combo(root: &Path) -> Result<Vec<String>> {
    BEER_RR_COMBO
        .iter()
        .map(|name| Ok(graphics(root, name)?.unwrap_or_default()))
        .collect()
}

#[test]
fn beer_rr_sits_beside_ray_reconstruction_on_the_graphics_page_and_is_searchable() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let idx = key("rr_raw");
    assert_eq!(idx, key("ray_reconstruction") + 1);
    assert_eq!(ROWS.len(), REGISTRY.len() + RAW_BLOCK_REGISTRY.len());

    a.goto(Page::Graphics);
    let shown = a.items();
    let at = |name: &str| shown.iter().position(|item| *item == Item::Row(key(name)));
    assert_eq!(
        at("rr_raw"),
        at("ray_reconstruction").map(|i| i + 1),
        "{shown:?}"
    );
    assert!(at("rr_raw") < at("rt_ultra"));
    a.goto(Page::Experimental);
    assert!(!a.items().contains(&Item::Row(idx)));

    for query in [
        "beer",
        "rr",
        "raw",
        "reflections",
        "beer rr",
        "raw reflections",
    ] {
        a.goto(Page::Controls);
        a.settings_search = query.into();
        assert!(a.items().contains(&Item::Row(idx)), "{query}");
    }
    assert!(
        ROWS[idx]
            .about
            .contains("DLSS + Ray Reconstruction + RT Quality (Crisp) + Raw Reflections")
    );
    Ok(())
}

#[test]
fn turning_beer_rr_on_wires_the_whole_combo_and_turning_it_off_only_clears_rr_raw() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    rtx(&mut a);
    seed(
        &mut a,
        &[
            ("upscaler", "fsr".into()),
            ("ray_reconstruction", LmbValue::Bool(false)),
            ("rt_ultra", "off".into()),
            ("rr_rt_blend", "on".into()),
        ],
    )?;
    assert_eq!(combo(root)?, ["fsr", "false", "off", "off", ""]);

    a.goto(Page::Graphics);
    a.row_activate(key("rr_raw"), 1, None)?;
    a.flush()?;
    assert_eq!(combo(root)?, ["dlss", "true", "crisp", "off", "true"]);
    assert_eq!(
        a.message,
        "Beer RR enabled: DLSS + Ray Reconstruction + RT Quality (Crisp) + Raw Reflections"
    );
    let on_disk = fs::read_to_string(root.join("lmb.toml"))?;
    for line in [
        "upscaler = \"dlss\"",
        "ray_reconstruction = true",
        "rt_ultra = \"crisp\"",
        "rr_rt_blend = \"off\"",
        "rr_raw = true",
    ] {
        assert!(on_disk.contains(line), "{line}\n{on_disk}");
    }
    assert_eq!(store::load_lmb(root)?, a.cfg);

    a.row_activate(key("rr_raw"), 1, None)?;
    a.flush()?;
    assert_eq!(combo(root)?, ["dlss", "true", "crisp", "off", "false"]);
    Ok(())
}

#[test]
fn beer_rr_keeps_a_ray_tracing_quality_that_is_already_set() -> Result<()> {
    for kept in ["auto", "crisp", "max", "raw", "rr"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut a = app(root)?;
        rtx(&mut a);
        seed(&mut a, &[("rt_ultra", kept.into())])?;
        a.goto(Page::Graphics);
        a.set_row(key("rr_raw"), "on")?;
        a.flush()?;
        assert_eq!(graphics(root, "rt_ultra")?.as_deref(), Some(kept));
        assert_eq!(graphics(root, "rr_raw")?.as_deref(), Some("true"), "{kept}");
        assert_eq!(
            a.message,
            format!(
                "Beer RR enabled: DLSS + Ray Reconstruction + RT Quality ({}) + Raw Reflections",
                ROWS[key("rt_ultra")].label(kept)
            )
        );
    }
    Ok(())
}

#[test]
fn beer_rr_leaves_an_amd_or_intel_setup_untouched() -> Result<()> {
    for vendor in [0x1002, 0x8086] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut a = app(root)?;
        a.hw.vendor = Some(vendor);
        seed(&mut a, &[("upscaler", "fsr".into())])?;
        let before = combo(root)?;
        a.goto(Page::Graphics);
        let refused = a.row_activate(key("rr_raw"), 1, None).unwrap_err();
        assert_eq!(format!("{refused}"), beer_rr::NEEDS_RTX);
        a.flush()?;
        assert_eq!(combo(root)?, before, "{vendor:#x}");
        a.goto(Page::Home);
        frame(&mut a)?;
        assert!(!a.hits.iter().any(|hit| hit.node == BEER_RR), "{vendor:#x}");
    }
    Ok(())
}

#[test]
fn beer_rr_treats_gtx_16_series_cards_as_non_rtx() -> Result<()> {
    for gpu in [
        "NVIDIA GeForce GTX 1650",
        "NVIDIA GeForce GTX 1660 Ti",
        "NVIDIA GeForce GTX 1660 SUPER",
    ] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut a = app(root)?;
        a.hw.vendor = Some(0x10de);
        a.hw.gpu = Some(gpu.into());
        a.hw.gpu_arch = Some("turing".into());
        seed(&mut a, &[("upscaler", "fsr".into())])?;
        let before = combo(root)?;
        a.goto(Page::Graphics);
        let refused = a.row_activate(key("rr_raw"), 1, None).unwrap_err();
        assert_eq!(format!("{refused}"), beer_rr::NEEDS_RTX, "{gpu}");
        a.flush()?;
        assert_eq!(combo(root)?, before, "{gpu}");
        a.goto(Page::Home);
        frame(&mut a)?;
        assert!(!a.hits.iter().any(|hit| hit.node == BEER_RR), "{gpu}");

        seed(
            &mut a,
            &[
                ("upscaler", "dlss".into()),
                ("rr_raw", LmbValue::Bool(true)),
                ("ray_reconstruction", LmbValue::Bool(true)),
            ],
        )?;
        assert_eq!(a.row_badge(key("rr_raw")), Some(beer_rr::INACTIVE), "{gpu}");
        frame(&mut a)?;
        assert!(!a.hits.iter().any(|hit| hit.node == BEER_RR), "{gpu}");
    }
    Ok(())
}

#[test]
fn home_quick_pill_toggles_the_beer_rr_combo_for_rtx_owners() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    frame(&mut a)?;
    assert!(!a.hits.iter().any(|hit| hit.node == BEER_RR));

    rtx(&mut a);
    seed(
        &mut a,
        &[("upscaler", "xess".into()), ("rr_rt_blend", "auto".into())],
    )?;
    a.goto(Page::Home);
    frame(&mut a)?;
    click(&mut a, BEER_RR)?;
    a.flush()?;
    assert_eq!(combo(root)?, ["dlss", "true", "crisp", "off", "true"]);
    assert!(
        a.message
            .starts_with("Beer RR enabled: DLSS + Ray Reconstruction")
    );

    frame(&mut a)?;
    click(&mut a, BEER_RR)?;
    a.flush()?;
    assert_eq!(combo(root)?, ["dlss", "true", "crisp", "off", "false"]);
    Ok(())
}

#[test]
fn retired_rr_blend_is_off_the_settings_pages_and_search_but_still_loads_as_off() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    rtx(&mut a);
    let blend = Item::Row(key("rr_rt_blend"));
    for raw_tweaks in [false, true] {
        a.raw_tweaks = raw_tweaks;
        for page in PAGES {
            a.goto(page);
            assert!(!a.items().contains(&blend), "{page:?}");
            for query in [
                "rr_rt_blend",
                "RR ray tracing blend",
                "blend",
                "ray tracing",
                "LARP_RR_RT_BLEND",
            ] {
                a.settings_search = query.into();
                assert!(!a.items().contains(&blend), "{page:?} {query}");
            }
            a.settings_search.clear();
        }
    }
    a.goto(Page::Graphics);
    a.settings_search = "ray tracing".into();
    assert!(a.items().contains(&Item::Row(key("rt_ultra"))));
    assert!(a.row_activate(key("rr_rt_blend"), 1, None).is_err());

    for saved in ["on", "auto", "default", "1", "true", "strip", "raw", "0.5"] {
        fs::write(
            root.join("lmb.toml"),
            format!("[graphics]\nupscaler = \"fsr\"\nrr_rt_blend = \"{saved}\"\n"),
        )?;
        let loaded = store::load_lmb(root)?;
        assert_eq!(loaded.graphics.rr_rt_blend, "off", "{saved}");
        assert_eq!(loaded.graphics.upscaler, "fsr", "{saved}");
        assert!(
            loaded.serialize().contains("rr_rt_blend = \"off\""),
            "{saved}"
        );
    }
    for preset in ["ps5-pro", "high-end", "low-spec"] {
        let mut cfg = LmbConfig::parse("[graphics]\nrr_rt_blend = \"on\"\n")?;
        cfg.apply_profile(preset)?;
        assert_eq!(cfg.graphics.rr_rt_blend, "off", "{preset}");
    }
    Ok(())
}

#[test]
fn fg_camera_sits_beside_frame_generation_with_named_choices_and_saves() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    let camera = key("fg_camera");
    assert_eq!(camera, key("fg_multiplier") + 1);
    assert_eq!(key("fg_multiplier"), key("fg_backend") + 1);
    assert_eq!(ROWS[camera].section, Section::Core);
    assert_eq!(ROWS[camera].title, "FG camera mode");
    assert_eq!(
        ROWS[camera].about,
        "Camera data sent to DLSS Frame Generation. Projection avoids pan ghosting; Synced (GPU) uses render-frame matrices to reduce character warble; Real uses legacy CPU camera."
    );
    assert_eq!(
        a.choices(camera),
        [
            ("projection".to_owned(), "Projection (Default)".to_owned()),
            ("synced".to_owned(), "Synced (GPU)".to_owned()),
            ("real".to_owned(), "Real (CPU)".to_owned()),
        ]
    );

    a.goto(Page::Graphics);
    let shown = a.items();
    let at = |name: &str| shown.iter().position(|item| *item == Item::Row(key(name)));
    assert!(at("fg_multiplier").is_some());
    assert_eq!(
        at("fg_camera"),
        at("fg_multiplier").map(|i| i + 1),
        "{shown:?}"
    );
    assert_eq!(a.value_label(camera), "Projection (Default)");
    assert_eq!(graphics(root, "fg_camera")?, None);

    for (token, label) in [
        ("synced", "Synced (GPU)"),
        ("real", "Real (CPU)"),
        ("projection", "Projection (Default)"),
    ] {
        a.set_row(camera, token)?;
        a.flush()?;
        assert_eq!(graphics(root, "fg_camera")?.as_deref(), Some(token));
        assert_eq!(a.value_label(camera), label);
        assert_eq!(a.message, format!("FG camera mode · {label}"));
        let on_disk = fs::read_to_string(root.join("lmb.toml"))?;
        assert_eq!(
            on_disk
                .lines()
                .filter(|line| line.starts_with("fg_camera"))
                .collect::<Vec<_>>(),
            [format!("fg_camera = \"{token}\"")]
        );
        assert_eq!(store::load_lmb(root)?, a.cfg);
    }
    assert!(a.set_row(camera, "cpu").is_err());

    a.set_row(camera, "synced")?;
    a.flush()?;
    let (env, _) = frontier::v07_env(root, &a.cfg, &frontier::Host::default())?;
    assert!(!env.contains_key("LARP_FG_CAMERA"));
    a.goto(Page::Controls);
    a.settings_search = "camera".into();
    assert!(a.items().contains(&Item::Row(camera)));
    Ok(())
}

#[test]
fn dualsense_ps5_feel_is_a_controls_choice_that_defaults_to_auto_and_saves() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    let feel = key("ds_ps5_feel");
    assert_eq!(feel, key("ds_haptics") + 1);
    assert_eq!(ROWS[feel].section, Section::Controls);
    assert_eq!(ROWS[feel].title, "DualSense PS5 feel");
    assert_eq!(
        ROWS[feel].about,
        "Uses PS5 engine and shake tuning on PlayStation DualSense controllers only. Auto leaves Xbox controllers on stock Xbox rumble."
    );
    assert_eq!(ROWS[feel].help, "Takes effect on game restart.");
    assert_eq!(
        a.choices(feel),
        [
            ("auto".to_owned(), "Auto".to_owned()),
            ("on".to_owned(), "On".to_owned()),
            ("off".to_owned(), "Off".to_owned()),
        ]
    );
    let controls = |root: &Path| -> Result<Option<String>> {
        Ok(store::load_lmb(root)?
            .document()
            .get("controls", "ds_ps5_feel")
            .and_then(LmbValue::scalar_text))
    };

    a.goto(Page::Controls);
    assert!(a.items().contains(&Item::Row(feel)));
    assert_eq!(a.value_label(feel), "Auto");
    assert_eq!(controls(root)?, None);
    for (token, label) in [("on", "On"), ("off", "Off"), ("auto", "Auto")] {
        a.set_row(feel, token)?;
        a.flush()?;
        assert_eq!(controls(root)?.as_deref(), Some(token));
        assert_eq!(a.value_label(feel), label);
        assert_eq!(store::load_lmb(root)?, a.cfg);
    }
    assert!(a.set_row(feel, "ps5").is_err());

    a.set_row(feel, "on")?;
    a.flush()?;
    let mut reset = a.cfg.clone();
    reset.apply_profile("low-spec")?;
    assert_eq!(
        reset
            .document()
            .get("controls", "ds_ps5_feel")
            .and_then(LmbValue::scalar_text)
            .as_deref(),
        Some("on")
    );
    Ok(())
}

#[test]
fn v07_env_forces_the_rr_blend_off_under_beer_rr_unless_overrides_pin_it() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let host = frontier::Host::default();
    let cfg = |text: &str| LmbConfig::from_document(LmbDoc::parse(text));
    let blend = |cfg: &LmbConfig| -> Result<Option<String>> {
        Ok(frontier::v07_env(root, cfg, &host)?
            .0
            .get("LARP_RR_RT_BLEND")
            .cloned())
    };
    assert_eq!(blend(&cfg("[graphics]\nrr_rt_blend = \"on\"\n"))?, None);
    assert_eq!(
        blend(&cfg("[graphics]\nrr_raw = false\nrr_rt_blend = \"on\"\n"))?,
        None
    );
    assert_eq!(
        blend(&cfg("[graphics]\nrr_raw = true\nrr_rt_blend = \"on\"\n"))?.as_deref(),
        Some("off")
    );
    assert_eq!(
        blend(&cfg(
            "[graphics]\nrr_raw = true\n\n[overrides]\nLARP_RR_RT_BLEND = \"on\"\n"
        ))?
        .as_deref(),
        Some("on")
    );
    Ok(())
}

#[test]
fn ps5_pro_and_high_end_presets_run_beer_rr_only_where_dlss_ray_reconstruction_resolves()
-> Result<()> {
    for preset in ["ps5-pro", "high-end"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut cfg = LmbConfig::default();
        cfg.apply_profile(preset)?;
        let doc = cfg.document();
        let saved = |name: &str| doc.get("graphics", name).and_then(LmbValue::scalar_text);
        assert_eq!(saved("rr_raw").as_deref(), Some("true"), "{preset}");
        assert_eq!(saved("rt_ultra").as_deref(), Some("crisp"), "{preset}");
        assert_eq!(saved("rr_rt_blend").as_deref(), Some("off"), "{preset}");

        let host = |vendor: u32, gpu: &str| {
            let mut host = frontier::Host::default();
            host.gpu.vendor = Some(vendor);
            host.gpu.gpu = Some(gpu.into());
            host
        };
        for (vendor, gpu, raw) in [
            (0x10de, "NVIDIA GeForce RTX 5090", None),
            (0x10de, "NVIDIA GeForce RTX 4070", None),
            (0x10de, "NVIDIA GeForce RTX 3080", None),
            (0x10de, "NVIDIA GeForce RTX 2060", None),
            (0x10de, "NVIDIA GeForce GTX 1650", Some("0")),
            (0x10de, "NVIDIA GeForce GTX 1660 Ti", Some("0")),
            (0x10de, "NVIDIA GeForce GTX 1660 SUPER", Some("0")),
            (0x10de, "NVIDIA GeForce GTX 1080 Ti", Some("0")),
            (0x1002, "AMD Radeon RX 9070 XT", Some("0")),
            (0x8086, "Intel(R) Arc(TM) B580 Graphics", Some("0")),
        ] {
            let host = host(vendor, gpu);
            let (env, _) = frontier::v07_env(root, &cfg, &host)?;
            assert_eq!(
                env.get("LARP_RR_RAW").map(String::as_str),
                raw,
                "{preset} {gpu}"
            );
            assert_eq!(
                env.get("LARP_RR_RT_BLEND").map(String::as_str),
                Some("off"),
                "{preset} {gpu}"
            );
            assert_eq!(
                frontier::beer_rr_active(
                    &doc,
                    &frontier::effective_pipeline(root, &cfg, &host.gpu)
                ),
                raw.is_none(),
                "{preset} {gpu}"
            );
        }

        let mut pinned = cfg.clone();
        pinned.overrides.insert("LARP_RR_RAW".into(), "1".into());
        let (env, _) = frontier::v07_env(root, &pinned, &host(0x1002, "AMD Radeon RX 9070 XT"))?;
        assert_eq!(env.get("LARP_RR_RAW").map(String::as_str), Some("1"));
    }
    Ok(())
}

#[test]
fn beer_rr_needs_dlss_ray_reconstruction_even_on_rtx() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut host = frontier::Host::default();
    host.gpu.vendor = Some(0x10de);
    host.gpu.gpu = Some("NVIDIA GeForce RTX 5090".into());
    for (text, raw) in [
        (
            "[graphics]\nrr_raw = true\nupscaler = \"dlss\"\nray_reconstruction = true\n",
            None,
        ),
        (
            "[graphics]\nrr_raw = true\nupscaler = \"fsr\"\nray_reconstruction = true\n",
            Some("0"),
        ),
        (
            "[graphics]\nrr_raw = true\nupscaler = \"dlss\"\nray_reconstruction = false\n",
            Some("0"),
        ),
        ("[graphics]\nrr_raw = false\nupscaler = \"fsr\"\n", None),
    ] {
        let cfg = LmbConfig::from_document(LmbDoc::parse(text));
        let (env, _) = frontier::v07_env(root, &cfg, &host)?;
        assert_eq!(env.get("LARP_RR_RAW").map(String::as_str), raw, "{text}");
    }
    Ok(())
}

#[test]
fn beer_rr_row_says_it_is_inactive_off_rtx_and_can_still_be_turned_off() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    let idx = key("rr_raw");
    a.hw.vendor = Some(0x1002);
    a.hw.gpu = Some("AMD Radeon RX 9070 XT".into());
    seed(
        &mut a,
        &[
            ("rr_raw", LmbValue::Bool(true)),
            ("ray_reconstruction", LmbValue::Bool(true)),
        ],
    )?;
    assert_eq!(a.row_badge(idx), Some(beer_rr::INACTIVE));
    a.goto(Page::Home);
    frame(&mut a)?;
    assert!(!a.hits.iter().any(|hit| hit.node == BEER_RR));

    rtx(&mut a);
    a.recheck();
    assert_eq!(a.row_badge(idx), None);

    a.hw.vendor = Some(0x8086);
    a.hw.gpu = Some("Intel(R) Arc(TM) B580 Graphics".into());
    a.recheck();
    assert_eq!(a.row_badge(idx), Some(beer_rr::INACTIVE));
    a.set_row(idx, "off")?;
    a.flush()?;
    assert_eq!(a.row_badge(idx), None);
    assert_eq!(graphics(root, "rr_raw")?.as_deref(), Some("false"));
    Ok(())
}

fn low_commit_limit(a: &mut AppState) {
    a.hw.pagefile_mib = Some(18_432);
    a.hw.ram_mib = 16_384;
    a.health = Some(preflight::HealthReport {
        checks: vec![preflight::pagefile_check(18_432, 16_384, None)],
        system_log: String::new(),
    });
}

fn pagefile_row(a: &AppState) -> preflight::HealthCheck {
    a.health
        .as_ref()
        .and_then(|report| report.checks.iter().find(|c| c.id == "system.pagefile"))
        .cloned()
        .unwrap()
}

#[test]
fn low_commit_limit_row_offers_the_one_click_fix_and_the_manual_route() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    low_commit_limit(&mut a);
    a.goto(Page::Home);
    frame(&mut a)?;
    for id in [PAGEFILE, PAGEFILE_SETTINGS, HEALTH_ROW] {
        assert!(a.hits.iter().any(|hit| hit.node == id), "{id}");
    }
    assert!(matches!(
        click(&mut a, PAGEFILE_SETTINGS)?,
        Action::PagefileSettings
    ));
    #[cfg(not(windows))]
    assert_eq!(
        click(&mut a, PAGEFILE).unwrap_err().to_string(),
        "The pagefile fix requires Windows"
    );

    a.health = Some(preflight::HealthReport {
        checks: vec![preflight::pagefile_check(32_768, 16_384, None)],
        system_log: String::new(),
    });
    frame(&mut a)?;
    for id in [PAGEFILE, PAGEFILE_SETTINGS] {
        assert!(!a.hits.iter().any(|hit| hit.node == id), "{id}");
    }
    Ok(())
}

#[test]
fn applied_pagefile_fix_turns_the_warning_into_a_reboot_reminder_without_buttons() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    low_commit_limit(&mut a);
    assert_eq!(
        pagefile_row(&a).severity,
        preflight::HealthSeverity::Warning
    );
    assert_eq!(a.health.as_ref().unwrap().issue_count(), 1);

    let done = pagefile::plan('C', 16_384, 500_000).unwrap();
    a.pagefile_done(Ok(pagefile::FixOutcome::Applied(done)))?;
    assert_eq!(
        a.message,
        "Pagefile set to 16-32 GB on C: — reboot Windows once to apply"
    );
    let row = pagefile_row(&a);
    assert_eq!(row.severity, preflight::HealthSeverity::Tip);
    assert_eq!(row.title, a.message);
    assert_eq!(a.health.as_ref().unwrap().issue_count(), 0);
    a.goto(Page::Home);
    frame(&mut a)?;
    for id in [PAGEFILE, PAGEFILE_SETTINGS] {
        assert!(!a.hits.iter().any(|hit| hit.node == id), "{id}");
    }
    Ok(())
}

#[test]
fn refused_canceled_and_failed_pagefile_fixes_leave_the_warning_and_say_why() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    low_commit_limit(&mut a);
    let warning = pagefile_row(&a);

    let low_disk = pagefile::plan('C', 16_384, 21_504).unwrap_err();
    let refused = a
        .pagefile_done(Ok(pagefile::FixOutcome::LowDisk(low_disk)))
        .unwrap_err();
    assert_eq!(
        refused.to_string(),
        "Pagefile not changed: C: has 21 GB free and the fix needs 40 GB. Free up space, or set the pagefile yourself with Manual."
    );
    assert_eq!(pagefile_row(&a), warning);

    a.pagefile_done(Ok(pagefile::FixOutcome::Canceled))?;
    assert_eq!(a.message, "Canceled — no system changes made.");
    assert_eq!(pagefile_row(&a), warning);

    let failed = a
        .pagefile_done(Err(
            "Failed to set the Windows pagefile: Access denied (Win32 error 5)".into(),
        ))
        .unwrap_err();
    assert_eq!(
        failed.to_string(),
        "Failed to set the Windows pagefile: Access denied (Win32 error 5)"
    );
    assert_eq!(pagefile_row(&a), warning);
    Ok(())
}

#[test]
fn check_game_owner_surfaces_warning_when_game_lock_blocks_unsaved_edits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut a = app(root)?;
    let path = root.join("lmb.toml");
    let marker = larp_settings_core::lock::lock_path(&path);

    // Queue an unsaved edit before an external game process takes ownership of lmb.toml.
    a.edit("Frame rate", |c| c.display.frame_rate = 144)?;
    assert!(a.pending.is_some());

    let engine = tempfile::tempdir()?;
    let exe = engine.path().join("larp.exe");
    let keep_alive = engine.path().join("keep-alive");
    fs::copy(std::env::current_exe()?, &exe)?;
    fs::write(&keep_alive, [])?;
    let (_, module) = module_path!()
        .split_once("::")
        .context("fixture module name")?;
    let mut child = std::process::Command::new(&exe)
        .arg("--exact")
        .arg(format!("{module}::settings_owner_fixture"))
        .env("LARP_TEST_SETTINGS_OWNER", engine.path())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .spawn()?;
    let ready = engine.path().join("ready");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready.try_exists()? {
        ensure!(
            child.try_wait()?.is_none(),
            "settings owner fixture exited during startup"
        );
        ensure!(
            Instant::now() < deadline,
            "settings owner fixture did not start"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = child.id();
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    fs::write(&marker, format!("pid = {pid}\nstarted_unix = {started}\n"))?;

    a.next_game_probe = Instant::now() - Duration::from_secs(1);
    assert!(a.check_game_owner());
    assert!(a.game_running);
    assert!(a.pending.is_none());
    assert!(
        a.save_error
            .as_deref()
            .is_some_and(|msg| msg.contains("unsaved edits") && msg.contains("F10")),
        "expected clear save_error when game lock blocks flush, got: {:?}",
        a.save_error
    );
    assert!(
        a.message.contains("unsaved launcher edits"),
        "expected toast warning, got: {}",
        a.message
    );

    fs::remove_file(keep_alive)?;
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
fn fg_backend_dropdown_uses_the_shared_labels_and_offers_mvfg() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    let a = open(root)?;
    let choices = a.choices(key("fg_backend"));
    assert_eq!(
        choices
            .iter()
            .map(|(token, label)| (token.as_str(), label.as_str()))
            .collect::<Vec<_>>(),
        [
            ("auto", "Auto"),
            ("off", "Off"),
            ("dlss_streamline", "Streamline (Skodar)"),
            ("dlss_ngx", "DLSS NGX"),
            ("fsr", "FSR"),
            ("xess", "XeSS"),
            ("mvfg", "MVFG"),
        ]
    );
    for (token, label) in &choices {
        assert_eq!(
            FgBackend::from_token(token).map(FgBackend::label),
            Some(label.as_str())
        );
    }
    Ok(())
}

#[test]
fn mvfg_round_trips_from_the_dropdown_and_from_a_legacy_generator() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    installation(root)?;
    let mut a = open(root)?;
    let fg_row = key("fg_backend");
    a.save_now("Select MVFG", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "fg_backend", "mvfg");
            doc.set("graphics", "fg_multiplier", "3x");
        });
        Ok(())
    })?;
    assert_eq!(ROWS[fg_row].value(&a.settings), "mvfg");
    assert_eq!(a.value_label(fg_row), "MVFG");
    let on_disk = fs::read_to_string(root.join("lmb.toml"))?;
    assert!(on_disk.contains("fg_backend = \"mvfg\""), "{on_disk}");
    let saved = store::load_lmb(root)?;
    assert_eq!(saved.graphics.frame_generator, "mvfg");
    assert_eq!(saved.graphics.frame_generation, "3x");

    let legacy = tempfile::tempdir()?;
    let legacy_root = legacy.path();
    installation(legacy_root)?;
    fs::write(
        legacy_root.join("lmb.toml"),
        "[graphics]\nframe_generator = \"mvfg\"\nframe_generation = \"6x\"\n",
    )?;
    let migrated = open(legacy_root)?;
    assert_eq!(ROWS[fg_row].value(&migrated.settings), "mvfg");
    assert_eq!(ROWS[key("fg_multiplier")].value(&migrated.settings), "6x");
    Ok(())
}

fn mfg_hardware(model: &str, vendor: u32) -> discover::Hardware {
    discover::Hardware {
        vendor: Some(vendor),
        gpu: Some(format!("GeForce RTX {model}")),
        hags_enabled: Some(true),
        is_windows_11_or_newer: true,
        ..Default::default()
    }
}

fn mfg_graphics_fixture(root: &Path) -> Result<AppState> {
    installation(root)?;
    let sl = root.join("bin/streamline");
    fs::create_dir_all(&sl)?;
    for dll in [
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss_g.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
        "nvngx_dlssg.dll",
    ] {
        fs::write(sl.join(dll), b"fixture")?;
    }
    open(root)
}

fn mfg_dll() -> Vec<u8> {
    // Minimal DOS and COFF headers for the DLL validator.
    let mut data = vec![0u8; 88];
    data[..2].copy_from_slice(b"MZ");
    data[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
    data[64..68].copy_from_slice(b"PE\0\0");
    data[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
    data[86..88].copy_from_slice(&0x2000u16.to_le_bytes());
    data
}

#[test]
fn mfg_buttons_follow_supported_hardware_and_live_install_state() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = mfg_graphics_fixture(d.path())?;
    let picked = d.path().join("winmm.dll");
    fs::write(&picked, mfg_dll())?;
    for (gpu, vendor, graphics, tools) in [
        ("2080", 0x10de, true, true),
        ("3080", 0x10de, true, true),
        ("4090", 0x10de, false, true),
        ("5090", 0x10de, false, false),
        ("3080", 0x1002, false, false),
    ] {
        a.refresh_display(mfg_hardware(gpu, vendor))?;
        a.goto(Page::Graphics);
        assert_eq!(
            a.items().contains(&Item::MfgUnlocker),
            graphics,
            "{gpu} Graphics"
        );
        frame(&mut a)?;
        if graphics {
            assert_eq!(click(&mut a, MFG_INSTALL)?, Action::PickMfgUnlocker);
        }
        a.goto(Page::Tools);
        frame(&mut a)?;
        assert_eq!(!parts(&a, MFG_DOWNLOAD).is_empty(), tools, "{gpu} Tools");
    }
    a.refresh_display(mfg_hardware("4090", 0x10de))?;
    a.install_mfg_unlocker_file(picked)?;
    a.goto(Page::Graphics);
    assert!(a.items().contains(&Item::MfgUnlocker));
    frame(&mut a)?;
    assert!(!parts(&a, MFG_REMOVE).is_empty());
    assert!(parts(&a, MFG_DOWNLOAD).is_empty());
    click(&mut a, MFG_REMOVE)?;
    assert!(!a.items().contains(&Item::MfgUnlocker));
    Ok(())
}

#[test]
fn mfg_manual_install_preserves_requested_values_and_refreshes_the_pipeline() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let mut a = mfg_graphics_fixture(root)?;
    a.refresh_display(mfg_hardware("3080", 0x10de))?;
    a.goto(Page::Graphics);
    let picked = root.join("winmm.dll");
    let rejected = root.join("wrong.dll");
    fs::write(&picked, mfg_dll())?;
    for (mult, mode) in [
        ("off", "off"),
        ("2x", "auto"),
        ("3x", "on"),
        ("4x", "auto"),
        ("6x", "on"),
    ] {
        a.save_now("Frame generation preferences", |cfg| {
            cfg.edit_document(|doc| {
                doc.set("graphics", "fg_backend", "fsr");
                doc.set("graphics", "fg_multiplier", mult);
                doc.set("graphics", "mfg_unlocker", mode);
            });
            Ok(())
        })?;
        assert!(a.install_mfg_unlocker_file(rejected.clone()).is_err());
        assert_eq!(saved(&a)?.graphics.frame_generation, mult);
        assert_eq!(
            a.settings.get("graphics", "fg_backend"),
            Some(&LmbValue::from("fsr"))
        );
        assert!(!frontier::system_caps(root, &a.hw, &a.cfg).has_mfg_unlocker_dll);
        a.install_mfg_unlocker_file(picked.clone())?;
        let cfg = saved(&a)?;
        assert_eq!(
            cfg.document().get("graphics", "fg_backend"),
            Some(&LmbValue::from("dlss_streamline"))
        );
        assert_eq!(
            cfg.graphics.frame_generation,
            if mult == "off" { "2x" } else { mult }
        );
        assert_eq!(
            cfg.graphics.mfg_unlocker,
            if mode == "off" { "auto" } else { mode }
        );
        assert!(frontier::system_caps(root, &a.hw, &cfg).has_mfg_unlocker_dll);
        assert_eq!(a.pipeline.fg_backend, FgBackend::DlssStreamline);
        assert_eq!(a.pipeline.mfg_unlocker.effective, "on");
        assert!(a.guardrails.is_empty(), "{:?}", a.guardrails);
        a.remove_mfg_unlocker_file()?;
        assert_eq!(saved(&a)?.graphics.mfg_unlocker, "auto");
        assert!(!frontier::system_caps(root, &a.hw, &a.cfg).has_mfg_unlocker_dll);
        assert_eq!(a.pipeline.mfg_unlocker.effective, "off");
        assert!(a.guardrails.iter().any(|guard| guard.id == "fg"));
    }
    Ok(())
}

#[test]
fn mfg_download_job_verifies_and_installs_offline_then_refreshes_settings() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::{Cursor, Write};
    use std::sync::mpsc;
    struct Mock {
        bytes: Vec<u8>,
        resume: mpsc::Receiver<()>,
    }
    impl updater::HttpClient for Mock {
        fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
            assert_eq!(url, mfg_unlocker::RELEASE.url);
            assert!(self.bytes.len() <= max_bytes);
            self.resume.recv_timeout(Duration::from_secs(5))?;
            Ok(self.bytes.clone())
        }
    }
    let d = tempfile::tempdir()?;
    let root = d.path();
    let mut a = mfg_graphics_fixture(root)?;
    a.refresh_display(mfg_hardware("2080", 0x10de))?;
    a.goto(Page::Graphics);
    a.save_now("Disable frame generation", |cfg| {
        cfg.edit_document(|doc| {
            doc.set("graphics", "fg_multiplier", "off");
            doc.set("graphics", "mfg_unlocker", "off");
        });
        Ok(())
    })?;
    let dll = mfg_dll();
    let dll_sha256 = format!("{:x}", Sha256::digest(&dll));
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file("MFGUnlocker.dll", zip::write::SimpleFileOptions::default())?;
    zip.write_all(&dll)?;
    let zip = zip.finish()?.into_inner();
    let archive_sha256 = format!("{:x}", Sha256::digest(&zip));
    let (resume, pause) = mpsc::channel();
    a.download_mfg_unlocker(move || {
        mfg_unlocker::MfgRelease {
            url: mfg_unlocker::RELEASE.url,
            archive_sha256: &archive_sha256,
            dll_sha256: &dll_sha256,
        }
        .download(&Mock {
            bytes: zip,
            resume: pause,
        })
    })?;
    assert!(a.busy());
    assert!(a.activate(PLAY, 1, None).is_err());
    assert!(a.activate(MFG_INSTALL, 1, None).is_err());
    assert!(a.activate(MFG_DOWNLOAD, 1, None).is_err());
    assert!(!root.join("bin/mfg/MFGUnlocker.dll").exists());
    let mut close = CloseGate::default();
    assert!(!close.request(&mut a, Action::Quit, |_| Ok(())));
    resume.send(())?;
    assert_eq!(smoke::wait(&mut a)?, Action::None);
    let cfg = saved(&a)?;
    assert_eq!(cfg.graphics.frame_generation, "2x");
    assert_eq!(cfg.graphics.mfg_unlocker, "auto");
    assert_eq!(a.pipeline.fg_backend, FgBackend::DlssStreamline);
    assert_eq!(a.pipeline.mfg_unlocker.effective, "on");
    assert!(a.guardrails.is_empty(), "{:?}", a.guardrails);
    assert_eq!(fs::read(root.join("bin/mfg/MFGUnlocker.dll"))?, dll);
    assert_eq!(
        fs::read(root.join("RTX40MFG-UI.ini"))?,
        b"[Overlay]\r\nFirstLaunchMenuShown=1\r\n"
    );
    assert!(close.settle(&mut a, |_| Ok(())));
    Ok(())
}
