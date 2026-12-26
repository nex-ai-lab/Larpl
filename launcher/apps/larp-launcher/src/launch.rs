use super::*;
use discover::Release;
use larp_settings::{
    Value, legacy,
    lmb_config::LmbConfig,
    resolve::{Layers, resolve},
    store::Ini,
};
use larp_settings_core::lock::{LockProbe, classify_marker, lock_path};

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrewarmProgress {
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub done: u32,
    #[serde(default)]
    pub total: u32,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub pid: u32,
}

/// Read the engine's atomic `--progress-file` (`logs/prewarm-progress.json`) for the Launching view.
pub fn read_prewarm_progress(root: &Path) -> Option<PrewarmProgress> {
    let path = inside(root, Path::new("logs/prewarm-progress.json")).ok()?;
    let bytes = read(&path, 65536).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn same_installation(root: &Path, image: Option<&Path>) -> Result<bool> {
    let Some(path) = image.and_then(|p| p.canonicalize().ok()) else {
        eprintln!("warning: running game image could not be identified");
        return Ok(false);
    };
    Ok(path.starts_with(root.canonicalize()?))
}
#[test]
fn positive_match_only() {
    let d = tempfile::tempdir().unwrap();
    let r = d.path();
    assert!(!same_installation(r, None).unwrap());
    assert!(!same_installation(r, Some(&r.join("unknown"))).unwrap());
    assert!(same_installation(r, Some(r)).unwrap())
}
pub fn ensure_idle(root: &Path) -> Result<()> {
    let marker = lock_path(&root.join("lmb.toml"));
    let marker = inside(
        root,
        Path::new(marker.file_name().context("settings lock name")?),
    )?;
    let stale = match fs::read(&marker) {
        Ok(bytes) => match classify_marker(
            std::str::from_utf8(&bytes).unwrap_or_default(),
            is_live_larp_pid,
        ) {
            LockProbe::Held(_) => anyhow::bail!("game already running at this installation"),
            LockProbe::Stale(_) => Some(bytes),
            LockProbe::Free => None,
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err).context("Read settings lock"),
    };
    let mut sys = sysinfo::System::new();
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        sysinfo::ProcessRefreshKind::nothing(),
    );
    let candidates: Vec<_> = sys
        .processes()
        .values()
        .filter(|p| is_game_process(p.name()))
        .map(|p| p.pid())
        .collect();
    if !candidates.is_empty() {
        sys.refresh_processes_specifics(
            sysinfo::ProcessesToUpdate::Some(&candidates),
            true,
            sysinfo::ProcessRefreshKind::nothing()
                .with_cmd(sysinfo::UpdateKind::Always)
                .with_exe(sysinfo::UpdateKind::Always),
        );
    }
    for p in sys.processes().values() {
        if is_game_process(p.name()) {
            // The read-only profile/cpu-variant queries use the same executable as the game.
            if p.cmd()
                .get(1)
                .is_some_and(|arg| arg == "nv-profile" || arg == "cpu-variant")
            {
                continue;
            }
            ensure!(
                !same_installation(root, p.exe())?,
                "game already running at this installation since {}",
                p.start_time()
            )
        }
    }
    // Recheck after the process scan in case a game claimed settings in the meantime.
    match fs::read(&marker) {
        Ok(current) if stale.as_ref() == Some(&current) => {
            let _ = fs::remove_file(marker);
        }
        Ok(current) => ensure!(
            !matches!(
                classify_marker(
                    std::str::from_utf8(&current).unwrap_or_default(),
                    is_live_larp_pid
                ),
                LockProbe::Held(_)
            ),
            "game already running at this installation"
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err).context("Recheck settings lock"),
    }
    Ok(())
}

fn is_larp_image(image: &Path) -> bool {
    image.file_name().is_some_and(|name| {
        let name = name.to_string_lossy().to_ascii_lowercase();
        (cfg!(not(windows)) && name == "larp")
            || (name.starts_with("larp")
                && name.ends_with(".exe")
                && !name.starts_with("larp-launcher")
                && !name.starts_with("larp_launcher"))
    })
}

fn marker_start_matches(created_unix: u64, started_unix: u64) -> bool {
    // The engine records the time it claims settings, which can be after its
    // process creation. A reused PID was created after that claim. Allow one
    // second for timestamp resolution around the boundary.
    started_unix == 0 || created_unix <= started_unix.saturating_add(1)
}

#[cfg(windows)]
fn is_live_larp_pid(pid: u32, started_unix: u64) -> bool {
    use std::os::windows::ffi::OsStringExt;
    use windows::{
        Win32::{
            Foundation::{FILETIME, WAIT_TIMEOUT},
            System::Threading::{
                GetProcessTimes, OpenProcess, PROCESS_NAME_WIN32,
                PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, QueryFullProcessImageNameW,
                WaitForSingleObject,
            },
        },
        core::{Owned, PWSTR},
    };

    // Retain one handle for the name, creation time and liveness queries.
    unsafe {
        let Ok(handle) = OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
            false,
            pid,
        ) else {
            return false;
        };
        let handle = Owned::new(handle);
        let mut path = vec![0u16; 32768];
        let mut len = path.len() as u32;
        if QueryFullProcessImageNameW(
            *handle,
            PROCESS_NAME_WIN32,
            PWSTR(path.as_mut_ptr()),
            &mut len,
        )
        .is_err()
            || !is_larp_image(Path::new(&std::ffi::OsString::from_wide(
                &path[..len as usize],
            )))
        {
            return false;
        }

        if started_unix != 0 {
            let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
            if GetProcessTimes(*handle, &mut created, &mut exited, &mut kernel, &mut user).is_ok() {
                let ticks =
                    (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
                let created_unix = (ticks / 10_000_000).saturating_sub(11_644_473_600);
                if !marker_start_matches(created_unix, started_unix) {
                    return false;
                }
            }
        }
        WaitForSingleObject(*handle, 0) == WAIT_TIMEOUT
    }
}

#[cfg(not(windows))]
fn is_live_larp_pid(pid: u32, started_unix: u64) -> bool {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessStatus, ProcessesToUpdate, System, UpdateKind};

    let pid = Pid::from_u32(pid);
    let mut system = System::new();
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_exe(UpdateKind::Always),
    );
    system.process(pid).is_some_and(|process| {
        !matches!(
            process.status(),
            ProcessStatus::Dead | ProcessStatus::Zombie
        ) && process.exe().is_some_and(is_larp_image)
            && marker_start_matches(process.start_time(), started_unix)
    })
}

fn is_game_process(name: &std::ffi::OsStr) -> bool {
    matches!(
        name.to_string_lossy().to_ascii_lowercase().as_str(),
        "larp.exe" | "larp-znver5.exe" | "larp-alderlake.exe" | "larp"
    )
}

/// Build v0.7.0 engine CLI arguments with `--config <root>\lmb.toml` and
/// `--progress-file <root>\logs\prewarm-progress.json`.
pub fn args_v07(root: &Path, title: &Path, cfg: &LmbConfig) -> Result<Vec<String>> {
    let console = cfg.effective_console();
    ensure!(title.is_absolute() && matches!(console, "series-s" | "series-x"));
    let config_path = root.join("lmb.toml");
    let progress_path = root.join("logs").join("prewarm-progress.json");
    let mut args = vec![
        "run".into(),
        title.to_str().context("title")?.into(),
        "--execute".into(),
        "--console".into(),
        console.into(),
        "--config".into(),
        config_path.to_str().context("config path")?.into(),
        "--progress-file".into(),
        progress_path.to_str().context("progress path")?.into(),
    ];
    for (flag, value) in [
        ("--stream-budget", cfg.graphics.stream_budget),
        ("--card-budget", cfg.graphics.card_budget),
    ] {
        if value > 0 {
            args.extend([flag.into(), value.to_string()]);
        }
    }
    args.push("--".into());
    Ok(args)
}

pub fn args(title: &Path, console: &str, opt: &Map<String>) -> Result<Vec<String>> {
    ensure!(title.is_absolute() && matches!(console, "series-s" | "series-x"));
    let mut args = vec![
        "run".into(),
        title.to_str().context("title")?.into(),
        "--execute".into(),
        "--console".into(),
        console.into(),
    ];
    for k in ["stream_budget", "card_budget"] {
        if let Some(v) = opt
            .get(k)
            .filter(|s| !matches!(s.as_str(), "default" | "title"))
        {
            let n = v.parse::<u32>()?;
            ensure!(n > 0);
            args.extend([format!("--{}", k.replace('_', "-")), n.to_string()])
        }
    }
    args.push("--".into());
    Ok(args)
}
fn options(root: &Path) -> Result<Map<String>> {
    let p = root.join("options.ini");
    clean(&p)?;
    if !p.try_exists()? {
        return Ok(Map::new());
    }
    Ok(frontier::launch_options(&Ini::decode(&read(&p, 4 << 20)?)?))
}
fn wire(k: &str, v: &str) -> String {
    match (k, v) {
        ("streamline", "on") => "streamline",
        ("streamline", "off") => "",
        ("vsync" | "no_tearing" | "mfg_unlocker", "on") => "1",
        ("vsync" | "no_tearing" | "mfg_unlocker", "off") => "0",
        _ => v,
    }
    .into()
}
pub fn signed_preview(
    root: &Path,
    release: &Release,
    opt: &Map<String>,
    game: &Map<String>,
    env: &Map<String>,
) -> Result<(larp_settings::conflicts::Preview, Map<String>)> {
    let mut out: Map<String> = release
        .paths
        .iter()
        .map(|(k, p)| (k.clone(), root.join(p).to_string_lossy().into_owned()))
        .collect();
    let mut layers = Layers::default();
    for s in &release.catalog.settings {
        let source = if s.owner == "game" { game } else { opt };
        if let Some(v) = source.get(&s.key) {
            let v = v.to_ascii_lowercase();
            if s.domain.accepts(&Value::String(v.clone())) {
                layers.owner.insert(s.key.clone(), v.clone().into());
            } else {
                ensure!(
                    s.key == "frame_rate" && frontier::custom_rate(&v),
                    "unsupported saved {}",
                    s.key
                )
            }
            if let Some(e) = &s.env
                && s.owner == "options"
                && v != "default"
            {
                out.insert(e.clone(), wire(&s.key, &v));
            }
        }
        if let Some(e) = &s.env
            && let Some(v) = env.get(e)
            && s.domain.accepts(&Value::String(v.clone()))
        {
            layers.env_ini.insert(s.key.clone(), v.clone().into());
        }
    }
    let facts = Map::new();
    let plan = resolve(&release.catalog, &layers, &facts)?;
    let preview = larp_settings::conflicts::solve_mode(
        &release.catalog,
        &release.rules,
        &plan.effective,
        &facts,
        &plan.pins,
        true,
    )?;
    Ok((preview, out))
}
fn signed_env(
    root: &Path,
    release: &Release,
    opt: &Map<String>,
    game: &Map<String>,
    env: &Map<String>,
) -> Result<(Map<String>, Vec<String>)> {
    let (preview, mut out) = signed_preview(root, release, opt, game, env)?;
    ensure!(
        preview.blockers.is_empty(),
        "conflicts {:?}",
        preview.blockers
    );
    for change in preview.changes {
        let s = release.catalog.get(&change.key)?;
        let key = s.env.clone().context("unsupported repair")?;
        if let Some(v) = change.after.as_ref().and_then(Value::as_str) {
            out.insert(key, wire(&change.key, v));
        } else {
            out.remove(&key);
        }
    }
    if out.get("LARP_FG_BACKEND").is_some_and(String::is_empty) {
        out.remove("LARP_FG_BACKEND");
    }
    if out.get("LARP_FRAME_WARP").is_some_and(|s| s == "on") {
        out.insert("LARP_FG_BACKEND".into(), "native".into());
    }
    let mut warnings = Vec::new();
    for key in [frontier::SHADER_REPLACE, "LARP_CORES"] {
        if let Ok(value) = std::env::var(key)
            && !value.is_empty()
        {
            out.insert(key.into(), value);
        }
    }
    frontier::core_placement(opt, env, &mut out, frontier::intel_hybrid());
    frontier::shader_overrides(root, opt, env, &mut out, &mut warnings)?;
    signed_overrides(
        &mut out,
        std::env::var("LARP_TEXTURE_BIAS").ok().as_deref(),
        env,
    );
    Ok((out, warnings))
}

fn signed_overrides(out: &mut Map<String>, bias: Option<&str>, env: &Map<String>) {
    let key = "LARP_TEXTURE_BIAS";
    if let Some(value) = bias.filter(|s| !s.is_empty()) {
        out.insert(key.into(), value.into());
    } else {
        out.entry(key.into()).or_insert_with(|| "auto".into());
    }
    for (k, v) in env {
        if v.is_empty() {
            out.remove(k);
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
}
#[test]
fn signed_texture_bias_precedence() {
    let key = "LARP_TEXTURE_BIAS";
    let layer = |value: Option<&str>| {
        value
            .map(|s| Map::from([(key.into(), s.to_owned())]))
            .unwrap_or_default()
    };
    for (option, shell, ini, expected) in [
        (None, None, None, Some("auto")),
        (Some("1"), Some(""), None, Some("1")),
        (Some("1"), Some("0.75"), None, Some("0.75")),
        (Some("1"), Some("0.75"), Some("0.5"), Some("0.5")),
        (Some("1"), Some("0.75"), Some(""), None),
    ] {
        let mut out = layer(option);
        signed_overrides(&mut out, shell, &layer(ini));
        assert_eq!(out.get(key).map(String::as_str), expected);
    }
}

fn logs(root: &Path) -> Result<(fs::File, fs::File)> {
    let log = root.join("logs");
    clean(&log)?;
    fs::create_dir_all(&log)?;
    let open = |name: &str| -> Result<fs::File> {
        let p = log.join(name);
        clean(&p)?;
        if p.try_exists()? {
            let prev = log.join(format!("{name}.prev"));
            clean(&prev)?;
            fs::rename(&p, prev)?
        }
        Ok(fs::File::create_new(p)?)
    };
    Ok((open("play.log")?, open("play.log.err")?))
}
pub fn vrr_rate(hz: u32, game: &Map<String>) -> Option<u32> {
    use larp_settings::pacing::*;
    let fg = game
        .get("frame_generation")
        .and_then(|s| s.strip_suffix('x'))
        .and_then(|s| s.parse::<u8>().ok())
        .filter(|m| (2..=6).contains(m))
        .unwrap_or(1);
    resolve_cap(
        CapRequest::Auto,
        Some(Display {
            num: hz.into(),
            den: 1,
            vrr_confirmed_or_assumed: true,
        }),
        Some(fg),
        Policy::default(),
    )
    .map(|p| p.base_millihz / 1000)
}
pub struct LaunchPlan {
    title_id: String,
    base: PathBuf,
    r: Release,
    use_v07: bool,
    argv: Vec<String>,
    vars: Map<String>,
    env: Map<String>,
    game: Map<String>,
    screen: Option<String>,
    warnings: Vec<String>,
    memory: Option<String>,
    clean_launch: bool,
    mods_active: bool,
    auto_backup_saves: bool,
    slot: Option<frontier::LaunchSlot>,
    _lock: fs::File,
    #[cfg(windows)]
    _mutex: std::os::windows::io::OwnedHandle,
}

#[test]
fn play_uses_verified_engine_capabilities_and_migrates_under_its_launch_lock() -> Result<()> {
    for version in ["v0.8.0", "v0.7.0-ux-preview", "v0.6.3"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::create_dir_all(root.join("data/1234ABCD"))?;
        fs::write(
            root.join("bin/version.json"),
            format!(r#"{{"version":"{version}"}}"#),
        )?;
        fs::write(root.join("bin/larp.exe"), b"engine")?;
        fs::write(root.join("title.exe"), b"title")?;
        for name in discover::GAME_FILES {
            fs::write(root.join(name), [])?;
        }
        fs::write(root.join("options.ini"), "ds_speaker = off\n")?;
        let settings = root.join("data/1234ABCD/settings.ini");
        fs::write(&settings, "[picture]\nhdr_vignette = 0.50\n")?;
        let v07 = legacy::check_engine_version(version).is_native();
        if !v07 {
            fs::write(root.join("lmb.toml"), "[meta]\nsetup_done = true\n")?;
        }
        let pack = root.join("bin/shader-replace");
        fs::create_dir_all(&pack)?;
        fs::write(pack.join("abc123.dxil"), b"dxil")?;
        fs::write(
            pack.join("MANIFEST.json"),
            format!(
                r#"{{"schema":1,"release":"{version}","version":"{version}","compat_version":"{version}","files":{{"abc123.dxil":"sha"}}}}"#
            ),
        )?;
        let plan = prepare(root, (!v07).then_some("PS5 Pro"), true, || {
            Ok(discover::Hardware {
                vendor: Some(0x1002),
                ..Default::default()
            })
        })?;
        for flag in ["--config", "--progress-file"] {
            assert_eq!(plan.argv.iter().any(|arg| arg == flag), v07);
        }
        drop(plan);
        assert_eq!(settings.exists(), !v07);
        assert_eq!(root.join("options.ini").exists(), !v07);
        if v07 {
            let log = fs::read_to_string(root.join("logs/system.log"))?;
            assert!(!log.contains("check[game.files]"), "{log}");
            assert!(log.contains("check[game.build] Warning"), "{log}");
            let mut cfg = store::load_lmb(root)?;
            assert!(!cfg.controls.ds_speaker && cfg.graphics.vignette);
            cfg.ui.reduce_motion = true;
            store::save_lmb(root, &cfg, "Reduce motion")?;
            assert_eq!(store::load_lmb(root)?.graphics.game["hdr_vignette"], "0.50");
            assert!(
                pack.join("abc123.dxil").is_file(),
                "{version} pack quarantined"
            );
        }
    }
    Ok(())
}

// The fixture has PE headers but no NVIDIA Authenticode signature.
#[cfg(all(test, not(windows)))]
#[test]
fn installed_mfg_unlocker_resolves_the_rtx_20_and_30_launch_plan() -> Result<()> {
    use larp_settings_core::pipeline::{FgBackend, NvidiaArch};

    for (model, arch) in [
        ("2080", NvidiaArch::Turing20),
        ("3080", NvidiaArch::Ampere30),
    ] {
        let hw = discover::Hardware {
            gpu: Some(format!("GeForce RTX {model}")),
            vendor: Some(0x10de),
            hags_enabled: Some(true),
            is_windows_11_or_newer: true,
            refresh: Some(144),
            ..Default::default()
        };
        for name in ["winmm.dll", "MFGUnlocker.dll"] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let sl = root.join("bin/streamline");
            fs::create_dir_all(&sl)?;
            fs::write(root.join("bin/version.json"), br#"{"version":"v0.8.0"}"#)?;
            fs::write(root.join("bin/larp.exe"), b"fixture")?;
            fs::write(root.join("title.exe"), b"fixture")?;
            for game_file in discover::GAME_FILES {
                fs::write(root.join(game_file), [])?;
            }

            let mut pe = mods::pe::synthetic_pe(0x8664, true, &[0; 160]);
            let nt = 0x80;
            pe[nt + 24..nt + 26].copy_from_slice(&0x020bu16.to_le_bytes());
            pe[nt + 168..nt + 172].copy_from_slice(&((nt + 176) as u32).to_le_bytes());
            pe[nt + 172..nt + 176].copy_from_slice(&8u32.to_le_bytes());
            for dll in [
                "nvngx_dlss.dll",
                "nvngx_dlssg.dll",
                "nvngx_dlssd.dll",
                "sl.interposer.dll",
                "sl.common.dll",
                "sl.dlss_g.dll",
                "sl.reflex.dll",
                "sl.pcl.dll",
            ] {
                fs::write(sl.join(dll), &pe)?;
            }
            let picked = root.join(name);
            fs::write(&picked, &pe)?;
            assert_eq!(
                crate::mfg_unlocker::install_mfg_unlocker(root, &picked)?,
                name
            );

            for multiplier in ["2x", "3x"] {
                let mut cfg = LmbConfig::default();
                cfg.edit_document(|doc| {
                    doc.set("graphics", "fg_backend", "dlss_streamline");
                    doc.set("graphics", "fg_multiplier", multiplier);
                    doc.set("graphics", "mfg_unlocker", "auto");
                    doc.set("display", "vsync", "off");
                });
                store::save_lmb(root, &cfg, "Streamline frame generation")?;
                let cfg = store::load_lmb(root)?;
                let caps = frontier::system_caps(root, &hw, &cfg);
                assert_eq!(caps.nvidia_arch, arch);
                assert!(caps.has_mfg_unlocker_dll);
                let effective = frontier::effective_pipeline(root, &cfg, &hw);
                assert_eq!(effective.fg_backend, FgBackend::DlssStreamline);
                assert_eq!(effective.fg_multiplier.as_str(), multiplier);
                assert_eq!(effective.mfg_unlocker.effective, "on");
                let case = format!("RTX {model}, {name}, {multiplier}");
                let guardrails = frontier::evaluate_guardrails(root, &cfg, &hw);
                assert!(guardrails.is_empty(), "{case}: {guardrails:?}");
                let plan = preflight(root, &hw)?;
                assert!(plan.use_v07, "{case}");
                assert_eq!(plan.vars["LARP_FG_BACKEND"], "streamline", "{case}");
                assert_eq!(plan.vars["LARP_MFG_UNLOCKER"], "1", "{case}");
                assert!(plan.warnings.is_empty(), "{case}: {:?}", plan.warnings);
            }
        }
    }
    Ok(())
}

pub fn preflight(root: &Path, hw: &discover::Hardware) -> Result<LaunchPlan> {
    prepare(root, None, false, || Ok(hw.clone()))
}

fn prepare(
    root: &Path,
    profile: Option<&str>,
    force_v3: bool,
    hardware: impl FnOnce() -> Result<discover::Hardware>,
) -> Result<LaunchPlan> {
    let base = resolved_root(root)?;
    let root = base.as_path();
    inside(root, Path::new("logs"))?;
    #[cfg(windows)]
    let _mutex = win::mutex()?;
    let mut r = discover::verify_for_launch_with_options(root, force_v3)?;
    let _lock =
        lock(root, ".launcher-start.lock").context("Another launch or save is in progress")?;
    ensure_idle(root)?;
    if let Ok(restored) = mods::inventory::restore_stashed_proxies(root)
        && !restored.is_empty()
    {
        launcher_log(
            root,
            &format!(
                "Recovered stashed clean-session proxies: {}",
                restored.join(", ")
            ),
        );
    }
    if root.join("settings-backup/pending.json").try_exists()? {
        store::recover_for_play(root)?;
        r = discover::verify_for_launch_with_options(root, force_v3)?;
    }

    let title = discover::game(root, &discover::steam_roots(), &discover::xbox_roots())
        .context("Select target executable")?;
    let title_id = discover::title_id(root, Some(&title));

    if r.is_v07 {
        let hw = hardware()?;
        // Ensure lmb.toml exists (migrating from legacy v0.6 once if needed)
        let (mut cfg, mut mig) =
            migrate::migrate_if_needed_locked_with_hardware(root, &_lock, Some(&hw))?;
        if let Some(notice) = migrate::check_and_quarantine_shader_replace(root, &r.version)? {
            mig.warnings.push(format!(
                "Quarantined stale shader-replace to {}: {}",
                notice.quarantined_to.display(),
                notice.reason
            ));
        }
        let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        let reconciled = frontier::reconcile_cache_epoch(
            root,
            &mut cfg,
            frontier::ReleaseShaders::of(&r),
            local_app_data.as_deref(),
        );
        if reconciled.changed
            && let Some(edit) = store::preview_lmb(root, &cfg)?
        {
            store::save_locked(root, &[edit])?;
        }
        if let Some(p) = profile {
            let presets = preset_library::discover(root);
            let preset =
                preset_library::find(&presets, p).with_context(|| format!("Unknown preset {p}"))?;
            preset_library::apply(&mut cfg, preset);
            // Save updated lmb.toml without re-acquiring .launcher-start.lock (we already hold it)
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
        } else if !root.join("lmb.toml").is_file() {
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
        }

        let runtime_exes = preflight::runtime_exe_paths(root);
        let _ = preflight::ensure_gpu_preference(&runtime_exes);
        let _ = preflight::ensure_game_bar_registration(&runtime_exes);
        let _ = preflight::run_health_checks(root, &cfg, &hw, None, title.parent());

        let host = frontier::Host::probe(root, cfg.effective_console() == "series-s", hw.clone());
        let (mut vars, mut warnings) = frontier::v07_env(root, &cfg, &host)?;
        let mod_inv = mods::inventory::scan(root, &cfg, host.local.as_deref());
        let clean_launch = cfg.mods.clean_launch;
        let mods_active = mod_inv.mods_active(clean_launch);
        let auto_backup_saves = !clean_launch
            && cfg.mods.auto_backup_saves
            && mod_inv.has_trainer_or_mod_active()
            && !saves::has_backup_with_prefix(root, &title_id, "pre-mods-");

        if clean_launch {
            vars.insert("LARP_NO_MODS".into(), "1".into());
            vars.insert("VISE_XINPUT_NO_BOOTSTRAP".into(), "1".into());
            vars.insert("VISE_DISABLE_BOOTSTRAP".into(), "1".into());
        } else if mod_inv.has_reshade
            && mod_inv.vise_active()
            && !vars.contains_key("VISE_MENU_OVERLAY")
        {
            vars.insert("VISE_MENU_OVERLAY".into(), "dx12".into());
        }

        warnings.extend(mig.warnings);
        crate::nvidia::check_v07(root, &cfg, &hw)?;

        let argv = args_v07(root, &title, &cfg)?;
        let screen = hw.selected_resolution(&cfg.display.monitor);
        let slot =
            frontier::LaunchSlot::of(root, &cfg, local_app_data.as_deref(), reconciled.carry);
        return Ok(LaunchPlan {
            title_id,
            base,
            r,
            use_v07: true,
            argv,
            vars,
            env: cfg.overrides.clone(),
            game: cfg.graphics.game.clone(),
            screen,
            warnings,
            memory: None,
            clean_launch,
            mods_active,
            auto_backup_saves,
            slot,
            _lock,
            #[cfg(windows)]
            _mutex,
        });
    }

    // Legacy v0.6.x compatibility path
    let opt = options(root).context("Cannot read options.ini")?;
    let console = if opt.get("_console").is_some_and(|v| v == "s")
        || opt.get("console").is_some_and(|s| s == "series-s")
    {
        "series-s"
    } else {
        &r.console
    };
    let argv = if r.legacy {
        args(
            &title,
            console,
            &frontier::validated(&legacy::load_for(&r.version)?, &opt)?,
        )?
    } else {
        args(&title, console, &opt)?
    };
    let env = frontier::env_file(root).context("Cannot read env.ini")?;
    let settings = inside(root, Path::new(&discover::settings_rel(&title_id)))?;
    let game = if settings.try_exists()? {
        Ini::decode(&read(&settings, 4 << 20)?)
            .context("Cannot read settings.ini")?
            .all_values()
    } else {
        Map::new()
    };
    let hw = if r.legacy {
        hardware()?
    } else {
        Default::default()
    };
    let monitor_sel = opt.get("monitor").map(String::as_str).unwrap_or("primary");
    let (mut vars, mut warnings, memory) = if r.legacy {
        let l = legacy::load_for(&r.version)?;
        let (preview, _) = frontier::preview(root, &l, &opt, &game, &env, &hw)?;
        ensure!(
            preview.blockers.is_empty(),
            "conflicts {:?}",
            preview.blockers
        );
        let host = frontier::Host::probe(root, console == "series-s", hw.clone());
        let (vars, warnings) = frontier::scoped_env(root, &l, &opt, &game, &env, &host)?;
        crate::nvidia::check(root, &game, &vars, &hw)?;
        let low_ram = frontier::validated(&l, &opt)?
            .get("low_memory")
            .is_some_and(|v| v == "on");
        let memory = Some(frontier::memory_summary(low_ram, &vars));
        (vars, warnings, memory)
    } else {
        let (vars, warnings) = signed_env(root, &r, &opt, &game, &env)?;
        (vars, warnings, None)
    };
    if profile.is_some() {
        warnings
            .push("Profiles require v0.7 or newer. Using the installed v0.6 INI settings.".into());
    }
    if r.legacy {
        if !env.contains_key("LARP_MONITOR")
            && let Some(m) = opt.get("monitor").map(|m| m.trim()).filter(|m| {
                !m.is_empty()
                    && !m.eq_ignore_ascii_case("primary")
                    && !m.eq_ignore_ascii_case("default")
            })
        {
            vars.insert("LARP_MONITOR".into(), m.to_string());
        }
        if !env.contains_key("LARP_FRAME_RATE") {
            if opt.get("launcher_pacing").is_some_and(|v| v == "auto") {
                let hz = hw
                    .selected_refresh(monitor_sel)
                    .context("Refresh unavailable. Pick a fixed cap.")?;
                let cap = vrr_rate(hz, &game).context("Invalid display rate")?;
                vars.insert("LARP_FRAME_RATE".into(), cap.to_string());
                // Never export competing LARP_FRAME_PACING + LARP_FRAME_RATE together
                vars.remove("LARP_FRAME_PACING");
                vars.remove("LARP_FRAME_PACING_FPS");
            } else if opt.contains_key("launcher_pacing")
                && let Some(rate) = game.get("frame_rate").filter(|s| {
                    frontier::custom_rate(s)
                        && !matches!(s.as_str(), "30" | "40" | "60" | "120" | "240")
                })
            {
                vars.insert("LARP_FRAME_RATE".into(), rate.clone());
                vars.remove("LARP_FRAME_PACING");
                vars.remove("LARP_FRAME_PACING_FPS");
            }
        }
    }
    let screen = hw.selected_resolution(monitor_sel);
    let mod_inv = mods::inventory::scan(root, &LmbConfig::default(), None);
    let mods_active = mod_inv.mods_active(false);
    Ok(LaunchPlan {
        title_id,
        base,
        r,
        use_v07: false,
        argv,
        vars,
        env,
        game,
        screen,
        warnings,
        memory,
        clean_launch: false,
        mods_active,
        auto_backup_saves: false,
        slot: None,
        _lock,
        #[cfg(windows)]
        _mutex,
    })
}

pub fn launcher_log(root: &Path, message: &str) {
    use std::io::Write;
    let write = || -> Result<()> {
        let p = inside(root, Path::new("logs/launcher.log"))?;
        fs::create_dir_all(p.parent().unwrap())?;
        if p.metadata().is_ok_and(|md| md.len() > 256 * 1024) {
            let prev = inside(root, Path::new("logs/launcher.log.prev"))?;
            fs::rename(&p, prev)?;
        }
        writeln!(
            fs::OpenOptions::new().create(true).append(true).open(p)?,
            "{} {}",
            time::OffsetDateTime::now_utc().unix_timestamp(),
            message.chars().take(1536).collect::<String>()
        )?;
        Ok(())
    };
    let _ = write();
}

#[cfg(any(windows, test))]
fn isolated_hardware(
    root: &Path,
    cmd: &mut std::process::Command,
    limit: std::time::Duration,
) -> Result<discover::Hardware> {
    let mut probe = || -> Result<_> {
        let mut child = cmd.stdout(std::process::Stdio::piped()).spawn()?;
        let status = crate::nv_heap::bounded(&mut child, limit)?;
        ensure!(status.success(), "Hardware probe exited with {status}");
        Ok(serde_json::from_reader(
            child.stdout.take().context("Hardware probe output")?,
        )?)
    };
    probe()
        .context("Hardware probe failed")
        .inspect_err(|e| launcher_log(root, &format!("{e:#}")))
}
fn play_hardware(
    facts: Option<&str>,
    cold: impl FnOnce() -> Result<discover::Hardware>,
) -> Result<discover::Hardware> {
    match facts {
        Some(json) => Ok(serde_json::from_str(json)?),
        None => cold(),
    }
}
#[test]
fn hardware_pass_through() -> Result<()> {
    let hw = discover::Hardware {
        refresh: Some(144),
        ram_mib: 32563,
        gpu: Some("Test GPU".into()),
        ..Default::default()
    };
    let data = serde_json::to_string(&hw)?;
    let got = play_hardware(Some(&data), || panic!("unexpected probe"))?;
    assert_eq!(serde_json::to_string(&got)?, data);
    assert_eq!(
        frontier::Host::probe(tempfile::tempdir()?.path(), false, got).ram,
        32563
    );
    assert!(play_hardware(Some("invalid"), || panic!()).is_err());
    Ok(())
}
#[test]
fn hardware_timeout() -> Result<()> {
    if std::env::var_os("LARP_PROBE_SLEEP").is_some() {
        std::thread::sleep(std::time::Duration::from_secs(5));
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.args(["--exact", "launch::hardware_timeout"])
        .env("LARP_PROBE_SLEEP", "1");
    let now = std::time::Instant::now();
    let err = play_hardware(None, || {
        isolated_hardware(dir.path(), &mut cmd, std::time::Duration::from_millis(100))
    })
    .unwrap_err();
    assert_eq!(
        err.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::TimedOut
    );
    assert!(now.elapsed().as_secs() < 3);
    assert!(
        fs::read_to_string(dir.path().join("logs/launcher.log"))?.contains("Hardware probe failed")
    );
    Ok(())
}
fn seed_settings(
    root: &Path,
    title_id: &str,
    tag: &str,
    game: &Map<String>,
    vars: &Map<String>,
    screen: Option<&str>,
) -> Result<()> {
    let legacy = legacy::load_for(tag)?;
    let options = frontier::validated(&legacy, &options(root)?)?;
    let rate = match options["frame_rate"].as_str() {
        "menu" => legacy.preset.set["frame_rate"]
            .as_str()
            .context("missing frame rate")?,
        rate => rate,
    };
    let seeds = frontier::game_seeds(&options["resolution"], screen, game, vars);
    if seeds.is_empty()
        && game
            .get("frame_rate")
            .is_some_and(|v| !v.eq_ignore_ascii_case("default"))
    {
        return Ok(());
    }
    let path = discover::settings_rel(title_id);
    let settings = inside(root, Path::new(&path))?;
    let parent = settings.parent().context("Missing settings directory")?;
    fs::create_dir_all(parent)?;
    let _settings_lock = lock(parent, "settings.ini.lock").context("Game settings are in use")?;
    let edit = store::preview(root, &path, |ini| {
        ensure!(ini.all_values() == *game, "Settings changed before launch");
        for (key, value) in &seeds {
            ini.set_game(key, value)?;
        }
        if let Some(current) = game.get("frame_rate")
            && (!current.eq_ignore_ascii_case("default")
                || options["frame_rate"] != "menu"
                || game.iter().any(|(key, value)| {
                    !matches!(key.as_str(), "borderless" | "language" | "vehicle_camera")
                        && !value.is_empty()
                        && !value.eq_ignore_ascii_case("default")
                })
                || ini.text().lines().any(|line| {
                    line.trim_start()
                        .strip_prefix(';')
                        .is_some_and(|s| s.trim_start().starts_with("frontier-profile:"))
                })
                || root
                    .join(discover::profile_applied_rel(title_id))
                    .try_exists()?
                || [
                    "resolution",
                    "stream_budget",
                    "kept_textures",
                    "ui_half",
                    "rt_experimental",
                    "rr_rt_blend",
                    "stream_pool_12g",
                ]
                .iter()
                .any(|key| options[*key] != legacy.plan.options[*key][0]))
        {
            return Ok(());
        }
        ini.set_game("frame_rate", rate)
    })?;
    if let Some(edit) = edit {
        store::save_locked(root, &[edit])?;
    }
    Ok(())
}

#[test]
fn v06_plain_launch_rate_preserves_customizations() -> Result<()> {
    for (before, option, expected) in [
        ("", "menu", "unlimited"),
        ("frame_rate = default\nborderless = on", "menu", "unlimited"),
        (
            "frame_rate = default\nupscaler_mode = native",
            "menu",
            "default",
        ),
        ("frame_rate = 60 # keep", "menu", "60"),
        ("", "120", "120"),
        ("", "unlimited", "unlimited"),
    ] {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let path = root.join("data/1234ABCD/settings.ini");
        fs::write(root.join("options.ini"), format!("frame_rate = {option}"))?;
        if !before.is_empty() {
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(&path, before)?;
        }
        seed_settings(
            root,
            "1234ABCD",
            legacy::V06,
            &Ini::decode(before.as_bytes())?.all_values(),
            &Map::new(),
            None,
        )?;
        assert_eq!(
            Ini::decode(&fs::read(&path)?)?.all_values()["frame_rate"],
            expected
        );
    }
    Ok(())
}

fn claim_cache_slot(
    root: &Path,
    slot: Option<frontier::LaunchSlot>,
) -> Result<Option<frontier::LaunchClaim>> {
    let Some(slot) = slot else {
        return Ok(None);
    };
    let claim = slot
        .claim()
        .context("The shader cache is busy in another launcher. Close it and press Play again")?;
    if let Err(e) = &claim.carried {
        launcher_log(root, &format!("Pipeline catalog not carried: {e:#}"));
    }
    Ok(Some(claim))
}

#[cfg(not(windows))]
#[test]
fn a_failed_preflight_leaves_the_catalog_carry_for_the_retry() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("bin"))?;
    fs::write(root.join("bin/larp.exe"), b"engine")?;
    fs::write(root.join("title.exe"), b"title")?;
    let ship = |epoch: &str, hash: &str| {
        fs::write(
            root.join("bin/version.json"),
            format!(r#"{{"version":"v0.7.0","cache_epoch":"{epoch}","shader_hash":"{hash}"}}"#),
        )
    };
    let radeon = discover::Hardware {
        vendor: Some(0x1002),
        ..Default::default()
    };
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let cache = |root: &Path| -> Result<PathBuf> {
        Ok(frontier::resolved_cache_dir(
            root,
            &store::load_lmb(root)?,
            local.as_deref(),
        ))
    };

    ship("v070-a", "aa")?;
    drop(prepare(root, None, true, || Ok(radeon.clone()))?);
    let old = cache(root)?;
    fs::create_dir_all(old.join("pipelines"))?;
    for (name, list) in [
        ("created-pipelines.bin", &b"pipeline list"[..]),
        ("created-shaders.bin", b"shader list"),
    ] {
        fs::write(old.join("pipelines").join(name), list)?;
    }

    ship("v070-b", "bb")?;
    let geforce = discover::Hardware {
        vendor: Some(0x10de),
        gpu: Some("NVIDIA GeForce RTX 4070".into()),
        ..Default::default()
    };
    let refused = prepare(root, None, true, || Ok(geforce)).err();
    assert!(
        format!(
            "{:#}",
            refused.context("preflight passed without the DLSS library")?
        )
        .contains("nvngx_dlss.dll")
    );
    let fresh = cache(root)?;
    assert_ne!(
        fresh, old,
        "the failed preflight did not record the new slot"
    );
    assert!(!fresh.join("pipelines").exists());

    let mut plan = prepare(root, None, true, || Ok(radeon))?;
    let frontier::LaunchClaim { carried, .. } =
        plan.slot.take().context("managed slot")?.claim()?;
    carried?;
    assert_eq!(
        fs::read(fresh.join("pipelines/created-pipelines.bin"))?,
        b"pipeline list"
    );
    assert_eq!(
        fs::read(fresh.join("pipelines/created-shaders.bin"))?,
        b"shader list"
    );
    drop(plan);

    let mut plan = prepare(root, None, true, || {
        Ok(discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        })
    })?;
    let frontier::LaunchClaim { carried, .. } =
        plan.slot.take().context("managed slot")?.claim()?;
    carried?;
    assert_eq!(fs::read_dir(fresh.join("pipelines"))?.count(), 2);
    Ok(())
}

pub fn play(root: &Path, facts: Option<&str>) -> Result<i32> {
    play_with_options(root, facts, None, false)
}

pub fn play_with_options(
    root: &Path,
    facts: Option<&str>,
    profile: Option<&str>,
    force_v3: bool,
) -> Result<i32> {
    let plan = prepare(root, profile, force_v3, || {
        play_hardware(facts, || {
            #[cfg(windows)]
            return isolated_hardware(
                root,
                std::process::Command::new(std::env::current_exe()?).arg("--hardware-json"),
                std::time::Duration::from_secs(5),
            );
            #[cfg(not(windows))]
            Ok(discover::hardware())
        })
    })?;
    let LaunchPlan {
        title_id,
        base,
        r,
        use_v07,
        argv,
        vars,
        env,
        game,
        screen,
        warnings,
        memory,
        clean_launch,
        mods_active,
        auto_backup_saves,
        slot,
        _lock,
        #[cfg(windows)]
        _mutex,
    } = plan;
    let root = base.as_path();
    let _slot = claim_cache_slot(root, slot)?;
    if !use_v07 && r.legacy {
        seed_settings(root, &title_id, &r.version, &game, &vars, screen.as_deref())?;
    }

    // Trigger non-blocking pre-mod save backup once before the first modded launch when saves exist
    let backup_job = if auto_backup_saves {
        let root_bg = base.clone();
        let tid_bg = title_id.clone();
        std::thread::Builder::new()
            .spawn(move || {
                if let Err(e) = saves::backup_saves_with_prefix(&root_bg, &tid_bg, "pre-mods-") {
                    launcher_log(&root_bg, &format!("Pre-mod save backup skipped: {e:#}"));
                }
            })
            .ok()
    } else {
        None
    };

    // Crash-safe Clean Launch proxy stash with unconditional Drop restoration
    struct CleanStashGuard {
        root: PathBuf,
        active: bool,
    }
    impl Drop for CleanStashGuard {
        fn drop(&mut self) {
            if self.active
                && let Err(e) = mods::inventory::restore_stashed_proxies(&self.root)
            {
                launcher_log(
                    &self.root,
                    &format!("Failed to restore clean-session proxies: {e:#}"),
                );
            }
        }
    }
    let _stash_guard = if clean_launch {
        let moved = mods::inventory::stash_proxies_for_clean_launch(root)?;
        CleanStashGuard {
            root: base.clone(),
            active: !moved.is_empty(),
        }
    } else {
        CleanStashGuard {
            root: base.clone(),
            active: false,
        }
    };

    let files = logs(root)?;
    // Remove stale progress JSON before launch so Launching UI starts clean
    let progress_file = root.join("logs/prewarm-progress.json");
    if progress_file.is_file() {
        let _ = fs::remove_file(&progress_file);
    }
    let rate = env
        .get("LARP_FRAME_RATE")
        .or_else(|| game.get("frame_rate"));
    let custom = rate.filter(|v| {
        frontier::custom_rate(v)
            && r.catalog
                .get("frame_rate")
                .is_ok_and(|s| !s.domain.accepts(&Value::String((*v).clone())))
    });
    let mut session = serde_json::json!({
        "warnings": warnings,
        "custom_frame_rate": custom,
        "cpu_variant": r.cpu_variant,
        "launch_id": nonce(),
        "image": r.exe.file_name().unwrap().to_string_lossy(),
        "build": r.version,
        "sha256": r.hash,
        "custom_binary_bypass": r.custom_binary_bypass,
        "start": time::OffsetDateTime::now_utc().unix_timestamp(),
        "pending": true,
        "mods_active": mods_active,
        "clean_launch": clean_launch
    });
    atomic(&root.join("logs/session.json"), &canonical(&session)?)?;
    if let Some(memory) = &memory {
        launcher_log(root, memory);
    }
    let mut child = match spawn(root, &r.exe, &argv, &vars, &env, files) {
        Ok(child) => child,
        Err(e) => {
            session["pending"] = false.into();
            session["spawn_failed"] = true.into();
            let _ = atomic(&root.join("logs/session.json"), &canonical(&session)?);
            if let Some(job) = backup_job {
                let _ = job.join();
            }
            return Err(e);
        }
    };
    drop(vars);
    drop(r);
    drop(argv);
    drop(env);
    drop(game);
    let code = child.wait()?;
    drop(_stash_guard);
    if let Some(job) = backup_job {
        let _ = job.join();
    }
    session["pending"] = false.into();
    session["exit_code"] = code.into();
    if let Err(e) = atomic(&root.join("logs/session.json"), &canonical(&session)?) {
        eprintln!("session receipt: {e}")
    }
    Ok(code)
}
#[cfg(not(windows))]
struct Child(std::process::Child);
#[cfg(not(windows))]
impl Child {
    fn wait(&mut self) -> Result<i32> {
        use std::os::unix::process::ExitStatusExt;
        let status = self.0.wait()?;
        Ok(status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(0)))
    }
}
#[cfg(not(windows))]
fn spawn(
    root: &Path,
    exe: &Path,
    args: &[String],
    env: &Map<String>,
    overrides: &Map<String>,
    files: (fs::File, fs::File),
) -> Result<Child> {
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(exe);
    for (k, _) in std::env::vars_os() {
        let upper = k.to_string_lossy().to_ascii_uppercase();
        if upper.starts_with("LARP_")
            || upper == "VISE_XINPUT_NO_BOOTSTRAP"
            || upper == "VISE_DISABLE_BOOTSTRAP"
        {
            cmd.env_remove(k);
        }
    }
    for (k, v) in overrides {
        if v.is_empty() {
            let upper = k.trim().to_ascii_uppercase();
            cmd.env_remove(k);
            cmd.env_remove(upper);
        }
    }
    Ok(Child(
        cmd.args(args)
            .current_dir(root)
            .envs(env)
            .stdin(Stdio::null())
            .stdout(files.0)
            .stderr(files.1)
            .spawn()?,
    ))
}
#[cfg(windows)]
use win::spawn;
#[cfg(windows)]
mod win {
    use super::*;
    use std::os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    };
    use windows::{
        Win32::{Foundation::*, System::Threading::*},
        core::{HSTRING, PWSTR, w},
    };
    pub fn mutex() -> Result<OwnedHandle> {
        unsafe {
            let m = CreateMutexW(None, false, w!("Local\\larp-start"))?;
            let last = GetLastError();
            let guard = OwnedHandle::from_raw_handle(m.0);
            ensure!(last != ERROR_ALREADY_EXISTS, "another launch in progress");
            Ok(guard)
        }
    }
    struct List(LPPROC_THREAD_ATTRIBUTE_LIST);
    impl Drop for List {
        fn drop(&mut self) {
            unsafe { DeleteProcThreadAttributeList(self.0) }
        }
    }
    pub struct Child {
        process: OwnedHandle,
        _job: OwnedHandle,
    }
    impl Child {
        pub fn wait(&mut self) -> Result<i32> {
            unsafe {
                let process = HANDLE(self.process.as_raw_handle());
                // Discard cold setup pages once before the kernel wait.
                use windows::Win32::System::Memory::*;
                let me = GetCurrentProcess();
                let (mut min, mut max, mut flags) = (0, 0, 0);
                let bounded = GetProcessWorkingSetSizeEx(me, &mut min, &mut max, &mut flags)
                    .as_bool()
                    && SetProcessWorkingSetSizeEx(
                        me,
                        64 << 10,
                        2 << 20,
                        QUOTA_LIMITS_HARDWS_MAX_ENABLE,
                    )
                    .is_ok();
                let _ = SetProcessWorkingSetSize(me, usize::MAX, usize::MAX);
                let wait = WaitForSingleObject(process, INFINITE);
                if bounded {
                    let restore = if flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE.0 != 0 {
                        QUOTA_LIMITS_HARDWS_MAX_ENABLE
                    } else {
                        QUOTA_LIMITS_HARDWS_MAX_DISABLE
                    };
                    let _ = SetProcessWorkingSetSizeEx(me, min, max, restore);
                }
                ensure!(wait == WAIT_OBJECT_0, "wait for game");
                let mut code = 0;
                GetExitCodeProcess(process, &mut code)?;
                Ok(code as i32)
            }
        }
    }
    pub fn spawn(
        root: &Path,
        exe: &Path,
        args: &[String],
        vars: &Map<String>,
        overrides: &Map<String>,
        files: (fs::File, fs::File),
    ) -> Result<Child> {
        let mut env = std::collections::BTreeMap::new();
        for (k, v) in std::env::vars_os() {
            let k = k.to_string_lossy().to_ascii_uppercase();
            if !k.starts_with("LARP_")
                && k != "VISE_XINPUT_NO_BOOTSTRAP"
                && k != "VISE_DISABLE_BOOTSTRAP"
            {
                env.insert(k, v);
            }
        }
        for (k, v) in overrides {
            if v.is_empty() {
                env.remove(&k.trim().to_ascii_uppercase());
            }
        }
        for (k, v) in vars {
            env.insert(k.clone(), v.into());
        }
        let mut block = vec![];
        for (k, v) in env {
            block.extend(k.encode_utf16());
            block.push(61);
            block.extend(v.encode_wide());
            block.push(0)
        }
        block.push(0);
        let mut line = vec![];
        for arg in
            std::iter::once(exe.to_str().context("exe")?).chain(args.iter().map(String::as_str))
        {
            ensure!(!arg.contains(['"', '\0']) && !arg.ends_with('\\'));
            if !line.is_empty() {
                line.push(32)
            }
            line.push(34);
            line.extend(arg.encode_utf16());
            line.push(34)
        }
        line.push(0);
        let input = fs::File::open("NUL")?;
        let handles = [&input, &files.0, &files.1].map(|f| HANDLE(f.as_raw_handle()));
        unsafe {
            for h in handles {
                SetHandleInformation(h, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT)?
            }
            let mut bytes = 0;
            let _ = InitializeProcThreadAttributeList(None, 1, None, &mut bytes);
            ensure!(bytes > 0);
            let mut storage = vec![0usize; bytes.div_ceil(size_of::<usize>())];
            let ptr = LPPROC_THREAD_ATTRIBUTE_LIST(storage.as_mut_ptr().cast());
            InitializeProcThreadAttributeList(Some(ptr), 1, None, &mut bytes)?;
            let list = List(ptr);
            UpdateProcThreadAttribute(
                list.0,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                Some(handles.as_ptr().cast()),
                size_of_val(&handles),
                None,
                None,
            )?;
            let mut info = STARTUPINFOEXW::default();
            info.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
            info.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            info.StartupInfo.hStdInput = handles[0];
            info.StartupInfo.hStdOutput = handles[1];
            info.StartupInfo.hStdError = handles[2];
            info.lpAttributeList = list.0;
            let mut pi = PROCESS_INFORMATION::default();
            use windows::Win32::System::JobObjects::*;
            let job = OwnedHandle::from_raw_handle(CreateJobObjectW(None, None)?.0);
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                HANDLE(job.as_raw_handle()),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of_val(&limits) as u32,
            )?;
            CreateProcessW(
                &HSTRING::from(exe),
                Some(PWSTR(line.as_mut_ptr())),
                None,
                None,
                true,
                CREATE_SUSPENDED
                    | CREATE_NO_WINDOW
                    | CREATE_UNICODE_ENVIRONMENT
                    | EXTENDED_STARTUPINFO_PRESENT,
                Some(block.as_ptr().cast()),
                &HSTRING::from(root),
                &info.StartupInfo,
                &mut pi,
            )?;
            let _thread = OwnedHandle::from_raw_handle(pi.hThread.0);
            let process = OwnedHandle::from_raw_handle(pi.hProcess.0);
            if let Err(e) = AssignProcessToJobObject(HANDLE(job.as_raw_handle()), pi.hProcess) {
                let _ = TerminateProcess(pi.hProcess, 1);
                return Err(e.into());
            }
            ensure!(ResumeThread(pi.hThread) != u32::MAX);
            Ok(Child { process, _job: job })
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_mapping() {
        let l = legacy::load().unwrap();
        for s in l.catalog.settings {
            if let larp_settings::Domain::Enum { values } = s.domain {
                for v in values {
                    let w = wire(&s.key, &v);
                    match (s.key.as_str(), v.as_str()) {
                        ("streamline", "on") => assert_eq!(w, "streamline"),
                        ("streamline", "off") => assert!(w.is_empty()),
                        (_, "on" | "off") if s.codec == "one_zero" => {
                            assert!(w == "1" || w == "0")
                        }
                        _ => assert_eq!(w, v),
                    }
                }
            }
        }
    }
    #[test]
    fn argv_and_v07_args() {
        let root = std::env::current_dir().unwrap();
        let a = args(
            &root.join("My Title.exe"),
            "series-s",
            &Map::from([("stream_budget".into(), "123".into())]),
        )
        .unwrap();
        assert_eq!(
            &a[2..],
            [
                "--execute",
                "--console",
                "series-s",
                "--stream-budget",
                "123",
                "--"
            ]
        );
        let mut cfg = LmbConfig::default();
        cfg.meta.console = "series-x".into();
        cfg.graphics.card_budget = 512;
        let v07 = args_v07(&root, &root.join("Title.exe"), &cfg).unwrap();
        assert_eq!(v07[0], "run");
        assert_eq!(v07[2], "--execute");
        assert_eq!(v07[5], "--config");
        assert!(v07[6].ends_with("lmb.toml"));
        assert_eq!(v07[7], "--progress-file");
        assert!(v07[8].ends_with("prewarm-progress.json"));
        assert_eq!(&v07[9..], ["--card-budget", "512", "--"]);
    }
    #[test]
    fn parked_child() {
        if std::env::var_os("LARP_TEST_CHILD").is_some() {
            assert_eq!(std::env::var("LARP_FRAME_RATE").unwrap(), "60");
            println!("child log");
            std::thread::sleep(std::time::Duration::from_millis(150));
            std::process::exit(37);
        }
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let mut child = spawn(
            root,
            &std::env::current_exe().unwrap(),
            &[
                "--exact".into(),
                "launch::tests::parked_child".into(),
                "--nocapture".into(),
            ],
            &Map::from([
                ("LARP_TEST_CHILD".into(), "yes".into()),
                ("LARP_FRAME_RATE".into(), "60".into()),
            ]),
            &Map::new(),
            logs(root).unwrap(),
        )
        .unwrap();
        assert_eq!(child.wait().unwrap(), 37);
        assert!(
            fs::read_to_string(root.join("logs/play.log"))
                .unwrap()
                .contains("child log")
        )
    }
}

pub fn log_failure(root: &Path, message: &str) -> Result<()> {
    let p = inside(root, Path::new("logs/play.log.err"))?;
    fs::create_dir_all(p.parent().unwrap())?;
    writeln!(
        fs::OpenOptions::new().create(true).append(true).open(p)?,
        "{message}"
    )?;
    Ok(())
}
#[test]
fn append_failure() {
    let dir = tempfile::tempdir().unwrap();
    for m in ["one", "two"] {
        log_failure(dir.path(), m).unwrap()
    }
    assert_eq!(
        fs::read_to_string(dir.path().join("logs/play.log.err")).unwrap(),
        "one\ntwo\n"
    )
}

#[cfg(windows)]
#[test]
fn deny_write() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("image.exe");
    fs::write(&path, b"image").unwrap();
    let handle = pinned(&path, &digest(b"image")).unwrap();
    assert!(fs::write(&path, b"replacement").is_err());
    drop(handle);
    fs::write(path, b"replacement").unwrap()
}

#[test]
fn v06_rr_launch_seed_and_override_precedence() -> Result<()> {
    for (mode, expected) in [
        ("default", Some("default")),
        ("", None),
        ("quality", Some("quality")),
        ("performance", Some("performance")),
    ] {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let path = root.join("data/1234ABCD/settings.ini");
        fs::create_dir_all(path.parent().unwrap())?;
        let mut game = Map::from([
            ("upscaler".into(), "dlss-rr".into()),
            ("frame_rate".into(), "60".into()),
        ]);
        if !mode.is_empty() {
            game.insert("rr_mode".into(), mode.to_string());
        }
        fs::write(
            &path,
            game.iter()
                .map(|(k, v)| format!("{k}={v}\n"))
                .collect::<String>(),
        )?;
        seed_settings(root, "1234ABCD", legacy::V06, &game, &Map::new(), None)?;
        let saved = Ini::decode(&fs::read(path)?)?.all_values();
        assert_eq!(saved.get("rr_mode").map(String::as_str), expected);
        assert_eq!(saved["frame_rate"], "60");
        let l = legacy::load()?;
        let key = "LARP_DLSS_RR_SCALE";
        for requested in [None, Some(""), Some("native")] {
            let overrides = requested
                .into_iter()
                .map(|v| (key.into(), v.into()))
                .collect::<Map<String>>();
            let (out, _) = frontier::scoped_env(
                root,
                &l,
                &l.plan.shipped,
                &game,
                &overrides,
                &Default::default(),
            )?;
            let want = match requested {
                Some("") => None,
                Some(v) => Some(v),
                None => None,
            };
            assert_eq!(out.get(key).map(String::as_str), want);
        }
    }
    Ok(())
}

#[test]
fn f10_seeds_under_settings_lock_and_preserves_explicit_modes() -> Result<()> {
    let tag = "v0.6.0";
    let d = tempfile::tempdir()?;
    let root = d.path();
    let dir = root.join("data/1234ABCD");
    fs::create_dir_all(&dir)?;
    let path = dir.join("settings.ini");
    fs::write(root.join("options.ini"), "resolution=monitor")?;
    fs::write(
        &path,
        "[picture]\nresolution=default\nupscaler=fsr\nrr_mode=default\nframe_rate=60\n",
    )?;
    let read_game = || -> Result<Map<String>> { Ok(Ini::decode(&fs::read(&path)?)?.all_values()) };
    let game = read_game()?;
    let vars = Map::from([("LARP_UPSCALER".into(), "dlss-rr".into())]);
    let held = lock(&dir, "settings.ini.lock")?;
    assert!(seed_settings(root, "1234ABCD", tag, &game, &vars, Some("1920x1080")).is_err());
    assert_eq!(read_game()?, game);
    #[cfg(unix)]
    held.unlock()?;
    drop(held);
    seed_settings(root, "1234ABCD", tag, &game, &vars, Some("1920x1080"))?;
    let saved = read_game()?;
    assert_eq!(saved["resolution"], "1920x1080");
    assert_eq!(saved["rr_mode"], "default");
    assert_eq!(saved["frame_rate"], "60");
    seed_settings(root, "1234ABCD", tag, &saved, &vars, Some("2560x1440"))?;
    assert_eq!(read_game()?, saved);
    Ok(())
}

#[test]
fn stale_marker_does_not_block_play_save_or_update() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("bin"))?;
    fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
    fs::write(root.join("bin/larp.exe"), b"engine")?;
    fs::write(root.join("title.exe"), b"title")?;

    let marker = lock_path(&root.join("lmb.toml"));
    let non_game_owner = format!("pid = {}\nstarted_unix = 0\n", std::process::id());
    for stale in [
        b"pid = 4294967295\nstarted_unix = 1\n".as_slice(),
        non_game_owner.as_bytes(),
        b"\xffcorrupt",
        b"",
    ] {
        fs::write(&marker, stale)?;
        ensure_idle(root)?;
        assert!(!marker.exists());

        fs::write(&marker, stale)?;
        let hw = discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        };
        let plan = prepare(root, None, true, || Ok(hw))?;
        assert!(!marker.exists());
        drop(plan);

        fs::write(&marker, stale)?;
        let mut cfg = store::load_lmb(root)?;
        cfg.ui.reduce_motion = !cfg.ui.reduce_motion;
        let edit = store::preview_lmb(root, &cfg)?.context("settings edit")?;
        assert!(store::save(root, &[edit])?.is_some());
        assert!(!marker.exists());
        assert_eq!(
            store::load_lmb(root)?.ui.reduce_motion,
            cfg.ui.reduce_motion
        );

        fs::write(&marker, stale)?;
        updater::ensure_idle_for_update(root)?;
        assert!(!marker.exists());
    }
    Ok(())
}

#[test]
fn lock_start_time_accepts_startup_delay_and_rejects_pid_reuse() {
    assert!(marker_start_matches(1_700_000_000, 0));
    assert!(marker_start_matches(1_700_000_000, 1_700_000_300));
    assert!(marker_start_matches(1_700_000_001, 1_700_000_000));
    assert!(!marker_start_matches(1_700_000_002, 1_700_000_000));
}

#[test]
fn clean_launch_and_reshade_vise_env_plumbing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir_all(root.join("bin"))?;
    fs::create_dir_all(root.join("data/1234ABCD/saves/0009000000000001"))?;
    fs::write(
        root.join("data/1234ABCD/saves/0009000000000001/slot0.sav"),
        b"save-bytes",
    )?;
    fs::write(root.join("bin/version.json"), r#"{"version":"v0.7.0"}"#)?;
    fs::write(root.join("bin/larp.exe"), b"engine")?;
    fs::write(root.join("title.exe"), b"title")?;

    // Install VISE + ReShade dxgi.dll
    let zip = mods::vise::build_synthetic_vise_zip("0.8.0", false);
    let mut cfg = LmbConfig::default();
    cfg.meta.setup_done = true;
    mods::vise::install_vise_from_zip_bytes(root, &zip, None, &cfg)?;
    fs::write(root.join("bin/dxgi.dll"), mods::pe::synthetic_reshade_dll())?;
    store::save_lmb(root, &cfg, "init")?;

    // Modded launch: VISE_MENU_OVERLAY=dx12 set, mods_active=true, auto_backup_saves=true
    let plan = prepare(root, None, true, || {
        Ok(discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        })
    })?;
    assert!(!plan.clean_launch);
    assert!(plan.mods_active);
    assert!(plan.auto_backup_saves);
    assert_eq!(
        plan.vars.get("VISE_MENU_OVERLAY").map(String::as_str),
        Some("dx12")
    );
    assert!(!plan.vars.contains_key("LARP_NO_MODS"));
    assert!(!plan.vars.contains_key("VISE_XINPUT_NO_BOOTSTRAP"));
    drop(plan);

    // Clean Launch enabled: injects LARP_NO_MODS + VISE_* bypasses, mods_active=false
    cfg.mods.clean_launch = true;
    store::save_lmb(root, &cfg, "clean")?;
    let clean_plan = prepare(root, None, true, || {
        Ok(discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        })
    })?;
    assert!(clean_plan.clean_launch);
    assert!(!clean_plan.mods_active);
    assert!(!clean_plan.auto_backup_saves);
    assert_eq!(
        clean_plan.vars.get("LARP_NO_MODS").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        clean_plan
            .vars
            .get("VISE_XINPUT_NO_BOOTSTRAP")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        clean_plan
            .vars
            .get("VISE_DISABLE_BOOTSTRAP")
            .map(String::as_str),
        Some("1")
    );
    assert!(!clean_plan.vars.contains_key("VISE_MENU_OVERLAY"));
    Ok(())
}
