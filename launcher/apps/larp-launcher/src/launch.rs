use super::*;
use discover::{LaunchTarget, Release};
use larp_settings::{
    Value, legacy,
    lmb_config::{LmbConfig, is_retired_ownership_override},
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
/// Enumerate processes only on the startup worker, refresh workers, or
/// for an explicit operation such as launch. Never cache the settings lock.
pub fn check_game_processes(root: &Path) -> Result<()> {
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
                GameRunning {
                    since: Some(p.start_time())
                }
            )
        }
    }
    Ok(())
}

/// The game holds this installation, so files the launcher shares with it must not change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameRunning {
    pub since: Option<u64>,
}

impl std::fmt::Display for GameRunning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("game already running at this installation")?;
        match self.since {
            Some(since) => write!(f, " since {since}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for GameRunning {}

/// A launch that needs a settings change first, grouped by where that setting lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchBlocked {
    Conflicts(Vec<String>),
    RefreshUnknown,
    DisplayRate,
}

impl std::fmt::Display for LaunchBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflicts(blockers) => write!(f, "conflicts {blockers:?}"),
            Self::RefreshUnknown => f.write_str("Refresh unavailable. Pick a fixed cap."),
            Self::DisplayRate => f.write_str("Invalid display rate"),
        }
    }
}

impl std::error::Error for LaunchBlocked {}

pub fn ensure_idle(root: &Path) -> Result<()> {
    ensure_idle_with(root, || check_game_processes(root))
}

pub fn ensure_settings_idle(root: &Path, process_running: bool) -> Result<()> {
    ensure_idle_with(root, || {
        ensure!(!process_running, GameRunning { since: None });
        Ok(())
    })
}

fn ensure_idle_with(root: &Path, check_processes: impl FnOnce() -> Result<()>) -> Result<()> {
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
            LockProbe::Held(_) => anyhow::bail!(GameRunning { since: None }),
            LockProbe::Stale(_) => Some(bytes),
            LockProbe::Free => None,
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err).context("Read settings lock"),
    };
    check_processes()?;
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
            GameRunning { since: None }
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err).context("Recheck settings lock"),
    }
    Ok(())
}

fn is_larp_image(image: &Path) -> bool {
    image.file_name().is_some_and(|name| {
        if native_setup::is_package_tool(name) {
            return false;
        }
        let name = name.to_string_lossy().to_ascii_lowercase();
        (cfg!(not(windows)) && name == "larp")
            || name == discover::LEGACY_NATIVE_IMAGE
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
        "larp.exe"
            | "larp-znver5.exe"
            | "larp-alderlake.exe"
            | "larp"
            | discover::LEGACY_NATIVE_IMAGE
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

struct NativeLaunch {
    ready: native_setup::NativeReady,
    source: native_setup::SourceFiles,
    packs_sealed: bool,
}

fn is_overridden(cfg: &LmbConfig, key: &str) -> bool {
    cfg.overrides
        .keys()
        .any(|name| name.trim().eq_ignore_ascii_case(key))
}

fn absolute_text(root: &Path, path: impl AsRef<Path>) -> Result<String> {
    let path = root.join(path);
    ensure!(path.is_absolute(), "{} is not a full path", path.display());
    Ok(path
        .to_str()
        .with_context(|| format!("{} is not valid Unicode", path.display()))?
        .to_owned())
}

impl NativeLaunch {
    fn local_pack(&self, cfg: &LmbConfig) -> Option<&native_setup::LocalPack> {
        match &self.ready.shaders {
            native_setup::ReadyShaders::LocalPack(pack)
                if pack.hdr == native_setup::ShaderSettings::of(cfg).hdr =>
            {
                Some(pack)
            }
            _ => None,
        }
    }

    fn apply(
        &self,
        root: &Path,
        cfg: &LmbConfig,
        cache_dir: &Path,
        local_pack: Option<&native_setup::LocalPack>,
        vars: &mut Map<String>,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        let mut default = |key: &str, value: String| {
            if !is_overridden(cfg, key) {
                vars.insert(key.into(), value);
            }
        };
        if self.packs_sealed {
            default("LARP_TTPF_PACKS_SEAL", "preflight".into());
        }
        if native_setup::has_direct_storage(root) {
            default("LARP_PC_DSTORAGE", "1".into());
        } else {
            warnings.push(
                "The texture packs are not used because the DirectStorage files are missing beside the game"
                    .into(),
            );
        }
        let streamline = crate::nvidia::streamline_dir(root, cfg)
            .unwrap_or_else(|| root.join("bin/streamline"));
        for (key, directory) in [
            ("LARP_STREAMLINE_DIR", streamline),
            ("LARP_FSR_PATH", root.join("bin/fsr")),
            ("LARP_XESS_PATH", root.join("bin/xess")),
        ] {
            if directory.is_dir() && std::env::var_os(key).is_none() {
                default(key, absolute_text(root, directory)?);
            }
        }
        if std::env::var_os("LARP_DLSS_PATH").is_none()
            && let Some(directory) = ["bin/dlss", "bin/streamline", "streamline", "dlss"]
                .into_iter()
                .find(|directory| root.join(directory).join("nvngx_dlss.dll").is_file())
        {
            default("LARP_DLSS_PATH", absolute_text(root, directory)?);
        }
        if let Some(pack) = local_pack {
            for (key, value) in &pack.switches {
                default(key, value.clone());
            }
            if let Some(path) = &pack.tune_table {
                default("LARP_SHADER_TUNE_JSON", absolute_text(root, path)?);
            }
        } else if matches!(self.ready.shaders, native_setup::ReadyShaders::LocalPack(_)) {
            warnings.push(
                "The pre-baked shaders were made with a different HDR setting, so shaders compile while you play. Pre-bake them again to use them"
                    .into(),
            );
        }
        if cfg.graphics.prewarm_tier != "full" {
            default("LARP_PREWARM_TIER", cfg.graphics.prewarm_tier.clone());
        }
        vars.entry("LARP_SHADER_PACK_ONLY".into())
            .or_insert_with(|| "0".into());
        let data_dir = vars
            .get("LARP_DATA_DIR")
            .map_or(Path::new("data"), Path::new);
        let data_dir = absolute_text(root, data_dir)?;
        let cache_dir = absolute_text(
            root,
            local_pack.map_or(cache_dir, |pack| pack.cache_dir.as_path()),
        )?;
        for (key, value) in [
            ("LARP_GAME_DIR", absolute_text(root, &self.source.dir)?),
            (
                "LARP_TTPF_PACKS",
                absolute_text(root, native_setup::PACKS_DIR)?,
            ),
            ("LARP_DATA_DIR", data_dir),
            ("LARP_CACHE_DIR", cache_dir),
            (
                "LARP_PROGRESS_FILE",
                absolute_text(root, Path::new("logs").join("prewarm-progress.json"))?,
            ),
            ("LARP_CONFIG", absolute_text(root, "lmb.toml")?),
        ] {
            vars.insert(key.into(), value);
        }
        vars.retain(|key, _| !is_retired_ownership_override(key));
        Ok(())
    }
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
                && !is_retired_ownership_override(e)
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
        LaunchBlocked::Conflicts(preview.blockers)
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
        if is_retired_ownership_override(k) {
            continue;
        }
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

fn preserve_crashed_session(log: &Path) {
    let session_path = log.join("session.json");
    if clean(&session_path).is_err() || !session_path.is_file() {
        return;
    }
    let Ok(raw) = read(&session_path, 65536) else {
        return;
    };
    let Ok(val) = parse::<serde_json::Value>(&raw) else {
        return;
    };
    let crashed = !val["pending"].as_bool().unwrap_or(true)
        && !val["spawn_failed"].as_bool().unwrap_or(false)
        && val["exit_code"].as_i64().is_some_and(|code| code != 0)
        && val["launch_id"]
            .as_str()
            .is_some_and(|id| !id.trim().is_empty());
    if !crashed {
        return;
    }
    let dest = log.join("crashed-session");
    if clean(&dest).is_err() || fs::create_dir_all(&dest).is_err() {
        return;
    }
    for name in ["session.json", "play.log", "play.log.err"] {
        let target = dest.join(name);
        if clean(&target).is_ok() && target.try_exists().unwrap_or(false) {
            let _ = fs::remove_file(&target);
        }
        let src = log.join(name);
        if clean(&src).is_ok() && src.is_file() {
            let _ = fs::copy(&src, &target);
        }
    }
}

pub(crate) fn rotate_logs_for_launch(root: &Path) -> Result<(fs::File, fs::File)> {
    let log = root.join("logs");
    clean(&log)?;
    fs::create_dir_all(&log)?;
    preserve_crashed_session(&log);
    let session = log.join("session.json");
    clean(&session)?;
    if session.try_exists()? {
        let prev_session = log.join("session.json.prev");
        clean(&prev_session)?;
        fs::rename(&session, prev_session)?;
    }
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

fn logs(root: &Path) -> Result<(fs::File, fs::File)> {
    rotate_logs_for_launch(root)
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

impl LaunchPlan {
    pub fn release(&self) -> &Release {
        &self.r
    }

    pub fn runtime_variables(&self) -> &Map<String> {
        &self.vars
    }
}

#[test]
fn legacy_lmb_ownership_keys_load_without_rewrite_or_emission() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let path = root.join("lmb.toml");
    let legacy = r#"
dlc_ultimate_edition = true
[display]
frame_rate = 75
[Addons]
ultimate_edition = true
addon_content_pack = true
extra_ids = ["LEGACYID"]
[graphics.game]
extra_ids = ["OLDID"]
[overrides]
Larp_Owned = "LEGACYID"
LARP_CUSTOM_FLAG = "keep"
"#;
    fs::write(&path, legacy)?;
    let cfg = store::load_lmb(root)?;
    assert_eq!(cfg.display.frame_rate, 75);
    assert_eq!(
        cfg.overrides,
        Map::from([("LARP_CUSTOM_FLAG".into(), "keep".into())])
    );
    assert_eq!(fs::read_to_string(&path)?, legacy);

    store::save_lmb(root, &cfg, "Save settings")?;
    let saved = fs::read_to_string(&path)?.to_ascii_lowercase();
    for key in [
        "[addons]",
        "dlc_",
        "extra_ids",
        "ultimate_edition",
        "addon_content_pack",
        "larp_owned",
    ] {
        assert!(!saved.contains(key), "{key} persisted in lmb.toml");
    }

    let (env, _) = frontier::v07_env(root, &cfg, &frontier::Host::default())?;
    assert!(!env.keys().any(|key| is_retired_ownership_override(key)));
    assert_eq!(env["LARP_CUSTOM_FLAG"], "keep");

    let legacy_env = "larp_owned = LEGACYID\nLARP_CUSTOM_FLAG = keep\n";
    let parsed = migrate::parse_legacy_env_ini(legacy_env);
    assert_eq!(parsed, cfg.overrides);
    let env_input = Map::from([("LARP_OWNED".into(), "LEGACYID".into())]);
    let legacy = legacy::load()?;
    let options = Map::from([("owned_addons".into(), "LEGACYID".into())]);
    let (env, _) = frontier::scoped_env(
        root,
        &legacy,
        &options,
        &Map::new(),
        &env_input,
        &frontier::Host::default(),
    )?;
    assert!(!env.keys().any(|key| is_retired_ownership_override(key)));
    Ok(())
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

#[cfg(all(test, not(windows)))]
fn unsigned_dll() -> Vec<u8> {
    let mut pe = mods::pe::synthetic_pe(0x8664, true, &[0; 160]);
    let nt = 0x80;
    pe[nt + 24..nt + 26].copy_from_slice(&0x020bu16.to_le_bytes());
    pe[nt + 168..nt + 172].copy_from_slice(&((nt + 176) as u32).to_le_bytes());
    pe[nt + 172..nt + 176].copy_from_slice(&8u32.to_le_bytes());
    pe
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

            let pe = unsigned_dll();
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
                assert_eq!(
                    Path::new(&plan.vars["LARP_MFG_UNLOCKER_DLL"]).canonicalize()?,
                    root.join("bin/mfg").join(name).canonicalize()?,
                    "{case}"
                );
                assert!(plan.warnings.is_empty(), "{case}: {:?}", plan.warnings);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, not(windows)))]
#[test]
fn installed_sm86_resolves_the_launch_plan_on_every_rtx_generation() -> Result<()> {
    use larp_settings_core::pipeline::FgBackend;

    let dir = tempfile::tempdir()?;
    let root = &dir.path().canonicalize()?;
    let sl = root.join("bin/streamline");
    fs::create_dir_all(&sl)?;
    fs::write(root.join("bin/version.json"), br#"{"version":"v0.8.0"}"#)?;
    fs::write(root.join("bin/larp.exe"), b"fixture")?;
    fs::write(root.join("title.exe"), b"fixture")?;
    for game_file in discover::GAME_FILES {
        fs::write(root.join(game_file), [])?;
    }
    let pe = unsigned_dll();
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
    fs::create_dir_all(root.join("bin/mfg"))?;
    fs::write(root.join("bin/mfg/MFGUnlocker.dll"), &pe)?;
    crate::sm86_fg::fake_install(root);
    let ini = root.join("bin/sm86/dlssg_sm86.ini");
    let configure = |edits: &[(&str, &str, &str)]| -> Result<()> {
        let mut cfg = LmbConfig::default();
        cfg.edit_document(|doc| {
            doc.set("graphics", "fg_multiplier", "4x");
            doc.set("graphics", "sm86_fg", "on");
            doc.set("display", "vsync", "off");
            for (section, key, value) in edits {
                doc.set(section, key, *value);
            }
        });
        store::save_lmb(root, &cfg, "SM86 frame generation")?;
        Ok(())
    };
    let resolve = |hw: &discover::Hardware| -> Result<(Map<String>, Vec<String>)> {
        let plan = preflight(root, hw)?;
        Ok((plan.vars.clone(), plan.warnings.clone()))
    };
    let card = |model: &str| discover::Hardware {
        gpu: Some(format!("GeForce RTX {model}")),
        vendor: Some(0x10de),
        hags_enabled: Some(true),
        is_windows_11_or_newer: true,
        refresh: Some(144),
        ..Default::default()
    };
    for model in ["2080", "3080", "4080", "5080"] {
        let hw = card(model);
        for (engine, multiplier, name, generated) in [
            ("xess", "2x", "XeSS", 1),
            ("xess", "4x", "XeSS", 3),
            ("xess", "6x", "XeSS", 3),
            ("dlss", "2x", "DLSS", 1),
            ("dlss", "6x", "DLSS", 5),
        ] {
            configure(&[
                ("graphics", "sm86_fg_engine", engine),
                ("graphics", "fg_multiplier", multiplier),
            ])?;
            let case = format!("RTX {model}, {engine}, {multiplier}");
            let effective = frontier::effective_pipeline(root, &store::load_lmb(root)?, &hw);
            assert_eq!(effective.fg_backend, FgBackend::DlssStreamline, "{case}");
            let (vars, warnings) = resolve(&hw)?;
            assert_eq!(vars["LARP_SM86_FG"], "1", "{case}");
            assert_eq!(vars["LARP_MFG_UNLOCKER"], "0", "{case}");
            assert_eq!(vars["LARP_FG_BACKEND"], "streamline", "{case}");
            assert_eq!(
                Path::new(&vars["LARP_SM86_FG_DLL"]).canonicalize()?,
                root.join("bin/sm86/version.dll"),
                "{case}"
            );
            let clamped = engine == "xess" && multiplier == "6x";
            assert_eq!(warnings.is_empty(), !clamped, "{case}: {:?}", warnings);
            let text = fs::read_to_string(&ini)?;
            assert!(
                text.contains(&format!(
                    "Engine={name}\r\nMaxGeneratedFrames={generated}\r\n"
                )),
                "{case}: {text}"
            );
            assert!(text.contains("DebugHud=0\r\n"), "{case}");
        }
    }

    let hw = card("3080");
    configure(&[
        ("overrides", "LARP_MFG_UNLOCKER", "1"),
        ("graphics", "sm86_fg_hud", "on"),
    ])?;
    let (vars, warnings) = resolve(&hw)?;
    assert_eq!(vars["LARP_SM86_FG"], "1");
    assert_eq!(vars["LARP_MFG_UNLOCKER"], "0");
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("cannot run together"))
    );
    assert!(fs::read_to_string(&ini)?.contains("DebugHud=1\r\n"));

    let stands_down = |vars: &Map<String>| {
        !vars.contains_key("LARP_SM86_FG_DLL")
            && vars.get("LARP_SM86_FG").is_none_or(|value| value == "0")
    };
    configure(&[("graphics", "latency_mode", "frame_warp")])?;
    let (vars, warnings) = resolve(&hw)?;
    assert!(stands_down(&vars), "{:?}", vars);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("Frame Warp"))
    );
    configure(&[
        ("graphics", "latency_mode", "frame_warp"),
        ("graphics", "frame_warp_with_fg", "on"),
    ])?;
    assert_eq!(resolve(&hw)?.0["LARP_SM86_FG"], "1");

    configure(&[("mods", "clean_launch", "true")])?;
    let (vars, _) = resolve(&hw)?;
    assert!(
        stands_down(&vars) && !vars.contains_key("LARP_MFG_UNLOCKER_DLL"),
        "{:?}",
        vars
    );
    assert_eq!(vars["LARP_SM86_FG"], "0");
    assert_eq!(vars["LARP_MFG_UNLOCKER"], "0");

    configure(&[
        ("graphics", "sm86_fg", "off"),
        ("graphics", "fg_backend", "dlss_streamline"),
    ])?;
    let (vars, _) = resolve(&hw)?;
    assert!(stands_down(&vars));
    assert_eq!(vars["LARP_MFG_UNLOCKER"], "1");

    configure(&[])?;
    let amd = discover::Hardware {
        gpu: Some("Radeon RX 9070 XT".into()),
        vendor: Some(0x1002),
        ..card("0")
    };
    assert!(stands_down(&resolve(&amd)?.0));
    assert!(crate::sm86_fg::remove(root)?);
    let (vars, warnings) = resolve(&hw)?;
    assert!(stands_down(&vars));
    assert!(warnings.iter().any(|warning| warning.contains("bin/sm86")));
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
    let recovered_saves = saves::recover_interrupted_locked(root)?;
    if recovered_saves > 0 {
        launcher_log(root, "Put back saves from an interrupted import or restore");
    }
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

    let native = if r.launch_target() == LaunchTarget::NativeDirect {
        if !r.stamp.unchanged()? {
            r = discover::verify_for_launch_with_options(root, force_v3)?;
        }
        if let Err(error) = native_setup::retire_legacy_shaders_locked(root) {
            launcher_log(
                root,
                &format!("Older shader files were left in place: {error:#}"),
            );
        }
        let ready = native_setup::recorded_state(root)?;
        let source = native_setup::launch_source(root, &ready)?;
        let packs_sealed = native_setup::require_texture_bake(root, &source.dir)?.sealed;
        Some(NativeLaunch {
            ready,
            source,
            packs_sealed,
        })
    } else {
        None
    };
    let title = match &native {
        Some(native) => native.source.exe.clone(),
        None => discover::game_to_launch(root, &discover::steam_roots(), &discover::xbox_roots())?,
    };
    let title_id = discover::title_id(root, Some(&title));

    if r.is_v07 {
        let hw = hardware()?;
        let first_settings = native.is_some()
            && !root.join("lmb.toml").try_exists()?
            && !root.join("options.ini").try_exists()?;
        // Ensure lmb.toml exists (migrating from legacy v0.6 once if needed)
        let (mut cfg, mut mig) =
            migrate::migrate_if_needed_locked_with_hardware(root, &_lock, Some(&hw))?;
        if first_settings && cfg.graphics.prewarm_tier == "full" {
            cfg.graphics.prewarm_tier = "smart".into();
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
        }
        if let Some(notice) = migrate::check_and_quarantine_shader_replace(root, &r.version)? {
            mig.warnings.push(format!(
                "Quarantined stale shader-replace to {}: {}",
                notice.quarantined_to.display(),
                notice.reason
            ));
        }
        if let Some(msg) = migrate::normalize_missing_shader_replace(root, &mut cfg) {
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
            mig.warnings.push(msg);
        }
        if let Some(p) = profile {
            let presets = preset_library::discover(root);
            let preset =
                preset_library::find(&presets, p).with_context(|| format!("Unknown preset {p}"))?;
            preset_library::apply(&mut cfg, preset);
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
        } else if !root.join("lmb.toml").is_file() {
            if let Some(edit) = store::preview_lmb(root, &cfg)? {
                store::save_locked(root, &[edit])?;
            }
        }

        let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        let inherited_cache_dir = frontier::inherited_env_cache_dir();
        let local_pack = native.as_ref().and_then(|native| native.local_pack(&cfg));
        let reconciled = if local_pack.is_some() {
            frontier::CacheReconcile::default()
        } else {
            frontier::reconcile_cache_epoch_with_inherited(
                root,
                &mut cfg,
                frontier::ReleaseShaders::of(&r),
                local_app_data.as_deref(),
                inherited_cache_dir.as_deref(),
            )
        };
        if reconciled.changed
            && let Some(edit) = store::preview_lmb(root, &cfg)?
        {
            store::save_locked(root, &[edit])?;
        }

        let runtime_exes = match &native {
            Some(_) => vec![r.exe.clone()],
            None => preflight::runtime_exe_paths(root),
        };
        let _ = preflight::ensure_gpu_preference(&runtime_exes);
        let _ = preflight::ensure_game_bar_registration(&runtime_exes);
        let _ = preflight::run_health_checks(root, &cfg, &hw, None, title.parent());

        let mut host =
            frontier::Host::probe(root, cfg.effective_console() == "series-s", hw.clone());
        if let Some(ref cache_dir) = inherited_cache_dir {
            host.inherited
                .entry("LARP_CACHE_DIR".into())
                .or_insert_with(|| cache_dir.to_string_lossy().into_owned());
        }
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
        let nv_check = crate::nvidia::check_v07(root, &cfg, &hw)?;
        warnings.extend(nv_check.warnings);
        if nv_check.disable_dlss5_nr {
            vars.insert("LARP_DLSS_NR".into(), "0".into());
        }

        let argv = match &native {
            Some(native) => {
                let cache_dir = frontier::resolved_cache_dir_with_inherited(
                    root,
                    &cfg,
                    local_app_data.as_deref(),
                    inherited_cache_dir.as_deref(),
                );
                native.apply(root, &cfg, &cache_dir, local_pack, &mut vars, &mut warnings)?;
                Vec::new()
            }
            None => args_v07(root, &title, &cfg)?,
        };
        let screen = hw.selected_resolution(&cfg.display.monitor);
        let slot = if local_pack.is_some() {
            None
        } else {
            frontier::LaunchSlot::of_with_inherited(
                root,
                &cfg,
                local_app_data.as_deref(),
                inherited_cache_dir.as_deref(),
                reconciled.carry,
            )
        };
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
            LaunchBlocked::Conflicts(preview.blockers)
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
                    .context(LaunchBlocked::RefreshUnknown)?;
                let cap = vrr_rate(hz, &game).context(LaunchBlocked::DisplayRate)?;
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
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }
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

/// Whether a direct `--play` that failed with `error` opens the launcher to pick the game folder.
pub fn asks_for_game_folder(error: &anyhow::Error, started_by_launcher: bool) -> bool {
    !started_by_launcher && error.is::<discover::GameFolderMissing>()
}

pub fn play_with_options(
    root: &Path,
    facts: Option<&str>,
    profile: Option<&str>,
    force_v3: bool,
) -> Result<i32> {
    let _textures = if discover::launch_target(root) == LaunchTarget::NativeDirect {
        Some(
            native_setup::texture_bake_lock(&resolved_root(root)?)
                .context("Wait for texture baking to finish before playing")?,
        )
    } else {
        None
    };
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
    let working_dir = match r.launch_target() {
        LaunchTarget::NativeDirect => r.exe.parent().context("game folder")?,
        LaunchTarget::Hosted => root,
    };
    let mut child = match spawn(working_dir, &r.exe, &argv, &vars, &env, files) {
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
        let upper = k.to_string_lossy().trim().to_ascii_uppercase();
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
            .envs(
                env.iter()
                    .filter(|(key, _)| !is_retired_ownership_override(key)),
            )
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
            if !k.trim_start().starts_with("LARP_")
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
            if !is_retired_ownership_override(k) {
                env.insert(k.clone(), v.into());
            }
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
fn only_a_direct_play_without_a_game_folder_opens_the_launcher() {
    let missing = anyhow::Error::new(discover::GameFolderMissing { configured: true });
    assert!(asks_for_game_folder(&missing, false));
    assert!(!asks_for_game_folder(&missing, true));
    assert!(!asks_for_game_folder(&anyhow::anyhow!("other"), false));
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
fn the_next_launch_puts_back_saves_from_an_interrupted_restore() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("bin"))?;
    fs::write(root.join("bin/version.json"), br#"{"version":"v0.7.0"}"#)?;
    fs::write(root.join("bin/larp.exe"), b"engine")?;
    fs::write(root.join("title.exe"), b"title")?;
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }
    let title = root.join("data/1234ABCD");
    let pending = title.join(".save-transaction");
    for (path, bytes) in [
        (title.join("saves/account/slot1.sav"), &b"half restored"[..]),
        (pending.join("old/account/slot1.sav"), b"progress"),
        (pending.join("old/account/slot2.sav"), b"more progress"),
        (pending.join("new/account/slot3.sav"), b"never published"),
        (
            pending.join("journal.json"),
            br#"{"displaced":["account/slot1.sav","account/slot2.sav"],
                "installed":["account/slot1.sav","account/slot3.sav"],"created_dirs":[]}"#,
        ),
    ] {
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, bytes)?;
    }
    let hw = discover::Hardware {
        vendor: Some(0x1002),
        ..Default::default()
    };
    drop(prepare(root, None, true, || Ok(hw))?);
    assert_eq!(
        fs::read(title.join("saves/account/slot1.sav"))?,
        b"progress"
    );
    assert_eq!(
        fs::read(title.join("saves/account/slot2.sav"))?,
        b"more progress"
    );
    assert!(!title.join("saves/account/slot3.sav").exists());
    assert!(!pending.exists());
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
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }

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
    for name in discover::GAME_FILES {
        fs::write(root.join(name), [])?;
    }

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
    drop(clean_plan);

    for name in discover::GAME_FILES {
        fs::remove_file(root.join(name))?;
    }
    let absent = root.join("not on this pc");
    for (game_dir, configured) in [("", false), (absent.to_str().context("path")?, true)] {
        cfg.meta.game_dir = game_dir.into();
        store::save_lmb(root, &cfg, "shared")?;
        let shared = fs::read(root.join("lmb.toml"))?;
        let error = prepare(root, None, true, || {
            panic!("stops before the hardware probe")
        })
        .err()
        .context("launch must stop")?;
        assert_eq!(
            error.downcast_ref(),
            Some(&discover::GameFolderMissing { configured })
        );
        assert_eq!(fs::read(root.join("lmb.toml"))?, shared);
    }
    Ok(())
}

#[cfg(test)]
mod native_tests {
    use super::*;
    use native_setup::{
        DIRECT_STORAGE_DLLS, NATIVE_EXE, PACKS_DIR, SHADER_PACK_DIR, SOURCE_EXE,
        testing::{Install, put, settled},
    };

    fn hardware() -> Result<discover::Hardware> {
        Ok(discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        })
    }

    fn plan(root: &Path) -> LaunchPlan {
        settled(|| prepare(root, None, false, hardware)).unwrap()
    }

    fn refused(root: &Path) -> anyhow::Error {
        settled(|| {
            prepare(root, None, false, || {
                panic!("stops before the hardware probe")
            })
        })
        .err()
        .unwrap()
    }

    fn add_direct_storage(root: &Path) {
        for name in DIRECT_STORAGE_DLLS {
            put(&root.join(name), "library");
        }
    }

    fn text(path: PathBuf) -> String {
        path.to_str().unwrap().into()
    }

    fn save(root: &Path, change: impl FnOnce(&mut LmbConfig)) {
        let mut cfg = store::load_lmb(root).unwrap_or_default();
        change(&mut cfg);
        settled(|| store::save_lmb(root, &cfg, "test")).unwrap();
    }

    fn found<const N: usize>(vars: &Map<String>, keys: [&str; N]) -> [Option<String>; N] {
        keys.map(|key| vars.get(key).cloned())
    }

    #[test]
    fn a_finished_setup_launches_the_game_directly_with_runtime_compilation() {
        let install = Install::new();
        install.set_up();
        let root = &install.root;
        add_direct_storage(root);
        let plan = plan(root);
        assert_eq!(plan.r.launch_target(), LaunchTarget::NativeDirect);
        assert_eq!(plan.r.exe, root.join(NATIVE_EXE));
        assert!(plan.argv.is_empty(), "{:?}", plan.argv);
        assert_eq!(plan.title_id, "1A2B3C4D");
        let expected = [
            ("LARP_GAME_DIR", text(install.source.clone())),
            ("LARP_DATA_DIR", text(root.join("data"))),
            (
                "LARP_PROGRESS_FILE",
                text(root.join("logs").join("prewarm-progress.json")),
            ),
            ("LARP_CONFIG", text(root.join("lmb.toml"))),
            ("LARP_TTPF_PACKS", text(root.join(PACKS_DIR))),
            ("LARP_TTPF_PACKS_SEAL", "preflight".into()),
            ("LARP_PC_DSTORAGE", "1".into()),
            ("LARP_SHADER_PACK_ONLY", "0".into()),
            ("LARP_PREWARM_TIER", "smart".into()),
        ];
        for (key, value) in expected {
            assert_eq!(plan.vars.get(key), Some(&value), "{key}");
        }
        let cache = Path::new(&plan.vars["LARP_CACHE_DIR"]);
        assert!(cache.is_absolute());
        assert_ne!(cache, root.join("cache"));
        assert!(plan.slot.is_some());
        assert!(
            !plan
                .warnings
                .iter()
                .any(|warning| warning.contains("DirectStorage")),
            "{:?}",
            plan.warnings
        );
    }

    #[test]
    fn direct_launch_finds_both_dlss_models_in_the_sealed_streamline_directory() {
        let install = Install::new();
        install.set_up();
        let root = &install.root;
        let streamline = root.join("bin/streamline");
        put(&root.join("bin/dlss/nvngx_dlss.license.txt"), "license");
        for model in ["nvngx_dlss.dll", "nvngx_dlssd.dll"] {
            put(&streamline.join(model), model);
        }
        let launch = plan(root);
        let directory = Path::new(&launch.vars["LARP_DLSS_PATH"]);
        assert_eq!(directory, streamline);
        assert!(directory.join("nvngx_dlss.dll").is_file());
        assert!(directory.join("nvngx_dlssd.dll").is_file());
        drop(launch);

        let dlss = root.join("bin/dlss");
        put(&dlss.join("nvngx_dlss.dll"), "legacy SR model");
        assert_eq!(Path::new(&plan(root).vars["LARP_DLSS_PATH"]), dlss);

        fs::remove_file(dlss.join("nvngx_dlss.dll")).unwrap();
        fs::rename(&streamline, root.join("streamline")).unwrap();
        assert_eq!(
            Path::new(&plan(root).vars["LARP_DLSS_PATH"]),
            root.join("streamline")
        );
        fs::rename(root.join("streamline"), root.join("dlss")).unwrap();
        assert_eq!(
            Path::new(&plan(root).vars["LARP_DLSS_PATH"]),
            root.join("dlss")
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn direct_launch_hands_the_runtime_every_frame_generation_library() {
        use larp_settings_core::pipeline::probe_install_dlls_with_overrides;

        const STREAMLINE: [&str; 5] = [
            "sl.interposer.dll",
            "sl.common.dll",
            "sl.dlss_g.dll",
            "sl.reflex.dll",
            "sl.pcl.dll",
        ];
        let install = Install::new();
        install.set_up();
        let root = &install.root;
        let streamline = root.join("bin/streamline");
        let dlss = root.join("bin/dlss");
        put(&streamline.join("nvngx_dlssg.dll"), unsigned_dll());
        put(&dlss.join("nvngx_dlss.dll"), unsigned_dll());
        for name in STREAMLINE {
            put(&streamline.join(name), unsigned_dll());
        }
        for name in ["winmm.dll", "MFGUnlocker.dll"] {
            put(&root.join("bin/mfg").join(name), unsigned_dll());
        }
        let plan = |sm86: &str, dll: Option<&str>| {
            save(root, |cfg| {
                cfg.edit_document(|doc| {
                    doc.set("graphics", "fg_backend", "dlss_streamline");
                    doc.set("graphics", "fg_multiplier", "2x");
                    doc.set("graphics", "sm86_fg", sm86);
                    doc.set("display", "vsync", "off");
                });
                cfg.overrides = dll
                    .map(|dll| ("LARP_MFG_UNLOCKER_DLL".into(), dll.into()))
                    .into_iter()
                    .collect();
            });
            settled(|| {
                prepare(root, None, false, || {
                    Ok(discover::Hardware {
                        gpu: Some("GeForce RTX 3080".into()),
                        vendor: Some(0x10de),
                        hags_enabled: Some(true),
                        refresh: Some(144),
                        ..Default::default()
                    })
                })
            })
            .unwrap()
            .vars
            .clone()
        };
        let path = |vars: &Map<String>, key: &str| PathBuf::from(&vars[key]);
        let runtime_probe = |vars: &Map<String>| {
            probe_install_dlls_with_overrides(
                root,
                Some(&path(vars, "LARP_STREAMLINE_DIR")),
                Some(&path(vars, "LARP_DLSS_PATH")),
                None,
                None,
            )
        };

        let vars = plan("off", None);
        assert_eq!(path(&vars, "LARP_STREAMLINE_DIR"), streamline);
        assert_eq!(path(&vars, "LARP_DLSS_PATH"), dlss);
        assert_eq!(vars["LARP_MFG_UNLOCKER"], "1");
        assert_eq!(
            path(&vars, "LARP_MFG_UNLOCKER_DLL"),
            root.join("bin/mfg/winmm.dll")
        );
        let probe = runtime_probe(&vars);
        assert!(probe.has_dlssg_dll && probe.has_external_mfg_dll);
        assert_eq!(
            plan("off", Some("D:\\custom\\winmm.dll"))["LARP_MFG_UNLOCKER_DLL"],
            "D:\\custom\\winmm.dll"
        );

        crate::sm86_fg::fake_install(root);
        let vars = plan("on", None);
        assert_eq!(vars["LARP_SM86_FG"], "1");
        assert!(!vars.contains_key("LARP_MFG_UNLOCKER_DLL"));
        let probe = runtime_probe(&vars);
        assert!(probe.has_dlssg_dll && probe.has_sm86_fg_dll);

        for name in STREAMLINE {
            fs::rename(streamline.join(name), dlss.join(name)).unwrap();
        }
        assert_eq!(path(&plan("on", None), "LARP_STREAMLINE_DIR"), dlss);
    }

    #[test]
    fn a_saved_prewarm_choice_is_kept() {
        let install = Install::new();
        install.set_up();
        save(&install.root, |cfg| {
            cfg.graphics.prewarm_tier = "full".into()
        });
        let plan = plan(&install.root);
        assert_ne!(
            plan.vars.get("LARP_PREWARM_TIER").map(String::as_str),
            Some("smart")
        );
        assert_eq!(
            store::load_lmb(&install.root)
                .unwrap()
                .graphics
                .prewarm_tier,
            "full"
        );
    }

    #[test]
    fn zero_partial_and_complete_bakes_gate_native_play_and_resume() -> Result<()> {
        use native_setup::{bake_texture_packs, prepare_core, testing::ARCHIVES};

        for partial in [23, 37] {
            let install = Install::new();
            let root = &install.root;
            let request = install.request();
            for archive in ARCHIVES {
                fs::remove_file(install.source.join(archive))?;
            }
            for index in 0..55 {
                put(
                    &install.source.join(format!("textures/{index:02}.ttpf")),
                    format!("source {index}"),
                );
            }
            prepare_core(&request, &install.tools, &install.tools.cancel, &mut |_| {})?;
            assert!(refused(root).to_string().contains("0 / 55"));
            assert!(launch_play_error(root).contains("0 / 55"));

            install.tools.fail_after_archives.set(Some(partial));
            assert!(
                bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {})
                    .is_err()
            );
            assert!(
                refused(root)
                    .to_string()
                    .contains(&format!("{partial} / 55"))
            );
            assert!(launch_play_error(root).contains(&format!("{partial} / 55")));
            let first = root.join(PACKS_DIR).join("textures/00.txp");
            let written = first.metadata()?.modified()?;

            install.tools.fail_after_archives.set(None);
            let report =
                bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {})?;
            assert_eq!(
                (report.textures_kept, report.textures_baked),
                (partial, 55 - partial)
            );
            assert_eq!(first.metadata()?.modified()?, written);
            save(root, |cfg| {
                cfg.overrides
                    .insert("LARP_TTPF_PACKS".into(), "other-packs".into());
            });
            assert_eq!(
                plan(root).vars["LARP_TTPF_PACKS"],
                text(root.join(PACKS_DIR))
            );
        }
        Ok(())
    }

    fn install_with_a_partly_recorded_bake(recorded: usize) -> Install {
        use native_setup::{JOURNAL_FILE, testing::ARCHIVES};
        let install = Install::new();
        install.set_up();
        for archive in ARCHIVES {
            install.put_baked_pack(archive, 6);
        }
        native_setup::bake_texture_packs(
            &install.request(),
            &install.tools,
            &install.tools.cancel,
            &mut |_| {},
        )
        .unwrap();
        let mut journal = install.journal();
        journal.textures.finished = None;
        while journal.textures.verified.len() > recorded {
            journal.textures.verified.pop_last();
        }
        journal.save(&install.root).unwrap();
        assert!(install.root.join(JOURNAL_FILE).is_file());
        install.tools.forget_calls();
        install
    }

    #[test]
    fn existing_packs_from_this_source_play_without_setup_and_are_checked_by_the_runtime() {
        for recorded in [0, 2] {
            let install = install_with_a_partly_recorded_bake(recorded);
            for dll in DIRECT_STORAGE_DLLS {
                put(&install.root.join(dll), "dll");
            }
            let vars = plan(&install.root).vars;
            assert_eq!(vars["LARP_TTPF_PACKS"], text(install.root.join(PACKS_DIR)));
            assert_eq!(vars["LARP_PC_DSTORAGE"], "1");
            assert_eq!(vars.get("LARP_TTPF_PACKS_SEAL"), None);
            assert_eq!(install.tools.started("ttpf-bake"), 0);
        }
        let install = install_with_a_partly_recorded_bake(5);
        assert_eq!(plan(&install.root).vars["LARP_TTPF_PACKS_SEAL"], "preflight");
    }

    #[test]
    fn existing_packs_from_another_source_or_cut_short_still_block_play() {
        use native_setup::testing::ARCHIVES;
        let install = install_with_a_partly_recorded_bake(2);
        let short = install.pack(ARCHIVES[4]).with_extension("txp");
        let bytes = fs::read(&short).unwrap();
        fs::write(&short, &bytes[..bytes.len() - 1]).unwrap();
        assert!(refused(&install.root).to_string().contains("4 / 5"));

        let install = install_with_a_partly_recorded_bake(2);
        fs::File::options()
            .write(true)
            .open(install.source.join(ARCHIVES[4]))
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000))
            .unwrap();
        assert!(refused(&install.root).to_string().contains("4 / 5"));
    }

    #[test]
    fn setup_keeps_existing_packs_baked_at_another_level() -> Result<()> {
        use native_setup::testing::ARCHIVES;
        let install = install_with_a_partly_recorded_bake(2);
        let pack = install.pack(ARCHIVES[4]).with_extension("txp");
        let before = fs::read(&pack)?;
        assert_eq!((&before[..8], before[20]), (b"NVTXP001".as_slice(), 6));
        let report = native_setup::bake_texture_packs(
            &install.request(),
            &install.tools,
            &install.tools.cancel,
            &mut |_| {},
        )?;
        assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
        assert_eq!(fs::read(&pack)?, before);
        assert_eq!(plan(&install.root).vars["LARP_TTPF_PACKS_SEAL"], "preflight");
        Ok(())
    }

    fn launch_play_error(root: &Path) -> String {
        format!("{:#}", play(root, None).unwrap_err())
    }

    #[test]
    fn pack_loss_corruption_and_missing_or_invalid_records_block_until_repaired() -> Result<()> {
        use native_setup::{JOURNAL_FILE, bake_texture_packs, testing::PACKS};

        let install = Install::new();
        install.set_up();
        let root = &install.root;
        let request = install.request();
        let repair =
            || bake_texture_packs(&request, &install.tools, &install.tools.cancel, &mut |_| {});
        let missing = install.pack(PACKS[0]);
        let corrupt = install.pack(PACKS[1]);
        fs::remove_file(&missing)?;
        let original = fs::read(&corrupt)?;
        let original_time = corrupt.metadata()?.modified()?;
        fs::write(&corrupt, vec![0; original.len()])?;
        fs::File::options()
            .write(true)
            .open(&corrupt)?
            .set_modified(original_time)?;
        put(&root.join(PACKS_DIR).join("unrelated.txp"), "extra");
        assert!(refused(root).to_string().contains("3 / 5"));
        assert_eq!(repair()?.textures_baked, 2);
        assert_eq!(fs::read(&corrupt)?, original);
        drop(plan(root));

        let journal_file = root.join(JOURNAL_FILE);
        fs::remove_file(&journal_file)?;
        assert!(refused(root).to_string().contains("0 / 5"));
        assert_eq!(repair()?.textures_baked, 0);
        drop(plan(root));

        let mut journal = install.journal();
        journal.textures.finished.as_mut().unwrap().archive_count = 4;
        journal.save(root)?;
        assert!(refused(root).to_string().contains("5 / 5"));
        repair()?;
        drop(plan(root));

        fs::write(&journal_file, b"invalid setup records")?;
        assert!(format!("{:#}", refused(root)).contains("Cannot understand"));
        assert_eq!(install.set_up().textures_baked, 0);
        drop(plan(root));

        for archive in native_setup::testing::ARCHIVES {
            fs::remove_file(install.source.join(archive))?;
        }
        assert!(
            refused(root)
                .to_string()
                .contains("Check the source texture archives")
        );
        Ok(())
    }

    #[test]
    fn direct_storage_needs_both_libraries_and_respects_an_override() {
        let install = Install::new();
        install.set_up();
        let root = &install.root;
        for name in DIRECT_STORAGE_DLLS {
            put(&root.join(name), "library");
            let plan = plan(root);
            assert_eq!(plan.vars.get("LARP_PC_DSTORAGE"), None, "{name}");
            assert!(
                plan.warnings
                    .iter()
                    .any(|warning| warning.contains("DirectStorage"))
            );
            fs::remove_file(root.join(name)).unwrap();
        }
        add_direct_storage(root);
        save(root, |cfg| {
            for (key, value) in [("LARP_PC_DSTORAGE", "0"), ("LARP_TTPF_PACKS_SEAL", "lazy")] {
                cfg.overrides.insert(key.into(), value.into());
            }
        });
        assert_eq!(
            found(
                &plan(root).vars,
                ["LARP_PC_DSTORAGE", "LARP_TTPF_PACKS_SEAL"]
            ),
            [Some("0".into()), Some("lazy".into())]
        );
    }

    #[test]
    fn a_local_shader_pack_is_the_cache_the_game_reads_and_the_compiler_stays_on() {
        let install = Install::new();
        let request = install.local_baker();
        install.set_up_with(&request).0.unwrap();
        let root = &install.root;
        let plan = plan(root);
        let tune_table = root.join("Shader Config").join("tune table.json");
        for (key, value) in [
            ("LARP_SHADER_PACK_ONLY", "0".to_owned()),
            ("LARP_PREWARM_TIER", "smart".into()),
            ("LARP_CACHE_DIR", text(root.join("cache/baked"))),
            ("LARP_TEST_SWITCH", "7".into()),
            ("LARP_SHADER_TUNE_JSON", text(tune_table)),
        ] {
            assert_eq!(plan.vars.get(key), Some(&value), "{key}");
        }
        let read_by_game = Path::new(&plan.vars["LARP_CACHE_DIR"]).join("shaders");
        assert_eq!(
            native_setup::pack_format(&read_by_game).unwrap(),
            native_setup::PackFormat::Bindless
        );
        assert!(!root.join("cache").join("shaders").exists());
        assert!(plan.slot.is_none());
        drop(plan);
        fs::remove_dir_all(read_by_game).unwrap();
        let message = format!("{:#}", refused(root));
        assert!(
            message.contains("shader pack") && message.contains("run setup again"),
            "{message}"
        );
    }

    #[test]
    fn a_pack_baked_for_another_hdr_setting_is_not_used() {
        let install = Install::new();
        let root = &install.root;
        install.set_up_with(&install.local_baker()).0.unwrap();
        let baked = text(root.join("cache/baked"));
        assert_eq!(plan(root).vars["LARP_CACHE_DIR"], baked);
        save(root, |cfg| cfg.display.hdr = true);
        let other = plan(root);
        assert_ne!(other.vars["LARP_CACHE_DIR"], baked);
        assert_eq!(other.vars["LARP_SHADER_PACK_ONLY"], "0");
        assert_eq!(other.vars.get("LARP_TEST_SWITCH"), None);
        assert!(other.slot.is_some());
        assert!(other.warnings.iter().any(|warning| warning.contains("HDR")));
        drop(other);
        install.set_up_with(&install.local_baker()).0.unwrap();
        assert_eq!(plan(root).vars["LARP_CACHE_DIR"], baked);
        save(root, |cfg| cfg.display.hdr = false);
        assert_ne!(plan(root).vars["LARP_CACHE_DIR"], baked);
    }

    #[test]
    fn an_older_shader_pack_never_reaches_the_game() {
        let install = Install::new();
        install.leave_an_older_shader_pack();
        let root = &install.root;
        let pack = root.join("cache").join(SHADER_PACK_DIR);
        assert!(pack.join("shaders.data").is_file());
        let plan = plan(root);
        assert_eq!(plan.vars["LARP_SHADER_PACK_ONLY"], "0");
        let cache = Path::new(&plan.vars["LARP_CACHE_DIR"]);
        assert!(!cache.starts_with(root.join("cache")));
        assert!(plan.slot.is_some());
        assert!(!pack.join("shaders.data").exists() && !pack.join("shaders.index").exists());
        assert!(install.tools.calls.borrow().is_empty());
    }

    #[test]
    fn retired_ownership_settings_never_reach_the_game() {
        let install = Install::new();
        let request = install.local_baker();
        let profile = install.root.join("Shader Config").join("gpu profile.json");
        let allowed = fs::read(&profile).unwrap();
        let retired = ["LARP_OWNED", "larp_owned"];
        put(&profile, r#"{"switches":{"LARP_OWNED":"1"}}"#);
        let error = install.set_up_with(&request).0.unwrap_err();
        assert!(
            format!("{error:#}").contains("unsupported switch"),
            "{error:#}"
        );
        put(&profile, allowed);
        install.set_up_with(&request).0.unwrap();
        save(&install.root, |cfg| {
            for key in retired {
                cfg.overrides.insert(key.into(), "1".into());
            }
        });
        let vars = plan(&install.root).vars;
        assert_eq!(vars["LARP_TEST_SWITCH"], "7");
        let leaked: Vec<_> = vars
            .keys()
            .filter(|key| {
                is_retired_ownership_override(key) || key.to_ascii_uppercase().contains("OWNED")
            })
            .collect();
        assert!(leaked.is_empty(), "{leaked:?}");
    }

    #[test]
    fn a_moved_source_folder_stops_before_launch_and_can_be_chosen_again() {
        let install = Install::new();
        install.set_up();
        let root = &install.root;
        let moved = install.source.with_file_name("Moved Files");
        fs::rename(&install.source, &moved).unwrap();
        let error = refused(root);
        assert_eq!(
            error.downcast_ref(),
            Some(&discover::GameFolderMissing { configured: true })
        );
        assert!(asks_for_game_folder(&error, false));
        assert!(
            format!("{error:#}").contains("choose the folder again"),
            "{error:#}"
        );
        save(root, |cfg| cfg.meta.game_dir = text(moved.clone()));
        assert!(refused(root).to_string().contains("5 / 5"));
        let request = native_setup::SetupRequest::new(root, &moved);
        let report = install.set_up_with(&request).0.unwrap();
        assert_eq!((report.textures_baked, report.textures_kept), (0, 5));
        assert_eq!(plan(root).vars["LARP_GAME_DIR"], text(moved.clone()));

        put(&moved.join(SOURCE_EXE), "updated title code");
        let message = format!("{:#}", refused(root));
        assert!(message.contains("changed since setup"), "{message}");
    }

    #[test]
    fn unfinished_or_damaged_setups_do_not_launch() {
        let install = Install::new();
        assert!(format!("{:#}", refused(&install.root)).contains("run setup"));
        let stop_at = |action| {
            install.tools.cancel_when_starting.set(Some(action));
            install.set_up_with(&install.local_baker()).0.unwrap_err();
            install.tools.cancel_when_starting.set(None);
            let cancel = &install.tools.cancel;
            cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        };
        stop_at("verify");
        assert!(format!("{:#}", refused(&install.root)).contains("run setup"));
        stop_at("bake");
        let mut finished = install.journal();
        let mut publishing = finished.clone();
        publishing.pending = Some(native_setup::PendingPublish {
            staging: "cache/.moonshot-staging".into(),
            target: "cache/baked".into(),
            files: Vec::new(),
        });
        publishing.save(&install.root).unwrap();
        assert!(format!("{:#}", refused(&install.root)).contains("Setup has not finished"));
        finished.save(&install.root).unwrap();
        assert!(refused(&install.root).to_string().contains("0 / 5"));
        install.set_up();
        drop(plan(&install.root));
        put(&install.root.join(native_setup::RUNTIME_DLL), "replaced");
        assert!(format!("{:#}", refused(&install.root)).contains(native_setup::RUNTIME_DLL));
    }

    #[test]
    fn running_games_are_recognised_by_image_name() {
        for name in [
            "Native-VI.exe",
            "native-vi.EXE",
            "larp.exe",
            "larp-znver5.exe",
        ] {
            assert!(
                is_larp_image(&Path::new("some folder").join(name)),
                "{name}"
            );
            assert!(is_game_process(name.as_ref()), "{name}");
        }
        for name in [
            "native-vi-convert.exe",
            "native-vi-baker.exe",
            "larp-convert.exe",
            "larp-baker.exe",
            "Larp-Shader-Baker.exe",
            "larp-launcher.exe",
            "other.exe",
        ] {
            assert!(!is_larp_image(Path::new(name)), "{name}");
            assert!(!is_game_process(name.as_ref()), "{name}");
        }
    }
}
