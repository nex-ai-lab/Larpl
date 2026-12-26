//! One-time v0.6 -> v0.7 `lmb.toml` auto-migrator and stale `bin/shader-replace/` quarantine.

use super::*;
use larp_settings::{
    lmb_config::{CANONICAL_GAME_KEYS, LmbConfig, TomlValue, is_retired_ownership_override},
    store::Ini,
};
use serde::{Deserialize, Serialize};

/// All 59 dead placebo keys from legacy `options.ini` that do nothing in v0.7.0+,
/// plus stale internal keys (`_console`, `launcher_*`, `dlc_*`).
pub const DEAD_OPTION_KEYS: &[&str] = &[
    // 9 dead Frontier-only launcher/driver controls
    "launcher_language",
    "updates",
    "system_checks",
    "nv_low_latency",
    "nv_power",
    "nv_shader_cache",
    "nv_smooth_motion",
    "nv_vsync",
    "vram_limit",
    // 50 dead legacy post-FX / video / input / audio / shader-debug options
    "antilag2",
    "apu_workers",
    "arena_keep",
    "audio_gain",
    "audio_reverb",
    "compile_async",
    "copy_in_place",
    "cpu_qos",
    "d3d12_background",
    "defer_discards",
    "defer_lists",
    "ds_create",
    "ds_full_power",
    "ds_haptics_band",
    "ds_haptics_layers",
    "ds_lightbar_idle",
    "ds_pad",
    "ds_ps5_drive",
    "ds_speed_limiter",
    "ds_touchpad",
    "dsp_thread",
    "dynamic_depth_bias",
    "exec_batch",
    "fg_proxy",
    "first_draw",
    "frame_cap",
    "fsr_fg_version",
    "guards",
    "heap_nonuniform",
    "host_dedupe",
    "input_mix",
    "intel_mesh_rest",
    "interp_f16_fix",
    "kept_auto_cap",
    "lens_flare",
    "letterbox",
    "lumasharpen",
    "memory_saver",
    "mesh_counts",
    "mesh_warm",
    "mouse_confine",
    "opt_window_clip",
    "pad_hides_cursor",
    "plane_composite",
    "precompile",
    "rt_boot_cycle",
    "rt_narrow_barriers",
    "screen_overlay",
    "vibrance",
    "xma_pool",
    // Stale pacing/internal keys
    "frame_pacing",
    "frame_pacing_fps",
    "pacing_fps",
    "max_refresh",
    "desired_fps",
    "pipeline_hold",
];

pub fn is_dead_option_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    DEAD_OPTION_KEYS.contains(&lower.as_str())
        || lower == "_console"
        || lower.starts_with("dlc_")
        || lower == "owned_addons"
        || (lower.starts_with("launcher_")
            && !matches!(
                lower.as_str(),
                "launcher_preset"
                    | "launcher_setup"
                    | "launcher_pacing"
                    | "launcher_before_auto"
                    | "launcher_heatwave"
                    | "launcher_prewarm_tier"
                    | "launcher_monitor"
            ))
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationReport {
    pub migrated: bool,
    pub tree_tess_carryover: bool,
    pub movies_off_warning: bool,
    #[serde(default)]
    pub shader_replace_normalized: bool,
    #[serde(default)]
    pub ignored_env_ini: bool,
    pub migrated_keys: Vec<String>,
    pub dropped_dead_keys: usize,
    pub archived_dir: Option<PathBuf>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderQuarantineNotice {
    pub quarantined_to: PathBuf,
    pub reason: String,
    pub dxil_count: usize,
}

fn timestamp_slug() -> String {
    let now = time::OffsetDateTime::now_utc();
    let fmt =
        time::format_description::parse_borrowed::<2>("[year][month][day]-[hour][minute][second]")
            .unwrap();
    now.format(&fmt)
        .unwrap_or_else(|_| now.unix_timestamp().to_string())
}

fn parse_bool_str(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Parse legacy `env.ini` stripping both `#` and `;` comments outside quotes and unwrapping
/// matching outer `"..."` or `'...'` quotes on hand-edited values.
pub fn parse_legacy_env_ini(text: &str) -> Map<String> {
    let mut out = Map::new();
    for raw in text
        .strip_prefix('\u{feff}')
        .unwrap_or(text)
        .split(['\r', '\n'])
    {
        let cleaned = strip_ini_comment(raw).trim();
        if cleaned.is_empty() || cleaned.starts_with('[') {
            continue;
        }
        let Some((k, v)) = cleaned.split_once('=') else {
            continue;
        };
        let k = k.trim();
        if k.is_empty()
            || is_retired_ownership_override(k)
            || !k
                .bytes()
                .enumerate()
                .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
        {
            continue;
        }
        let mut val = v.trim();
        if val.len() >= 2
            && ((val.starts_with('"') && val.ends_with('"'))
                || (val.starts_with('\'') && val.ends_with('\'')))
        {
            val = &val[1..val.len() - 1];
        }
        out.insert(k.to_ascii_uppercase(), val.to_string());
    }
    out
}

fn strip_ini_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' | ';' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn read_optional_ini(path: &Path) -> Result<Option<Ini>> {
    clean(path)?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let bytes = read(path, 4 << 20)?;
    Ok(Some(Ini::decode(&bytes)?))
}

fn unique_dir(parent: &Path, base_name: &str) -> PathBuf {
    let candidate = parent.join(base_name);
    if !candidate.exists() {
        return candidate;
    }
    for n in 1..1000 {
        let numbered = parent.join(format!("{base_name}-{n}"));
        if !numbered.exists() {
            return numbered;
        }
    }
    parent.join(format!("{base_name}-{}", nonce()))
}

pub(crate) const HOSTED_MARKERS: [&str; 2] =
    ["larp-hosted-legacy.json", "native-vi-hosted-legacy.json"];

fn hosted_marker(root: &Path) -> &'static Path {
    let present = HOSTED_MARKERS
        .into_iter()
        .find(|name| root.join(name).is_file());
    Path::new(present.unwrap_or(HOSTED_MARKERS[0]))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum HostedMigrationState {
    #[default]
    LegacyAvailable,
    Superseded,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostedInstall {
    pub version: Option<String>,
    pub legacy_exes: Vec<PathBuf>,
    pub state: HostedMigrationState,
}

fn supported_hosted_version(version: &str) -> bool {
    larp_settings::legacy::parse_engine_version(version)
        .is_some_and(|v| v.major == 0 && v.minor == 8 && v.patch <= 1)
}

fn has_native_setup_files(root: &Path) -> Result<bool> {
    for names in crate::native_setup::GENERATIONS {
        if inside(root, Path::new(names.exe))?.is_file()
            && inside(root, Path::new(names.manifest))?.is_file()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn hosted_migration_pending(root: &Path) -> bool {
    let marker = root.join(hosted_marker(root));
    marker.is_file()
        && !read(&marker, 1 << 20)
            .ok()
            .and_then(|raw| serde_json::from_slice::<HostedInstall>(&raw).ok())
            .is_some_and(|hosted| hosted.state == HostedMigrationState::Superseded)
}

/// Detect a hosted 0.8.0/0.8.1 install and list its legacy game binaries.
/// The hosted layout also works when older packages omit bin/version.json.
pub fn detect_hosted_install(root: &Path) -> Result<Option<HostedInstall>> {
    if !inside(root, Path::new("lmb.toml"))?.is_file()
        || !inside(root, Path::new("bin/larp.exe"))?.is_file()
    {
        return Ok(None);
    }
    let marker = inside(root, hosted_marker(root))?;
    let previous: Option<HostedInstall> = marker
        .try_exists()?
        .then(|| {
            serde_json::from_slice(&read(&marker, 1 << 20)?).context("Read hosted migration state")
        })
        .transpose()?;

    let version_path = inside(root, Path::new("bin/version.json"))?;
    let installed = version_path
        .try_exists()?
        .then(|| discover::read_hosted_version_manifest(root))
        .transpose()?
        .map(|version| version.version);
    let version = match installed {
        Some(v) if supported_hosted_version(&v) => Some(v),
        Some(_) if previous.is_none() => return Ok(None),
        _ => previous
            .as_ref()
            .and_then(|previous| previous.version.clone()),
    };
    let mut legacy_exes = Vec::new();
    for entry in fs::read_dir(inside(root, Path::new("bin"))?)? {
        let entry = entry?;
        if crate::updater::is_hosted_game_exe(&entry.file_name()) && entry.file_type()?.is_file() {
            legacy_exes.push(Path::new("bin").join(entry.file_name()));
        }
    }
    legacy_exes.sort();
    let state = if previous
        .is_some_and(|previous| previous.state == HostedMigrationState::Superseded)
        && has_native_setup_files(root)?
    {
        HostedMigrationState::Superseded
    } else {
        HostedMigrationState::LegacyAvailable
    };
    Ok(Some(HostedInstall {
        version,
        legacy_exes,
        state,
    }))
}

/// Preserve the hosted installation as a rollback option and migrate its
/// settings document. Call with `native_setup_verified` only after setup has
/// validated the converted EXE and manifest. The marker is safe to update on retry.
pub fn migrate_hosted_to_native(
    root: &Path,
    native_setup_verified: bool,
) -> Result<Option<HostedInstall>> {
    let _guard = lock(root, ".launcher-start.lock")?;
    let _setup = crate::updater::lock_native_setup_for_update(root)?;
    crate::updater::ensure_game_and_setup_marker_idle(root)?;
    let Some(mut hosted) = detect_hosted_install(root)? else {
        return Ok(None);
    };
    if native_setup_verified {
        ensure!(
            has_native_setup_files(root)?,
            "Verified game setup files are missing"
        );
    }
    store::recover_for_play(root)?;
    store::migrate_lmb_locked(root)?;
    hosted.state = if native_setup_verified {
        HostedMigrationState::Superseded
    } else {
        HostedMigrationState::LegacyAvailable
    };
    atomic(
        &inside(root, hosted_marker(root))?,
        &serde_json::to_vec_pretty(&hosted)?,
    )?;
    Ok(Some(hosted))
}

/// Run the one-time v0.6 -> v0.7 migration if `lmb.toml` does not yet exist.
/// If `lmb.toml` already exists, loads it cleanly without modifying legacy files.
pub fn migrate_if_needed(root: &Path) -> Result<(LmbConfig, MigrationReport)> {
    migrate_if_needed_with_hardware(root, None)
}

/// Like [`migrate_if_needed`], using detected display hardware to guard against
/// legacy `settings.ini` resolutions exceeding the primary monitor.
pub fn migrate_if_needed_with_hardware(
    root: &Path,
    hw: Option<&discover::Hardware>,
) -> Result<(LmbConfig, MigrationReport)> {
    let guard = lock(root, ".launcher-start.lock")?;
    crate::launch::ensure_idle(root)?;
    store::recover_for_play(root)?;
    migrate_if_needed_locked_with_hardware(root, &guard, hw)
}

pub(crate) fn migrate_if_needed_locked_with_hardware(
    root: &Path,
    guard: &fs::File,
    hw: Option<&discover::Hardware>,
) -> Result<(LmbConfig, MigrationReport)> {
    if inside(root, Path::new("lmb.toml"))?.try_exists()? {
        return existing_config(root);
    }
    migrate_from_legacy_locked(root, true, guard, hw)
}

/// Auto-normalize `shader_replace = "on"` to `"auto"` when `bin/shader-replace`
/// is missing or has no `.dxil` files (fixes v0.6.3 overlay crash `Exit 1`).
pub fn normalize_missing_shader_replace(root: &Path, cfg: &mut LmbConfig) -> Option<String> {
    if cfg.graphics.shader_replace.trim().eq_ignore_ascii_case("on")
        && !frontier::holds_dxil(&root.join("bin/shader-replace"))
    {
        cfg.edit_document(|doc| doc.set("graphics", "shader_replace", "auto"));
        return Some(
            "shader_replace was set to on with no .dxil files in bin/shader-replace; auto-switched to auto to prevent startup crashes."
                .into(),
        );
    }
    None
}

pub const IGNORED_ENV_INI_WARNING: &str =
    "env.ini is ignored once lmb.toml exists; add overrides under Advanced -> Overrides";

fn existing_config(root: &Path) -> Result<(LmbConfig, MigrationReport)> {
    let mut cfg = store::migrate_lmb_locked(root)?;
    let mut report = MigrationReport::default();
    let upgrade_preset =
        preset_library::preset_stamp(&cfg.document()) == preset_library::PresetStamp::Legacy;
    if let Some(msg) = normalize_missing_shader_replace(root, &mut cfg) {
        report.shader_replace_normalized = true;
        report.warnings.push(msg);
    }
    if upgrade_preset {
        cfg.edit_document(preset_library::stamp_settings);
    }
    if (upgrade_preset || report.shader_replace_normalized)
        && let Some(edit) = store::preview_lmb(root, &cfg)?
    {
        store::save_locked(root, &[edit])?;
    }
    if let Ok(env_path) = inside(root, Path::new("env.ini"))
        && env_path.try_exists()?
    {
        report.ignored_env_ini = true;
        report.warnings.push(IGNORED_ENV_INI_WARNING.into());
    }
    if cfg.graphics.tree_tessellation_enabled {
        report.tree_tess_carryover = true;
        report.warnings.push(
                "tree_tessellation_enabled is on; disable it for much better foliage FPS and stability."
                    .into(),
            );
    }
    if cfg.graphics.movies == "off" {
        report.movies_off_warning = true;
        report
            .warnings
            .push("movies = off breaks in-game TVs; switch to movies = intro.".into());
    }
    Ok((cfg, report))
}

/// Explicitly import legacy v0.6 config files into a new `lmb.toml` and optionally archive
/// the legacy config files under `data/migrated-v06-<ts>/` (NEVER touching `data/<id>/saves/`!).
pub fn migrate_from_legacy(root: &Path, archive_old: bool) -> Result<(LmbConfig, MigrationReport)> {
    migrate_from_legacy_with_hardware(root, archive_old, None)
}

/// Like [`migrate_from_legacy`], using detected display hardware to guard against
/// legacy `settings.ini` resolutions exceeding the primary monitor.
pub fn migrate_from_legacy_with_hardware(
    root: &Path,
    archive_old: bool,
    hw: Option<&discover::Hardware>,
) -> Result<(LmbConfig, MigrationReport)> {
    let guard = lock(root, ".launcher-start.lock")?;
    crate::launch::ensure_idle(root)?;
    store::recover_for_play(root)?;
    migrate_from_legacy_locked(root, archive_old, &guard, hw)
}

fn primary_monitor_dims(hw: &discover::Hardware) -> Option<(u32, u32)> {
    hw.selected_monitor("primary")
        .filter(|m| m.width > 0 && m.height > 0)
        .map(|m| (m.width, m.height))
        .or_else(|| {
            hw.resolution
                .as_deref()
                .and_then(frontier::parse_resolution)
        })
}

fn migrate_from_legacy_locked(
    root: &Path,
    archive_old: bool,
    _guard: &fs::File,
    hw: Option<&discover::Hardware>,
) -> Result<(LmbConfig, MigrationReport)> {
    let mut cfg = LmbConfig::default();
    let mut report = MigrationReport::default();
    let mut to_archive: Vec<(PathBuf, String)> = Vec::new();

    // 1. game-dir.txt
    for (base, rel_label) in [
        (root.to_path_buf(), "game-dir.txt"),
        (
            root.parent().unwrap_or(root).to_path_buf(),
            "parent-game-dir.txt",
        ),
    ] {
        let p = base.join("game-dir.txt");
        if clean(&p).is_ok()
            && p.try_exists().unwrap_or(false)
            && let Ok(bytes) = read(&p, 65536)
            && let Some(line) = bytes.split(|b| matches!(b, 10 | 13)).next()
            && let Ok(text) = std::str::from_utf8(line)
        {
            let cleaned = text
                .trim_start_matches('\u{feff}')
                .trim()
                .trim_matches('"')
                .to_string();
            if !cleaned.is_empty() && cfg.meta.game_dir.is_empty() {
                cfg.meta.game_dir = cleaned;
                report.migrated_keys.push("meta.game_dir".into());
                if base == root {
                    to_archive.push((p, rel_label.into()));
                }
            }
        }
    }

    let title_id = discover::title_id(
        root,
        (!cfg.meta.game_dir.is_empty()).then(|| Path::new(&cfg.meta.game_dir)),
    );

    // 2. options.ini
    let options_path = inside(root, Path::new("options.ini"))?;
    if let Some(ini) = read_optional_ini(&options_path)? {
        to_archive.push((options_path, "options.ini".into()));
        let vals = ini.all_values();
        let mut saw_auto_pacing = false;
        let mut explicit_vignette: Option<bool> = None;
        let mut legacy_dark_edges: Option<bool> = None;
        for (raw_k, raw_v) in &vals {
            let k = raw_k.to_ascii_lowercase();
            let v = raw_v.trim();
            if is_dead_option_key(&k) {
                report.dropped_dead_keys += 1;
                if k == "_console" {
                    if v.eq_ignore_ascii_case("s") {
                        cfg.meta.console = "series-s".into();
                        report.migrated_keys.push("meta.console".into());
                    } else if v.eq_ignore_ascii_case("x") {
                        cfg.meta.console = "series-x".into();
                        report.migrated_keys.push("meta.console".into());
                    }
                }
                continue;
            }
            match k.as_str() {
                "console" => {
                    if v.eq_ignore_ascii_case("series-s") || v.eq_ignore_ascii_case("s") {
                        cfg.meta.console = "series-s".into();
                    } else {
                        cfg.meta.console = "series-x".into();
                    }
                    report.migrated_keys.push("meta.console".into());
                }
                "launcher_preset" => {
                    if let Some(p) = LmbConfig::canonical_profile_name(v) {
                        cfg.meta.profile = p.into();
                        report.migrated_keys.push("meta.profile".into());
                    }
                }
                "launcher_setup" => {
                    cfg.meta.setup_done = parse_bool_str(v).unwrap_or(!v.is_empty());
                    report.migrated_keys.push("meta.setup_done".into());
                }
                "monitor" => {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("default") {
                        cfg.display.monitor = v.to_string();
                        report.migrated_keys.push("display.monitor".into());
                    }
                }
                "resolution" => {
                    cfg.set_resolution(v);
                    report.migrated_keys.push("display.resolution".into());
                }
                "display_mode" | "borderless" => {
                    let wm = match v.to_ascii_lowercase().as_str() {
                        "fullscreen" => "fullscreen",
                        "windowed" | "off" | "0" => "windowed",
                        _ => "borderless",
                    };
                    cfg.display.window_mode = wm.into();
                    report.migrated_keys.push("display.window_mode".into());
                }
                "launcher_pacing" => {
                    if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("auto_vrr") {
                        cfg.display.frame_pacing = "auto_vrr".into();
                        saw_auto_pacing = true;
                    } else {
                        cfg.display.frame_pacing = "manual".into();
                    }
                    report.migrated_keys.push("display.frame_pacing".into());
                }
                "launcher_before_auto" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.vsync_before_auto = b;
                    }
                }
                "vsync" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.vsync = b;
                        report.migrated_keys.push("display.vsync".into());
                    }
                }
                "no_tearing" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.no_tearing = b;
                        report.migrated_keys.push("display.no_tearing".into());
                    }
                }
                "hdr" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.hdr = b;
                        report.migrated_keys.push("display.hdr".into());
                    }
                }
                "hdr_auto" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.hdr_auto = b;
                        report.migrated_keys.push("display.hdr_auto".into());
                    }
                }
                "hdr_tonemap" => {
                    let tm = v.to_ascii_lowercase();
                    if matches!(
                        tm.as_str(),
                        "renodrt"
                            | "renodx"
                            | "psychov"
                            | "aces"
                            | "dice"
                            | "reinhard"
                            | "off"
                            | "game"
                            | "vanilla"
                    ) {
                        cfg.display.hdr_tonemap = tm;
                        report.migrated_keys.push("display.hdr_tonemap".into());
                    }
                }
                "hdr_max_nits" | "hdr_peak_nits" => {
                    if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("display") {
                        cfg.display.hdr_peak_nits = 0;
                        report.migrated_keys.push("display.hdr_peak_nits".into());
                    } else if let Ok(n) = v.parse::<u32>() {
                        cfg.display.hdr_peak_nits = if n == 0 { 0 } else { n.clamp(400, 4000) };
                        report.migrated_keys.push("display.hdr_peak_nits".into());
                    }
                }
                "hdr_paper_white" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.display.hdr_paper_white = n.clamp(80, 600);
                        report.migrated_keys.push("display.hdr_paper_white".into());
                    }
                }
                "background_fps" => {
                    if v.eq_ignore_ascii_case("off") {
                        cfg.display.background_fps = 0;
                        report.migrated_keys.push("display.background_fps".into());
                    } else if let Ok(n) = v.parse::<u32>() {
                        cfg.display.background_fps = n;
                        report.migrated_keys.push("display.background_fps".into());
                    }
                }
                "stretch" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.stretch = b;
                        report.migrated_keys.push("display.stretch".into());
                    }
                }
                "streamline" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "auto" | "on" | "off") {
                        cfg.graphics.streamline = s;
                        report.migrated_keys.push("graphics.streamline".into());
                    }
                }
                "mfg_unlocker" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "auto" | "on" | "off") {
                        cfg.graphics.mfg_unlocker = s;
                        report.migrated_keys.push("graphics.mfg_unlocker".into());
                    }
                }
                "xess_fg" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "auto" | "on" | "off") {
                        cfg.graphics.xess_fg = s;
                        report.migrated_keys.push("graphics.xess_fg".into());
                    }
                }
                "dlss_preset" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "default" | "j" | "k" | "l" | "m") {
                        cfg.graphics.dlss_preset = s;
                        report.migrated_keys.push("graphics.dlss_preset".into());
                    }
                }
                "frame_warp" | "reflex2" => {
                    let on = parse_bool_str(v).unwrap_or(false)
                        || matches!(v.to_ascii_lowercase().as_str(), "native" | "ngx");
                    cfg.graphics.frame_warp = if on { "on" } else { "off" }.into();
                    report.migrated_keys.push("graphics.frame_warp".into());
                }
                "dlss_nr" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.dlss_nr = b;
                        report.migrated_keys.push("graphics.dlss_nr".into());
                    }
                }
                "dlss_nr_build" => {
                    let s = v.to_ascii_lowercase();
                    cfg.graphics.dlss_nr_build = match s.as_str() {
                        "fp8" => "fp8".into(),
                        "fp16" => "fp16".into(),
                        _ => "auto".into(),
                    };
                    report.migrated_keys.push("graphics.dlss_nr_build".into());
                }
                "dlss_nr_intensity" => {
                    if let Some(fraction) = frontier::legacy_nr_fraction(v) {
                        cfg.graphics.dlss_nr_intensity = (100.0 * fraction).round() as u32;
                        report
                            .migrated_keys
                            .push("graphics.dlss_nr_intensity".into());
                    }
                }
                "dlss_nr_structure" => {
                    if let Some(fraction) = frontier::legacy_nr_fraction(v) {
                        cfg.graphics.dlss_nr_structure = (100.0 * fraction).round() as u32;
                        report
                            .migrated_keys
                            .push("graphics.dlss_nr_structure".into());
                    }
                }
                "dlss_nr_tone" => {
                    if let Some(fraction) = frontier::legacy_nr_fraction(v) {
                        cfg.graphics.dlss_nr_tone = (100.0 * fraction).round() as u32;
                        report.migrated_keys.push("graphics.dlss_nr_tone".into());
                    }
                }
                "dlss_nr_skin" => {
                    if let Some(fraction) = frontier::legacy_nr_fraction(v) {
                        cfg.graphics.dlss_nr_skin = (100.0 * fraction).round() as u32;
                        report.migrated_keys.push("graphics.dlss_nr_skin".into());
                    }
                }
                "rt_ultra" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "off" | "auto" | "crisp" | "max" | "raw" | "rr") {
                        cfg.graphics.rt_ultra = s;
                        report.migrated_keys.push("graphics.rt_ultra".into());
                    }
                }
                "rt_gi_ultra" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.rt_gi_ultra = b;
                        report.migrated_keys.push("graphics.rt_gi_ultra".into());
                    }
                }
                "depth_of_field" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.depth_of_field = b;
                        report.migrated_keys.push("graphics.depth_of_field".into());
                    }
                }
                "vignette" => {
                    if let Some(b) = parse_bool_str(v) {
                        explicit_vignette = Some(b);
                    }
                }
                "dark_edges" => {
                    if let Some(b) = parse_bool_str(v) {
                        legacy_dark_edges = Some(b);
                    }
                }
                "aim_vignette" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.extra_keys
                            .entry("graphics".into())
                            .or_default()
                            .insert("aim_vignette".into(), TomlValue::Bool(b));
                        report.migrated_keys.push("graphics.aim_vignette".into());
                    }
                }
                "launcher_heatwave" | "heatwave" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.heatwave = b;
                        report.migrated_keys.push("graphics.heatwave".into());
                    }
                }
                "view_distance" => {
                    if matches!(v, "0.75" | "1.00" | "1.25" | "1.50") {
                        cfg.graphics.view_distance = v.to_string();
                        report.migrated_keys.push("graphics.view_distance".into());
                    }
                }
                "movies" => {
                    let m = v.to_ascii_lowercase();
                    if matches!(m.as_str(), "intro" | "all" | "off") {
                        if m == "off" {
                            report.movies_off_warning = true;
                            report.warnings.push(
                                "Migrated movies = off from options.ini; note this breaks in-game TVs (recommend movies = intro)."
                                    .into(),
                            );
                        }
                        cfg.graphics.movies = m;
                        report.migrated_keys.push("graphics.movies".into());
                    }
                }
                "hair_tile_shadows" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.hair_tile_shadows = b;
                        report
                            .migrated_keys
                            .push("graphics.hair_tile_shadows".into());
                    }
                }
                "rr_rt_blend" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "default" | "auto" | "on" | "off") {
                        cfg.graphics.rr_rt_blend =
                            larp_settings::lmb_config::RR_RT_BLEND_RETIRED.into();
                        report.migrated_keys.push("graphics.rr_rt_blend".into());
                    }
                }
                "aniso_16" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.aniso_16 = b;
                        report.migrated_keys.push("graphics.aniso_16".into());
                    }
                }
                "weather_fix" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.weather_fix = b;
                        report.migrated_keys.push("graphics.weather_fix".into());
                    }
                }
                "rain_fix" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.rain_fix = b;
                        report.migrated_keys.push("graphics.rain_fix".into());
                    }
                }
                "ui_half" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "default" | "half" | "off") {
                        cfg.graphics.ui_half = larp_settings::lmb_config::normalize_ui_half(&s);
                        report.migrated_keys.push("graphics.ui_half".into());
                    }
                }
                "low_memory" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "auto" | "on" | "off") {
                        cfg.graphics.low_memory = s;
                        report.migrated_keys.push("graphics.low_memory".into());
                    }
                }
                "launcher_prewarm_tier" | "prewarm_tier" => {
                    let s = match v.to_ascii_lowercase().as_str() {
                        "smart" => "smart",
                        "essential" | "fast" => "fast",
                        "off" | "0" => "off",
                        _ => "full",
                    };
                    cfg.graphics.prewarm_tier = s.into();
                    report.migrated_keys.push("graphics.prewarm_tier".into());
                }
                "shader_replace" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(s.as_str(), "auto" | "on" | "off") {
                        cfg.graphics.shader_replace = s;
                        if let Some(msg) = normalize_missing_shader_replace(root, &mut cfg) {
                            report.shader_replace_normalized = true;
                            report.warnings.push(msg);
                        }
                        report.migrated_keys.push("graphics.shader_replace".into());
                    }
                }
                "stream_budget" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.graphics.stream_budget = n;
                        report.migrated_keys.push("graphics.stream_budget".into());
                    }
                }
                "card_budget" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.graphics.card_budget = n;
                        report.migrated_keys.push("graphics.card_budget".into());
                    }
                }
                "kbm_controls" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.kbm_enabled = b;
                        report.migrated_keys.push("controls.kbm_enabled".into());
                    }
                }
                "pad_first_person" => {
                    if cfg.controls.set_pad_first_person(v) {
                        report
                            .migrated_keys
                            .push("controls.pad_first_person".into());
                    }
                }
                "mixed_input" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.mixed_input = b;
                        report.migrated_keys.push("controls.mixed_input".into());
                    }
                }
                "prompts" => {
                    let s = v.to_ascii_lowercase();
                    if matches!(
                        s.as_str(),
                        "auto" | "xbox" | "playstation" | "steam" | "keys"
                    ) {
                        cfg.controls.prompts = s;
                        report.migrated_keys.push("controls.prompts".into());
                    }
                }
                "ds_haptics" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_haptics = b;
                        report.migrated_keys.push("controls.ds_haptics".into());
                    }
                }
                "ds_haptics_gain" => {
                    if let Ok(n) = v.parse::<i32>() {
                        cfg.controls.ds_haptics_gain = n;
                        report.migrated_keys.push("controls.ds_haptics_gain".into());
                    }
                }
                "ds_triggers" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_triggers = b;
                        report.migrated_keys.push("controls.ds_triggers".into());
                    }
                }
                "ds_trigger_strength" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.controls.ds_trigger_strength = n.min(100);
                        report
                            .migrated_keys
                            .push("controls.ds_trigger_strength".into());
                    }
                }
                "ds_trigger_rumble" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_trigger_rumble = b;
                        report
                            .migrated_keys
                            .push("controls.ds_trigger_rumble".into());
                    }
                }
                "ds_speaker" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_speaker = b;
                        report.migrated_keys.push("controls.ds_speaker".into());
                    }
                }
                "ds_speaker_gain" => {
                    if let Ok(n) = v.parse::<i32>() {
                        cfg.controls.ds_speaker_gain = n;
                        report.migrated_keys.push("controls.ds_speaker_gain".into());
                    }
                }
                "ds_police_radio" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_police_radio = b;
                        report.migrated_keys.push("controls.ds_police_radio".into());
                    }
                }
                "ds_lightbar" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.ds_lightbar = b;
                        report.migrated_keys.push("controls.ds_lightbar".into());
                    }
                }
                "frame_rate" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.display.frame_rate = n;
                        report.migrated_keys.push("display.frame_rate".into());
                    }
                }
                _ => {
                    // Unrecognized legacy option key — drop safely and count as dropped.
                    report.dropped_dead_keys += 1;
                }
            }
        }
        if let Some(b) = explicit_vignette.or(legacy_dark_edges) {
            cfg.graphics.vignette = b;
            report.migrated_keys.push("graphics.vignette".into());
        }
        if saw_auto_pacing {
            cfg.display.vsync = false;
        }
    }

    // 3. env.ini -> [overrides] (and extract LARP_CACHE_DIR -> meta.cache_dir)
    let env_path = inside(root, Path::new("env.ini"))?;
    if clean(&env_path).is_ok() && env_path.try_exists()? {
        let bytes = read(&env_path, 4 << 20)?;
        let text = String::from_utf8_lossy(&bytes);
        let parsed = parse_legacy_env_ini(&text);
        to_archive.push((env_path, "env.ini".into()));
        for (k, v) in parsed {
            if k == "LARP_CACHE_DIR" && !v.is_empty() {
                cfg.meta.cache_dir = v;
                report.migrated_keys.push("meta.cache_dir".into());
            } else {
                cfg.overrides.insert(k.clone(), v);
                report.migrated_keys.push(format!("overrides.{k}"));
            }
        }
    }

    // 4. data/<title_id>/settings.ini
    let settings_rel = discover::settings_rel(&title_id);
    let settings_path = inside(root, Path::new(&settings_rel))?;
    if let Some(ini) = read_optional_ini(&settings_path)? {
        to_archive.push((settings_path, format!("{title_id}-settings.ini")));
        for (raw_k, raw_v) in ini.all_values() {
            let k = raw_k.to_ascii_lowercase();
            let v = raw_v.trim();
            if v.is_empty() || v.eq_ignore_ascii_case("default") {
                continue;
            }
            match k.as_str() {
                "resolution" => {
                    if cfg.display.resolution == "match_monitor" {
                        let mut probe = LmbConfig::default();
                        probe.set_resolution(v);
                        let exceeds_primary = hw
                            .and_then(primary_monitor_dims)
                            .zip(frontier::parse_resolution(&probe.display.resolution))
                            .filter(|&((mw, mh), (rw, rh))| rw > mw || rh > mh);
                        if let Some(((mw, mh), (rw, rh))) = exceeds_primary {
                            cfg.display.resolution = "match_monitor".into();
                            report.warnings.push(format!(
                                "Legacy settings.ini resolution {rw}x{rh} exceeds primary monitor ({mw}x{mh}); reset display.resolution to match_monitor."
                            ));
                        } else {
                            cfg.set_resolution(v);
                            report.migrated_keys.push("display.resolution".into());
                        }
                    }
                }
                "borderless" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.display.window_mode = if b { "borderless" } else { "windowed" }.into();
                        report.migrated_keys.push("display.window_mode".into());
                    }
                }
                "frame_rate" => {
                    if v.eq_ignore_ascii_case("unlimited") {
                        cfg.display.frame_rate = 0;
                    } else if let Ok(n) = v.parse::<u32>() {
                        cfg.display.frame_rate = n;
                    }
                    report.migrated_keys.push("display.frame_rate".into());
                }
                "upscaler" => {
                    cfg.graphics.upscaler = v.to_ascii_lowercase();
                    report.migrated_keys.push("graphics.upscaler".into());
                }
                "upscaler_mode" => {
                    cfg.graphics.upscaler_mode = match v.to_ascii_lowercase().as_str() {
                        "performance" => "perf".into(),
                        "ultra-performance" => "ultra-perf".into(),
                        other => other.to_string(),
                    };
                    report.migrated_keys.push("graphics.upscaler_mode".into());
                }
                "rr_mode" => {
                    cfg.graphics.rr_mode = match v.to_ascii_lowercase().as_str() {
                        "performance" => "perf".into(),
                        other => other.to_string(),
                    };
                    report.migrated_keys.push("graphics.rr_mode".into());
                }
                "frame_generator" => {
                    let lower = v.to_ascii_lowercase();
                    cfg.graphics.frame_generator = if lower == "skodar" {
                        "dlss".into()
                    } else {
                        lower
                    };
                    report.migrated_keys.push("graphics.frame_generator".into());
                }
                "frame_generation" => {
                    cfg.graphics.frame_generation = v.to_ascii_lowercase();
                    report
                        .migrated_keys
                        .push("graphics.frame_generation".into());
                }
                "reflex" => {
                    cfg.graphics.reflex = v.to_ascii_lowercase();
                    report.migrated_keys.push("graphics.reflex".into());
                }
                "vram_limit" => {
                    cfg.graphics.vram_limit = v.to_ascii_lowercase();
                    report.migrated_keys.push("graphics.vram_limit".into());
                }
                "depth_of_field" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.depth_of_field = b;
                        report.migrated_keys.push("graphics.depth_of_field".into());
                    }
                }
                "first_person" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.first_person = b;
                        report.migrated_keys.push("controls.first_person".into());
                    }
                }
                "tree_tessellation_enabled" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.graphics.tree_tessellation_enabled = b;
                        if b {
                            report.tree_tess_carryover = true;
                            report.warnings.push(
                                "Detected carried-over tree_tessellation_enabled = true from v0.6 settings.ini; disabling it is strongly recommended for v0.7.0."
                                    .into(),
                            );
                        }
                        report
                            .migrated_keys
                            .push("graphics.tree_tessellation_enabled".into());
                    }
                }
                "hdr_peak_nits" => {
                    if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("display") {
                        cfg.display.hdr_peak_nits = 0;
                        report.migrated_keys.push("display.hdr_peak_nits".into());
                    } else if let Ok(n) = v.parse::<u32>() {
                        cfg.display.hdr_peak_nits = if n == 0 { 0 } else { n.clamp(400, 4000) };
                        report.migrated_keys.push("display.hdr_peak_nits".into());
                    }
                }
                "overlay_style" => {
                    cfg.ui.overlay_style = larp_settings::lmb_config::normalize_overlay_style(v);
                    report.migrated_keys.push("ui.overlay_style".into());
                }
                "pad_first_person" => {
                    if cfg.controls.set_pad_first_person(v) {
                        report
                            .migrated_keys
                            .push("controls.pad_first_person".into());
                    }
                }
                "hdr_vignette" => {
                    cfg.graphics
                        .game
                        .insert("hdr_vignette".into(), v.to_string());
                    report
                        .migrated_keys
                        .push("graphics.game.hdr_vignette".into());
                    if v.parse::<f64>() == Ok(0.0) {
                        cfg.graphics.vignette = false;
                        report.migrated_keys.push("graphics.vignette".into());
                    }
                }
                "sync_interval" | "desired_fps" => {
                    // Drop legacy sync_interval / desired_fps self-conflict traps.
                    report.dropped_dead_keys += 1;
                }
                other => {
                    if !CANONICAL_GAME_KEYS.contains(&other) {
                        cfg.graphics.game.insert(other.into(), v.to_string());
                        report.migrated_keys.push(format!("graphics.game.{other}"));
                    }
                }
            }
        }
    }

    // 5. data/<title_id>/menu_style.ini
    let menu_path = inside(root, Path::new(&format!("data/{title_id}/menu_style.ini")))?;
    if let Some(ini) = read_optional_ini(&menu_path)? {
        to_archive.push((menu_path, format!("{title_id}-menu_style.ini")));
        for (raw_k, raw_v) in ini.all_values() {
            let k = raw_k.to_ascii_lowercase();
            let v = raw_v.trim();
            match k.as_str() {
                "mfg_unlocker" => {
                    if let Some(b) = parse_bool_str(v)
                        && cfg.graphics.mfg_unlocker == "auto"
                    {
                        cfg.graphics.mfg_unlocker = if b { "on" } else { "off" }.into();
                        report.migrated_keys.push("graphics.mfg_unlocker".into());
                    }
                }
                "corner" | "panel_corner" => {
                    cfg.ui.panel_corner = v.to_ascii_lowercase();
                    report.migrated_keys.push("ui.panel_corner".into());
                }
                "opacity" | "panel_opacity" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.ui.panel_opacity = n.min(100);
                        report.migrated_keys.push("ui.panel_opacity".into());
                    }
                }
                "scale" | "panel_scale" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.ui.panel_scale = n.clamp(50, 150);
                        report.migrated_keys.push("ui.panel_scale".into());
                    }
                }
                "color" | "panel_color" => {
                    cfg.ui.panel_color = v.to_ascii_lowercase();
                    report.migrated_keys.push("ui.panel_color".into());
                }
                "style" | "overlay_style" => {
                    cfg.ui.overlay_style = larp_settings::lmb_config::normalize_overlay_style(v);
                    report.migrated_keys.push("ui.overlay_style".into());
                }
                "overlay_pad_chord" | "pad_chord" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.ui.pad_chord = b;
                        report.migrated_keys.push("ui.pad_chord".into());
                    }
                }
                _ => {}
            }
        }
    }

    // 6. data/<title_id>/controls.ini
    let controls_path = inside(root, Path::new(&format!("data/{title_id}/controls.ini")))?;
    if let Some(ini) = read_optional_ini(&controls_path)? {
        to_archive.push((controls_path, format!("{title_id}-controls.ini")));
        for (raw_k, raw_v) in ini.all_values() {
            let k = raw_k.to_ascii_lowercase();
            let v = raw_v.trim();
            match k.as_str() {
                "enabled" | "kbm_enabled" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.kbm_enabled = b;
                        report.migrated_keys.push("controls.kbm_enabled".into());
                    }
                }
                "keyboard_driving" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.keyboard_driving = b;
                        report
                            .migrated_keys
                            .push("controls.keyboard_driving".into());
                    }
                }
                "pad_first_person" => {
                    if cfg.controls.set_pad_first_person(v) {
                        report
                            .migrated_keys
                            .push("controls.pad_first_person".into());
                    }
                }
                "sensitivity" => {
                    if let Ok(f) = v.parse::<f32>()
                        && f.is_finite()
                    {
                        cfg.controls.sensitivity = f;
                        report.migrated_keys.push("controls.sensitivity".into());
                    }
                }
                "invert_y" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.invert_y = b;
                        report.migrated_keys.push("controls.invert_y".into());
                    }
                }
                "native_aim" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.native_aim = b;
                        report.migrated_keys.push("controls.native_aim".into());
                    }
                }
                "menu_mouse" => {
                    if let Some(b) = parse_bool_str(v) {
                        cfg.controls.menu_mouse = b;
                        report.migrated_keys.push("controls.menu_mouse".into());
                    }
                }
                _ => {}
            }
        }
    }

    // 7. bindings.ini
    let bindings_path = inside(root, Path::new("bindings.ini"))?;
    if let Some(ini) = read_optional_ini(&bindings_path)? {
        to_archive.push((bindings_path, "bindings.ini".into()));
        for raw_line in ini.text().lines() {
            let line = strip_ini_comment(raw_line).trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let k = k.trim();
                let v = v.trim();
                if !k.is_empty() && !v.is_empty() {
                    cfg.controls.bindings.insert(k.to_string(), v.to_string());
                    report.migrated_keys.push(format!("controls.bindings.{k}"));
                }
            }
        }
    }

    if to_archive.is_empty() {
        // Fresh install — nothing to migrate yet.
        return Ok((cfg, report));
    }

    report.migrated = true;
    if let Some(edit) = store::preview_lmb(root, &cfg)? {
        store::save_locked_with_summary(
            root,
            &[edit],
            Some("Migrated v0.6 settings to lmb.toml".into()),
        )?;
    }

    if archive_old {
        let data_dir = inside(root, Path::new("data"))?;
        fs::create_dir_all(&data_dir)?;
        let archive_dir = unique_dir(&data_dir, &format!("migrated-v06-{}", timestamp_slug()));
        fs::create_dir_all(&archive_dir)?;
        for (src, archive_name) in to_archive {
            // Double-check we NEVER touch anything inside saves/
            if src
                .components()
                .any(|c| c.as_os_str().eq_ignore_ascii_case("saves"))
            {
                continue;
            }
            if src.is_file() {
                let dst = archive_dir.join(archive_name);
                if fs::rename(&src, &dst).is_err() {
                    fs::copy(&src, &dst)?;
                    let _ = fs::remove_file(&src);
                }
            }
        }
        report.archived_dir = Some(archive_dir);
    }

    Ok((cfg, report))
}

/// Inspect `bin/shader-replace/` for stale `.dxil` files from an overwrite over v0.5.x/v0.6.x.
/// If any `.dxil` exists without a valid `MANIFEST.json` matching `expected_release` (e.g. `"v0.7.0"`)
/// or with unlisted `.dxil` files, quarantines `bin/shader-replace` to `bin/shader-replace.old-<ts>/`.
pub fn check_and_quarantine_shader_replace(
    root: &Path,
    expected_release: &str,
) -> Result<Option<ShaderQuarantineNotice>> {
    let sr_dir = inside(root, Path::new("bin/shader-replace"))?;
    if !sr_dir.try_exists()? || !sr_dir.is_dir() {
        return Ok(None);
    }

    let mut dxil_files = Vec::new();
    for entry in fs::read_dir(&sr_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dxil"))
        {
            dxil_files.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    if dxil_files.is_empty() {
        return Ok(None);
    }

    let manifest_path = sr_dir.join("MANIFEST.json");
    let reason: Option<String> = if !manifest_path.is_file() {
        Some(format!(
            "Found {} .dxil shader override(s) without a {expected_release} MANIFEST.json (likely left over from an older release).",
            dxil_files.len()
        ))
    } else {
        match read(&manifest_path, 1 << 20).and_then(|b| parse::<serde_json::Value>(&b)) {
            Err(_) => Some("bin/shader-replace/MANIFEST.json is invalid JSON.".into()),
            Ok(v) => {
                let rel = v.get("release").and_then(|r| r.as_str()).unwrap_or("");
                let series =
                    |tag: &str| larp_settings::legacy::check_engine_version(tag).native_series();
                let runtime = series(expected_release);
                let compatible = |tag: &str| runtime.is_some() && series(tag) == runtime;
                let version = v.get("version").and_then(|tag| tag.as_str()).unwrap_or(rel);
                let compat = v
                    .get("compat_version")
                    .and_then(|tag| tag.as_str())
                    .unwrap_or(version);
                if !compatible(version)
                    || !compatible(compat)
                    || (!rel.is_empty() && !compatible(rel))
                {
                    Some(format!(
                        "bin/shader-replace/MANIFEST.json targets '{rel}' instead of '{expected_release}'."
                    ))
                } else if let Some(files) = v.get("files").and_then(|f| f.as_object()) {
                    let unlisted: Vec<&str> = dxil_files
                        .iter()
                        .map(String::as_str)
                        .filter(|name| !files.contains_key(*name))
                        .collect();
                    if !unlisted.is_empty() {
                        Some(format!(
                            "Found {} unlisted .dxil file(s) in bin/shader-replace (e.g. {}).",
                            unlisted.len(),
                            unlisted[0]
                        ))
                    } else {
                        None
                    }
                } else {
                    Some("bin/shader-replace/MANIFEST.json is missing a 'files' object.".into())
                }
            }
        }
    };

    let Some(reason) = reason else {
        return Ok(None);
    };

    let bin_dir = inside(root, Path::new("bin"))?;
    let quarantined_to = unique_dir(
        &bin_dir,
        &format!("shader-replace.old-{}", timestamp_slug()),
    );
    fs::rename(&sr_dir, &quarantined_to)?;

    Ok(Some(ShaderQuarantineNotice {
        quarantined_to,
        reason,
        dxil_count: dxil_files.len(),
    }))
}

/// 1-click Restore API for a previously quarantined `bin/shader-replace.old-<ts>/` folder.
pub fn restore_quarantined_shader_replace(root: &Path, quarantined_dir: &Path) -> Result<()> {
    let bin_dir = inside(root, Path::new("bin"))?;
    clean(quarantined_dir)?;
    let canon_bin = bin_dir.canonicalize()?;
    let canon_q = quarantined_dir.canonicalize()?;
    ensure!(
        canon_q.parent() == Some(canon_bin.as_path()),
        "Quarantined folder must be inside bin/"
    );
    ensure!(
        canon_q
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("shader-replace.old-")),
        "Unexpected quarantined shader-replace folder name"
    );
    let target = inside(root, Path::new("bin/shader-replace"))?;
    if target.try_exists()? {
        let displaced = unique_dir(
            &bin_dir,
            &format!("shader-replace.displaced-{}", timestamp_slug()),
        );
        fs::rename(&target, &displaced)?;
    }
    fs::rename(quarantined_dir, &target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_migration_preserves_files_and_stages_supersession() -> Result<()> {
        for (version, names) in ["v0.8.0", "v0.8.1"]
            .into_iter()
            .zip(crate::native_setup::GENERATIONS)
        {
            let root = tempfile::tempdir()?;
            let root = root.path();
            let paths = [
                "bin/larp.exe",
                "bin/larp-alderlake.exe",
                "bin/larp-launcher.exe",
                "saves/world.sav",
                "mods/addon.ini",
                "data/user/blob",
                "logs/play.log",
            ];
            for rel in paths {
                let path = root.join(rel);
                fs::create_dir_all(path.parent().unwrap())?;
                fs::write(path, rel)?;
            }
            fs::write(
                root.join("bin/version.json"),
                serde_json::to_vec(&serde_json::json!({"version": version}))?,
            )?;
            fs::write(
                root.join("lmb.toml"),
                r#"[graphics]
movies = "off"
dlc_extra = true

[addons]
extra = true

[personal]
saved_setting = "keep"
"#,
            )?;
            let detected = detect_hosted_install(root)?.unwrap();
            assert_eq!(detected.version.as_deref(), Some(version));
            assert_eq!(
                detected.legacy_exes,
                [
                    PathBuf::from("bin/larp-alderlake.exe"),
                    PathBuf::from("bin/larp.exe")
                ]
            );
            assert!(migrate_hosted_to_native(root, true).is_err());
            assert_eq!(
                migrate_hosted_to_native(root, false)?.unwrap().state,
                HostedMigrationState::LegacyAvailable
            );
            let settings = fs::read_to_string(root.join("lmb.toml"))?;
            assert!(settings.contains("movies = \"off\""));
            assert!(settings.contains("saved_setting = \"keep\""));
            assert!(!settings.contains("dlc_extra"));
            assert!(!settings.contains("[addons]"));
            assert!(root.join("lmb.toml.bak").is_file());
            fs::write(root.join("bin/version.json"), br#"{"version":"v0.8.3"}"#)?;
            fs::write(root.join("larp.exe"), b"hosted engine")?;
            assert!(migrate_hosted_to_native(root, true).is_err());
            fs::remove_file(root.join("larp.exe"))?;
            let old_marker = root.join(HOSTED_MARKERS[1]);
            fs::rename(root.join(HOSTED_MARKERS[0]), &old_marker)?;
            fs::write(root.join(names.exe), b"converted")?;
            fs::write(root.join(names.manifest), b"{}")?;
            let superseded = migrate_hosted_to_native(root, true)?.unwrap();
            assert_eq!(superseded.state, HostedMigrationState::Superseded);
            assert_eq!(superseded.version.as_deref(), Some(version));
            assert_eq!(detect_hosted_install(root)?, Some(superseded));
            assert_eq!(settings, fs::read_to_string(root.join("lmb.toml"))?);
            for rel in paths {
                assert_eq!(fs::read(root.join(rel))?, rel.as_bytes());
            }
            assert!(old_marker.is_file() && !root.join(HOSTED_MARKERS[0]).exists());
            fs::remove_file(root.join(names.manifest))?;
            assert_eq!(
                detect_hosted_install(root)?.unwrap().state,
                HostedMigrationState::LegacyAvailable
            );
        }
        Ok(())
    }

    #[test]
    fn hosted_detection_handles_unversioned_and_other_releases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::create_dir(root.join("bin"))?;
        fs::write(root.join("bin/larp.exe"), b"hosted")?;
        assert!(detect_hosted_install(root)?.is_none());
        fs::write(root.join("lmb.toml"), b"[graphics]\nmovies = \"off\"\n")?;
        assert_eq!(detect_hosted_install(root)?.unwrap().version, None);
        fs::write(root.join("bin/version.json"), br#"{"version":"v0.8.2"}"#)?;
        assert!(detect_hosted_install(root)?.is_none());
        Ok(())
    }

    #[test]
    fn migrates_legacy_v06_strips_dead_keys_and_preserves_saves() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let game = root.join("Title");
        fs::create_dir_all(&game)?;
        fs::write(
            game.join("MicrosoftGame.config"),
            "<Game><TitleId>1234ABCD</TitleId></Game>",
        )?;
        fs::write(
            root.join("game-dir.txt"),
            format!("\"{}\"\r\n", game.display()),
        )?;
        fs::write(
            root.join("options.ini"),
            "\
_console = x
launcher_preset = PS5 Pro
launcher_setup = 1
hdr = on
hdr_tonemap = game
movies = off
ds_speaker = off
ds_police_radio = off
; dead placebo keys
nv_vsync = 0x60925292
lumasharpen = on
vibrance = 0.5
aim_vignette = off
dark_edges = off
screen_overlay = off
vram_limit = 80
updates = off
precompile = on
ds_touchpad = on
launcher_language = en
dlc_old = 1
",
        )?;
        fs::write(
            root.join("env.ini"),
            "# comment\n; semi comment\nLARP_CACHE_DIR = \"D:\\Games\\Cache\" ; inline\nLARP_CUSTOM_FLAG = 'hello' # note\n",
        )?;
        let title_data = root.join("data/1234ABCD");
        let saves = title_data.join("saves/0009000000000001");
        fs::create_dir_all(&saves)?;
        fs::write(saves.join("slot0.sav"), b"precious save data")?;
        fs::write(
            title_data.join("settings.ini"),
            "[picture]\nupscaler = dlss-rr\ntree_tessellation_enabled = on\ntexture_quality = ultra\nsync_interval = 2\nfirst_person = on\n",
        )?;
        fs::write(
            title_data.join("controls.ini"),
            "enabled = 1\nkeyboard_driving = 1\nsensitivity = 1.5\n",
        )?;
        fs::write(root.join("bindings.ini"), "Y = F\nX = E\n")?;

        let (cfg, report) = migrate_if_needed(root)?;
        assert!(report.migrated);
        assert!(report.tree_tess_carryover);
        assert!(report.movies_off_warning);
        assert!(report.dropped_dead_keys >= 12);
        assert!(report.archived_dir.as_ref().is_some_and(|p| p.is_dir()));

        assert_eq!(cfg.meta.profile, "ps5-pro");
        assert_eq!(cfg.meta.cache_dir, r"D:\Games\Cache");
        assert!(cfg.display.hdr);
        assert_eq!(cfg.display.hdr_tonemap, "game");
        assert_eq!(cfg.graphics.movies, "off");
        assert!(
            !cfg.graphics.vignette,
            "legacy dark_edges = off must migrate to graphics.vignette = false"
        );
        assert_eq!(
            cfg.extra_keys
                .get("graphics")
                .and_then(|g| g.get("aim_vignette")),
            Some(&TomlValue::Bool(false)),
            "legacy aim_vignette = off must migrate to graphics.aim_vignette = false"
        );
        assert!(cfg.graphics.tree_tessellation_enabled);
        assert_eq!(cfg.graphics.game["texture_quality"], "ultra");
        assert!(!cfg.graphics.game.contains_key("sync_interval"));
        assert!(cfg.controls.first_person && !cfg.graphics.game.contains_key("first_person"));
        assert_eq!(cfg.controls.pad_first_person, "off");
        assert!(!cfg.controls.ds_speaker);
        assert!(!cfg.controls.ds_police_radio);
        assert!(cfg.controls.keyboard_driving);
        assert_eq!(cfg.controls.bindings["Y"], "F");
        assert_eq!(cfg.overrides["LARP_CUSTOM_FLAG"], "hello");

        // Saves must be 100% untouched!
        assert_eq!(fs::read(saves.join("slot0.sav"))?, b"precious save data");
        // Legacy files archived away from root
        assert!(!root.join("options.ini").exists());
        assert!(!root.join("env.ini").exists());
        assert!(root.join("lmb.toml").is_file());

        // Second call loads existing lmb.toml without re-migrating
        let (cfg2, report2) = migrate_if_needed(root)?;
        assert!(!report2.migrated);
        assert_eq!(cfg2.document().to_toml(), cfg.document().to_toml());
        Ok(())
    }

    #[test]
    fn migration_maps_legacy_dark_edges_to_graphics_vignette() -> Result<()> {
        for (ini_body, expected, expect_migrated) in [
            ("dark_edges = off\n", false, true),
            ("dark_edges = 0\n", false, true),
            ("dark_edges = false\n", false, true),
            ("dark_edges = on\n", true, true),
            ("dark_edges = 1\n", true, true),
            ("dark_edges = true\n", true, true),
            // Explicit vignette takes precedence regardless of key order.
            ("dark_edges = off\nvignette = on\n", true, true),
            ("vignette = off\ndark_edges = on\n", false, true),
            // Unrecognized value leaves default true untouched.
            ("dark_edges = maybe\n", true, false),
        ] {
            let d = tempfile::tempdir()?;
            fs::write(d.path().join("options.ini"), ini_body)?;
            let (cfg, report) = migrate_if_needed(d.path())?;
            assert_eq!(cfg.graphics.vignette, expected, "ini={ini_body:?}");
            assert_eq!(
                report
                    .migrated_keys
                    .iter()
                    .any(|k| k == "graphics.vignette"),
                expect_migrated,
                "ini={ini_body:?}"
            );
            assert!(!is_dead_option_key("dark_edges"));
        }
        Ok(())
    }

    #[test]
    fn migration_preserves_explicit_aim_vignette_and_omits_when_absent() -> Result<()> {
        assert!(!is_dead_option_key("aim_vignette"));
        for (ini_body, expected) in [
            ("aim_vignette = off\n", Some(TomlValue::Bool(false))),
            ("aim_vignette = 0\n", Some(TomlValue::Bool(false))),
            ("aim_vignette = on\n", Some(TomlValue::Bool(true))),
            ("vignette = off\n", None),
        ] {
            let d = tempfile::tempdir()?;
            fs::write(d.path().join("options.ini"), ini_body)?;
            let (cfg, report) = migrate_if_needed(d.path())?;
            let actual = cfg
                .extra_keys
                .get("graphics")
                .and_then(|g| g.get("aim_vignette"))
                .cloned();
            assert_eq!(actual, expected, "ini={ini_body:?}");
            assert_eq!(
                report
                    .migrated_keys
                    .iter()
                    .any(|k| k == "graphics.aim_vignette"),
                expected.is_some(),
                "ini={ini_body:?}"
            );
            let serialized = fs::read_to_string(d.path().join("lmb.toml"))?;
            assert_eq!(
                serialized.contains("aim_vignette"),
                expected.is_some(),
                "ini={ini_body:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn saved_and_legacy_upscaler_modes_survive_the_quality_default() -> Result<()> {
        for (legacy, mode) in [
            ("performance", "perf"),
            ("balanced", "balanced"),
            ("native", "native"),
        ] {
            let existing = tempfile::tempdir()?;
            let lmb = existing.path().join("lmb.toml");
            let saved = format!("[graphics]\nupscaler_mode = \"{mode}\"\n");
            fs::write(&lmb, &saved)?;
            let (cfg, report) = migrate_if_needed(existing.path())?;
            assert!(!report.migrated, "{mode}");
            assert_eq!(cfg.graphics.upscaler_mode, mode);
            assert_eq!(fs::read_to_string(&lmb)?, saved);

            let d = tempfile::tempdir()?;
            let root = d.path();
            let title_id = discover::title_id(root, None);
            let settings = root.join("data").join(title_id).join("settings.ini");
            fs::create_dir_all(settings.parent().unwrap())?;
            fs::write(&settings, format!("[picture]\nupscaler_mode = {legacy}\n"))?;
            let (cfg, report) = migrate_if_needed(root)?;
            assert!(report.migrated, "{legacy}");
            assert_eq!(cfg.graphics.upscaler_mode, mode, "{legacy}");
            assert_eq!(
                store::load_lmb(root)?.graphics.upscaler_mode,
                mode,
                "{legacy}"
            );
        }
        Ok(())
    }

    fn stored_sync_interval(root: &Path) -> Result<Option<larp_settings_core::toml::LmbValue>> {
        let text = fs::read_to_string(root.join("lmb.toml"))?;
        let (doc, _) = larp_settings_core::toml::LmbDoc::parse_with_issues(&text);
        assert_eq!(
            doc.get("display", "vsync"),
            Some(&larp_settings_core::toml::LmbValue::Bool(true)),
            "{text}"
        );
        assert!(
            doc.get("graphics.game", "sync_interval").is_none(),
            "{text}"
        );
        Ok(doc.get("display", "sync_interval").cloned())
    }

    #[test]
    fn vsync_on_never_gains_a_zero_sync_interval_through_migrate_save_or_preset() -> Result<()> {
        use larp_settings_core::toml::LmbValue;
        for (saved, kept) in [
            ("[display]\nvsync = true\n", None),
            (
                "[display]\nvsync = true\nsync_interval = 2\n",
                Some(LmbValue::Int(2)),
            ),
            ("[display]\nvsync = true\nsync_interval = 0\n", None),
            (
                "[display]\nvsync = true\n[graphics.game]\nsync_interval = \"0\"\n",
                None,
            ),
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            fs::write(root.join("lmb.toml"), saved)?;

            let (mut cfg, _) = migrate_if_needed(root)?;
            assert_eq!(stored_sync_interval(root)?, kept, "migrate {saved}");

            cfg.display.hdr = true;
            store::save_lmb(root, &cfg, "")?;
            assert_eq!(stored_sync_interval(root)?, kept, "save {saved}");

            let mut cfg = store::load_lmb(root)?;
            cfg.apply_profile("ps5-pro")?;
            store::save_lmb(root, &cfg, "")?;
            assert_eq!(stored_sync_interval(root)?, kept, "preset {saved}");

            let reloaded = store::load_lmb(root)?;
            assert!(reloaded.display.vsync && reloaded.display.hdr, "{saved}");
            assert_eq!(
                reloaded.display.sync_interval,
                if kept.is_some() { 2 } else { 0 },
                "{saved}"
            );
        }
        Ok(())
    }

    #[test]
    fn clearing_sync_interval_back_to_zero_removes_it_instead_of_forcing_vsync_off() -> Result<()> {
        use larp_settings_core::toml::LmbValue;
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::write(root.join("lmb.toml"), "[display]\nvsync = true\n")?;
        let (mut cfg, _) = migrate_if_needed(root)?;
        cfg.display.sync_interval = 2;
        store::save_lmb(root, &cfg, "")?;
        assert_eq!(stored_sync_interval(root)?, Some(LmbValue::Int(2)));

        let mut cfg = store::load_lmb(root)?;
        cfg.display.sync_interval = 0;
        store::save_lmb(root, &cfg, "")?;
        assert_eq!(stored_sync_interval(root)?, None);

        let mut cfg = store::load_lmb(root)?;
        cfg.edit_document(|doc| doc.set("display", "sync_interval", LmbValue::Int(0)));
        store::save_lmb(root, &cfg, "")?;
        assert_eq!(stored_sync_interval(root)?, None);
        Ok(())
    }

    #[test]
    fn legacy_options_ini_with_vsync_migrates_without_a_zero_sync_interval() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::write(root.join("options.ini"), "vsync = on\n")?;
        let (cfg, report) = migrate_if_needed(root)?;
        assert!(report.migrated);
        assert!(cfg.display.vsync);
        assert_eq!(stored_sync_interval(root)?, None);
        Ok(())
    }

    #[test]
    fn explicit_balanced_upscaling_and_overrides_survive_load_save_and_preset_switch() -> Result<()>
    {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let saved = "[graphics]\nupscaler_mode = \"balanced\"\n[overrides]\nLARP_TEXTURE_BIAS = \"nvidia\"\n";
        fs::write(root.join("lmb.toml"), saved)?;
        let (mut cfg, _) = migrate_if_needed(root)?;
        assert_eq!(cfg.graphics.upscaler_mode, "balanced");
        cfg.display.hdr = true;
        store::save_lmb(root, &cfg, "")?;
        let reloaded = store::load_lmb(root)?;
        assert_eq!(reloaded.graphics.upscaler_mode, "balanced");
        assert_eq!(reloaded.overrides["LARP_TEXTURE_BIAS"], "nvidia");

        let mut cfg = reloaded;
        cfg.apply_profile("ps5-pro")?;
        store::save_lmb(root, &cfg, "")?;
        assert_eq!(
            store::load_lmb(root)?.overrides["LARP_TEXTURE_BIAS"],
            "nvidia"
        );
        Ok(())
    }

    #[test]
    fn migration_preserves_only_explicit_shortcut_choices() -> Result<()> {
        for (legacy, expected) in [
            ("", "off"),
            ("pad_first_person = default", "off"),
            ("pad_first_person = square_dpad_down", "square_dpad_down"),
            ("pad_first_person = Off", "off"),
            ("pad_first_person = stick_clicks", "stick_clicks"),
            ("pad_first_person = steam_grip", "steam_grip"),
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let title_id = discover::title_id(root, None);
            let controls = root.join("data").join(title_id).join("controls.ini");
            fs::create_dir_all(controls.parent().unwrap())?;
            fs::write(&controls, format!("enabled = 1\n{legacy}\n"))?;

            let (cfg, report) = migrate_if_needed(root)?;
            assert!(report.migrated);
            assert_eq!(cfg.controls.pad_first_person, expected);
            assert_eq!(store::load_lmb(root)?.controls.pad_first_person, expected);
        }
        Ok(())
    }

    #[test]
    fn migration_keeps_the_pad_chord_on_unless_the_menu_turned_it_off() -> Result<()> {
        for (legacy, expected, recorded) in [
            ("", true, false),
            ("overlay_pad_chord = maybe", true, false),
            ("overlay_pad_chord = 0", false, true),
            ("overlay_pad_chord = 1", true, true),
            ("overlay_pad_chord = off", false, true),
            ("overlay_pad_chord = false", false, true),
            ("pad_chord = 0", false, true),
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let title_id = discover::title_id(root, None);
            let menu = root.join("data").join(title_id).join("menu_style.ini");
            fs::create_dir_all(menu.parent().unwrap())?;
            fs::write(&menu, format!("style = quick\n{legacy}\n"))?;

            let (cfg, report) = migrate_if_needed(root)?;
            assert!(report.migrated);
            assert_eq!(cfg.ui.pad_chord, expected, "{legacy:?}");
            assert_eq!(store::load_lmb(root)?.ui.pad_chord, expected, "{legacy:?}");
            assert_eq!(
                report.migrated_keys.iter().any(|k| k == "ui.pad_chord"),
                recorded,
                "{legacy:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn migration_keeps_a_classic_f10_menu_and_sends_everything_else_to_modern() -> Result<()> {
        for (file, text, expected) in [
            ("settings.ini", "[picture]\noverlay_style = quick\n", "modern"),
            ("settings.ini", "[picture]\noverlay_style = classic\n", "classic"),
            ("settings.ini", "[picture]\noverlay_style = Classic\n", "classic"),
            ("settings.ini", "[picture]\noverlay_style = sideways\n", "modern"),
            ("menu_style.ini", "style = quick\n", "modern"),
            ("menu_style.ini", "style = new\n", "modern"),
            ("menu_style.ini", "style = classic\n", "classic"),
            ("menu_style.ini", "overlay_style = classic\n", "classic"),
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let title_id = discover::title_id(root, None);
            let path = root.join("data").join(title_id).join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(&path, text)?;

            let (cfg, report) = migrate_if_needed(root)?;
            assert!(report.migrated, "{file}: {text:?}");
            assert_eq!(cfg.ui.overlay_style, expected, "{file}: {text:?}");
            assert_eq!(store::load_lmb(root)?.ui.overlay_style, expected, "{file}: {text:?}");
            assert!(report.migrated_keys.iter().any(|k| k == "ui.overlay_style"), "{file}: {text:?}");
        }
        Ok(())
    }

    #[test]
    fn shader_replace_quarantine_and_restore() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let sr = root.join("bin/shader-replace");
        fs::create_dir_all(&sr)?;
        fs::write(sr.join("abc123.dxil"), b"stale")?;

        // Missing MANIFEST.json -> quarantined
        let notice = check_and_quarantine_shader_replace(root, "v0.7.0")?.unwrap();
        assert_eq!(notice.dxil_count, 1);
        assert!(!sr.exists());
        assert!(notice.quarantined_to.join("abc123.dxil").is_file());

        // 1-click restore brings it back
        restore_quarantined_shader_replace(root, &notice.quarantined_to)?;
        assert!(sr.join("abc123.dxil").is_file());
        assert!(!notice.quarantined_to.exists());

        // Valid v0.7.0 manifest listing the .dxil -> NOT quarantined
        fs::write(
            sr.join("MANIFEST.json"),
            r#"{"schema":1,"release":"v0.7.0","files":{"abc123.dxil":"sha"}}"#,
        )?;
        assert!(check_and_quarantine_shader_replace(root, "v0.7.0")?.is_none());

        for good in ["v0.7.0-ux-preview", "v0.7.0-rc1", "v0.7.1"] {
            let manifest = serde_json::json!({"schema":1,"release":good,"version":good,
                "compat_version":"v0.7.0","files":{"abc123.dxil":"sha"}});
            fs::write(sr.join("MANIFEST.json"), serde_json::to_vec(&manifest)?)?;
            assert!(check_and_quarantine_shader_replace(root, "v0.7.0-ux-preview")?.is_none());
        }
        let stale = serde_json::json!({"release":"v0.6.3","files":{"abc123.dxil":"sha"}});
        fs::write(sr.join("MANIFEST.json"), serde_json::to_vec(&stale)?)?;
        let stale = check_and_quarantine_shader_replace(root, "v0.7.0-ux-preview")?.unwrap();
        restore_quarantined_shader_replace(root, &stale.quarantined_to)?;
        fs::write(
            sr.join("MANIFEST.json"),
            r#"{"release":"v0.7.0","files":{"abc123.dxil":"sha"}}"#,
        )?;

        // Unlisted stale .dxil alongside valid manifest -> quarantined!
        fs::write(sr.join("old_v06.dxil"), b"stale2")?;
        let notice2 = check_and_quarantine_shader_replace(root, "v0.7.0")?.unwrap();
        assert_eq!(notice2.dxil_count, 2);
        assert!(notice2.reason.contains("unlisted"));
        Ok(())
    }

    #[test]
    fn shader_replace_accepts_v08_sealed_packs_and_quarantines_other_series() -> Result<()> {
        let pack = |tag: &str| {
            serde_json::json!({"schema":1,"release":tag,"version":tag,
                "compat_version":tag,"files":{"abc123.dxil":"sha"}})
        };
        let setup = |manifest: Option<serde_json::Value>| -> Result<tempfile::TempDir> {
            let d = tempfile::tempdir()?;
            let sr = d.path().join("bin/shader-replace");
            fs::create_dir_all(&sr)?;
            fs::write(sr.join("abc123.dxil"), b"dxil")?;
            if let Some(m) = manifest {
                fs::write(sr.join("MANIFEST.json"), serde_json::to_vec(&m)?)?;
            }
            Ok(d)
        };

        for (pack_tag, runtime) in [
            ("v0.8.0", "v0.8.0"),
            ("v0.8.0", "v0.8.1"),
            ("v0.8.1", "v0.8.0"),
            ("v0.8.0-rc1", "v0.8.0"),
            ("v0.7.1", "v0.7.0"),
        ] {
            let d = setup(Some(pack(pack_tag)))?;
            assert!(
                check_and_quarantine_shader_replace(d.path(), runtime)?.is_none(),
                "{pack_tag} pack on {runtime} runtime must be kept"
            );
            assert!(d.path().join("bin/shader-replace/abc123.dxil").is_file());
        }

        let mut mixed = pack("v0.8.0");
        mixed["compat_version"] = "v0.7.0".into();
        for (manifest, runtime) in [
            (Some(pack("v0.7.0")), "v0.8.0"),
            (Some(pack("v0.8.0")), "v0.7.0"),
            (Some(pack("v0.6.3")), "v0.8.0"),
            (Some(pack("v0.9.0")), "v0.8.0"),
            (Some(pack("v0.8.0")), "v0.9.0"),
            (Some(pack("v0.8.0")), "v0.6.3"),
            (Some(mixed), "v0.8.0"),
            (None, "v0.8.0"),
        ] {
            let label = format!("{manifest:?} on {runtime}");
            let d = setup(manifest)?;
            let notice = check_and_quarantine_shader_replace(d.path(), runtime)?
                .unwrap_or_else(|| panic!("{label} must quarantine"));
            assert_eq!(notice.dxil_count, 1, "{label}");
            assert!(!d.path().join("bin/shader-replace").exists(), "{label}");
            assert!(
                notice.quarantined_to.join("abc123.dxil").is_file(),
                "{label}"
            );
        }

        let d = setup(Some(pack("v0.8.0")))?;
        fs::write(d.path().join("bin/shader-replace/old_v07.dxil"), b"stale")?;
        let notice = check_and_quarantine_shader_replace(d.path(), "v0.8.0")?.unwrap();
        assert_eq!(notice.dxil_count, 2);
        assert!(notice.reason.contains("unlisted"), "{}", notice.reason);
        Ok(())
    }

    #[test]
    fn legacy_settings_resolution_exceeding_primary_monitor_resets_to_match_monitor() -> Result<()>
    {
        let hw_1440p = discover::Hardware {
            monitors: vec![discover::MonitorInfo {
                index: 1,
                device: r"\\.\DISPLAY1".into(),
                name: "Primary 1440p".into(),
                width: 2560,
                height: 1440,
                refresh: 144,
                primary: true,
                hdr_capable: Some(false),
            }],
            ..Default::default()
        };

        // 4K settings.ini on a 1440p monitor resets to match_monitor with a migration warning,
        // and retired frame_generator=skodar migrates to dlss.
        let d1 = tempfile::tempdir()?;
        fs::create_dir_all(d1.path().join("data/1234ABCD"))?;
        fs::write(
            d1.path().join("data/1234ABCD/settings.ini"),
            "[picture]\nresolution = 3840x2160\nframe_generator = skodar\n",
        )?;
        let (cfg1, rep1) = migrate_from_legacy_with_hardware(d1.path(), false, Some(&hw_1440p))?;
        assert_eq!(cfg1.display.resolution, "match_monitor");
        assert_eq!(cfg1.graphics.frame_generator, "dlss");
        assert!(
            rep1.warnings.iter().any(|w| w.contains("3840x2160")
                && w.contains("2560x1440")
                && w.contains("match_monitor")),
            "{:?}",
            rep1.warnings
        );

        // 1080p settings.ini on a 1440p monitor is preserved as 1920x1080.
        let d2 = tempfile::tempdir()?;
        fs::create_dir_all(d2.path().join("data/1234ABCD"))?;
        fs::write(
            d2.path().join("data/1234ABCD/settings.ini"),
            "[picture]\nresolution = 1920x1080\n",
        )?;
        let (cfg2, rep2) = migrate_from_legacy_with_hardware(d2.path(), false, Some(&hw_1440p))?;
        assert_eq!(cfg2.display.resolution, "1920x1080");
        assert!(!rep2.warnings.iter().any(|w| w.contains("match_monitor")));
        Ok(())
    }

    #[test]
    fn existing_config_normalizes_missing_shader_replace_and_warns_on_env_ini() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::write(root.join("lmb.toml"), "[graphics]\nshader_replace = \"on\"\n")?;
        fs::write(root.join("env.ini"), "LARP_MOUSE_CAMERA=off\n")?;

        let (cfg, report) = migrate_if_needed(root)?;
        assert_eq!(cfg.graphics.shader_replace, "auto");
        assert!(report.shader_replace_normalized);
        assert!(report.ignored_env_ini);
        assert!(report.warnings.iter().any(|w| w == IGNORED_ENV_INI_WARNING));
        let reloaded = store::load_lmb(root)?;
        assert_eq!(reloaded.graphics.shader_replace, "auto");

        // When bin/shader-replace contains a .dxil file, shader_replace = "on" is kept.
        let d2 = tempfile::tempdir()?;
        let r2 = d2.path();
        fs::create_dir_all(r2.join("bin/shader-replace"))?;
        fs::write(r2.join("bin/shader-replace/test.dxil"), b"dxil")?;
        fs::write(r2.join("lmb.toml"), "[graphics]\nshader_replace = \"on\"\n")?;
        let (cfg2, rep2) = migrate_if_needed(r2)?;
        assert_eq!(cfg2.graphics.shader_replace, "on");
        assert!(!rep2.shader_replace_normalized);
        assert!(!rep2.ignored_env_ini);
        Ok(())
    }
}
