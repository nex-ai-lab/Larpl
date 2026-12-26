pub(crate) const MENU_VARS: [(&str, &str, fn(&str) -> Option<&'static str>); 16] = [
    ("controls", "LARP_CONTROLS", |v| match v {
        "mnk" => Some("mnk"),
        "pad" => Some("pad"),
        _ => None,
    }),
    ("prompts", "LARP_PROMPTS", |v| match v {
        "xbox" => Some("xbox"),
        "playstation" => Some("playstation"),
        "keys" => Some("keys"),
        "steam" => Some("steam"),
        _ => None,
    }),
    ("ds_triggers", "LARP_DS_TRIGGERS", |v| match v {
        "0" => Some("0"),
        "1" => Some("1"),
        _ => None,
    }),
    ("mfg_unlocker", "LARP_MFG_UNLOCKER", |v| match v {
        "1" => Some("1"),
        "0" => Some("0"),
        _ => None,
    }),
    ("fg_backend", "LARP_FG_BACKEND", |v| (v == "streamline").then_some("streamline")),
    ("perf_overlay", "LARP_PERF_OVERLAY", |v| match v {
        "mini" => Some("mini"),
        "1" | "medium" => Some("medium"),
        _ => None,
    }),
    ("advisor", "LARP_NO_ADVISOR", |v| (v == "0").then_some("1")),
    ("stretch", "LARP_STRETCH", |v| (v == "1").then_some("1")),
    ("display_mode", "LARP_DISPLAY_MODE", |v| match v {
        "borderless" => Some("borderless"),
        "fullscreen" => Some("fullscreen"),
        "windowed" => Some("windowed"),
        _ => None,
    }),
    ("perf_overlay_style", "LARP_PERF_OVERLAY_STYLE", |v| match v {
        "classic" | "v063" | "v0.6.3" | "legacy" => Some("classic"),
        "modern" => Some("modern"),
        _ => None,
    }),
    ("panel_corner", "LARP_PANEL_CORNER", |v| match v {
        "top-left" | "top_left" => Some("top-left"),
        "top-center" | "top_center" => Some("top-center"),
        "top-right" | "top_right" => Some("top-right"),
        "bottom-left" | "bottom_left" => Some("bottom-left"),
        "bottom-right" | "bottom_right" => Some("bottom-right"),
        _ => None,
    }),
    ("shader_toast", "LARP_SHADER_TOAST", |v| match v {
        "0" | "off" | "false" => Some("0"),
        "1" | "on" | "true" => Some("1"),
        _ => None,
    }),
    ("panel_opacity", "LARP_PANEL_OPACITY", |v| match v {
        "0" => Some("0"),
        "25" => Some("25"),
        "75" => Some("75"),
        "100" => Some("100"),
        _ => None,
    }),
    ("panel_small_detail", "LARP_PANEL_SMALL_DETAIL", |v| (v == "0").then_some("0")),
    ("panel_scale", "LARP_PANEL_SCALE", |v| match v {
        "50" => Some("50"),
        "60" => Some("60"),
        "70" => Some("70"),
        "80" => Some("80"),
        "90" => Some("90"),
        "110" => Some("110"),
        "120" => Some("120"),
        "130" => Some("130"),
        "140" => Some("140"),
        "150" => Some("150"),
        _ => None,
    }),
    ("panel_color", "LARP_PANEL_COLOR", |v| match v {
        "plum" => Some("plum"),
        "graphite" => Some("graphite"),
        "navy" => Some("navy"),
        "petrol" => Some("petrol"),
        "forest" => Some("forest"),
        "wine" => Some("wine"),
        "violet" => Some("violet"),
        "brown" => Some("brown"),
        "midnight" => Some("midnight"),
        _ => None,
    }),
];

fn saved_switch(value: &str) -> Option<&'static str> {
    match value { "0" => Some("0"), "1" => Some("1"), _ => None }
}

const SHEET_VARS: [(&str, &str, fn(&str) -> Option<&'static str>); 10] = [
    ("fg_camera", "LARP_FG_CAMERA", |v| match v {
        "projection" => Some("projection"),
        "real" | "synced" | "gpu" | "auto" | "default" => Some("real"),
        _ => None,
    }),
    ("vsync", "LARP_VSYNC", saved_switch),
    ("vignette", "LARP_VIGNETTE", saved_switch),
    ("ds_haptics", "LARP_DS_HAPTICS", saved_switch),
    ("rt_gi_ultra", "LARP_RT_GI_ULTRA", saved_switch),
    ("hdr", "LARP_HDR", |v| (v == "1").then_some("1")),
    ("rt_ultra", "LARP_RT_ULTRA", |v| match v {
        "crisp" => Some("crisp"),
        "max" => Some("max"),
        "auto" => Some("auto"),
        _ => None,
    }),
    ("dlss_preset", "LARP_DLSS_PRESET", |v| {
        larp_hle::settings::lmb_config::dlss_preset_choice(v).filter(|p| !p.is_empty())
    }),
    ("frame_warp", "LARP_FRAME_WARP", |v| (v == "on").then_some("on")),
    ("dlss_nr", "LARP_DLSS_NR", |v| (v == "1").then_some("1")),
];

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `larp_hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Run before startup probes, mods and the title.
const PT_VARS: [&str; 5] = [
    "LARP_PT_LITE", "LARP_PT_ENABLE_GI", "LARP_PT_ENABLE_GUIDE_FILL",
    "LARP_PT_ENABLE_SUN", "LARP_PT_GI_BOUNCE_STRENGTH",
];

const PIPELINE_VARS: [&str; 16] = [
    "LARP_UPSCALER",
    "LARP_DLSS_RR",
    "LARP_FG_BACKEND",
    "LARP_FRAME_GENERATOR",
    "LARP_XESS_FG",
    "LARP_FRAME_GENERATION",
    "LARP_MFG_UNLOCKER",
    "LARP_SM86_FG",
    "LARP_SM86_FG_ENGINE",
    "LARP_SM86_FG_HUD",
    "LARP_REFLEX",
    "LARP_FRAME_WARP",
    "LARP_FRAME_WARP_WITH_FG",
    "LARP_DLSS_NR",
    "LARP_DLSS_NR_BUILD",
    "LARP_HDR",
];

fn claim_and_migrate(lmb_path: &Path) {
    use larp_hle::settings::boot;
    match boot::acquire_lock(lmb_path) {
        Ok(boot::Claim::HeldBy(pid)) => {
            println!(
                "settings       {} is in use by larp process {pid}; this session reads it but will not save changes",
                lmb_path.display()
            );
            return;
        }
        Ok(boot::Claim::Owned) => {}
        Err(e) => tracing::warn!("settings: {} not created ({e})", boot::lock_path(lmb_path).display()),
    }
    match boot::migrate_file(lmb_path) {
        Ok(Some(report)) => {
            println!(
                "settings       {} moved to the shared layout ({} keys moved, {} duplicates dropped); the original is {}",
                lmb_path.display(),
                report.moved_keys.len(),
                report.removed_duplicates.len(),
                boot::backup_path(lmb_path).display()
            );
            if report.removed_retired.iter().any(|key| key.ends_with(".pt_gi_only")) {
                tracing::info!("settings: standalone path traced GI is disabled in this release; the saved pt_gi_only was removed");
            }
        }
        Ok(None) => {}
        Err(e) => tracing::warn!("settings: {} not migrated ({e})", lmb_path.display()),
    }
}

fn enforce_pipeline_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn should_enforce_pipeline(bench: bool, enforce_flag: Option<&str>) -> bool {
    !bench || enforce_pipeline_flag(enforce_flag)
}

fn apply_pipeline(
    doc: &larp_hle::settings::lmb_config::LmbDocument,
    overridden: std::collections::BTreeSet<String>,
    bench: bool,
    enforce_pipeline: bool,
    probe_caps: impl FnOnce(&Path) -> larp_hle::settings::boot::SystemCaps,
) {
    use larp_hle::settings::boot;
    let exe_dir = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf)).unwrap_or_default();
    let caps = probe_caps(&exe_dir);
    let canonical = doc.canonical_doc();
    let (_, effective) = boot::resolve(&canonical, caps, overridden.clone());
    let receipt = effective.format_boot_receipt();
    tracing::info!("{receipt}");
    for line in receipt.lines() {
        println!("settings       {line}");
    }
    larp_hle::settings::audit::arm(bench);
    if bench && !enforce_pipeline {
        return;
    }
    let nr_override = boot::nr_override_dir();
    let env = boot::pipeline_env(&effective, &exe_dir, nr_override.as_deref());
    for key in PT_VARS {
        if !overridden.contains(key) && boot::pipeline_value(key).is_some() {
            unsafe { std::env::remove_var(key) };
        }
    }
    for (var, value) in env.into_iter().chain(boot::path_tracing_env(&canonical, &effective)) {
        if overridden.contains(var) {
            continue;
        }
        unsafe { std::env::set_var(var, &value) };
        larp_hle::settings::set_by_menu(var);
        boot::note_pipeline_var(var);
        if PT_VARS.contains(&var) {
            larp_gpu::pt::note_profile_var(var);
        }
        println!("settings       pipeline: {var}={value}");
    }
}

pub fn menu_choices(exe: &Path, stream: Option<u64>, card: Option<u64>) -> (Option<u64>, Option<u64>) {
    menu_choices_with_probe(exe, stream, card, larp_hle::settings::boot::probe_caps)
}

fn menu_choices_with_probe(
    exe: &Path,
    stream: Option<u64>,
    card: Option<u64>,
    probe_caps: impl FnOnce(&Path) -> larp_hle::settings::boot::SystemCaps,
) -> (Option<u64>, Option<u64>) {
    let clean_launch = crate::mods::latch_clean_launch();
    let bench = larp_gpu::overlay::ingame::bench_mode(std::env::vars());
    if let Some(lmb_path) = larp_hle::settings::lmb_config::active_path() {
        let inherited: std::collections::BTreeSet<String> = PIPELINE_VARS
            .iter()
            .chain(PT_VARS.iter().filter(|var| larp_hle::settings::boot::pipeline_value(var).is_none()))
            .filter(|var| std::env::var_os(var).is_some())
            .map(|var| (*var).to_owned())
            .collect();
        claim_and_migrate(&lmb_path);
        let doc = match larp_hle::settings::lmb_config::LmbDocument::load_file(&lmb_path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                larp_hle::settings::lmb_config::LmbDocument::new()
            }
            Err(e) => {
                tracing::warn!("settings: {} not read ({e})", lmb_path.display());
                larp_hle::settings::lmb_config::LmbDocument::new()
            }
        };
        let mut ach_cfg = larp_hle::settings::lmb_config::read_achievements_config(&doc);
        if larp_hle::achievements::apply_env_override(
            &mut ach_cfg,
            std::env::var("LARP_ACHIEVEMENTS").ok().as_deref(),
        ) {
            larp_hle::settings::record_override("LARP_ACHIEVEMENTS");
            println!("settings       override: LARP_ACHIEVEMENTS={}", u8::from(ach_cfg.enabled));
        }
        larp_hle::achievements::set_config(ach_cfg);
        let enforce_pipeline = should_enforce_pipeline(bench, std::env::var("LARP_ENFORCE_PIPELINE").ok().as_deref());
        let mut plan = larp_hle::settings::lmb_config::build_startup_plan(&doc, bench && !enforce_pipeline);
        if clean_launch {
            plan.overrides.retain(|(var, _)| !crate::mods::clean_launch_owns(var));
        }
        // The launcher can already have exported an explicit override. Preserve
        // its ownership when the environment resolver correctly skips a duplicate.
        for (key, value) in &plan.overrides {
            if value.as_ref().is_some_and(|v| std::env::var(key).as_ref() == Ok(v)) {
                larp_hle::settings::record_override(key);
            }
        }
        let mut applied_lmb_vars: Vec<String> = Vec::new();
        for change in plan.resolve(|var| std::env::var_os(var).is_some()) {
            match change {
                larp_hle::settings::lmb_config::StartupEnv::Unset(k) => {
                    larp_hle::settings::record_override(&k);
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::remove_var(&k) };
                    println!("settings       override: unset {k}");
                }
                larp_hle::settings::lmb_config::StartupEnv::Override(k, val) => {
                    larp_hle::settings::record_override(&k);
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::set_var(&k, &val) };
                    println!("settings       override: {k}={val}");
                    applied_lmb_vars.push(k);
                }
                larp_hle::settings::lmb_config::StartupEnv::Menu(var, val) => {
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::set_var(var, &val) };
                    larp_hle::settings::set_by_menu(var);
                    applied_lmb_vars.push(var.to_owned());
                    println!("settings       lmb.toml: {var}={val}");
                }
            }
        }
        if !applied_lmb_vars.is_empty() {
            larp_gpu::bug_bundle::note_lmb_vars(applied_lmb_vars);
        }
        if plan.heatwave_off {
            larp_gpu::pipeline::set_heatwave_enabled(false);
        }
        let pacing = std::env::var("LARP_FRAME_PACING").ok();
        if plan.auto_vrr
            && !plan.clears("LARP_FRAME_PACING")
            && pacing.is_none_or(|value| value.trim().eq_ignore_ascii_case("auto"))
        {
            larp_gpu::frame::start_auto_vrr();
        }
        let mut overridden = inherited;
        overridden.extend(plan.overrides.iter().map(|(key, _)| key.clone()));
        apply_pipeline(&doc, overridden, bench, enforce_pipeline, probe_caps);
        larp_hle::settings::prime_frame_generation();
        return (stream.or(plan.stream_budget_mb), card.or(plan.card_budget_mb));
    }

    let mut ach_cfg = larp_hle::achievements::AchievementsConfig::default();
    if larp_hle::achievements::apply_env_override(
        &mut ach_cfg,
        std::env::var("LARP_ACHIEVEMENTS").ok().as_deref(),
    ) {
        larp_hle::settings::record_override("LARP_ACHIEVEMENTS");
        larp_hle::achievements::set_config(ach_cfg);
        println!("settings       override: LARP_ACHIEVEMENTS={}", u8::from(ach_cfg.enabled));
    }

    let Ok(cfg) = larp_core::Config::load() else { return (stream, card) };
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title.id)) else { return (stream, card) };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| larp_hle::settings::menu_value(&settings, key);
    for (key, var, to) in MENU_VARS.into_iter().chain(SHEET_VARS) {
        if !menu_sets(key, std::env::var_os(var).is_some(), bench) {
            continue;
        }
        if let Some(to) = value(key).as_deref().and_then(to) {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(var, to) };
            larp_hle::settings::set_by_menu(var);
            println!("settings       menu: {var}={to}");
        }
    }
    if value("fg_backend").as_deref() == Some("mvfg")
        && std::env::var_os("LARP_FG_BACKEND").is_none()
        && std::env::var_os("LARP_FRAME_GENERATOR").is_none()
    {
        // SAFETY: single-threaded startup before worker threads spawn.
        unsafe { std::env::set_var("LARP_FRAME_GENERATOR", "mvfg") };
        larp_hle::settings::set_by_menu("LARP_FRAME_GENERATOR");
        larp_hle::settings::boot::note_pipeline_var("LARP_FRAME_GENERATOR");
    }
    if std::env::var("LARP_FRAME_GENERATOR").as_deref() == Ok("mvfg") {
        if std::env::var_os("LARP_FG_BACKEND").is_none() {
            // SAFETY: single-threaded startup before worker threads spawn.
            unsafe { std::env::set_var("LARP_FG_BACKEND", "mvfg") };
            larp_hle::settings::set_by_menu("LARP_FG_BACKEND");
        }
        if std::env::var_os("LARP_FRAME_GENERATION").is_none()
            && let Some(multiplier) = value("frame_generation")
            && matches!(
                multiplier.as_str(),
                "off" | "2x" | "3x" | "4x" | "5x" | "6x"
            )
        {
            // SAFETY: single-threaded startup before worker threads spawn.
            unsafe { std::env::set_var("LARP_FRAME_GENERATION", &multiplier) };
            larp_hle::settings::set_by_menu("LARP_FRAME_GENERATION");
        }
        larp_hle::settings::prime_frame_generation();
    }
    let budget = |key: &str| value(key).and_then(|v| crate::parse_budget_mb(&v).ok());
    (stream.or_else(|| budget("stream_budget")), card.or_else(|| budget("card_budget")))
}

fn menu_sets(key: &str, in_env: bool, bench: bool) -> bool {
    !in_env && !(bench && matches!(key, "perf_overlay" | "hdr" | "rt_ultra" | "dlss_preset" | "frame_warp" | "dlss_nr" | "vsync" | "vignette" | "ds_haptics" | "rt_gi_ultra"))
}
