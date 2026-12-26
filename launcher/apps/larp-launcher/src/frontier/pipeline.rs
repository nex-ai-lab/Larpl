use super::*;
use larp_settings_core::{
    pipeline::{
        self, EffectivePipeline, FeatureStatus, FeatureTruth, FgMultiplier, FixPatch, LatencyMode,
        MfgUnlocker, NvidiaArch, PipelineIntent, RawHardwareProbe, SystemCaps, Upscaler,
    },
    registry::{Backend, SettingDef, SettingId, setting},
    toml::LmbDoc,
};

pub fn override_names(def: &SettingDef) -> impl Iterator<Item = &str> {
    use SettingId::*;
    let aliases: &[&str] = match def.id {
        RayReconstruction => &["LARP_DLSS_RR"],
        FgBackend => &["LARP_FRAME_GENERATOR", "LARP_XESS_FG"],
        FgMultiplier => &["LARP_XESS_FG"],
        LatencyMode => &["LARP_FRAME_WARP"],
        FrameRate => &["LARP_FRAME_RATE"],
        SyncInterval => &["LARP_SYNC_INTERVAL"],
        SoftShadows => &["LARP_SOFT_SHADOWS_LOW"],
        Monitor => &["LARP_MONITOR"],
        Movies => &["LARP_MOVIES"],
        LowMemory => &["LARP_LOW_MEMORY"],
        PrewarmTier => &["LARP_PREWARM_TIER"],
        CompileSpeed => &["LARP_PIPELINE_WORKERS"],
        VramLimit => &["LARP_VRAM_LIMIT"],
        ShaderReplace => &["LARP_SHADER_REPLACE"],
        UiHalf => &["LARP_UI_HALF"],
        _ => &[],
    };
    let backend = match def.backend {
        Backend::Engine(name) if name.starts_with("LARP_") => Some(name),
        _ => None,
    };
    backend.into_iter().chain(aliases.iter().copied())
}

pub fn override_for<'a>(def: &SettingDef, overrides: &'a Map<String>) -> Option<&'a str> {
    override_names(def).find_map(|name| {
        overrides
            .keys()
            .find(|key| key.trim().eq_ignore_ascii_case(name))
            .map(String::as_str)
    })
}

fn environment(overrides: &Map<String>, name: &str) -> Option<String> {
    overrides
        .iter()
        .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
}

fn override_path(root: &Path, overrides: &Map<String>, name: &str) -> Option<PathBuf> {
    if let Some((_, value)) = overrides
        .iter()
        .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
    {
        let value = value.trim();
        return (!value.is_empty()).then(|| root.join(value));
    }
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(|value| root.join(value))
}

/// Overlay explicit environment settings on a temporary document using the canonical core resolver.
pub fn pipeline_intent(doc: &LmbDoc, overrides: &Map<String>) -> PipelineIntent {
    pipeline::resolve_pipeline_intent(doc, |name| {
        overrides
            .iter()
            .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
    })
}

fn rtx_arch(hw: &discover::Hardware) -> Option<NvidiaArch> {
    match hw.arch_name() {
        "blackwell" => Some(NvidiaArch::Blackwell50),
        "ada" => Some(NvidiaArch::Ada40),
        "ampere" => Some(NvidiaArch::Ampere30),
        "turing" => Some(NvidiaArch::Turing20),
        _ => None,
    }
}

pub fn system_caps(root: &Path, hw: &discover::Hardware, cfg: &LmbConfig) -> SystemCaps {
    let monitor = environment(&cfg.overrides, "LARP_MONITOR");
    let monitor = monitor.as_deref().unwrap_or(&cfg.display.monitor);
    let streamline_override = override_path(root, &cfg.overrides, "LARP_STREAMLINE_DIR");
    let dlss_override = override_path(root, &cfg.overrides, "LARP_DLSS_PATH");
    let nr_override = override_path(root, &cfg.overrides, "LARP_DLSS_NR_PATH")
        .or_else(|| override_path(root, &cfg.overrides, "LARP_DLSS_NR_DIR"));
    let xess_override = override_path(root, &cfg.overrides, "LARP_XESS_PATH");
    let mut dlls = pipeline::probe_install_dlls_with_overrides(
        &root.join("bin"),
        streamline_override.as_deref(),
        dlss_override.as_deref(),
        nr_override.as_deref(),
        xess_override.as_deref(),
    );
    if let Some(dll) = override_path(root, &cfg.overrides, "LARP_SM86_FG_DLL") {
        dlls.has_sm86_fg_dll = dll.is_file();
    }
    pipeline::normalize_caps(&RawHardwareProbe {
        vendor_id: hw.vendor,
        nvidia_arch: rtx_arch(hw),
        vram_mib: hw
            .dedicated_mib
            .and_then(|v| v.try_into().ok())
            .unwrap_or_default(),
        hags_registry_value: hw.hags_enabled,
        is_windows_11_or_newer: hw.is_windows_11_or_newer,
        dlls,
        hdr_capable: hw.selected_hdr_capable(monitor),
        vrr_capable: hw.vrr_supported,
        refresh_hz: hw.selected_refresh(monitor),
    })
}

pub fn effective_pipeline(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
) -> EffectivePipeline {
    pipeline::resolve_pipeline(
        &pipeline_intent(&cfg.document(), &cfg.overrides),
        &system_caps(root, hw, cfg),
    )
}

pub(super) fn bootstrap_sm86_fg(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
    effective: &EffectivePipeline,
    vars: &mut Map<String>,
) -> Option<String> {
    let intent = pipeline_intent(&cfg.document(), &cfg.overrides);
    if cfg.mods.clean_launch
        || hw.vendor != Some(0x10de)
        || rtx_arch(hw).is_none()
        || effective.sm86_fg.effective != "on"
    {
        return None;
    }
    vars.insert("LARP_SM86_FG".into(), "1".into());
    vars.insert("LARP_MFG_UNLOCKER".into(), "0".into());
    if override_for(setting(SettingId::FgBackend), &cfg.overrides).is_none() {
        vars.insert("LARP_FG_BACKEND".into(), "streamline".into());
    }
    if environment(&cfg.overrides, "LARP_SM86_FG_DLL").is_some() || !crate::sm86_fg::is_installed(root) {
        return None;
    }
    vars.insert(
        "LARP_SM86_FG_DLL".into(),
        crate::sm86_fg::proxy_path(root).to_string_lossy().into_owned(),
    );
    crate::sm86_fg::write_config(
        root,
        &crate::sm86_fg::Sm86Config {
            engine: intent.sm86_fg_engine,
            multiplier: effective.fg_multiplier,
            debug_hud: intent.sm86_fg_hud,
        },
    )
    .err()
    .map(|error| format!("SM86 frame generation is using its previous settings: {error:#}"))
}

pub(super) fn bootstrap_mfg_unlocker(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
    effective: &EffectivePipeline,
    vars: &mut Map<String>,
) {
    // Supply the external proxy's startup flags on RTX cards that need it for 2x and up.
    if !cfg.mods.clean_launch
        && !vars.contains_key("LARP_SM86_FG")
        && hw.vendor == Some(0x10de)
        && matches!(
            rtx_arch(hw),
            Some(NvidiaArch::Ampere30 | NvidiaArch::Turing20)
        )
        && effective.fg_backend == pipeline::FgBackend::DlssStreamline
        && effective.mfg_unlocker.effective == "on"
        && environment(&cfg.overrides, "LARP_MFG_UNLOCKER_DLL").is_none()
        && let Some(proxy) = crate::mfg_unlocker::installed_proxy(root)
    {
        vars.insert("LARP_MFG_UNLOCKER".into(), "1".into());
        vars.insert(
            "LARP_MFG_UNLOCKER_DLL".into(),
            proxy.to_string_lossy().into_owned(),
        );
        if override_for(setting(SettingId::FgBackend), &cfg.overrides).is_none() {
            vars.insert("LARP_FG_BACKEND".into(), "streamline".into());
        }
    }
}

pub(super) fn enforce_clean_launch(vars: &mut Map<String>) {
    for key in ["LARP_SM86_FG_DLL", "LARP_MFG_UNLOCKER_DLL"] {
        vars.remove(key);
    }
    for (key, value) in [
        ("LARP_SM86_FG", "0"),
        ("LARP_MFG_UNLOCKER", "0"),
        ("LARP_NO_MODS", "1"),
    ] {
        vars.insert(key.into(), value.into());
    }
}

pub fn pipeline_features(
    p: &EffectivePipeline,
) -> [(&'static str, &'static str, &FeatureTruth); 9] {
    [
        ("upscaler", "Upscaler", &p.upscaler),
        (
            "ray_reconstruction",
            "Ray Reconstruction",
            &p.ray_reconstruction,
        ),
        ("fg", "Frame generation", &p.frame_gen),
        ("mfg_unlocker", "MFG Unlocker", &p.mfg_unlocker),
        ("sm86_fg", "SM86 frame generation", &p.sm86_fg),
        ("dlss_nr", "DLSS 5 Neural Rendering", &p.dlss5_nr),
        ("latency_mode", "Latency mode", &p.latency),
        ("frame_warp", "Frame Warp", &p.frame_warp),
        ("hdr", "HDR", &p.hdr),
    ]
}

pub(super) fn pipeline_guardrails(pipeline: &EffectivePipeline, cfg: &LmbConfig) -> Vec<Guardrail> {
    pipeline_features(pipeline)
        .into_iter()
        .filter_map(|(id, feature, truth)| {
            if id == "latency_mode" && truth.status == pipeline.frame_warp.status {
                return None;
            }
            let (severity, detail, fix) = match &truth.status {
                FeatureStatus::Blocked { reason, fix } => {
                    (GuardrailSeverity::Conflict, reason.clone(), *fix)
                }
                FeatureStatus::Adjusted { reason } => {
                    (GuardrailSeverity::Warning, reason.clone(), None)
                }
                _ => return None,
            };
            let fixes = fix
                .filter(|patch| {
                    override_for(setting(fix_setting(*patch)), &cfg.overrides).is_none()
                })
                .map(|patch| GuardrailFix {
                    label: format!(
                        "Set {} to {}",
                        setting(fix_setting(patch)).label,
                        fix_label(patch)
                    ),
                    action: GuardrailFixAction::Pipeline(patch),
                })
                .into_iter()
                .collect();
            Some(Guardrail {
                id: id.into(),
                severity,
                title: feature.into(),
                detail,
                fixes,
            })
        })
        .collect()
}

fn fix_setting(patch: FixPatch) -> SettingId {
    use SettingId::*;
    match patch {
        FixPatch::SetUpscaler(_) => Upscaler,
        FixPatch::SetRayReconstruction(_) => RayReconstruction,
        FixPatch::SetFgBackend(_) => FgBackend,
        FixPatch::SetFgMultiplier(_) => FgMultiplier,
        FixPatch::SetMfgUnlocker(_) => MfgUnlocker,
        FixPatch::SetSm86Fg(_) => Sm86Fg,
        FixPatch::SetLatencyMode(_) => LatencyMode,
        FixPatch::SetDlssNr(_) => DlssNr,
        FixPatch::SetHdr(_) => Hdr,
    }
}

fn fix_label(patch: FixPatch) -> String {
    let on_off = |on| if on { "On" } else { "Off" };
    match patch {
        FixPatch::SetUpscaler(value) => match value {
            Upscaler::Off => "Off",
            Upscaler::Dlss => "DLSS",
            Upscaler::Fsr => "FSR",
            Upscaler::DittoSr => "DittoSR",
            Upscaler::Xess => "XeSS",
        },
        FixPatch::SetFgBackend(value) => value.label(),
        FixPatch::SetFgMultiplier(FgMultiplier::Off) => "Off",
        FixPatch::SetFgMultiplier(value) => return value.as_str().replace('x', "×"),
        FixPatch::SetMfgUnlocker(value) => match value {
            MfgUnlocker::Auto => "Auto",
            MfgUnlocker::Off => "Off",
            MfgUnlocker::On => "On",
        },
        FixPatch::SetLatencyMode(value) => match value {
            LatencyMode::Off => "Off",
            LatencyMode::Reflex => "Reflex",
            LatencyMode::ReflexBoost => "Reflex Boost",
            LatencyMode::FrameWarp => "Frame Warp",
        },
        FixPatch::SetRayReconstruction(on)
        | FixPatch::SetSm86Fg(on)
        | FixPatch::SetDlssNr(on)
        | FixPatch::SetHdr(on) => on_off(on),
    }
    .into()
}

pub(super) fn apply_pipeline_fix(cfg: &mut LmbConfig, patch: FixPatch) {
    cfg.edit_document(|doc| {
        let mut intent = PipelineIntent::from_lmb(doc);
        pipeline::apply_fix(&mut intent, &patch);
        let switch = |value| if value { "on" } else { "off" };
        let value = match patch {
            FixPatch::SetUpscaler(_) => intent.upscaler.as_str(),
            FixPatch::SetRayReconstruction(_) => switch(intent.ray_reconstruction),
            FixPatch::SetFgBackend(_) => intent.fg_backend.as_str(),
            FixPatch::SetFgMultiplier(_) => intent.fg_multiplier.as_str(),
            FixPatch::SetMfgUnlocker(_) => intent.mfg_unlocker.as_str(),
            FixPatch::SetSm86Fg(_) => switch(intent.sm86_fg),
            FixPatch::SetLatencyMode(_) => intent.latency_mode.as_str(),
            FixPatch::SetDlssNr(_) => switch(intent.dlss_nr),
            FixPatch::SetHdr(_) => switch(intent.hdr),
        };
        let def = setting(fix_setting(patch));
        doc.set(def.section, def.key, value);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_settings_core::{
        pipeline::{FgBackend, FgMultiplier, GpuVendor, LatencyMode, Upscaler},
        toml::LmbValue,
    };

    #[test]
    fn fixes_name_the_choice_the_way_the_settings_page_does() {
        for (patch, expected) in [
            (FixPatch::SetUpscaler(Upscaler::Fsr), "FSR"),
            (FixPatch::SetUpscaler(Upscaler::Dlss), "DLSS"),
            (FixPatch::SetUpscaler(Upscaler::Xess), "XeSS"),
            (FixPatch::SetFgMultiplier(FgMultiplier::X2), "2×"),
            (FixPatch::SetLatencyMode(LatencyMode::ReflexBoost), "Reflex Boost"),
            (FixPatch::SetHdr(false), "Off"),
        ] {
            assert_eq!(fix_label(patch), expected);
        }
    }

    #[test]
    fn rtx_20_and_30_need_the_mfg_unlocker_from_2x_and_rtx_40_from_3x() {
        use pipeline::{MfgUnlocker, resolve_pipeline};
        let rtx = |nvidia_arch, has_mfg_unlocker_dll| SystemCaps {
            gpu_vendor: GpuVendor::Nvidia,
            nvidia_arch,
            vram_mib: 8192,
            hags_enabled: true,
            has_streamline_dll: true,
            has_dlssg_dll: true,
            has_mfg_unlocker_dll,
            has_sm86_fg_dll: false,
            has_xess_fg_dll: true,
            has_dlss5_fp8: true,
            has_dlss5_fp16: true,
            hdr_capable: true,
            vrr_capable: true,
            refresh_hz: Some(144),
        };
        let ask = |fg_backend, fg_multiplier, mfg_unlocker, latency_mode, caps: &SystemCaps| {
            resolve_pipeline(
                &PipelineIntent {
                    fg_backend,
                    fg_multiplier,
                    mfg_unlocker,
                    latency_mode,
                    ..PipelineIntent::default()
                },
                caps,
            )
        };
        let reflex = LatencyMode::Reflex;
        for arch in [NvidiaArch::Ampere30, NvidiaArch::Turing20] {
            let with_dll = rtx(arch, true);
            let bare = rtx(arch, false);
            for multiplier in [FgMultiplier::X2, FgMultiplier::X3, FgMultiplier::X4] {
                let automatic = ask(FgBackend::Auto, multiplier, MfgUnlocker::Auto, reflex, &with_dll);
                assert_eq!(automatic.fg_backend, FgBackend::Fsr, "{arch:?}");
                assert_eq!(automatic.mfg_unlocker.effective, "off", "{arch:?} {multiplier:?}");

                for (backend, unlocker) in [
                    (FgBackend::Auto, MfgUnlocker::On),
                    (FgBackend::DlssStreamline, MfgUnlocker::Auto),
                ] {
                    let on = ask(backend, multiplier, unlocker, reflex, &with_dll);
                    assert_eq!(on.fg_backend, FgBackend::DlssStreamline, "{arch:?}");
                    assert_eq!(on.fg_multiplier, multiplier, "{arch:?}");
                    assert_eq!(
                        on.mfg_unlocker.effective, "on",
                        "{arch:?} {backend:?} {unlocker:?} {multiplier:?}"
                    );
                }
            }

            for (latency, caps) in [(reflex, &bare), (LatencyMode::FrameWarp, &with_dll)] {
                let auto = ask(
                    FgBackend::Auto,
                    FgMultiplier::X2,
                    MfgUnlocker::Auto,
                    latency,
                    caps,
                );
                assert_eq!(auto.fg_backend, FgBackend::Fsr, "{arch:?} {latency:?}");
                assert_eq!(auto.fg_multiplier, FgMultiplier::X2);
                assert_eq!(auto.mfg_unlocker.effective, "off");
            }
            for (multiplier, unlocker, caps) in [
                (FgMultiplier::X2, MfgUnlocker::Auto, &bare),
                (FgMultiplier::X3, MfgUnlocker::Auto, &bare),
                (FgMultiplier::X2, MfgUnlocker::On, &bare),
                (FgMultiplier::X2, MfgUnlocker::Off, &with_dll),
            ] {
                let blocked = ask(
                    FgBackend::DlssStreamline,
                    multiplier,
                    unlocker,
                    reflex,
                    caps,
                );
                assert_eq!(
                    blocked.fg_backend,
                    FgBackend::Off,
                    "{arch:?} {multiplier:?}"
                );
                assert_eq!(blocked.fg_multiplier, FgMultiplier::Off);
                assert_ne!(blocked.mfg_unlocker.effective, "on");
                assert!(
                    matches!(
                        blocked.frame_gen.status,
                        FeatureStatus::Blocked {
                            fix: Some(FixPatch::SetFgMultiplier(FgMultiplier::Off)),
                            ..
                        }
                    ),
                    "{arch:?} {multiplier:?} {unlocker:?}: {:?}",
                    blocked.frame_gen
                );
            }
        }

        let ada = rtx(NvidiaArch::Ada40, true);
        let native = ask(
            FgBackend::DlssStreamline,
            FgMultiplier::X2,
            MfgUnlocker::Auto,
            reflex,
            &ada,
        );
        assert_eq!(native.fg_backend, FgBackend::DlssStreamline);
        assert_eq!(native.mfg_unlocker.effective, "off");
        let unlocked = ask(
            FgBackend::DlssStreamline,
            FgMultiplier::X3,
            MfgUnlocker::Auto,
            reflex,
            &ada,
        );
        assert_eq!(unlocked.mfg_unlocker.effective, "on");
    }

    #[test]
    fn clean_launch_outranks_every_proxy_override() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        crate::sm86_fg::fake_install(root);
        let requested = [
            ("LARP_SM86_FG", "1"),
            ("LARP_SM86_FG_DLL", "custom/version.dll"),
            ("LARP_MFG_UNLOCKER", "1"),
            ("LARP_MFG_UNLOCKER_DLL", "custom/winmm.dll"),
            ("LARP_NO_MODS", "0"),
        ];
        let host = Host {
            gpu: discover::Hardware {
                vendor: Some(0x10de),
                gpu: Some("GeForce RTX 3080".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let resolve = |clean, spell: fn(&str) -> String, blank: bool| -> Result<_> {
            let mut cfg = LmbConfig::default();
            cfg.mods.clean_launch = clean;
            cfg.overrides = requested
                .iter()
                .map(|(key, value)| {
                    let value = if blank { "" } else { value };
                    (spell(key), value.to_owned())
                })
                .collect();
            let (vars, _) = v07_env(root, &cfg, &host)?;
            Ok(requested.map(|(key, _)| vars.get(key).cloned()))
        };
        let on = Some("1".to_owned());
        let off = Some("0".to_owned());
        let modded = requested.map(|(_, value)| Some(value.to_owned()));
        assert_eq!(resolve(false, str::to_owned, false)?, modded);
        let clean = [off.clone(), None, off, None, on];
        for spell in [str::to_owned, |key: &str| format!(" {} ", key.to_lowercase())] {
            for blank in [false, true] {
                assert_eq!(resolve(true, spell, blank)?, clean);
            }
        }
        Ok(())
    }

    #[test]
    fn unknown_hags_uses_the_windows_build_default() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = LmbConfig::default();
        let mut hw = discover::Hardware::default();
        assert!(!system_caps(dir.path(), &hw, &cfg).hags_enabled);
        hw.is_windows_11_or_newer = true;
        assert!(system_caps(dir.path(), &hw, &cfg).hags_enabled);
        hw.hags_enabled = Some(false);
        assert!(!system_caps(dir.path(), &hw, &cfg).hags_enabled);
        Ok(())
    }

    #[test]
    fn ada_has_builtin_mfg_and_only_bin_mfg_paths_are_detected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = LmbConfig::default();
        let mut hw = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("GeForce RTX 4090".into()),
            ..Default::default()
        };
        assert!(system_caps(dir.path(), &hw, &cfg).has_mfg_unlocker_dll);
        hw.gpu = Some("GeForce RTX 3090".into());
        assert!(!system_caps(dir.path(), &hw, &cfg).has_mfg_unlocker_dll);
        for relative in [
            "bin/mfg/winmm.dll",
            "bin/mfg/MFGUnlocker.dll",
            "bin/MFGUnlocker.dll",
            "bin/winmm.dll",
            "mods/MFGUnlocker.dll",
        ] {
            let file = dir.path().join(relative);
            fs::create_dir_all(file.parent().unwrap())?;
            fs::write(&file, [])?;
            assert!(
                system_caps(dir.path(), &hw, &cfg).has_mfg_unlocker_dll,
                "{relative}"
            );
            fs::remove_file(file)?;
        }
        // Root-level mfg/ is intentionally NOT probed by the canonical bin/ layout.
        for ignored in ["mfg/winmm.dll", "mfg/MFGUnlocker.dll"] {
            let file = dir.path().join(ignored);
            fs::create_dir_all(file.parent().unwrap())?;
            fs::write(&file, [])?;
            assert!(
                !system_caps(dir.path(), &hw, &cfg).has_mfg_unlocker_dll,
                "{ignored} must not be probed"
            );
            fs::remove_file(file)?;
        }
        Ok(())
    }

    #[test]
    fn dlss_nr_standard_is_fp16_and_overrides_support_both_builds() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut cfg = LmbConfig::default();
        let hw = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("GeForce RTX 4090".into()),
            dedicated_mib: Some(24 * 1024),
            ..Default::default()
        };
        cfg.graphics.dlss_nr = true;
        let standard = root.join("bin/dlssnr/standard/nvngx_dlssnr.dll");
        fs::create_dir_all(standard.parent().unwrap())?;
        fs::write(&standard, [])?;
        let caps = system_caps(root, &hw, &cfg);
        assert!(caps.has_dlss5_fp16 && !caps.has_dlss5_fp8);
        assert_eq!(
            effective_pipeline(root, &cfg, &hw).dlss5_nr.effective,
            "fp16"
        );
        assert_eq!(
            crate::nvidia::find_dlss_nr(root, "fp16")?
                .context("standard DLSS NR model")?
                .canonicalize()?,
            standard.canonicalize()?
        );

        let override_dir = root.join("Custom Model");
        fs::create_dir(&override_dir)?;
        let dll = override_dir.join("nvngx_dlssnr.dll");
        fs::write(&dll, [])?;
        cfg.overrides
            .insert("LARP_DLSS_NR_DIR".into(), "Custom Model".into());
        let caps = system_caps(root, &hw, &cfg);
        assert!(caps.has_dlss5_fp8 && caps.has_dlss5_fp16);
        cfg.overrides.insert(
            "LARP_DLSS_NR_PATH".into(),
            "Custom Model/nvngx_dlssnr.dll".into(),
        );
        assert_eq!(crate::nvidia::dlss_nr_override(root, &cfg), Some(dll));
        Ok(())
    }

    #[test]
    fn display_probes_fail_open_and_streamline_requires_all_five_dlls_including_pcl() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let cfg = LmbConfig::default();
        let mut hw = discover::Hardware::default();
        let streamline = root.join("bin/streamline");
        fs::create_dir_all(&streamline)?;
        fs::write(root.join("bin/nvngx_dlssg.dll"), [])?;
        for dll in [
            "sl.interposer.dll",
            "sl.common.dll",
            "sl.dlss_g.dll",
            "sl.reflex.dll",
        ] {
            fs::write(streamline.join(dll), [])?;
        }
        let caps = system_caps(root, &hw, &cfg);
        assert!(caps.hdr_capable && caps.vrr_capable && caps.has_dlssg_dll);
        assert!(
            !caps.has_streamline_dll,
            "Streamline must stay unavailable until sl.pcl.dll is present"
        );

        hw.monitors.push(discover::MonitorInfo {
            hdr_capable: Some(false),
            ..Default::default()
        });
        hw.vrr_supported = Some(false);
        fs::write(streamline.join("sl.pcl.dll"), [])?;
        let caps = system_caps(root, &hw, &cfg);
        assert!(!caps.hdr_capable && !caps.vrr_capable && caps.has_streamline_dll);
        Ok(())
    }

    #[test]
    fn canonical_vendor_fail_open_turing20_and_env_override_parsing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let cfg = LmbConfig::default();

        // vendor_id == None fails open to NVIDIA Blackwell50.
        let unknown = discover::Hardware::default();
        let caps = system_caps(root, &unknown, &cfg);
        assert_eq!(caps.gpu_vendor, GpuVendor::Nvidia);
        assert_eq!(caps.nvidia_arch, NvidiaArch::Blackwell50);

        // RTX 20 preserves Turing20 (never collapsed into Ampere30).
        let rtx20 = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("NVIDIA GeForce RTX 2080 Ti".into()),
            ..Default::default()
        };
        let caps = system_caps(root, &rtx20, &cfg);
        assert_eq!(caps.gpu_vendor, GpuVendor::Nvidia);
        assert_eq!(caps.nvidia_arch, NvidiaArch::Turing20);


        for gpu in [
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1660 Ti",
            "NVIDIA GeForce GTX 1660 SUPER",
        ] {
            let gtx16 = discover::Hardware {
                vendor: Some(0x10de),
                gpu: Some(gpu.into()),
                ..Default::default()
            };
            let caps = system_caps(root, &gtx16, &cfg);
            assert_eq!(caps.gpu_vendor, GpuVendor::Nvidia, "{gpu}");
            assert_eq!(caps.nvidia_arch, NvidiaArch::Older, "{gpu}");
            let mut wants_rr = LmbConfig::default();
            wants_rr.edit_document(|doc| {
                doc.set("graphics", "upscaler", "dlss");
                doc.set("graphics", "ray_reconstruction", LmbValue::Bool(true));
            });
            let effective = effective_pipeline(root, &wants_rr, &gtx16);
            assert_ne!(effective.upscaler.effective, "dlss", "{gpu}");
            assert_ne!(effective.ray_reconstruction.effective, "on", "{gpu}");
        }

        // Non-NVIDIA zeroes nvidia_arch to None.
        let amd = discover::Hardware {
            vendor: Some(0x1002),
            gpu: Some("AMD Radeon RX 7900 XTX".into()),
            ..Default::default()
        };
        let caps = system_caps(root, &amd, &cfg);
        assert_eq!(caps.gpu_vendor, GpuVendor::Amd);
        assert_eq!(caps.nvidia_arch, NvidiaArch::None);

        // Canonical env-override parsing matches core resolve_pipeline_intent.
        let doc = LmbDoc::new();
        let overrides = Map::from([
            ("LARP_UPSCALER".into(), "0".into()),
            ("LARP_FG_BACKEND".into(), "skodar".into()),
            ("LARP_FRAME_GENERATION".into(), "1".into()),
            ("LARP_FRAME_WARP".into(), "yes".into()),
        ]);
        let intent = pipeline_intent(&doc, &overrides);
        assert_eq!(intent.upscaler, Upscaler::Off);
        assert_eq!(intent.fg_backend, FgBackend::DlssStreamline);
        assert_eq!(intent.fg_multiplier, FgMultiplier::Off);
        assert_eq!(intent.latency_mode, LatencyMode::FrameWarp);

        let overrides = Map::from([
            ("LARP_FG_BACKEND".into(), "sl".into()),
            ("LARP_FRAME_GENERATION".into(), "3".into()),
        ]);
        let intent = pipeline_intent(&doc, &overrides);
        assert_eq!(intent.fg_backend, FgBackend::DlssStreamline);
        assert_eq!(intent.fg_multiplier, FgMultiplier::X3);

        let overrides = Map::from([("LARP_FG_BACKEND".into(), "native".into())]);
        let intent = pipeline_intent(&doc, &overrides);
        assert_eq!(intent.fg_backend, FgBackend::DlssNgx);
        Ok(())
    }

    #[test]
    fn custom_streamline_dir_override_enables_has_streamline_dll() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let custom_sl = root.join("custom-streamline");
        fs::create_dir_all(&custom_sl)?;
        for dll in [
            "sl.interposer.dll",
            "sl.common.dll",
            "sl.dlss_g.dll",
            "sl.reflex.dll",
            "sl.pcl.dll",
        ] {
            fs::write(custom_sl.join(dll), [])?;
        }
        let hw = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("GeForce RTX 5090".into()),
            dedicated_mib: Some(32 * 1024),
            ..Default::default()
        };
        let mut cfg = LmbConfig::default();
        assert!(!system_caps(root, &hw, &cfg).has_streamline_dll);
        cfg.overrides
            .insert("LARP_STREAMLINE_DIR".into(), "custom-streamline".into());
        assert!(system_caps(root, &hw, &cfg).has_streamline_dll);
        Ok(())
    }
}
