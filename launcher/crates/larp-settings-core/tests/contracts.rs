use std::collections::BTreeSet;
use std::fs;

use larp_settings_core::pipeline::*;
use larp_settings_core::presets::*;
use larp_settings_core::registry::*;
use larp_settings_core::toml::*;

#[test]
fn schema_is_unique_and_block_fields_fit_without_aliases() {
    let mut ids = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let mut occupied = [false; BLOCK_SIZE];
    let mut occupy = |offset: usize, kind: BlockKind| {
        for byte in &mut occupied[offset..offset + kind.size()] {
            assert!(!*byte, "overlap at {offset:#x}");
            *byte = true;
        }
    };
    for def in REGISTRY {
        assert!(ids.insert(def.id));
        assert!(keys.insert((def.section, def.key)));
        assert_eq!(setting(def.id).key, def.key);
        assert!(def.accepts(def.default), "invalid default for {}", def.key);
        assert_eq!(
            def.surface == Surface::LauncherOnly,
            def.tab == Tab::PreLaunch
        );
        if let Backend::GameBlock { offset, kind } = def.backend {
            occupy(offset, kind);
        }
    }
    const STARTUP_ONLY: [&str; 14] = [
        "async_compute_enabled",
        "bvh_quality",
        "desired_fps",
        "hair_gpu_memory_budget",
        "map_msaa",
        "rt_directional_shadows",
        "rt_dynamic_shadows",
        "rt_local_shadows",
        "rt_lod_light_shadows",
        "tessellation",
        "texture_quality",
        "transfer_queues_enabled",
        "vrs_enabled",
        "water_tessellation_quality",
    ];
    for key in STARTUP_ONLY {
        assert!(RAW_BLOCK_REGISTRY.iter().any(|raw| raw.key == key), "{key}");
    }
    for raw in RAW_BLOCK_REGISTRY {
        assert!(keys.insert(("raw_block", raw.key)));
        assert!(!raw.choices.is_empty());
        if STARTUP_ONLY.contains(&raw.key) {
            assert_eq!(raw.when, When::Restart, "startup-only raw field {}", raw.key);
        } else {
            assert!(
                matches!(raw.when, When::Live | When::FrameReset),
                "expected Live or FrameReset for {}, got {:?}",
                raw.key,
                raw.when
            );
        }
        occupy(raw.offset, raw.kind);
    }
    assert_eq!(RAW_BLOCK_REGISTRY.len(), 76);
    for (id, offset, kind) in [
        (SettingId::Resolution, 0x654, BlockKind::Resolution),
        (SettingId::DirectionalShadowQuality, 0x4a0, BlockKind::I32),
        (SettingId::LocalShadowQuality, 0x4b8, BlockKind::I32),
        (SettingId::VolumetricsQuality, 0x4d8, BlockKind::I32),
        (SettingId::ReflectionQuality, 0x4c4, BlockKind::I32),
        (SettingId::WaterQuality, 0x4dc, BlockKind::I32),
    ] {
        assert_eq!(setting(id).backend, Backend::GameBlock { offset, kind });
    }
    assert_eq!(
        setting(SettingId::StreamBudget).backend,
        Backend::Engine("--stream-budget")
    );
}

#[test]
fn slash_search_obeys_surface_and_raw_visibility() {
    let hits = |query, raw, surface| search_settings(query, raw, surface);
    assert_eq!(
        hits("/sun quality", false, SurfaceFilter::F10)[0].tier(),
        Tier::Standard
    );
    assert_eq!(
        hits("/neural rendering", false, SurfaceFilter::Launcher)[0].tier(),
        Tier::Experimental
    );
    assert_eq!(
        hits("/decoration texture", true, SurfaceFilter::F10)[0].tier(),
        Tier::RawBlock
    );
    assert!(hits("/decoration texture", false, SurfaceFilter::Launcher).is_empty());
    assert!(
        hits("/monitor", false, SurfaceFilter::F10)
            .iter()
            .all(|hit| hit.key() != "monitor")
    );
    assert!(
        hits("/monitor", false, SurfaceFilter::Launcher)
            .iter()
            .any(|hit| hit.key() == "monitor")
    );
}

fn hardware() -> [SystemCaps; 6] {
    let template = SystemCaps {
        gpu_vendor: GpuVendor::Nvidia,
        nvidia_arch: NvidiaArch::Blackwell50,
        vram_mib: 32768,
        hags_enabled: true,
        has_streamline_dll: true,
        has_dlssg_dll: true,
        has_mfg_unlocker_dll: true,
        has_sm86_fg_dll: true,
        has_xess_fg_dll: true,
        has_dlss5_fp8: true,
        has_dlss5_fp16: true,
        hdr_capable: true,
        vrr_capable: true,
        refresh_hz: Some(144),
    };
    [
        template, // RTX 5090
        SystemCaps {
            nvidia_arch: NvidiaArch::Ada40,
            vram_mib: 16384,
            ..template
        }, // RTX 4080
        SystemCaps {
            nvidia_arch: NvidiaArch::Ampere30,
            vram_mib: 8192,
            ..template
        }, // RTX 3070
        SystemCaps {
            nvidia_arch: NvidiaArch::Turing20,
            vram_mib: 8192,
            ..template
        }, // RTX 2070
        SystemCaps {
            gpu_vendor: GpuVendor::Amd,
            nvidia_arch: NvidiaArch::None,
            vram_mib: 16384,
            ..template
        }, // RX 9070 XT
        SystemCaps {
            gpu_vendor: GpuVendor::Intel,
            nvidia_arch: NvidiaArch::None,
            vram_mib: 12288,
            ..template
        }, // Arc B580
    ]
}

fn features(pipeline: &EffectivePipeline) -> [&FeatureTruth; 9] {
    [
        &pipeline.upscaler,
        &pipeline.ray_reconstruction,
        &pipeline.frame_gen,
        &pipeline.mfg_unlocker,
        &pipeline.sm86_fg,
        &pipeline.dlss5_nr,
        &pipeline.latency,
        &pipeline.frame_warp,
        &pipeline.hdr,
    ]
}

#[test]
fn exhaustive_pipeline_matrix_has_no_silent_noops_or_broken_fixes() {
    let upscalers = [
        Upscaler::Off,
        Upscaler::Dlss,
        Upscaler::Fsr,
        Upscaler::DittoSr,
        Upscaler::Xess,
    ];
    let backends = [
        FgBackend::Auto,
        FgBackend::Off,
        FgBackend::DlssStreamline,
        FgBackend::DlssNgx,
        FgBackend::Fsr,
        FgBackend::Xess,
        FgBackend::Mvfg,
    ];
    let multipliers = [
        FgMultiplier::Off,
        FgMultiplier::X2,
        FgMultiplier::X3,
        FgMultiplier::X4,
        FgMultiplier::X5,
        FgMultiplier::X6,
    ];
    let modes = [
        LatencyMode::Off,
        LatencyMode::Reflex,
        LatencyMode::ReflexBoost,
        LatencyMode::FrameWarp,
    ];
    let mut intent = PipelineIntent::default();
    let mut states = 0;
    let mut fixes = 0;
    let mut sm86_states = 0;
    for hardware in hardware() {
        for mask in [0b1111111, 0b0000000, 0b1011000] {
            let caps = SystemCaps {
                has_streamline_dll: mask & 1 != 0,
                has_dlssg_dll: mask & 2 != 0,
                has_mfg_unlocker_dll: mask & 4 != 0,
                has_xess_fg_dll: mask & 8 != 0,
                has_dlss5_fp8: mask & 16 != 0,
                has_dlss5_fp16: mask & 32 != 0,
                has_sm86_fg_dll: mask & 64 != 0,
                ..hardware
            };
            for upscaler in upscalers {
                intent.upscaler = upscaler;
                for rr in [false, true] {
                    intent.ray_reconstruction = rr;
                    for backend in backends {
                        intent.fg_backend = backend;
                        for mult in multipliers {
                            intent.fg_multiplier = mult;
                            for mode in modes {
                                intent.latency_mode = mode;
                                for nr in [false, true] {
                                    intent.dlss_nr = nr;
                                    // Rotate independent knobs across the full cross product above.
                                    intent.mfg_unlocker =
                                        [MfgUnlocker::Auto, MfgUnlocker::Off, MfgUnlocker::On]
                                            [states % 3];
                                    intent.dlss_nr_build =
                                        [DlssNrBuild::Auto, DlssNrBuild::Fp8, DlssNrBuild::Fp16]
                                            [(states / 11) % 3];
                                    intent.frame_warp_with_fg = states % 5 == 0;
                                    intent.vsync = states % 9 == 0;
                                    intent.sm86_fg = states % 13 < 6;
                                    intent.sm86_fg_engine =
                                        [Sm86FgEngine::Xess, Sm86FgEngine::Dlss][(states / 13) % 2];
                                    intent.frame_rate = if states % 7 == 0 { 60 } else { 0 };
                                    let pipeline = resolve_pipeline(&intent, &caps);
                                    for (index, truth) in
                                        features(&pipeline).into_iter().enumerate()
                                    {
                                        if truth.requested != "off" && truth.effective == "off" {
                                            assert!(
                                                matches!(&truth.status, FeatureStatus::Blocked { reason, .. } if !reason.is_empty()),
                                                "{intent:?} {caps:?} {truth:?}"
                                            );
                                        }
                                        if let FeatureStatus::Blocked { fix: Some(fix), .. } =
                                            &truth.status
                                        {
                                            fixes += 1;
                                            let mut repaired = intent.clone();
                                            apply_fix(&mut repaired, fix);
                                            let pipeline_after_fix =
                                                resolve_pipeline(&repaired, &caps);
                                            let fixed = features(&pipeline_after_fix)[index];
                                            assert!(
                                                !matches!(
                                                    fixed.status,
                                                    FeatureStatus::Blocked { .. }
                                                ),
                                                "{intent:?} {caps:?} {truth:?} still blocked: {fixed:?}"
                                            );
                                        }
                                    }
                                    assert!(
                                        pipeline.ray_reconstruction.effective == "off"
                                            || pipeline.upscaler.effective == "dlss"
                                    );
                                    assert!(
                                        pipeline.dlss5_nr.effective == "off"
                                            || pipeline.upscaler.effective == "dlss"
                                    );
                                    assert!(
                                        pipeline.dlss5_nr.effective != "fp8"
                                            || caps.nvidia_arch == NvidiaArch::Blackwell50
                                                && caps.has_dlss5_fp8
                                    );
                                    assert!(
                                        pipeline.dlss5_nr.effective != "fp16"
                                            || caps.has_dlss5_fp16
                                    );
                                    assert!(
                                        pipeline.frame_warp.effective == "off"
                                            || pipeline.fg_backend == FgBackend::Off
                                            || intent.frame_warp_with_fg
                                    );
                                    if backend == FgBackend::DlssStreamline {
                                        assert!(matches!(
                                            pipeline.fg_backend,
                                            FgBackend::Off | FgBackend::DlssStreamline
                                        ));
                                        if !caps.has_streamline_dll
                                            || !caps.has_dlssg_dll
                                            || caps.gpu_vendor != GpuVendor::Nvidia
                                        {
                                            assert_eq!(pipeline.fg_backend, FgBackend::Off);
                                        }
                                    }
                                    if matches!(
                                        pipeline.fg_backend,
                                        FgBackend::DlssStreamline | FgBackend::DlssNgx
                                    ) {
                                        assert!(matches!(
                                            pipeline.latency.effective.as_str(),
                                            "reflex" | "reflex_boost"
                                        ));
                                    }
                                    if pipeline.sm86_fg.effective == "on" {
                                        assert!(intent.sm86_fg);
                                        assert_eq!(pipeline.fg_backend, FgBackend::DlssStreamline);
                                        assert_eq!(pipeline.mfg_unlocker.effective, "off");
                                        assert!(caps.has_sm86_fg_dll && caps.has_streamline_dll);
                                        assert!(mode != LatencyMode::FrameWarp || intent.frame_warp_with_fg);
                                        assert!(
                                            intent.sm86_fg_engine == Sm86FgEngine::Dlss
                                                || pipeline.fg_multiplier.factor() <= 4
                                        );
                                        sm86_states += 1;
                                    }
                                    if pipeline.mfg_unlocker.effective == "on" {
                                        assert_eq!(pipeline.fg_backend, FgBackend::DlssStreamline);
                                        let minimum = match caps.nvidia_arch {
                                            NvidiaArch::Ada40 => 3,
                                            NvidiaArch::Ampere30 | NvidiaArch::Turing20 => 2,
                                            arch => panic!("unexpected unlocker architecture: {arch:?}"),
                                        };
                                        assert!(pipeline.fg_multiplier.factor() >= minimum);
                                        assert_ne!(mode, LatencyMode::FrameWarp);
                                        assert!(caps.has_mfg_unlocker_dll);
                                    }
                                    states += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(states, 60_480);
    assert!(fixes > 10_000);
    assert!(sm86_states > 0);
}

fn sm86_intent(engine: &str, multiplier: &str) -> PipelineIntent {
    PipelineIntent::from_lmb(&LmbDoc::parse(&format!(
        "[graphics]\nupscaler = 'dlss'\nfg_backend = 'auto'\nfg_multiplier = '{multiplier}'\nsm86_fg = 'on'\nsm86_fg_engine = '{engine}'\n"
    )))
}

#[test]
fn sm86_is_off_by_default_and_changes_nothing_until_it_is_turned_on() {
    let intent = PipelineIntent::default();
    assert!(!intent.sm86_fg && !intent.sm86_fg_hud);
    assert_eq!(intent.sm86_fg_engine, Sm86FgEngine::Xess);
    for caps in hardware() {
        for multiplier in [FgMultiplier::Off, FgMultiplier::X2, FgMultiplier::X6] {
            let intent = PipelineIntent { fg_multiplier: multiplier, ..PipelineIntent::default() };
            let installed = resolve_pipeline(&intent, &caps);
            let missing = resolve_pipeline(&intent, &SystemCaps { has_sm86_fg_dll: false, ..caps });
            assert_eq!(installed, missing);
            assert_eq!(installed.sm86_fg.status, FeatureStatus::Off);
            assert!(!installed.format_boot_receipt().contains("SM86"));
        }
    }
}

#[test]
fn sm86_unlocks_every_rtx_generation_and_caps_only_the_xess_engine() {
    for caps in &hardware()[..4] {
        let caps = SystemCaps { has_mfg_unlocker_dll: false, ..*caps };
        for (engine, requested, expected) in [
            ("xess", "2x", FgMultiplier::X2),
            ("xess", "3x", FgMultiplier::X3),
            ("xess", "4x", FgMultiplier::X4),
            ("xess", "5x", FgMultiplier::X4),
            ("xess", "6x", FgMultiplier::X4),
            ("dlss", "2x", FgMultiplier::X2),
            ("dlss", "3x", FgMultiplier::X3),
            ("dlss", "4x", FgMultiplier::X4),
            ("dlss", "5x", FgMultiplier::X5),
            ("dlss", "6x", FgMultiplier::X6),
        ] {
            let pipeline = resolve_pipeline(&sm86_intent(engine, requested), &caps);
            assert_eq!(pipeline.sm86_fg.status, FeatureStatus::Active);
            assert_eq!(pipeline.fg_backend, FgBackend::DlssStreamline);
            assert_eq!(pipeline.fg_multiplier, expected, "{engine} {requested}");
            assert_eq!(
                matches!(pipeline.frame_gen.status, FeatureStatus::Adjusted { .. }),
                expected.as_str() != requested
            );
            assert!(pipeline.format_boot_receipt().contains("SM86 frame generation: on -> on"));
        }
    }
}

#[test]
fn sm86_guardrails_name_the_missing_requirement() {
    let ready = hardware()[2];
    let reason = |intent: &PipelineIntent, caps: &SystemCaps| {
        let pipeline = resolve_pipeline(intent, caps);
        match pipeline.sm86_fg.status {
            FeatureStatus::Blocked { reason, fix } => {
                assert_eq!(fix, Some(FixPatch::SetSm86Fg(false)));
                reason
            }
            status => panic!("expected a block, got {status:?}"),
        }
    };
    for engine in ["xess", "dlss"] {
        let intent = sm86_intent(engine, "2x");
        assert!(reason(&intent, &hardware()[4]).contains("NVIDIA RTX"));
        assert!(reason(&intent, &SystemCaps { has_sm86_fg_dll: false, ..ready }).contains("bin/sm86"));
        assert!(reason(&intent, &SystemCaps { has_streamline_dll: false, ..ready }).contains("bin/streamline"));
        assert!(reason(&intent, &SystemCaps { hags_enabled: false, ..ready }).contains("HAGS"));
        let other_backend = PipelineIntent { fg_backend: FgBackend::Fsr, ..intent.clone() };
        assert!(reason(&other_backend, &ready).contains("Streamline"));
        assert!(reason(&sm86_intent(engine, "off"), &ready).contains("2x"));
        let mut warp = PipelineIntent { latency_mode: LatencyMode::FrameWarp, ..intent };
        assert!(reason(&warp, &ready).contains("Frame Warp"));
        warp.frame_warp_with_fg = true;
        assert_eq!(resolve_pipeline(&warp, &ready).sm86_fg.status, FeatureStatus::Active);
    }
}

#[test]
fn sm86_and_the_mfg_unlocker_never_run_together() {
    for caps in &hardware()[..4] {
        let mut intent = sm86_intent("dlss", "4x");
        for mode in [MfgUnlocker::Auto, MfgUnlocker::Off, MfgUnlocker::On] {
            intent.mfg_unlocker = mode;
            let pipeline = resolve_pipeline(&intent, caps);
            assert_eq!(pipeline.sm86_fg.effective, "on");
            assert_eq!(pipeline.mfg_unlocker.effective, "off");
            assert_eq!(
                matches!(
                    &pipeline.mfg_unlocker.status,
                    FeatureStatus::Blocked { reason, fix: Some(FixPatch::SetMfgUnlocker(MfgUnlocker::Off)) }
                        if reason.contains("cannot run together")
                ),
                mode == MfgUnlocker::On
            );
        }
        intent.sm86_fg = false;
        intent.mfg_unlocker = MfgUnlocker::On;
        let mfg = resolve_pipeline(&intent, caps);
        assert_eq!(mfg.sm86_fg.effective, "off");
        assert_eq!(mfg.mfg_unlocker.effective == "on", caps.nvidia_arch != NvidiaArch::Blackwell50);
    }
}

#[test]
fn sm86_environment_values_override_the_file_and_are_reported() {
    let doc = LmbDoc::parse("[graphics]\nfg_multiplier = '2x'\nsm86_fg = 'off'\n");
    for (value, expected) in [("1", true), ("on", true), ("TRUE", true), ("0", false), ("off", false), ("junk", false)] {
        let intent = resolve_pipeline_intent(&doc, |name| match name {
            "LARP_SM86_FG" => Some(value.to_owned()),
            "LARP_SM86_FG_ENGINE" => Some("DLSS".to_owned()),
            "LARP_SM86_FG_HUD" => Some("1".to_owned()),
            _ => None,
        });
        assert_eq!(intent.sm86_fg, expected, "{value}");
        assert_eq!(intent.sm86_fg_engine, Sm86FgEngine::Dlss);
        assert!(intent.sm86_fg_hud);
        assert_eq!(
            resolve_pipeline(&intent, &hardware()[2]).sm86_fg.status,
            FeatureStatus::OverriddenByEnv { env_var: "LARP_SM86_FG".to_owned() }
        );
    }
}

#[test]
fn sm86_file_values_are_normalised_and_survive_presets() {
    for (raw, expected) in [("true", "on"), ("1", "on"), ("'on'", "on"), ("false", "off"), ("'no'", "off")] {
        let mut doc = LmbDoc::parse(&format!("[graphics]\nsm86_fg = {raw}\n"));
        migrate_in_place(&mut doc);
        assert_eq!(doc.get("graphics", "sm86_fg").and_then(LmbValue::as_str), Some(expected), "{raw}");
    }
    for id in [SettingId::Sm86Fg, SettingId::Sm86FgEngine, SettingId::Sm86FgHud] {
        assert_eq!(setting(id).preset_scope, PresetScope::UserPersonal);
    }
}

#[test]
fn sm86_probe_needs_every_payload_dll_beside_the_proxy() {
    let root = std::env::temp_dir().join(format!("larp-sm86-probe-{}", std::process::id()));
    let bin = root.join("bin");
    for dll in SM86_FG_DLLS {
        assert!(!probe_install_dlls(&bin, None, None).has_sm86_fg_dll);
        let path = bin.join("sm86").join(dll);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, []).unwrap();
    }
    for exe_dir in [&bin, &root] {
        let dlls = probe_install_dlls(exe_dir, None, None);
        assert!(dlls.has_sm86_fg_dll);
        assert!(normalize_caps(&RawHardwareProbe { dlls, ..RawHardwareProbe::default() }).has_sm86_fg_dll);
    }
    for dll in SM86_FG_DLLS {
        let path = bin.join("sm86").join(dll);
        fs::remove_file(&path).unwrap();
        assert!(!probe_install_dlls(&bin, None, None).has_sm86_fg_dll, "{dll}");
        fs::write(path, []).unwrap();
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn stream_and_ngx_requirements_have_one_click_fixes() {
    let mut caps = hardware()[0];
    let request = |fg_backend| PipelineIntent {
        fg_backend,
        fg_multiplier: FgMultiplier::X4,
        latency_mode: LatencyMode::Off,
        ..PipelineIntent::default()
    };
    let intent = request(FgBackend::DlssStreamline);
    let native = resolve_pipeline(&intent, &caps);
    assert_eq!(native.fg_multiplier, FgMultiplier::X4);
    assert_eq!(native.mfg_unlocker.effective, "off");
    assert_eq!(native.latency.effective, "reflex");
    assert!(matches!(
        native.latency.status,
        FeatureStatus::Adjusted { .. }
    ));
    for (streamline, dlssg, hags) in [
        (false, true, true),
        (true, false, true),
        (true, true, false),
    ] {
        caps.has_streamline_dll = streamline;
        caps.has_dlssg_dll = dlssg;
        caps.hags_enabled = hags;
        let pipeline = resolve_pipeline(&intent, &caps);
        assert!(matches!(
            pipeline.frame_gen.status,
            FeatureStatus::Blocked {
                fix: Some(FixPatch::SetFgMultiplier(FgMultiplier::Off)),
                ..
            }
        ));
    }
    let ngx = resolve_pipeline(&request(FgBackend::DlssNgx), &hardware()[0]);
    assert_eq!(ngx.fg_multiplier, FgMultiplier::X2);
    assert_eq!(ngx.latency.effective, "reflex");
}

#[test]
fn frame_generation_without_an_active_upscaler_is_blocked_with_a_working_fix() {
    let backends = [
        FgBackend::Auto,
        FgBackend::DlssStreamline,
        FgBackend::DlssNgx,
        FgBackend::Xess,
        FgBackend::Fsr,
    ];
    let without_upscaler = hardware()
        .into_iter()
        .map(|caps| (Upscaler::Off, caps))
        .chain(
            hardware()
                .into_iter()
                .skip(4)
                .map(|caps| (Upscaler::Dlss, caps)),
        );
    for (upscaler, caps) in without_upscaler {
        for fg_backend in backends {
            for fg_multiplier in [FgMultiplier::X2, FgMultiplier::X4] {
                let mut intent = PipelineIntent {
                    upscaler,
                    fg_backend,
                    fg_multiplier,
                    ..PipelineIntent::default()
                };
                let case = format!("{upscaler:?} {fg_backend:?} {fg_multiplier:?} on {caps:?}");
                let pipeline = resolve_pipeline(&intent, &caps);
                assert_eq!(pipeline.fg_backend, FgBackend::Off, "{case}");
                assert_eq!(pipeline.fg_multiplier, FgMultiplier::Off, "{case}");
                let FeatureStatus::Blocked {
                    reason,
                    fix: Some(fix),
                } = &pipeline.frame_gen.status
                else {
                    panic!("{case}: {:?}", pipeline.frame_gen);
                };
                assert!(
                    reason.contains("requires an active upscaler"),
                    "{case}: {reason}"
                );
                apply_fix(&mut intent, fix);
                let fixed = resolve_pipeline(&intent, &caps);
                assert!(
                    !matches!(fixed.frame_gen.status, FeatureStatus::Blocked { .. }),
                    "{case}: {:?}",
                    fixed.frame_gen
                );
            }
        }
    }
    let caps = hardware()[0];
    for (upscaler, fg_backend, fg_multiplier, expected) in [
        (
            Upscaler::Dlss,
            FgBackend::Auto,
            FgMultiplier::X4,
            FgBackend::DlssStreamline,
        ),
        (
            Upscaler::Dlss,
            FgBackend::DlssStreamline,
            FgMultiplier::X4,
            FgBackend::DlssStreamline,
        ),
        (
            Upscaler::Dlss,
            FgBackend::DlssNgx,
            FgMultiplier::X2,
            FgBackend::DlssNgx,
        ),
        (
            Upscaler::Fsr,
            FgBackend::Auto,
            FgMultiplier::X2,
            FgBackend::Fsr,
        ),
        (
            Upscaler::Fsr,
            FgBackend::Fsr,
            FgMultiplier::X2,
            FgBackend::Fsr,
        ),
        (
            Upscaler::Xess,
            FgBackend::Auto,
            FgMultiplier::X2,
            FgBackend::Xess,
        ),
        (
            Upscaler::Xess,
            FgBackend::Xess,
            FgMultiplier::X2,
            FgBackend::Xess,
        ),
    ] {
        let intent = PipelineIntent {
            upscaler,
            fg_backend,
            fg_multiplier,
            ..PipelineIntent::default()
        };
        let pipeline = resolve_pipeline(&intent, &caps);
        assert_eq!(pipeline.fg_backend, expected, "{upscaler:?} {fg_backend:?}");
        assert_eq!(
            pipeline.fg_multiplier, fg_multiplier,
            "{upscaler:?} {fg_backend:?}"
        );
        assert!(
            !matches!(pipeline.frame_gen.status, FeatureStatus::Blocked { .. }),
            "{upscaler:?} {fg_backend:?}: {:?}",
            pipeline.frame_gen
        );
    }
}

#[test]
fn mfg_and_warp_exclusions_and_refresh_limit_are_explicit() {
    let mut caps = hardware()[1];
    let mut intent = PipelineIntent {
        fg_backend: FgBackend::DlssStreamline,
        fg_multiplier: FgMultiplier::X3,
        ..PipelineIntent::default()
    };
    assert_eq!(
        resolve_pipeline(&intent, &caps).mfg_unlocker.effective,
        "on"
    );
    caps.has_mfg_unlocker_dll = false;
    let limited = resolve_pipeline(&intent, &caps);
    assert_eq!(limited.fg_multiplier, FgMultiplier::X2);
    assert!(matches!(
        limited.frame_gen.status,
        FeatureStatus::Adjusted { .. }
    ));
    intent.mfg_unlocker = MfgUnlocker::On;
    assert!(matches!(
        resolve_pipeline(&intent, &caps).frame_gen.status,
        FeatureStatus::Blocked {
            fix: Some(FixPatch::SetFgMultiplier(FgMultiplier::X2)),
            ..
        }
    ));
    caps.has_mfg_unlocker_dll = true;
    intent.mfg_unlocker = MfgUnlocker::Auto;
    intent.fg_backend = FgBackend::DlssStreamline;
    intent.latency_mode = LatencyMode::FrameWarp;
    let conflicting = resolve_pipeline(&intent, &caps);
    assert_eq!(conflicting.mfg_unlocker.effective, "off");
    assert!(matches!(
        conflicting.frame_warp.status,
        FeatureStatus::Blocked {
            fix: Some(FixPatch::SetFgMultiplier(FgMultiplier::Off)),
            ..
        }
    ));
    intent.frame_warp_with_fg = true;
    intent.vsync = true;
    caps.refresh_hz = Some(60);
    let limited = resolve_pipeline(&intent, &caps);
    assert_eq!(limited.frame_warp.effective, "on");
    assert_eq!(limited.fg_multiplier, FgMultiplier::X2);
    assert!(matches!(
        limited.frame_gen.status,
        FeatureStatus::Adjusted { .. }
    ));
}

#[test]
fn neural_rendering_model_folders_and_env_override_receipts() {
    let mut caps = hardware()[0];
    let mut intent = PipelineIntent {
        dlss_nr: true,
        ..PipelineIntent::default()
    };
    assert_eq!(resolve_pipeline(&intent, &caps).dlss5_nr.effective, "fp8");
    caps.has_dlss5_fp8 = false;
    assert_eq!(resolve_pipeline(&intent, &caps).dlss5_nr.effective, "fp16");
    caps.has_dlss5_fp16 = false;
    let receipt = resolve_pipeline(&intent, &caps).format_boot_receipt();
    assert!(receipt.contains("bin/dlssnr/fp8"));
    assert!(receipt.contains("bin/dlssnr/fp16"));
    assert!(receipt.lines().count() <= 18);
    caps.nvidia_arch = NvidiaArch::Ada40;
    caps.has_dlss5_fp8 = true;
    assert!(
        resolve_pipeline(&intent, &caps)
            .format_boot_receipt()
            .contains("bin/dlssnr/fp16")
    );
    intent.upscaler = Upscaler::Fsr;
    intent.ray_reconstruction = true;
    intent.overridden_keys.insert("LARP_UPSCALER".into());
    let pipeline = resolve_pipeline(&intent, &caps);
    assert_eq!(
        pipeline.upscaler.status,
        FeatureStatus::OverriddenByEnv {
            env_var: "LARP_UPSCALER".into()
        }
    );
    assert!(matches!(
        pipeline.ray_reconstruction.status,
        FeatureStatus::Blocked {
            fix: Some(FixPatch::SetRayReconstruction(false)),
            ..
        }
    ));
}

#[test]
fn codec_round_trips_unknown_values_quoted_keys_and_tables() {
    let input = r####"
title = "Larp"
[display]
hdr = on ; Notepad
vsync = 0
[controls.bindings]
"key.with.dots" = "A;B#C"
["section.with.dots"]
nested.key = { txt = "x", pair = [1, 2.5], flags = { valid = true } }
numbers = [1_000, 0xFF, 0o755, 0b1000, 4e2]
dates = [2024-02-29, 07:32:00.999, 1979-05-27T07:32:00Z]
multiline = """
abc
def"""
[[future.entries]]
value = "first"
[future.entries.child]
value = 'kept'
[[future.entries]]
value = "second"
"####;
    let (mut doc, issues) = LmbDoc::parse_with_issues(input);
    assert!(issues.is_empty(), "{issues:?}");
    assert_eq!(
        doc.get("display", "hdr").and_then(LmbValue::as_bool),
        Some(true)
    );
    assert_eq!(
        doc.get("display", "vsync").and_then(LmbValue::as_bool),
        Some(false)
    );
    assert_eq!(
        doc.get("controls.bindings", "key.with.dots")
            .and_then(LmbValue::as_str),
        Some("A;B#C")
    );
    assert_eq!(
        doc.get(r#""section.with.dots""#, "multiline")
            .and_then(LmbValue::as_str),
        Some("abc\ndef")
    );
    migrate_in_place(&mut doc);
    let serialized = doc.to_toml();
    let (round_trip, issues) = LmbDoc::parse_with_issues(&serialized);
    assert!(issues.is_empty(), "{serialized}\n{issues:?}");
    assert_eq!(round_trip, doc);
    assert_eq!(round_trip.to_toml(), serialized);
    assert!(serialized.contains("hdr = true"));
    assert!(serialized.contains("vsync = false"));
}

#[test]
fn codec_tolerates_bom_comments_unescaped_paths_and_damaged_lines() {
    let input = format!(
        "\u{feff}{}",
        r#"; opening comment
[meta]
cache_dir = "C:\new\render\tmp" ; a comment
dotted = "\\server\share\new"
preserve_hash = 'C:\folder#one\semi;colon'
folder = "C:\games\" ; trailing slash
broken line
unknown = "a \"b\" c"
[display]
hdr = "YES"
frame_rate = 60
"#
    );
    let (doc, issues) = LmbDoc::parse_with_issues(&input);
    assert_eq!(issues.len(), 1);
    for (key, expected) in [
        ("cache_dir", r"C:\new\render\tmp"),
        ("folder", r"C:\games\"),
        ("dotted", r"\\server\share\new"),
        ("preserve_hash", r"C:\folder#one\semi;colon"),
        ("unknown", "a \"b\" c"),
    ] {
        assert_eq!(
            doc.get("meta", key).and_then(LmbValue::as_str),
            Some(expected)
        );
        assert_eq!(
            LmbDoc::parse(&doc.to_toml())
                .get("meta", key)
                .and_then(LmbValue::as_str),
            Some(expected)
        );
    }
    assert_eq!(
        doc.get("display", "hdr").and_then(LmbValue::as_bool),
        Some(true)
    );
}

#[test]
fn notepad_corruption_fuzz_yields_deterministic_toml() {
    let initial = "[graphics.game]\r\nwater_quality=\"high\"\r\n[future.test]\r\nchecked = [\"a\", \"b\", 42]\r\n";
    let corruptions = [
        ";", "\"", "'", "#", "[", "]", ",", "=", "\n", "\r", "X", "\u{feff}", "\x00", "é", "\\",
    ];
    for cut in initial.char_indices().map(|(index, _)| index) {
        for corruption in corruptions {
            let damaged = format!("{}{}{}", &initial[..cut], corruption, &initial[cut + 1..]);
            let canonical = LmbDoc::parse(&damaged).to_toml();
            let (parsed, issues) = LmbDoc::parse_with_issues(&canonical);
            assert!(
                issues.is_empty(),
                "{damaged:?} -> {canonical:?}: {issues:?}"
            );
            assert_eq!(parsed.to_toml(), canonical, "{damaged:?}");
        }
    }
}

#[test]
fn codec_atomic_save_replaces_existing_document() {
    let dir = std::env::temp_dir().join(format!("larp-settings-contract-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("lmb.toml");
    fs::write(&path, "[display]\nhdr = false\n").unwrap();
    let doc = LmbDoc::parse("[display]\nhdr = on\n");
    save_atomic(&path, &doc).unwrap();
    assert_eq!(fs::read_to_string(path).unwrap(), "[display]\nhdr = true\n");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn migration_collapses_duplicates_and_retains_unknown_and_override_data() {
    let mut doc = LmbDoc::parse(
        r#"
[graphics]
upscaler = "dlss-rr"
directional_shadow_quality = "high"
sun_shadow_sharpness = "150%"
frame_generation = "3x"
[graphics.game]
upscaler = "fsr"
resolution = "1920x1080"
directional_shadow_quality = "ultra"
shadow_soft_shadows = "medium"
volumetrics_quality = "low"
tree_tessellation_enabled = on
water_simulation_quality = "medium"
future_field = { a = 1 }
[raw_block]
water_simulation_quality = "ultra"
[overrides]
LARP_FG_BACKEND = "ngx"
"#,
    );
    let report = migrate_in_place(&mut doc);
    assert_eq!(report.removed_duplicates.len(), 3);
    assert_eq!(
        doc.get("graphics", "sun_shadow_sharpness").and_then(LmbValue::as_str),
        Some("150")
    );
    for (section, key, expected) in [
        ("graphics", "upscaler", "dlss"),
        ("graphics", "directional_shadow_quality", "high"),
        ("graphics", "volumetrics_quality", "low"),
        ("graphics", "soft_shadows", "medium"),
        ("display", "resolution", "1920x1080"),
        ("raw_block", "water_simulation_quality", "ultra"),
        ("overrides", "LARP_FG_BACKEND", "ngx"),
        ("graphics", "fg_multiplier", "3x"),
    ] {
        assert_eq!(
            doc.get(section, key).and_then(LmbValue::as_str),
            Some(expected),
            "{key}"
        );
    }
    assert_eq!(
        doc.get("graphics", "ray_reconstruction"),
        Some(&LmbValue::Bool(true))
    );
    assert_eq!(
        doc.get("graphics", "tree_tessellation"),
        Some(&LmbValue::Bool(true))
    );
    assert!(matches!(
        doc.get("graphics.game", "future_field"),
        Some(LmbValue::InlineTable(_))
    ));
    assert_eq!(doc.section("graphics.game").count(), 1);
    assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
}

#[test]
fn sparse_v07_upscaler_preserves_ray_reconstruction_choice() {
    for (upscaler, expected_rr) in [("dlss", false), ("dlss-rr", true)] {
        let mut doc = LmbDoc::parse(&format!("[graphics]\nupscaler = \"{upscaler}\"\n"));
        migrate_in_place(&mut doc);
        assert_eq!(doc.get("graphics", "upscaler"), Some(&"dlss".into()));
        assert_eq!(
            doc.get("graphics", "ray_reconstruction"),
            Some(&LmbValue::Bool(expected_rr))
        );
        assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
    }

    for canonical in [
        "fg_backend = auto",
        "fg_multiplier = off",
        "latency_mode = reflex",
    ] {
        let mut doc = LmbDoc::parse(&format!("[graphics]\nupscaler = dlss\n{canonical}\n"));
        migrate_in_place(&mut doc);
        assert_eq!(doc.get("graphics", "ray_reconstruction"), None);
    }
}

#[test]
fn migration_normalizes_overlay_style_and_retires_unknown_values() {
    for (raw, want) in [
        ("modern", "modern"),
        ("quick", "modern"),
        ("Default", "modern"),
        ("classic", "classic"),
        ("full", "classic"),
        ("Legacy", "classic"),
        ("og", "classic"),
        ("v0.6.3", "classic"),
    ] {
        let mut doc = LmbDoc::parse(&format!("[ui]\noverlay_style = \"{raw}\"\n"));
        let report = migrate_in_place(&mut doc);
        assert!(report.removed_retired.is_empty(), "{raw}");
        assert_eq!(doc.get("ui", "overlay_style"), Some(&LmbValue::from(want)), "{raw}");
        assert_eq!(migrate_in_place(&mut doc), MigrationReport::default(), "{raw}");
    }

    let mut doc = LmbDoc::parse(
        "[ui]\noverlay_style = sideways\nperf_overlay = mini\n[graphics.game]\noverlay_style = full\n",
    );
    let report = migrate_in_place(&mut doc);
    assert_eq!(report.removed_retired, ["ui.overlay_style"]);
    assert_eq!(doc.get("ui", "overlay_style"), Some(&LmbValue::from("classic")));
    assert_eq!(doc.get("graphics.game", "overlay_style"), None);
    assert_eq!(doc.get("ui", "perf_overlay"), Some(&"mini".into()));
    assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());

    let mut doc = LmbDoc::parse("[graphics.game]\noverlay_style = 7\n");
    let report = migrate_in_place(&mut doc);
    assert_eq!(report.removed_retired, ["graphics.game.overlay_style"]);
    assert_eq!(doc.get("ui", "overlay_style"), None);
}

#[test]
fn migration_drops_the_raw_reflection_settings_and_moves_the_synced_camera_to_real() {
    for section in ["graphics", "graphics.game"] {
        let mut doc = LmbDoc::parse(&format!("[{section}]\nrr_raw = true\nrr_rt_blend = \"on\"\nfg_camera = \"synced\"\n"));
        let report = migrate_in_place(&mut doc);
        assert_eq!(report.removed_retired, [format!("{section}.rr_raw"), format!("{section}.rr_rt_blend")]);
        for section in ["graphics", "graphics.game"] {
            assert_eq!(doc.get(section, "rr_raw"), None);
            assert_eq!(doc.get(section, "rr_rt_blend"), None);
        }
        assert_eq!(doc.get("graphics", "fg_camera"), Some(&LmbValue::from("real")));
        assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
    }
}

#[test]
fn the_fg_camera_defaults_to_real_and_a_saved_projection_choice_survives_migration() {
    assert_eq!(setting(SettingId::FgCamera).default, "real");
    assert_eq!(setting(SettingId::FgCamera).when, When::Live);
    for (saved, kept) in [("projection", "projection"), ("real", "real"), ("auto", "real"), ("gpu", "real")] {
        let mut doc = LmbDoc::parse(&format!("[graphics]\nfg_camera = \"{saved}\"\n"));
        migrate_in_place(&mut doc);
        assert_eq!(doc.get("graphics", "fg_camera"), Some(&LmbValue::from(kept)), "{saved}");
    }
}

#[test]
fn presets_never_touch_the_f10_menu_style() {
    assert_eq!(setting(SettingId::OverlayStyle).preset_scope, PresetScope::UserPersonal);
    assert_eq!(setting(SettingId::OverlayStyle).default, "modern");
    for preset in BUILTIN_PRESETS.iter() {
        let mut doc = LmbDoc::parse("[ui]\noverlay_style = \"classic\"\n");
        apply_preset(&mut doc, preset);
        assert_eq!(
            doc.get("ui", "overlay_style"),
            Some(&LmbValue::from("classic")),
            "preset {} changed the F10 menu style",
            preset.name
        );
    }
}

#[test]
fn all_legacy_frame_gen_routes_keep_their_identity() {
    for (legacy, backend, mult) in [
        (
            "frame_generator = dlss\nstreamline = auto\nframe_generation = 2x",
            "auto",
            "2x",
        ),
        (
            "frame_generator = dlss\nstreamline = on\nframe_generation = 4x",
            "dlss_streamline",
            "4x",
        ),
        (
            "frame_generator = dlss\nstreamline = off\nframe_generation = 2x",
            "dlss_ngx",
            "2x",
        ),
        (
            "frame_generator = dlss\nfg_backend = ngx\nframe_generation = 2x",
            "dlss_ngx",
            "2x",
        ),
        (
            "frame_generator = skodar\nstreamline = on\nframe_generation = 6x",
            "dlss_streamline",
            "6x",
        ),
        (
            "frame_generator = fsr\nstreamline = on\nframe_generation = 2x",
            "fsr",
            "2x",
        ),
        ("frame_generator = xess", "xess", "2x"),
        (
            "frame_generator = mvfg\nframe_generation = 6x",
            "mvfg",
            "6x",
        ),
        (
            "frame_generator = mvfg\nstreamline = on\nxess_fg = 2x\nframe_generation = 3x",
            "mvfg",
            "3x",
        ),
        (
            "frame_generator = xess\nxess_fg = off\nframe_generation = 2x",
            "off",
            "off",
        ),
        (
            "frame_generator = fsr\nxess_fg = 3x\nframe_generation = 2x",
            "xess",
            "3x",
        ),
        (
            "frame_generator = xess\nxess_fg = 4x\nframe_generation = off",
            "xess",
            "off",
        ),
        (
            "fg_backend = dlss_ngx\nfg_multiplier = 3x\nframe_generator = fsr",
            "dlss_ngx",
            "3x",
        ),
    ] {
        let mut doc = LmbDoc::parse(&format!("[graphics]\n{legacy}\nreflex = boost\n"));
        migrate_in_place(&mut doc);
        assert_eq!(
            doc.get("graphics", "fg_backend").and_then(LmbValue::as_str),
            Some(backend)
        );
        assert_eq!(
            doc.get("graphics", "fg_multiplier")
                .and_then(LmbValue::as_str),
            Some(mult)
        );
        assert_eq!(
            doc.get("graphics", "latency_mode")
                .and_then(LmbValue::as_str),
            Some("reflex_boost")
        );
        assert_eq!(doc.section("graphics").count(), 3);
        assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
    }
    let mut unsupported =
        LmbDoc::parse("[graphics]\nframe_generator = ditto\nframe_generation = 3x\n");
    let report = migrate_in_place(&mut unsupported);
    assert_eq!(report.unmapped_keys, ["graphics.frame_generator"]);
    assert_eq!(
        unsupported
            .get("graphics", "frame_generator")
            .and_then(LmbValue::as_str),
        Some("ditto")
    );
}

#[test]
fn each_builtin_applies_detects_and_validates_on_its_target_gpu() {
    let gpus = hardware();
    let mut doc =
        LmbDoc::parse("[display]\nmonitor = secondary\n[overrides]\nLARP_TEST = preserve\n");
    for (preset, gpu) in BUILTIN_PRESETS
        .iter()
        .zip([gpus[1], gpus[1], gpus[2], gpus[2], gpus[0]])
    {
        // Reuse the same document to exercise clearing prior preset-owned fields.
        apply_preset(&mut doc, preset);
        assert_eq!(
            detect_active_preset(&doc, &BUILTIN_PRESETS[..]),
            preset.name
        );
        let intent = PipelineIntent::from_lmb(&doc);
        let pipeline = resolve_pipeline(&intent, &gpu);
        assert!(
            features(&pipeline)
                .iter()
                .all(|truth| !matches!(truth.status, FeatureStatus::Blocked { .. })),
            "{}: {}",
            preset.name,
            pipeline.format_boot_receipt()
        );
        assert_eq!(pipeline.fg_multiplier, FgMultiplier::X2);
        assert_eq!(
            doc.get("display", "monitor"),
            Some(&LmbValue::from("secondary"))
        );
        assert_eq!(
            doc.get("overrides", "LARP_TEST"),
            Some(&LmbValue::from("preserve"))
        );
        let exported = export_preset(&doc, &preset.name);
        let imported = import_preset(&exported).unwrap();
        assert_eq!(imported.preset.name, preset.name);
        assert!(imported.stripped_keys.is_empty());
        doc.set("graphics", "fg_multiplier", "4x");
        assert_eq!(detect_active_preset(&doc, &BUILTIN_PRESETS[..]), "Custom");
    }
    let low = BUILTIN_PRESETS
        .iter()
        .find(|preset| preset.name == "low_spec_8gb")
        .unwrap();
    apply_preset(&mut doc, low);
    assert_eq!(
        doc.get("graphics", "stream_budget"),
        Some(&LmbValue::Int(3600))
    );
    assert_eq!(
        doc.get("graphics", "vram_limit"),
        Some(&LmbValue::from("85"))
    );
    assert_eq!(
        doc.get("graphics", "low_memory"),
        Some(&LmbValue::from("on"))
    );
    assert_eq!(
        doc.get("graphics", "ui_half"),
        Some(&LmbValue::from("default"))
    );
}

#[test]
fn retired_ownership_keys_are_dropped_and_neighbours_survive() {
    let former_pack = ["vice", "city", "pack"].join("_");
    let text = format!(
        "dlc_ultimate_edition = true\n[display]\nframe_rate = 75\n[Addons]\nultimate_edition = true\n\
         extra_ids = [\"LEGACYID\"]\n[graphics]\n{former_pack} = true\nupscaler = \"fsr\"\n\
         [graphics.game]\nextra_ids = [\"OLDID\"]\n[overrides]\nLarp_Owned = \"LEGACYID\"\nLARP_CUSTOM_FLAG = \"keep\"\n"
    );
    let mut doc = LmbDoc::parse(&text);
    let before = format!("{doc:?}").to_ascii_lowercase();
    let retired = ["addons", "dlc_", "ultimate_edition", "extra_ids", former_pack.as_str(), "larp_owned", "legacyid", "oldid"];
    for key in retired {
        assert!(before.contains(key), "{key} must start in the file");
    }
    migrate_in_place(&mut doc);
    let after = format!("{doc:?}").to_ascii_lowercase();
    for key in retired {
        assert!(!after.contains(key), "{key} survived: {after}");
    }
    assert_eq!(doc.get("display", "frame_rate"), Some(&LmbValue::Int(75)));
    assert_eq!(doc.get("graphics", "upscaler"), Some(&LmbValue::from("fsr")));
    assert_eq!(doc.get("overrides", "LARP_CUSTOM_FLAG"), Some(&LmbValue::from("keep")));
}

#[test]
fn presets_strip_paths_machine_fields_unknowns_and_overrides() {
    let input = r#"
[meta]
name = "My settings"
cache_dir = 'C:\cache'
[graphics]
upscaler = "fsr"
view_distance = 1.25
sharpen_mode = 'C:\bin\inject.dll'
loader_path = '/tmp/a'
[display]
vsync = true
monitor = 3
[addons]
ultimate_edition = true
extra_ids = ["id"]
[updates]
channel = "experimental"
[raw_block]
particle_quality = "high"
future = "data"
[overrides]
LARP_UPSCALER = "off"
[overrides.hidden]
LARP_RR_MODE = "off"
"#;
    let imported = import_preset(input).unwrap();
    assert!(!imported.stripped_keys.iter().any(|key| key.starts_with("addons.")));
    for stripped in [
        "meta.cache_dir",
        "graphics.sharpen_mode",
        "graphics.loader_path",
        "display.monitor",
        "updates.channel",
        "raw_block.future",
        "overrides.LARP_UPSCALER",
        "overrides.hidden.LARP_RR_MODE",
    ] {
        assert!(
            imported.stripped_keys.iter().any(|key| key == stripped),
            "{stripped}"
        );
    }
    assert_eq!(
        imported.preset.settings.get("graphics", "upscaler"),
        Some(&LmbValue::from("fsr"))
    );
    assert_eq!(
        imported
            .preset
            .settings
            .get("raw_block", "particle_quality"),
        Some(&LmbValue::from("high"))
    );
    let exported = export_preset(&LmbDoc::parse(input), "My settings");
    assert_eq!(
        exported,
        imported.preset.settings.to_toml().replacen(
            "[display]",
            "[meta]\nname = \"My settings\"\n\n[display]",
            1
        )
    );
    for unsafe_fragment in [
        "cache_dir",
        "inject.dll",
        "monitor",
        "edition",
        "extra_ids",
        "[updates]",
        "overrides",
        "/tmp",
    ] {
        assert!(!exported.contains(unsafe_fragment), "{unsafe_fragment}");
    }
}

#[test]
fn preset_validation_rejects_invalid_values_and_incomplete_input() {
    for input in [
        "[graphics]\nfg_backend = 'other'\n",
        "[graphics]\nsharpening = 0.55\n",
        "[display]\nvsync = 12\n",
        "[controls]\nfirst_person_fov = 58\n",
        "[raw_block]\nbvh_quality = 'turbo'\n",
        "[graphics]\nfg_backend = ['auto']\n",
    ] {
        assert!(
            matches!(import_preset(input), Err(PresetError::InvalidValue { .. })),
            "{input}"
        );
    }
    assert!(matches!(
        import_preset("[graphics]\nupscaler = ["),
        Err(PresetError::Parse(_))
    ));
    assert_eq!(
        import_preset("[overrides]\nLARP_UPSCALER = 'fsr'"),
        Err(PresetError::Empty)
    );
}

#[test]
fn see_through_shadows_are_never_given_the_half_resolution_ultra_level() {
    for preset in BUILTIN_PRESETS.iter() {
        let value = preset.settings.get("raw_block", "shadow_alpha_shadow_quality");
        assert_ne!(value, Some(&LmbValue::from("ultra")), "{}", preset.name);
    }
    let value = |name: &str| {
        BUILTIN_PRESETS
            .iter()
            .find(|preset| preset.name == name)
            .unwrap()
            .settings
            .get("raw_block", "shadow_alpha_shadow_quality")
            .cloned()
    };
    assert_eq!(value("high_end_pc"), Some(LmbValue::from("high")));
    assert_eq!(value("ps5_pro"), Some(LmbValue::from("high")));
}

#[test]
fn the_hidden_lighting_and_raymarch_quality_fields_are_raw_block_settings() {
    for (key, offset) in [
        ("ambient_lighting_quality", 0x494),
        ("particle_lighting_quality", 0x578),
        ("volumetrics_raymarch_quality", 0x5e4),
    ] {
        let raw = RAW_BLOCK_REGISTRY
            .iter()
            .find(|raw| raw.key == key)
            .unwrap_or_else(|| panic!("{key} is not registered"));
        assert_eq!(raw.offset, offset, "{key}");
        assert_eq!(raw.kind, BlockKind::I32, "{key}");
        let offered: Vec<&str> = raw.choices.iter().map(|choice| choice.text).collect();
        assert_eq!(offered, ["low", "medium", "high", "ultra"], "{key}");
    }
    let offsets: Vec<usize> = RAW_BLOCK_REGISTRY.iter().map(|raw| raw.offset).collect();
    assert!(offsets.windows(2).all(|w| w[0] < w[1]), "raw block fields are in block order");
}

#[test]
fn toxic_dirty_config_preset_reset_wipes_all_quality_and_raw_keeps_user_personal() {
    let mut dirty = LmbDoc::new();
    // Seed EVERY REGISTRY row to a non-default toxic value.
    for def in REGISTRY {
        let toxic: LmbValue = match def.id {
            SettingId::LodScale => LmbValue::from("4"),
            SettingId::ViewDistance => LmbValue::Float(1.5),
            SettingId::RtUltra => LmbValue::from("max"),
            SettingId::RtGiUltra => LmbValue::Bool(true),
            SettingId::PathTracing => LmbValue::from("full"),
            SettingId::DlssNr => LmbValue::Bool(true),
            SettingId::DlssNrIntensity => LmbValue::Int(77),
            SettingId::DlssNrStructure => LmbValue::Int(81),
            SettingId::DlssNrTone => LmbValue::Int(23),
            SettingId::DlssNrSkin => LmbValue::Int(19),
            SettingId::DlssNrBuild => LmbValue::from("fp8"),
            SettingId::TextureDetail => LmbValue::from("2 levels down"),
            SettingId::TextureBias => LmbValue::from("2"),
            SettingId::Sharpening => LmbValue::Float(0.9),
            SettingId::SharpenMode => LmbValue::from("cas"),
            SettingId::Vignette => LmbValue::Bool(false),
            SettingId::AimVignette => LmbValue::Bool(false),
            SettingId::MotionBlur => LmbValue::Bool(false),
            SettingId::MotionBlurScale => LmbValue::Float(2.0),
            SettingId::MotionBlurLimit => LmbValue::Float(32.0),
            SettingId::DepthOfField => LmbValue::Bool(false),
            SettingId::Heatwave => LmbValue::Bool(false),
            SettingId::Monitor => LmbValue::from("DELL-PRIMARY-2"),
            SettingId::FrameRate => LmbValue::Int(90),
            SettingId::SyncInterval => LmbValue::Int(2),
            SettingId::FirstPersonFov => LmbValue::Int(95),
            _ => match def.kind {
                Kind::Bool => LmbValue::Bool(parse_tolerant_bool(def.default) == Some(false)),
                Kind::Enum(choices) => {
                    let pick = choices
                        .iter()
                        .rev()
                        .find(|c| !c.text.eq_ignore_ascii_case(def.default))
                        .unwrap();
                    LmbValue::from(pick.text)
                }
                Kind::IntRange { min, max, .. } => {
                    let def_num: i64 = def.default.parse().unwrap_or(min);
                    LmbValue::Int(if def_num == max { min } else { max })
                }
                Kind::FloatStep { values } => {
                    let def_num: f64 = def.default.parse().unwrap_or(values[0]);
                    let pick = *values
                        .iter()
                        .rev()
                        .find(|&&v| (v - def_num).abs() > 1e-6)
                        .unwrap();
                    LmbValue::Float(pick)
                }
                Kind::Text => LmbValue::from("custom-text"),
            },
        };
        dirty.set(def.section, def.key, toxic);
    }
    // Seed ALL 73 RAW_BLOCK_REGISTRY rows to non-default values.
    for raw in RAW_BLOCK_REGISTRY {
        let val = if raw.kind == BlockKind::Bool {
            LmbValue::Bool(true)
        } else {
            LmbValue::from(raw.choices.last().unwrap().text)
        };
        dirty.set("raw_block", raw.key, val);
    }
    // Seed personal non-registry sections that presets must never touch.
    dirty.set("controls.bindings", "jump", "Space");
    dirty.set("overrides", "LARP_SENTINEL", "keep");
    dirty.set("mods", "custom_mod", LmbValue::Bool(true));

    let personal_snapshot: Vec<(&str, &str, LmbValue)> = REGISTRY
        .iter()
        .filter(|def| def.preset_scope == PresetScope::UserPersonal)
        .map(|def| {
            (
                def.section,
                def.key,
                dirty.get(def.section, def.key).unwrap().clone(),
            )
        })
        .collect();

    for preset in BUILTIN_PRESETS.iter() {
        let mut doc = dirty.clone();
        apply_preset(&mut doc, preset);

        // 1. Zero leaked Quality keys: every Quality key not in preset.settings must be removed.
        for def in REGISTRY
            .iter()
            .filter(|def| def.preset_scope == PresetScope::Quality)
        {
            assert_eq!(
                doc.get(def.section, def.key),
                preset.settings.get(def.section, def.key),
                "preset {} leaked or misapplied quality key {}.{}",
                preset.name,
                def.section,
                def.key
            );
        }
        // 2. Zero leaked raw_block keys.
        for raw in RAW_BLOCK_REGISTRY {
            assert_eq!(
                doc.get("raw_block", raw.key),
                preset.settings.get("raw_block", raw.key),
                "preset {} leaked raw_block.{}",
                preset.name,
                raw.key
            );
        }
        // 3. Every UserPersonal key & personal section must survive untouched!
        for (section, key, expected) in &personal_snapshot {
            assert_eq!(
                doc.get(section, key),
                Some(expected),
                "preset {} clobbered UserPersonal key {}.{}",
                preset.name,
                section,
                key
            );
        }
        assert_eq!(
            doc.get("controls.bindings", "jump"),
            Some(&LmbValue::from("Space"))
        );
        assert_eq!(
            doc.get("overrides", "LARP_SENTINEL"),
            Some(&LmbValue::from("keep"))
        );
        assert_eq!(doc.get("mods", "custom_mod"), Some(&LmbValue::Bool(true)));
        assert_eq!(
            detect_active_preset(&doc, &BUILTIN_PRESETS[..]),
            preset.name,
            "active preset mismatch for {}",
            preset.name
        );
    }

    // 4. Switching PS5 Pro -> High End PC must NEVER downgrade any of the 11 RT/lighting keys.
    let ps5 = BUILTIN_PRESETS
        .iter()
        .find(|p| p.name == "ps5_pro")
        .unwrap();
    let high = BUILTIN_PRESETS
        .iter()
        .find(|p| p.name == "high_end_pc")
        .unwrap();
    let mut ps5_doc = LmbDoc::parse("[graphics]\nrt_ultra = 'max'\n");
    apply_preset(&mut ps5_doc, ps5);
    for (key, value) in [
        ("texture_streaming_quality", "high"),
        ("texture_quality", "high"),
        ("ped_max_texture_quality", "ultra"),
        ("ped_prop_max_texture_quality", "ultra"),
        ("weapon_max_texture_quality", "high"),
        ("max_tex_upgrades_per_frame", "20"),
        ("volumetrics_lighting_quality", "medium"),
        ("rt_directional_shadows", "low"),
    ] {
        assert_eq!(ps5_doc.get("raw_block", key), Some(&LmbValue::from(value)), "{key}");
    }
    for (key, value) in [
        ("upscaler_mode", "balanced"),
        ("directional_shadow_quality", "high"),
        ("local_shadow_quality", "medium"),
        ("reflection_quality", "high"),
    ] {
        assert_eq!(ps5_doc.get("graphics", key), Some(&LmbValue::from(value)), "{key}");
    }
    let mut high_doc = ps5_doc.clone();
    high_doc.set("graphics", "rt_ultra", "max");
    apply_preset(&mut high_doc, high);
    for doc in [&ps5_doc, &high_doc] {
        assert_eq!(doc.get("graphics", "rt_ultra"), Some(&LmbValue::from("crisp")));
    }

    let rank = |section: &str, key: &str, doc: &LmbDoc| -> f64 {
        let val = doc
            .get(section, key)
            .unwrap_or_else(|| panic!("missing {section}.{key} in preset"));
        if section == "raw_block" {
            let raw = RAW_BLOCK_REGISTRY.iter().find(|r| r.key == key).unwrap();
            if raw.kind == BlockKind::Bool {
                return if val.as_bool().unwrap() { 1.0 } else { 0.0 };
            }
            let text = val.scalar_text().unwrap();
            raw.choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(&text))
                .unwrap()
                .value
        } else {
            let def = REGISTRY
                .iter()
                .find(|d| d.section == section && d.key == key)
                .unwrap();
            let Kind::Enum(choices) = def.kind else {
                panic!("expected enum for {section}.{key}");
            };
            let text = val.scalar_text().unwrap();
            choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(&text))
                .unwrap()
                .value
        }
    };

    for (section, key) in [
        ("raw_block", "lighting_quality"),
        ("raw_block", "rt_directional_shadows"),
        ("raw_block", "rt_lod_light_shadows"),
        ("raw_block", "rt_dynamic_shadows"),
        ("raw_block", "global_illumination_quality"),
        ("graphics", "reflection_quality"),
        ("raw_block", "mirror_quality"),
        ("raw_block", "shadow_alpha_tinted_shadows"),
        ("raw_block", "map_msaa"),
        ("raw_block", "directional_screen_space_shadow_quality"),
    ] {
        let p_val = rank(section, key, &ps5_doc);
        let h_val = rank(section, key, &high_doc);
        assert!(
            h_val >= p_val,
            "High End PC downgraded {section}.{key}: ps5_pro={p_val} high_end_pc={h_val}"
        );
    }
    // Lower shift = higher texture resolution for decoration_resolution_shift.
    assert!(
        rank("raw_block", "decoration_resolution_shift", &high_doc)
            <= rank("raw_block", "decoration_resolution_shift", &ps5_doc)
    );
}

#[test]
fn migration_produces_100_percent_registry_valid_docs_and_strips_poison() {
    let mut doc = LmbDoc::parse(
        r#"
[display]
vsync = true
sync_interval = 0

[graphics]
graphics_preset = "ultra"
mfg_unlocker = true
fg_backend = "skodar"

[raw_block]
async_compute_enabled = "true"
damage_models_enabled = "false"
map_msaa = "on"
vrs_enabled = "off"
rt_lod_light_shadows = "true"
rt_dynamic_shadows = "false"
shadow_alpha_tinted_shadows = "true"
shadow_long_shadows = "false"
shadow_particle_shadows = "true"
transfer_queues_enabled = "false"
volumetrics_raymarch_resolution_unclamped = "true"
water_reflection_ssr = "false"
"#,
    );
    let report = migrate_in_place(&mut doc);
    assert!(
        report
            .removed_retired
            .contains(&"display.sync_interval".to_owned()),
        "{report:?}"
    );
    assert_eq!(doc.get("display", "sync_interval"), None);
    assert_eq!(doc.get("meta", "profile"), Some(&LmbValue::from("high_end_pc")));
    assert_eq!(
        doc.get("graphics", "mfg_unlocker"),
        Some(&LmbValue::from("auto"))
    );
    assert_eq!(
        doc.get("graphics", "fg_backend"),
        Some(&LmbValue::from("dlss_streamline"))
    );
    assert!(!setting(SettingId::FgBackend).accepts("skodar"));
    assert_eq!(
        FgBackend::from_token("skodar"),
        Some(FgBackend::DlssStreamline)
    );
    assert_eq!(FgBackend::parse("Skodar"), Some(FgBackend::DlssStreamline));
    assert_eq!(FgBackend::DlssStreamline.label(), "Streamline (Skodar)");
    assert_eq!(FgBackend::parse("mvfg"), Some(FgBackend::Mvfg));
    assert_eq!(FgBackend::Mvfg.label(), "MVFG");

    // Every BlockKind::Bool in [raw_block] must be normalized to native LmbValue::Bool.
    for raw in RAW_BLOCK_REGISTRY
        .iter()
        .filter(|raw| raw.kind == BlockKind::Bool)
    {
        assert!(
            matches!(doc.get("raw_block", raw.key), Some(LmbValue::Bool(_))),
            "raw_block.{} was not normalized to Bool: {:?}",
            raw.key,
            doc.get("raw_block", raw.key)
        );
    }

    // Every REGISTRY key present in the migrated doc must be accepted by REGISTRY.
    for def in REGISTRY {
        if let Some(text) = doc
            .get(def.section, def.key)
            .and_then(LmbValue::scalar_text)
        {
            assert!(
                def.accepts(&text),
                "migrated {}.{} = {text} rejected by REGISTRY",
                def.section,
                def.key
            );
        }
    }

    // Second migration is strictly idempotent.
    assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
}

#[test]
fn normalize_caps_and_probe_install_dlls_resolve_all_5_caps_divergences() {
    let dir = std::env::temp_dir().join(format!("larp-core-caps-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let bin = dir.join("bin");
    let sl = bin.join("streamline");
    fs::create_dir_all(&sl).unwrap();
    for dll in [
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss_g.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
    ] {
        fs::write(sl.join(dll), b"").unwrap();
    }
    // Put root-level mfg/winmm.dll (must NOT count!)
    fs::create_dir_all(dir.join("mfg")).unwrap();
    fs::write(dir.join("mfg/winmm.dll"), b"").unwrap();

    // Case 1: RTX 20 preserves Turing20 (never collapses to Ampere30)
    // Case 5: root-level mfg/winmm.dll is ignored
    let dlls = probe_install_dlls(&bin, None, None);
    let rtx20 = normalize_caps(&RawHardwareProbe {
        vendor_id: Some(0x10DE),
        nvidia_arch: Some(NvidiaArch::Turing20),
        vram_mib: 8192,
        hags_registry_value: Some(true),
        dlls,
        ..RawHardwareProbe::default()
    });
    assert_eq!(rtx20.gpu_vendor, GpuVendor::Nvidia);
    assert_eq!(rtx20.nvidia_arch, NvidiaArch::Turing20);
    assert!(rtx20.has_streamline_dll);
    assert!(!rtx20.has_mfg_unlocker_dll);

    // Putting winmm.dll in bin/mfg/ DOES count.
    fs::create_dir_all(bin.join("mfg")).unwrap();
    fs::write(bin.join("mfg/winmm.dll"), b"").unwrap();
    let rtx20_mfg = normalize_caps(&RawHardwareProbe {
        vendor_id: Some(0x10DE),
        nvidia_arch: Some(NvidiaArch::Turing20),
        vram_mib: 8192,
        hags_registry_value: Some(true),
        dlls: probe_install_dlls(&bin, None, None),
        ..RawHardwareProbe::default()
    });
    assert!(rtx20_mfg.has_mfg_unlocker_dll);

    // Case 4: missing sl.pcl.dll disables has_streamline_dll.
    fs::remove_file(sl.join("sl.pcl.dll")).unwrap();
    let no_pcl = normalize_caps(&RawHardwareProbe {
        vendor_id: Some(0x10DE),
        nvidia_arch: Some(NvidiaArch::Blackwell50),
        dlls: probe_install_dlls(&bin, None, None),
        ..RawHardwareProbe::default()
    });
    assert!(!no_pcl.has_streamline_dll);

    // Cases 2 & 3: DXGI probe failure (vendor_id: None) fails open to NVIDIA Blackwell,
    // while known non-NVIDIA vendor zeroes nvidia_arch to None.
    let failed_probe = normalize_caps(&RawHardwareProbe::default());
    assert_eq!(failed_probe.gpu_vendor, GpuVendor::Nvidia);
    assert_eq!(failed_probe.nvidia_arch, NvidiaArch::Blackwell50);
    assert!(failed_probe.hdr_capable && failed_probe.vrr_capable);

    let amd = normalize_caps(&RawHardwareProbe {
        vendor_id: Some(0x1002),
        nvidia_arch: Some(NvidiaArch::Ada40),
        ..RawHardwareProbe::default()
    });
    assert_eq!(amd.gpu_vendor, GpuVendor::Amd);
    assert_eq!(amd.nvidia_arch, NvidiaArch::None);
    assert!(!amd.has_mfg_unlocker_dll);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn probe_install_dlls_honors_custom_streamline_dir_and_dlss_path() {
    let dir = std::env::temp_dir().join(format!("larp-core-sl-override-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let bin = dir.join("bin");
    let custom_sl = dir.join("custom-streamline");
    let custom_dlss = dir.join("custom-dlss");
    let empty_override = dir.join("empty-streamline");
    fs::create_dir_all(&bin).unwrap();
    fs::create_dir_all(&custom_sl).unwrap();
    fs::create_dir_all(&custom_dlss).unwrap();
    fs::create_dir_all(&empty_override).unwrap();

    let sl_dlls = [
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss_g.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
    ];
    for dll in sl_dlls {
        fs::write(custom_sl.join(dll), b"").unwrap();
        fs::write(custom_dlss.join(dll), b"").unwrap();
    }
    fs::write(custom_dlss.join("nvngx_dlss.dll"), b"").unwrap();

    let caps_for = |dlls| {
        normalize_caps(&RawHardwareProbe {
            vendor_id: Some(0x10DE),
            nvidia_arch: Some(NvidiaArch::Blackwell50),
            dlls,
            ..RawHardwareProbe::default()
        })
    };

    // Without overrides, empty bin/ has no Streamline DLLs.
    assert!(!caps_for(probe_install_dlls(&bin, None, None)).has_streamline_dll);

    // Custom LARP_STREAMLINE_DIR with all 5 DLLs sets has_streamline_dll = true.
    assert!(
        caps_for(probe_install_dlls_with_overrides(
            &bin,
            Some(&custom_sl),
            None,
            None,
            None,
        ))
        .has_streamline_dll
    );

    // LARP_DLSS_PATH (directory or file inside directory) is searched when LARP_STREAMLINE_DIR is unset.
    assert!(
        caps_for(probe_install_dlls_with_overrides(
            &bin,
            None,
            Some(&custom_dlss),
            None,
            None,
        ))
        .has_streamline_dll
    );
    assert!(
        caps_for(probe_install_dlls_with_overrides(
            &bin,
            None,
            Some(&custom_dlss.join("nvngx_dlss.dll")),
            None,
            None,
        ))
        .has_streamline_dll
    );

    // Explicit LARP_STREAMLINE_DIR takes strict precedence over bin/streamline (matches slfg::dir_in).
    let bin_sl = bin.join("streamline");
    fs::create_dir_all(&bin_sl).unwrap();
    for dll in sl_dlls {
        fs::write(bin_sl.join(dll), b"").unwrap();
    }
    assert!(
        !caps_for(probe_install_dlls_with_overrides(
            &bin,
            Some(&empty_override),
            Some(&custom_dlss),
            None,
            None,
        ))
        .has_streamline_dll
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_root_level_executable_finds_frame_generation_libraries_under_bin() {
    let dir = std::env::temp_dir().join(format!("larp-core-root-exe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let streamline = dir.join("bin/streamline");
    let dlss = dir.join("bin/dlss");
    let mfg = dir.join("bin/mfg");
    for folder in [&streamline, &dlss, &mfg] {
        fs::create_dir_all(folder).unwrap();
    }
    fs::write(dlss.join("nvngx_dlss.dll"), b"").unwrap();
    let probe = || {
        probe_install_dlls_with_overrides(&dir, Some(&streamline), Some(&dlss), None, None)
    };
    assert!(!probe().has_dlssg_dll && !probe().has_external_mfg_dll);

    let dlssg = streamline.join("nvngx_dlssg.dll");
    fs::write(&dlssg, b"").unwrap();
    assert!(probe().has_dlssg_dll);
    fs::remove_file(dlssg).unwrap();
    assert!(!probe().has_dlssg_dll);

    for name in ["winmm.dll", "MFGUnlocker.dll"] {
        let unlocker = mfg.join(name);
        fs::write(&unlocker, b"").unwrap();
        assert!(probe().has_external_mfg_dll, "{name}");
        fs::remove_file(unlocker).unwrap();
        assert!(!probe().has_external_mfg_dll, "{name}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn comfort_toggles_are_user_personal_and_survive_preset_switches() {
    for id in [
        SettingId::MotionBlur,
        SettingId::MotionBlurScale,
        SettingId::DepthOfField,
        SettingId::Vignette,
        SettingId::AimVignette,
    ] {
        assert_eq!(
            setting(id).preset_scope,
            PresetScope::UserPersonal,
            "{id:?} must be UserPersonal so presets never override player comfort toggles"
        );
    }

    let high = BUILTIN_PRESETS
        .iter()
        .find(|p| p.name == "high_end_pc")
        .unwrap();
    let ps5 = BUILTIN_PRESETS
        .iter()
        .find(|p| p.name == "ps5_pro")
        .unwrap();

    let mut doc = LmbDoc::new();
    apply_preset(&mut doc, high);
    doc.set("graphics", "vignette", LmbValue::Bool(false));
    doc.set("graphics", "aim_vignette", LmbValue::Bool(false));
    doc.set("graphics", "motion_blur", LmbValue::Bool(false));
    doc.set("graphics", "motion_blur_scale", LmbValue::Float(0.5));
    doc.set("graphics", "depth_of_field", LmbValue::Bool(false));
    assert_eq!(detect_active_preset(&doc, &BUILTIN_PRESETS[..]), "high_end_pc");

    apply_preset(&mut doc, ps5);
    assert_eq!(detect_active_preset(&doc, &BUILTIN_PRESETS[..]), "ps5_pro");
    assert_eq!(doc.get("graphics", "vignette"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("graphics", "aim_vignette"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("graphics", "motion_blur"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("graphics", "motion_blur_scale"), Some(&LmbValue::Float(0.5)));
    assert_eq!(doc.get("graphics", "depth_of_field"), Some(&LmbValue::Bool(false)));

    apply_preset(&mut doc, high);
    assert_eq!(detect_active_preset(&doc, &BUILTIN_PRESETS[..]), "high_end_pc");
    assert_eq!(doc.get("graphics", "vignette"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("graphics", "motion_blur"), Some(&LmbValue::Bool(false)));
}

#[test]
fn resolve_pipeline_intent_covers_all_10_env_override_divergences() {
    let base = LmbDoc::parse(
        "[graphics]\nupscaler = \"dlss\"\nfg_backend = \"auto\"\nfg_multiplier = \"2x\"\nlatency_mode = \"reflex\"\n",
    );
    let run = |pairs: &[(&str, &str)]| {
        resolve_pipeline_intent(&base, |name| {
            pairs
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| (*v).to_owned())
        })
    };

    // 1 & 2: LARP_UPSCALER=0 and LARP_UPSCALER=false -> Off
    assert_eq!(run(&[("LARP_UPSCALER", "0")]).upscaler, Upscaler::Off);
    assert_eq!(run(&[("LARP_UPSCALER", "false")]).upscaler, Upscaler::Off);

    // 3 & 4: LARP_FG_BACKEND=sl -> DlssStreamline, native -> DlssNgx, skodar -> DlssStreamline
    assert_eq!(
        run(&[("LARP_FG_BACKEND", "sl")]).fg_backend,
        FgBackend::DlssStreamline
    );
    assert_eq!(
        run(&[("LARP_FG_BACKEND", "native")]).fg_backend,
        FgBackend::DlssNgx
    );
    assert_eq!(
        run(&[("LARP_FG_BACKEND", "skodar")]).fg_backend,
        FgBackend::DlssStreamline
    );

    // 5: LARP_FRAME_GENERATOR records canonical env var name in overridden_keys
    let fg_gen = run(&[("LARP_FRAME_GENERATOR", "fsr")]);
    assert_eq!(fg_gen.fg_backend, FgBackend::Fsr);
    assert!(fg_gen.overridden_keys.contains("LARP_FRAME_GENERATOR"));

    // 6: LARP_FRAME_GENERATION=1 -> Off (1x = no generated frames)
    assert_eq!(
        run(&[("LARP_FRAME_GENERATION", "1")]).fg_multiplier,
        FgMultiplier::Off
    );

    // 7, 8, 9, 10: LARP_FRAME_WARP=yes and =2 -> FrameWarp + LARP_FRAME_WARP in overridden_keys
    for val in ["yes", "2"] {
        let warp = run(&[("LARP_FRAME_WARP", val)]);
        assert_eq!(warp.latency_mode, LatencyMode::FrameWarp, "val={val}");
        assert!(warp.overridden_keys.contains("LARP_FRAME_WARP"), "val={val}");
    }

    // Forced env LARP_MFG_UNLOCKER=1 still maps to MfgUnlocker::On
    assert_eq!(
        run(&[("LARP_MFG_UNLOCKER", "1")]).mfg_unlocker,
        MfgUnlocker::On
    );
    // Retired Skodar via env or TOML still requires Reflex in resolve_pipeline!
    let skodar_intent = run(&[("LARP_FG_BACKEND", "skodar"), ("LARP_REFLEX", "off")]);
    let effective = resolve_pipeline(&skodar_intent, &hardware()[0]);
    assert_eq!(effective.fg_backend, FgBackend::DlssStreamline);
    assert_eq!(effective.latency.effective, "reflex");
}

#[test]
fn quality_presets_keep_the_manual_card_budget() {
    let mut doc = LmbDoc::parse("[graphics]\ncard_budget = 6144\n");
    for preset in BUILTIN_PRESETS.iter() {
        apply_preset(&mut doc, preset);
        assert_eq!(doc.get("graphics", "card_budget"), Some(&LmbValue::Int(6144)), "{}", preset.name);
    }
}

#[test]
fn registry_bounds_and_low_spec_export_import_roundtrip() {
    // Aligned bounds checks
    assert!(setting(SettingId::CardBudget).accepts("65536"));
    assert!(!setting(SettingId::CardBudget).accepts("65537"));
    assert!(setting(SettingId::StreamBudget).accepts("65536"));
    assert!(!setting(SettingId::StreamBudget).accepts("65537"));
    assert!(setting(SettingId::HdrPaperWhite).accepts("500"));
    assert!(!setting(SettingId::HdrPaperWhite).accepts("501"));
    assert!(setting(SettingId::HdrPeakNits).accepts("10000"));
    assert!(setting(SettingId::VramLimit).accepts("95"));
    assert_eq!(setting(SettingId::VramLimit).backend, Backend::Engine("LARP_CARD_BUDGET_PERCENT"));
    assert_eq!(setting(SettingId::CardBudget).preset_scope, PresetScope::UserPersonal);

    let low = BUILTIN_PRESETS
        .iter()
        .find(|p| p.name == "low_spec_8gb")
        .unwrap();
    let mut src = LmbDoc::new();
    apply_preset(&mut src, low);

    let exported = export_preset(&src, "My 8GB");
    let imported = import_preset(&exported).unwrap();
    assert!(imported.stripped_keys.is_empty(), "{:?}", imported.stripped_keys);
    assert_eq!(
        imported.preset.settings.get("meta", "console"),
        Some(&LmbValue::from("series-s"))
    );
    assert_eq!(
        imported.preset.settings.get("graphics", "low_memory"),
        Some(&LmbValue::from("on"))
    );
    assert_eq!(
        imported.preset.settings.get("graphics", "vram_limit"),
        Some(&LmbValue::from("85"))
    );
    assert_eq!(
        imported.preset.settings.get("graphics", "ui_half"),
        Some(&LmbValue::from("default"))
    );
    assert_eq!(
        imported.preset.settings.get("graphics", "stream_budget"),
        Some(&LmbValue::Int(3600))
    );
}

fn builtin_preset(name: &str) -> &'static Preset {
    BUILTIN_PRESETS
        .iter()
        .find(|preset| preset.name == name)
        .unwrap()
}

const PERSONAL: &str = "[controls]\nfirst_person_fov = 90\nkbm_enabled = false\n[ui]\nperf_overlay = \"medium\"\n";

#[test]
fn builtin_preset_scrubs_misplaced_quality_keys_from_raw_block_and_keeps_personal_ones() {
    let low = builtin_preset("low_spec_8gb");
    let mut doc = LmbDoc::parse(&format!(
        "{PERSONAL}[raw_block]\nreflection_quality = \"ultra\"\nvolumetrics_quality = \"ultra\"\ntexture_quality = \"ultra\"\nnot_a_title_field = 3\n"
    ));
    apply_preset(&mut doc, low);

    let mut expected = LmbDoc::parse(PERSONAL);
    apply_preset(&mut expected, low);
    assert_eq!(doc, expected);
    assert_eq!(doc.section("raw_block").count(), 0);
    for (section, key) in [("graphics", "reflection_quality"), ("graphics", "volumetrics_quality")] {
        assert_eq!(doc.get(section, key), None, "{section}.{key}");
    }
    assert_eq!(doc.get("controls", "first_person_fov"), Some(&LmbValue::Int(90)));
    assert_eq!(doc.get("controls", "kbm_enabled"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("ui", "perf_overlay"), Some(&LmbValue::from("medium")));
    assert_eq!(detect_active_preset(&doc, &BUILTIN_PRESETS[..]), "low_spec_8gb");
}

#[test]
fn builtin_preset_keeps_misplaced_personal_title_fields_by_rehoming_them() {
    let low = builtin_preset("low_spec_8gb");
    let mut doc = LmbDoc::parse("[raw_block]\nmotion_blur = false\ngamma = 20\nreflection_quality = \"ultra\"\n");
    apply_preset(&mut doc, low);

    let mut expected = LmbDoc::parse("[graphics]\nmotion_blur = false\n[display]\ngamma = 20\n");
    apply_preset(&mut expected, low);
    assert_eq!(doc, expected);
    assert_eq!(doc.get("graphics", "motion_blur"), Some(&LmbValue::Bool(false)));
    assert_eq!(doc.get("display", "gamma"), Some(&LmbValue::Int(20)));
}

#[test]
fn imported_preset_leaves_the_raw_block_table_alone() {
    let mut doc = LmbDoc::parse("[raw_block]\ntexture_quality = \"ultra\"\nnot_a_title_field = 3\n");
    let before = doc.clone();
    apply_preset(&mut doc, &Preset::new("mine", LmbDoc::parse("[graphics]\nupscaler = \"dlss\"\n")));
    assert_eq!(doc.section("raw_block").collect::<Vec<_>>(), before.section("raw_block").collect::<Vec<_>>());
}

#[test]
fn migration_rehomes_misplaced_raw_block_title_fields_unless_the_canonical_key_is_set() {
    let mut doc = LmbDoc::parse(
        "[graphics]\nvolumetrics_quality = \"low\"\n[raw_block]\nreflection_quality = \"ultra\"\nvolumetrics_quality = \"ultra\"\ntexture_quality = \"high\"\n",
    );
    let report = migrate_in_place(&mut doc);

    let expected = LmbDoc::parse(
        "[graphics]\nvolumetrics_quality = \"low\"\nreflection_quality = \"ultra\"\n[raw_block]\ntexture_quality = \"high\"\n",
    );
    assert_eq!(doc, expected);
    assert_eq!(report.moved_keys, vec!["raw_block.reflection_quality".to_owned()]);
    assert_eq!(report.removed_duplicates, vec!["raw_block.volumetrics_quality".to_owned()]);
    assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
}

#[test]
fn an_explicit_other_frame_generator_ignores_an_inherited_xess_fg() {
    let base = LmbDoc::parse(
        "[graphics]\nupscaler = \"dlss\"\nfg_backend = \"auto\"\nfg_multiplier = \"2x\"\nlatency_mode = \"reflex\"\n",
    );
    let run = |pairs: &[(&str, &str)]| {
        resolve_pipeline_intent(&base, |name| {
            pairs
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| (*v).to_owned())
        })
    };
    for (var, value, backend) in [
        ("LARP_FG_BACKEND", "fsr", FgBackend::Fsr),
        ("LARP_FG_BACKEND", "dlss_ngx", FgBackend::DlssNgx),
        ("LARP_FG_BACKEND", "ngx", FgBackend::DlssNgx),
        ("LARP_FG_BACKEND", "streamline", FgBackend::DlssStreamline),
        ("LARP_FG_BACKEND", "off", FgBackend::Off),
        ("LARP_FG_BACKEND", "0", FgBackend::Off),
        ("LARP_FG_BACKEND", "false", FgBackend::Off),
        ("LARP_FRAME_GENERATOR", "fsr", FgBackend::Fsr),
    ] {
        let intent = run(&[(var, value), ("LARP_XESS_FG", "3")]);
        assert_eq!(intent.fg_backend, backend, "{var}={value}");
        assert_eq!(intent.fg_multiplier, FgMultiplier::X2, "{var}={value}");
        assert!(!intent.overridden_keys.contains("LARP_XESS_FG"), "{var}={value}");
        let effective = resolve_pipeline(&intent, &hardware()[0]);
        assert_ne!(effective.fg_backend, FgBackend::Xess, "{var}={value}");
    }
    let xess = run(&[("LARP_FG_BACKEND", "xess"), ("LARP_XESS_FG", "3")]);
    assert_eq!((xess.fg_backend, xess.fg_multiplier), (FgBackend::Xess, FgMultiplier::X3));
    let auto = run(&[("LARP_FG_BACKEND", "auto"), ("LARP_XESS_FG", "3")]);
    assert_eq!(auto.fg_multiplier, FgMultiplier::X3);
    let inherited = run(&[("LARP_XESS_FG", "2")]);
    assert_eq!(inherited.fg_backend, FgBackend::Xess);
}

#[test]
fn reflex_frame_warp_with_frame_warp_switched_off_is_plain_reflex_and_keeps_legacy_mfg() {
    let base = LmbDoc::parse(
        "[graphics]\nupscaler = \"dlss\"\nfg_backend = \"dlss_streamline\"\nfg_multiplier = \"4x\"\nlatency_mode = \"reflex\"\n",
    );
    let run = |pairs: &[(&str, &str)]| {
        resolve_pipeline_intent(&base, |name| {
            pairs
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| (*v).to_owned())
        })
    };
    let ada = hardware()[1];
    for off in ["off", "0", "false", "OFF"] {
        let intent = run(&[("LARP_REFLEX", "frame_warp"), ("LARP_FRAME_WARP", off)]);
        assert_eq!(intent.latency_mode, LatencyMode::Reflex, "{off}");
        let effective = resolve_pipeline(&intent, &ada);
        assert_eq!(effective.latency.effective, "reflex", "{off}");
        assert_eq!(effective.fg_multiplier, FgMultiplier::X4, "{off}");
        assert_eq!(effective.mfg_unlocker.effective, "on", "{off}");
        assert_eq!(effective.frame_warp.effective, "off", "{off}");
    }
    let warp = run(&[("LARP_REFLEX", "frame_warp")]);
    assert_eq!(warp.latency_mode, LatencyMode::FrameWarp);
    assert_eq!(resolve_pipeline(&warp, &ada).mfg_unlocker.effective, "off");
}

#[test]
fn migration_drops_a_saved_standalone_gi_and_keeps_path_tracing() {
    for section in ["graphics", "graphics.game"] {
        for saved in [true, false] {
            let mut doc = LmbDoc::parse("[graphics]\npath_tracing = \"full\"\n");
            doc.set(section, "pt_gi_only", LmbValue::Bool(saved));
            let report = migrate_in_place(&mut doc);
            assert_eq!(report.removed_retired, [format!("{section}.pt_gi_only")]);
            assert_eq!(doc.get(section, "pt_gi_only"), None);
            assert_eq!(doc.get("graphics", "path_tracing"), Some(&LmbValue::from("full")));
            assert_eq!(migrate_in_place(&mut doc), MigrationReport::default());
        }
    }
}
