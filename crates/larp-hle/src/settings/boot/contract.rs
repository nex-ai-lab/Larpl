use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use larp_gpu::sysprobe::{DisplayFacts, NvidiaGen};
use larp_settings_core::lock::{LockMarker, format_marker, parse_marker};
use larp_settings_core::pipeline::{
    EffectivePipeline, NvidiaArch, PipelineIntent, RawHardwareProbe, SystemCaps, normalize_caps, probe_install_dlls,
    resolve_pipeline, resolve_pipeline_intent,
};
use larp_settings_core::registry::{REGISTRY, SettingId, setting};
use larp_settings_core::toml::{LmbDoc, LmbValue};

use super::{
    Claim, acquire_with, backup_path, env_value, hardware_probe_caps, lock_path, migrate_file, pipeline_env, pipeline_intent, release_lock,
};
use crate::settings::contract::{dense_defaults, typed};
use crate::settings::lmb_config::{self, LmbDocument, StartupEnv};

#[derive(Clone, Copy, Debug)]
struct Machine {
    name: &'static str,
    vendor: Option<u32>,
    arch: NvidiaArch,
    vram_mib: u32,
}

const MACHINES: [Machine; 9] = [
    Machine { name: "rtx 50", vendor: Some(0x10DE), arch: NvidiaArch::Blackwell50, vram_mib: 32768 },
    Machine { name: "rtx 40", vendor: Some(0x10DE), arch: NvidiaArch::Ada40, vram_mib: 16384 },
    Machine { name: "rtx 30", vendor: Some(0x10DE), arch: NvidiaArch::Ampere30, vram_mib: 10240 },
    Machine { name: "rtx 20", vendor: Some(0x10DE), arch: NvidiaArch::Turing20, vram_mib: 8192 },
    Machine { name: "gtx 10", vendor: Some(0x10DE), arch: NvidiaArch::Older, vram_mib: 8192 },
    Machine { name: "radeon", vendor: Some(0x1002), arch: NvidiaArch::None, vram_mib: 16384 },
    Machine { name: "arc", vendor: Some(0x8086), arch: NvidiaArch::None, vram_mib: 12288 },
    Machine { name: "other vendor", vendor: Some(0x1AF4), arch: NvidiaArch::None, vram_mib: 2048 },
    Machine { name: "probe failed", vendor: None, arch: NvidiaArch::None, vram_mib: 0 },
];

const REFRESH: [Option<u32>; 5] = [Some(60), Some(120), Some(144), Some(240), None];

const STREAMLINE: [&str; 5] = ["sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

const SPLIT: [&str; 11] = [
    "bin/streamline/sl.interposer.dll",
    "bin/streamline/sl.common.dll",
    "bin/streamline/sl.dlss_g.dll",
    "bin/streamline/sl.reflex.dll",
    "bin/streamline/sl.pcl.dll",
    "bin/dlss/nvngx_dlssg.dll",
    "bin/xess/libxess_fg.dll",
    "bin/xess/libxell.dll",
    "bin/mfg/winmm.dll",
    "bin/dlssnr/fp8/nvngx_dlssnr.dll",
    "bin/dlssnr/fp16/nvngx_dlssnr.dll",
];

fn layouts() -> Vec<(&'static str, Vec<String>)> {
    let split = |gone: &[&str], added: &[&str]| -> Vec<String> {
        SPLIT.iter().filter(|file| !gone.contains(file)).chain(added).map(|file| (*file).to_owned()).collect()
    };
    let colocated = STREAMLINE
        .iter()
        .map(|dll| format!("bin/{dll}"))
        .chain(["bin/nvngx_dlssg.dll", "bin/libxess_fg.dll", "bin/libxell.dll", "bin/MFGUnlocker.dll", "bin/dlssnr/standard/nvngx_dlssnr.dll"].map(str::to_owned))
        .collect();
    let in_dlss = STREAMLINE.iter().map(|dll| format!("bin/dlss/{dll}")).chain(["bin/dlss/nvngx_dlssg.dll".to_owned()]).collect();
    vec![
        ("split", split(&[], &[])),
        ("colocated", colocated),
        ("streamline in dlss", in_dlss),
        ("missing sl.dlss_g", split(&["bin/streamline/sl.dlss_g.dll"], &[])),
        ("missing provider", split(&["bin/dlss/nvngx_dlssg.dll"], &[])),
        ("missing xess_fg", split(&["bin/xess/libxess_fg.dll"], &[])),
        ("missing sl.pcl", split(&["bin/streamline/sl.pcl.dll"], &[])),
        ("root-level mfg", split(&["bin/mfg/winmm.dll"], &["mfg/winmm.dll"])),
        ("bare", Vec::new()),
    ]
}

fn install(name: &str, files: &[String]) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("larp-contract-layout-{}-{unique}-{}", std::process::id(), name.replace(' ', "-")));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("bin")).unwrap();
    for file in files {
        let path = root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"").unwrap();
    }
    root
}

fn nvidia_gen(arch: NvidiaArch) -> Option<NvidiaGen> {
    match arch {
        NvidiaArch::Blackwell50 => Some(NvidiaGen::Blackwell),
        NvidiaArch::Ada40 => Some(NvidiaGen::Ada),
        NvidiaArch::Ampere30 => Some(NvidiaGen::Ampere),
        NvidiaArch::Turing20 => Some(NvidiaGen::Turing),
        NvidiaArch::Older => Some(NvidiaGen::Older),
        NvidiaArch::None => None,
    }
}

fn engine_caps(root: &Path, machine: Machine, hdr: Option<bool>, refresh: Option<u32>) -> SystemCaps {
    let display = machine.vendor.map(|vendor_id| DisplayFacts {
        vendor_id,
        dedicated_vram: u64::from(machine.vram_mib) * 1024 * 1024,
        nvidia_gen: (vendor_id == 0x10DE).then(|| nvidia_gen(machine.arch)).flatten(),
        hdr_capable: hdr,
        vrr_capable: hdr,
    });
    hardware_probe_caps(&root.join("bin"), display, || machine.arch, true, None, None, None, None, refresh)
}

fn launcher_caps(root: &Path, machine: Machine, hdr: Option<bool>, refresh: Option<u32>) -> SystemCaps {
    normalize_caps(&RawHardwareProbe {
        vendor_id: machine.vendor,
        nvidia_arch: (machine.vendor == Some(0x10DE)).then_some(machine.arch),
        vram_mib: machine.vram_mib,
        hags_registry_value: Some(true),
        is_windows_11_or_newer: false,
        dlls: probe_install_dlls(&root.join("bin"), None, None),
        hdr_capable: hdr,
        vrr_capable: hdr,
        refresh_hz: refresh,
    })
}

fn caps_fields(caps: &SystemCaps) -> [(&'static str, String); 14] {
    [
        ("gpu_vendor", format!("{:?}", caps.gpu_vendor)),
        ("nvidia_arch", format!("{:?}", caps.nvidia_arch)),
        ("vram_mib", caps.vram_mib.to_string()),
        ("hags_enabled", caps.hags_enabled.to_string()),
        ("has_streamline_dll", caps.has_streamline_dll.to_string()),
        ("has_dlssg_dll", caps.has_dlssg_dll.to_string()),
        ("has_mfg_unlocker_dll", caps.has_mfg_unlocker_dll.to_string()),
        ("has_sm86_fg_dll", caps.has_sm86_fg_dll.to_string()),
        ("has_xess_fg_dll", caps.has_xess_fg_dll.to_string()),
        ("has_dlss5_fp8", caps.has_dlss5_fp8.to_string()),
        ("has_dlss5_fp16", caps.has_dlss5_fp16.to_string()),
        ("hdr_capable", caps.hdr_capable.to_string()),
        ("vrr_capable", caps.vrr_capable.to_string()),
        ("refresh_hz", format!("{:?}", caps.refresh_hz)),
    ]
}

const CAPS_DIVERGENCES: [(&str, &str, &str); 0] = [];

fn pinned_rule(field: &str, machine: &str, layout: &str) -> Option<usize> {
    CAPS_DIVERGENCES.iter().position(|(f, m, l)| *f == field && (*m == "*" || *m == machine) && (*l == "*" || *l == layout))
}

struct CapsGrid {
    pairs: Vec<(String, usize, SystemCaps, SystemCaps)>,
    unexplained: Vec<String>,
    fired: BTreeSet<usize>,
    cases: usize,
}

fn caps_grid() -> CapsGrid {
    let mut grid = CapsGrid { pairs: Vec::new(), unexplained: Vec::new(), fired: BTreeSet::new(), cases: 0 };
    for (layout, files) in layouts() {
        let root = install(layout, &files);
        for machine in MACHINES {
            for refresh in REFRESH {
                for hdr in [Some(true), Some(false)] {
                    let hdr = machine.vendor.and(hdr);
                    grid.cases += 1;
                    let engine = engine_caps(&root, machine, hdr, refresh);
                    let launcher = launcher_caps(&root, machine, hdr, refresh);
                    let mut rules = BTreeSet::new();
                    for ((field, ours), (_, theirs)) in caps_fields(&engine).into_iter().zip(caps_fields(&launcher)) {
                        if ours == theirs {
                            continue;
                        }
                        match pinned_rule(field, machine.name, layout) {
                            Some(rule) => {
                                rules.insert(rule);
                            }
                            None => grid.unexplained.push(format!("{}/{layout}/{refresh:?}: {field} engine {ours} launcher {theirs}", machine.name)),
                        }
                    }
                    grid.fired.extend(&rules);
                    if let Some(&rule) = rules.first() {
                        grid.pairs.push((format!("{}/{layout}", machine.name), rule, engine, launcher));
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }
    grid
}

#[test]
fn law3_machine_facts_caps_equal_the_launcher_caps_on_every_gpu_layout_and_refresh() {
    let grid = caps_grid();
    assert_eq!(grid.cases, layouts().len() * MACHINES.len() * REFRESH.len() * 2);
    assert_eq!(grid.unexplained, Vec::<String>::new(), "{:#?}", grid.unexplained);
    assert_eq!(grid.fired, (0..CAPS_DIVERGENCES.len()).collect(), "a pinned caps divergence no longer happens; unpin it");
}

fn choices(id: SettingId) -> Vec<String> {
    let def = setting(id);
    let mut values = vec![def.default.to_owned()];
    values.extend(crate::settings::contract::variants(def));
    values
}

fn intent_grid() -> Vec<LmbDoc> {
    use SettingId::*;
    let mut docs = Vec::new();
    for upscaler in choices(Upscaler) {
        for backend in choices(FgBackend) {
            for multiplier in choices(FgMultiplier) {
                for latency in choices(LatencyMode) {
                    for warp in ["false", "true"] {
                        for vsync in ["false", "true"] {
                            for frame_rate in ["0", "60", "90"] {
                                let mut doc = LmbDoc::new();
                                for (id, text) in [
                                    (Upscaler, upscaler.as_str()),
                                    (FgBackend, &backend),
                                    (FgMultiplier, &multiplier),
                                    (LatencyMode, &latency),
                                    (FrameWarpWithFg, warp),
                                    (Vsync, vsync),
                                    (FrameRate, frame_rate),
                                ] {
                                    let def = setting(id);
                                    doc.set(def.section, def.key, typed(def, text).expect("grid value"));
                                }
                                docs.push(doc);
                            }
                        }
                    }
                }
            }
        }
    }
    docs
}

fn pipeline_fields(effective: &EffectivePipeline) -> Vec<(&'static str, String)> {
    vec![
        ("upscaler", format!("{:?}", effective.upscaler)),
        ("ray_reconstruction", format!("{:?}", effective.ray_reconstruction)),
        ("frame_gen", format!("{:?}", effective.frame_gen)),
        ("mfg_unlocker", format!("{:?}", effective.mfg_unlocker)),
        ("sm86_fg", format!("{:?}", effective.sm86_fg)),
        ("dlss5_nr", format!("{:?}", effective.dlss5_nr)),
        ("latency", format!("{:?}", effective.latency)),
        ("frame_warp", format!("{:?}", effective.frame_warp)),
        ("hdr", format!("{:?}", effective.hdr)),
        ("fg_backend", format!("{:?}", effective.fg_backend)),
        ("fg_multiplier", format!("{:?}", effective.fg_multiplier)),
    ]
}

const PIPELINE_CONSEQUENCES: &[&str] = &[];

#[test]
fn law3_resolve_pipeline_matches_on_both_sides_except_where_a_pinned_caps_divergence_moves_it() {
    let grid = caps_grid();
    let intents: Vec<PipelineIntent> = intent_grid().iter().map(|doc| pipeline_intent(doc, &[])).collect();
    assert!(intents.len() > 3000, "{}", intents.len());
    let mut seen_pairs = BTreeSet::new();
    let mut per_place: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    let pairs: Vec<_> = grid
        .pairs
        .iter()
        .filter(|(_, rule, engine, launcher)| seen_pairs.insert(format!("{rule} {engine:?} {launcher:?}")))
        .filter(|(place, rule, _, _)| {
            let taken = per_place.entry((*rule, place.as_str())).or_default();
            *taken += 1;
            *taken <= 1
        })
        .collect();
    let consequences: BTreeSet<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = pairs
            .chunks(pairs.len().div_ceil(8).max(1))
            .map(|chunk| {
                let intents = &intents;
                scope.spawn(move || {
                    let mut moved = BTreeSet::new();
                    for (_, rule, engine, launcher) in chunk {
                        for intent in intents {
                            let ours = pipeline_fields(&resolve_pipeline(intent, engine));
                            let theirs = pipeline_fields(&resolve_pipeline(intent, launcher));
                            for ((field, a), (_, b)) in ours.iter().zip(&theirs) {
                                if a != b {
                                    let (caps_field, machine, layout) = CAPS_DIVERGENCES[*rule];
                                    moved.insert(format!("{caps_field}@{machine}/{layout} moves {field}"));
                                }
                            }
                        }
                    }
                    moved
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().expect("pipeline worker")).collect()
    });
    println!("law3 pipeline: {} intents over {} divergent caps pairs", intents.len(), pairs.len());
    assert_eq!(consequences, PIPELINE_CONSEQUENCES.iter().map(|line| (*line).to_owned()).collect(), "{consequences:#?}");
}

fn launcher_intent(doc: &LmbDoc, overrides: &[(String, String)]) -> PipelineIntent {
    resolve_pipeline_intent(doc, |name| env_value(overrides, name))
}

const OVERRIDE_VALUES: &[(&str, &[&str])] = &[
    ("LARP_UPSCALER", &["dlss", "dlss-rr", "fsr", "xess", "off", "0", "false"]),
    ("LARP_HDR", &["1", "0", "on"]),
    ("LARP_VSYNC", &["1", "0"]),
    ("LARP_MFG_UNLOCKER", &["1", "0", "on", "auto"]),
    ("LARP_SM86_FG", &["1", "0", "on", "off"]),
    ("LARP_SM86_FG_ENGINE", &["xess", "dlss"]),
    ("LARP_SM86_FG_HUD", &["1", "0"]),
    ("LARP_FRAME_WARP_WITH_FG", &["1", "0"]),
    ("LARP_DLSS_NR", &["1", "0"]),
    ("LARP_DLSS_NR_BUILD", &["fp8", "fp16"]),
    ("LARP_DLSS_RR", &["1", "0", "true"]),
    ("LARP_FRAME_RATE", &["0", "60", "90"]),
    ("LARP_FG_BACKEND", &["on", "streamline", "sl", "ngx", "native", "xess", "fsr", "off"]),
    ("LARP_XESS_FG", &["0", "2", "4", "off"]),
    ("LARP_FRAME_GENERATOR", &["dlss", "fsr", "xess", "off"]),
    ("LARP_FRAME_GENERATION", &["2", "3", "4", "2x", "off", "0", "1"]),
    ("LARP_REFLEX", &["on", "boost", "2", "0", "off"]),
    ("LARP_FRAME_WARP", &["1", "0", "on", "native", "yes", "2"]),
];

const FG_VARS: [&str; 6] = ["LARP_FG_BACKEND", "LARP_XESS_FG", "LARP_FRAME_GENERATOR", "LARP_FRAME_GENERATION", "LARP_REFLEX", "LARP_FRAME_WARP"];

fn override_sets() -> Vec<Vec<(String, String)>> {
    let values = |name: &str| OVERRIDE_VALUES.iter().find(|(var, _)| *var == name).map_or(&[][..], |(_, values)| *values);
    let mut sets: Vec<Vec<(String, String)>> = OVERRIDE_VALUES
        .iter()
        .flat_map(|(name, values)| values.iter().map(move |value| vec![((*name).to_owned(), (*value).to_owned())]))
        .collect();
    for (i, first) in FG_VARS.iter().enumerate() {
        for second in &FG_VARS[i + 1..] {
            for a in values(first) {
                for b in values(second) {
                    sets.push(vec![((*first).to_owned(), (*a).to_owned()), ((*second).to_owned(), (*b).to_owned())]);
                }
            }
        }
    }
    sets
}

fn base_docs() -> Vec<(&'static str, LmbDoc)> {
    let fg_on = LmbDoc::parse("[graphics]\nupscaler = \"dlss\"\nfg_backend = \"dlss_streamline\"\nfg_multiplier = \"3x\"\nlatency_mode = \"reflex\"\n");
    let fg_off = LmbDoc::parse("[graphics]\nupscaler = \"fsr\"\nfg_backend = \"off\"\nfg_multiplier = \"off\"\nlatency_mode = \"frame_warp\"\n");
    vec![("dense", dense_defaults()), ("fg on", fg_on), ("fg off", fg_off), ("sparse", LmbDoc::new())]
}

const INTENT_DIVERGENCES: &[(&str, &str, &str)] = &[];

fn intent_divergence(env: &[(String, String)], field: &str) -> Option<usize> {
    INTENT_DIVERGENCES
        .iter()
        .position(|(var, value, f)| *f == field && env.iter().any(|(name, v)| name == var && (*value == "*" || v == value)))
}

fn intent_fields(intent: &PipelineIntent) -> Vec<(String, String)> {
    let mut plain = intent.clone();
    plain.overridden_keys.clear();
    let text = format!("{plain:#?}");
    let mut fields: Vec<(String, String)> = text
        .lines()
        .filter_map(|line| line.trim().split_once(": "))
        .map(|(field, value)| (field.to_owned(), value.trim_end_matches(',').to_owned()))
        .collect();
    fields.push(("overridden_keys".to_owned(), format!("{:?}", intent.overridden_keys)));
    fields
}

#[test]
fn law3_engine_and_launcher_overrides_build_the_same_pipeline_intent() {
    let mut unexplained = Vec::new();
    let mut fired = BTreeSet::new();
    let mut cases = 0;
    for (base, doc) in base_docs() {
        for env in override_sets() {
            cases += 1;
            let ours = intent_fields(&pipeline_intent(&doc, &env));
            let theirs = intent_fields(&launcher_intent(&doc, &env));
            for ((field, a), (_, b)) in ours.iter().zip(&theirs) {
                if a == b {
                    continue;
                }
                match intent_divergence(&env, field) {
                    Some(rule) => {
                        fired.insert(rule);
                    }
                    None => unexplained.push(format!("{base} {env:?}: {field} engine {a} launcher {b}")),
                }
            }
        }
    }
    assert!(cases > 1000, "{cases}");
    assert_eq!(unexplained, Vec::<String>::new(), "{unexplained:#?}");
    assert_eq!(fired, (0..INTENT_DIVERGENCES.len()).collect(), "a pinned intent divergence no longer happens; unpin it");
}

const LEGACY: [(&str, &str); 5] = [
    (
        "legacy game table with the poisoned display rows",
        "[graphics.game]\nsync_interval = 0\nvsync = true\nframe_rate = 90\nupscaler_mode = \"ultra-quality\"\nframe_generator = \"dlss\"\nframe_generation = \"3\"\nreflex = \"on\"\nupscaler = \"dlss\"\n\n[overrides]\nLARP_SKIP_INTRO = \"1\"\nLARP_CONTRACT_SENTINEL = \"kept verbatim\"\n",
    ),
    (
        "flat legacy graphics keys",
        "[meta]\nprofile = \"high-end\"\n\n[graphics]\nupscaler = \"dlss-rr\"\nframe_generator = \"xess\"\nxess_fg = \"2\"\nframe_warp = true\nupscaler_mode = \"ultra-quality\"\n\n[display]\nvsync = true\nsync_interval = 0\nframe_rate = 90\n\n[overrides]\nLARP_FRAME_GENERATION = \"2\"\nLARP_MOVIES = \"\"\n",
    ),
    (
        "canonical file with the poisoned display rows",
        "[display]\nvsync = true\nsync_interval = 0\nframe_rate = 90\nframe_pacing = \"auto_vrr\"\n\n[graphics]\nupscaler_mode = \"ultra-quality\"\nfg_backend = \"dlss_ngx\"\nfg_multiplier = \"4x\"\nlatency_mode = \"frame_warp\"\n\n[overrides]\nLARP_CONTRACT_SENTINEL = \"kept verbatim\"\n",
    ),
    (
        "renamed keys",
        "[graphics]\ngraphics_preset = \"ultra\"\nupscaler_sharpening = 0.4\nshadow_soft_shadows = \"high\"\ntree_tessellation_enabled = true\n\n[display]\nhdr_game_nits = 250\ndisplay_mode = \"windowed\"\n\n[ui]\ncheck_updates = false\noverlay_style = \"classic\"\n\n[overrides]\nLARP_UI_HALF = \"1\"\n",
    ),
    (
        "streamline legacy with a boosted reflex",
        "[graphics]\nupscaler = \"dlss\"\nframe_generator = \"dlss\"\nstreamline = \"on\"\nframe_generation = \"4x\"\nreflex = \"boost\"\nmfg_unlocker = true\n\n[overrides]\nLARP_REFLEX = \"\"\n",
    ),
];

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("larp-contract-boot-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn overrides_of(doc: &LmbDoc) -> Vec<(String, String)> {
    doc.section("overrides").map(|(key, value)| (key.to_owned(), format!("{value:?}"))).collect()
}

fn boot_env(text: &str, caps: &SystemCaps) -> (BTreeMap<String, String>, Vec<String>) {
    let doc = LmbDocument::from_file_text(text);
    let plan = lmb_config::build_startup_plan(&doc, false);
    let mut env: BTreeMap<String, String> = BTreeMap::new();
    let mut problems = Vec::new();
    for change in plan.resolve(|_| false) {
        let (var, value) = match change {
            StartupEnv::Unset(var) => {
                env.remove(&var);
                continue;
            }
            StartupEnv::Override(var, value) => (var, value),
            StartupEnv::Menu(var, value) => (var.to_owned(), value),
        };
        if let Some(before) = env.insert(var.clone(), value.clone())
            && before != value
        {
            problems.push(format!("the startup plan sets {var} twice: {before} then {value}"));
        }
    }
    let overridden: BTreeSet<String> = plan.overrides.iter().map(|(key, _)| key.clone()).collect();
    let inherited: Vec<(String, String)> = overridden.iter().filter_map(|key| env.get(key).map(|value| (key.clone(), value.clone()))).collect();
    let mut intent = pipeline_intent(&doc.canonical_doc(), &inherited);
    intent.overridden_keys.extend(overridden.iter().cloned());
    let effective = resolve_pipeline(&intent, caps);
    for (var, value) in pipeline_env(&effective, Path::new("C:/larp-contract-missing"), None) {
        if !overridden.contains(var) {
            env.insert(var.to_owned(), value);
        }
    }
    let get = |var: &str| env.get(var).map(String::as_str);
    if get("LARP_FRAME_RATE").is_some() && get("LARP_FRAME_PACING") == Some("auto") {
        problems.push("LARP_FRAME_PACING=auto next to LARP_FRAME_RATE".to_owned());
    }
    if get("LARP_VSYNC") == Some("0") && get("LARP_SYNC_INTERVAL").is_some_and(|n| n != "0") {
        problems.push("LARP_VSYNC=0 next to a forced LARP_SYNC_INTERVAL".to_owned());
    }
    if get("LARP_SYNC_INTERVAL") == Some("0") {
        problems.push("LARP_SYNC_INTERVAL=0 is exported".to_owned());
    }
    let generating = get("LARP_FRAME_GENERATION").is_some_and(|m| !matches!(m, "off" | "0" | "1" | "1x"));
    if !generating && get("LARP_FRAME_GENERATOR").is_some() {
        problems.push(format!("LARP_FRAME_GENERATOR={} without a multiplier", get("LARP_FRAME_GENERATOR").unwrap_or_default()));
    }
    if get("LARP_XESS_FG").is_some_and(|n| n != "0") && get("LARP_FRAME_GENERATOR") != Some("xess") {
        problems.push("LARP_XESS_FG on while another generator runs".to_owned());
    }
    if get("LARP_FRAME_WARP") == Some("on") && get("LARP_REFLEX") == Some("off") {
        problems.push("LARP_FRAME_WARP=on with LARP_REFLEX=off".to_owned());
    }
    (env, problems)
}

const MIGRATION_PINS: &[&str] = &[];

#[test]
fn law4_legacy_files_migrate_once_keep_overrides_and_never_boot_contradictory_env() {
    let dir = temp_dir("migrate");
    let caps = crate::settings::contract::ALL_CAPS;
    let mut problems = Vec::new();
    for (i, (name, legacy)) in LEGACY.iter().enumerate() {
        let lmb = dir.join(format!("lmb-{i}.toml"));
        std::fs::write(&lmb, legacy).unwrap();
        let report = migrate_file(&lmb).expect("migrate");
        if report.is_none() {
            problems.push(format!("{name}: migration changed nothing"));
        }
        match &report {
            Some(_) => assert_eq!(std::fs::read_to_string(backup_path(&lmb)).unwrap(), *legacy, "{name}: backup"),
            None => {
                assert!(!backup_path(&lmb).exists(), "{name}: an unchanged file left a backup");
                assert_eq!(std::fs::read_to_string(&lmb).unwrap(), *legacy, "{name}: an unchanged file was rewritten");
            }
        }
        let migrated = std::fs::read_to_string(&lmb).unwrap();
        if migrate_file(&lmb).expect("again").is_some() {
            problems.push(format!("{name}: a second migration still changes the file"));
        }
        let before = LmbDoc::parse(legacy);
        let after = LmbDoc::parse(&migrated);
        if overrides_of(&after) != overrides_of(&before) {
            problems.push(format!("{name}: [overrides] {:?} became {:?}", overrides_of(&before), overrides_of(&after)));
        }
        for def in REGISTRY {
            if let Some(value) = after.get(def.section, def.key).and_then(LmbValue::scalar_text)
                && !def.accepts(&value)
            {
                problems.push(format!("{name}: {}.{} = {value} is not a value of the row", def.section, def.key));
            }
        }
        for line in boot_env(&migrated, &caps).1 {
            problems.push(format!("{name}: {line}"));
        }
    }
    let _ = std::fs::remove_dir_all(dir);
    assert_eq!(problems, MIGRATION_PINS.iter().map(|line| (*line).to_owned()).collect::<Vec<_>>(), "{problems:#?}");
}

#[test]
fn law4_poisoned_display_rows_boot_without_a_zero_sync_interval_and_keep_the_cap() {
    let caps = crate::settings::contract::ALL_CAPS;
    for vsync in [true, false] {
        let text = format!("[display]\nvsync = {vsync}\nsync_interval = 0\nframe_rate = 90\nframe_pacing = \"auto_vrr\"\n");
        let (env, problems) = boot_env(&text, &caps);
        assert_eq!(problems, Vec::<String>::new(), "vsync {vsync}");
        assert_eq!(env.get("LARP_VSYNC").map(String::as_str), Some(if vsync { "1" } else { "0" }), "{env:?}");
        assert_eq!(env.get("LARP_SYNC_INTERVAL"), None, "{env:?}");
        assert_eq!(env.get("LARP_FRAME_PACING"), None, "{env:?}");
    }
}

const LOCK_CHILD: &str = "LARP_TEST_CONTRACT_LOCK";

#[test]
fn law4_a_dead_pid_lock_recovers_and_a_live_pid_lock_blocks_every_write() {
    const NAME: &str = "law4_a_dead_pid_lock_recovers_and_a_live_pid_lock_blocks_every_write";
    if std::env::var_os(LOCK_CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("settings::boot::contract::{NAME}"), "--nocapture"])
            .env(LOCK_CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success(), "lock child");
        return;
    }
    let holder = LockMarker { pid: 4242, started_unix: 1, image_hint: "larp.exe".to_owned() };
    let me = LockMarker { pid: 7, started_unix: 2, image_hint: "contract".to_owned() };
    let seed = "[display]\nframe_rate = 60\n\n[overrides]\nLARP_CONTRACT_SENTINEL = \"kept verbatim\"\n";

    let dead = temp_dir("dead-lock").join("lmb.toml");
    std::fs::write(&dead, seed).unwrap();
    std::fs::write(lock_path(&dead), format_marker(&holder)).unwrap();
    assert_eq!(acquire_with(&dead, &me, |_, _| false).unwrap(), Claim::Owned);
    assert_eq!(std::fs::read_to_string(lock_path(&dead)).ok().and_then(|text| parse_marker(&text)), Some(me.clone()));
    lmb_config::update_canonical_atomic(&dead, |doc| doc.set("display", "frame_rate", LmbValue::Int(90))).unwrap();
    let saved = LmbDoc::parse(&std::fs::read_to_string(&dead).unwrap());
    assert_eq!(saved.get("display", "frame_rate"), Some(&LmbValue::Int(90)));
    assert_eq!(overrides_of(&saved), overrides_of(&LmbDoc::parse(seed)));
    release_lock();

    let live = temp_dir("live-lock").join("lmb.toml");
    std::fs::write(&live, seed).unwrap();
    std::fs::write(lock_path(&live), format_marker(&holder)).unwrap();
    assert_eq!(acquire_with(&live, &me, |pid, _| pid == holder.pid).unwrap(), Claim::HeldBy(holder.pid));
    let canonical = lmb_config::update_canonical_atomic(&live, |doc| doc.set("display", "frame_rate", LmbValue::Int(90)));
    assert_eq!(canonical.map_err(|e| e.kind()), Err(std::io::ErrorKind::PermissionDenied));
    let layered = lmb_config::update_atomic(&live, |doc| doc.set("display", "frame_rate", lmb_config::LmbValue::Int(30)));
    assert_eq!(layered.map_err(|e| e.kind()), Err(std::io::ErrorKind::PermissionDenied));
    let raw = lmb_config::write_atomic_bytes(&live, b"[display]\nframe_rate = 1\n");
    assert_eq!(raw.map_err(|e| e.kind()), Err(std::io::ErrorKind::PermissionDenied));
    assert_eq!(std::fs::read_to_string(&live).unwrap(), seed);
    assert_eq!(std::fs::read_to_string(lock_path(&live)).ok().and_then(|text| parse_marker(&text)), Some(holder));
}
