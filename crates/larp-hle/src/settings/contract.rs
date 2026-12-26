use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use larp_game::settings::{BLOCK_SIZE, SETTINGS, Target};
use larp_settings_core::pipeline::{GpuVendor, NvidiaArch, PipelineIntent, SystemCaps, resolve_pipeline};
use larp_settings_core::registry::{Backend, BlockKind, Kind, RAW_BLOCK_REGISTRY, REGISTRY, RawBlockDef, SettingDef, Surface};
use larp_settings_core::toml::{LmbDoc, LmbValue, parse_tolerant_bool};

use super::lmb_config::{self, LmbDocument, StartupEnv};
use super::{Opt, State, boot, file, state, store};

pub(super) type Observation = BTreeMap<String, String>;

pub(super) const ALL_CAPS: SystemCaps = SystemCaps {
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
    refresh_hz: Some(240),
};

pub(super) const LAUNCHER_UI_ONLY: &[&str] = &["updates.check_on_startup", "updates.channel"];
/// Genuine metadata/preset-selector rows: selecting one in F10 stamps the preset's
/// quality keys, whereas on boot the individual quality keys drive engine state.
pub(super) const METADATA_SELECTOR_ROWS: &[&str] = &["meta.profile"];
pub(super) const VALUES_WITHOUT_A_RUNTIME_EFFECT: &[&str] = &["graphics.shader_replace=on", "graphics.sm86_fg_hud=true"];

const NR_ON: &[(&str, &str, &str)] = &[("graphics", "dlss_nr", "true")];

const SM86_AT_SIX: &[(&str, &str, &str)] = &[("graphics", "sm86_fg", "on"), ("graphics", "fg_multiplier", "6x")];

const PREREQUISITES: &[(&str, &[(&str, &str, &str)])] = &[
    ("sm86_fg_engine", SM86_AT_SIX),
    ("dlss_nr_intensity", NR_ON),
    ("dlss_nr_structure", NR_ON),
    ("dlss_nr_tone", NR_ON),
    ("dlss_nr_skin", NR_ON),
    ("dlss_nr_build", NR_ON),
];

pub(super) fn typed(def: &SettingDef, text: &str) -> Option<LmbValue> {
    match def.kind {
        Kind::Bool => parse_tolerant_bool(text).map(LmbValue::Bool),
        Kind::IntRange { .. } => text.parse().ok().map(LmbValue::Int),
        Kind::FloatStep { .. } => text.parse().ok().map(LmbValue::Float),
        Kind::Enum(_) | Kind::Text => Some(LmbValue::Str(text.to_owned())),
    }
}

pub(super) fn dense_defaults() -> LmbDoc {
    let mut doc = LmbDoc::new();
    for def in REGISTRY {
        if let Some(value) = typed(def, def.default) {
            doc.set(def.section, def.key, value);
        }
    }
    doc
}

pub(super) fn variants(def: &SettingDef) -> Vec<String> {
    let candidates: Vec<String> = match def.kind {
        Kind::Bool => vec!["true".into(), "false".into()],
        Kind::Enum(choices) => choices.iter().map(|choice| choice.text.to_owned()).collect(),
        Kind::IntRange { min, max, step, .. } => [min, max, min + step, max - step, (min + max) / 2 / step * step, 0, 30, 40, 60, 90, 120, 144, 240, 4096, 8192]
            .iter()
            .map(i64::to_string)
            .collect(),
        Kind::FloatStep { values } => values.iter().map(f64::to_string).collect(),
        Kind::Text => vec!["DELL U2723QE".into(), "Generic PnP Monitor 2".into()],
    };
    let default = typed(def, def.default);
    let mut seen: Vec<LmbValue> = Vec::new();
    candidates
        .into_iter()
        .filter(|text| def.accepts(text))
        .filter(|text| {
            let value = typed(def, text);
            let fresh = value.is_some() && value != default && !seen.contains(value.as_ref().unwrap());
            if let Some(value) = value.filter(|_| fresh) {
                seen.push(value);
            }
            fresh
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Row {
    Setting(&'static SettingDef),
    Raw(&'static RawBlockDef),
}

impl Row {
    pub(super) fn all() -> impl Iterator<Item = Row> {
        REGISTRY.iter().map(Row::Setting).chain(RAW_BLOCK_REGISTRY.iter().map(Row::Raw))
    }

    pub(super) fn section(self) -> &'static str {
        match self {
            Row::Setting(def) => def.section,
            Row::Raw(_) => "raw_block",
        }
    }

    pub(super) fn key(self) -> &'static str {
        match self {
            Row::Setting(def) => def.key,
            Row::Raw(raw) => raw.key,
        }
    }

    pub(super) fn location(self) -> String {
        format!("{}.{}", self.section(), self.key())
    }

    pub(super) fn typed(self, text: &str) -> Option<LmbValue> {
        match self {
            Row::Setting(def) => typed(def, text),
            Row::Raw(raw) if raw.kind == BlockKind::Bool => parse_tolerant_bool(text).map(LmbValue::Bool),
            Row::Raw(_) => Some(LmbValue::Str(text.to_owned())),
        }
    }

    pub(super) fn variants(self) -> Vec<String> {
        match self {
            Row::Setting(def) => variants(def),
            Row::Raw(raw) => raw.choices.iter().map(|choice| choice.text.to_owned()).filter(|text| raw.accepts(text)).collect(),
        }
    }

    pub(super) fn baseline(self) -> LmbDoc {
        let mut doc = dense_defaults();
        let needs = PREREQUISITES.iter().find(|(key, _)| *key == self.key()).map_or(&[][..], |(_, needs)| *needs);
        for (section, key, value) in needs {
            let needed = REGISTRY.iter().find(|d| d.section == *section && d.key == *key).expect("prerequisite row");
            doc.set(section, key, typed(needed, value).expect("prerequisite value"));
        }
        doc
    }

    pub(super) fn with(self, text: &str) -> LmbDoc {
        let mut doc = self.baseline();
        doc.set(self.section(), self.key(), self.typed(text).expect("variant value"));
        doc
    }
}

fn applied(games: &[(String, String)], pipeline_env: &[(&'static str, String)]) -> Vec<(String, String)> {
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
        .collect();
    let mut out = Vec::new();
    for (key, value) in games {
        let Some(o) = opts.iter_mut().find(|o| o.def.key == key) else {
            out.push((format!("unknown {key}"), value.clone()));
            continue;
        };
        if !super::take_saved(o, value) {
            out.push((format!("rejected {key}"), value.clone()));
        }
    }
    super::hold_resolved_pipeline(&mut opts, |var| pipeline_env.iter().find(|(name, _)| *name == var).map(|(_, value)| value.clone()));
    super::apply_startup_with(&mut opts, |_, _| {});
    out.extend(opts.iter().map(|o| (format!("apply {}", o.def.key), format!("{:?}", o.written()))));
    out.push(("apply startup_frame_rate".into(), format!("{:?}", super::startup_frame_rate(&opts))));
    out
}

pub(super) fn observe(text: &str) -> Observation {
    let doc = LmbDocument::from_file_text(text);
    let canonical = doc.canonical_doc();
    let mut seen = Observation::new();
    let plan = lmb_config::build_startup_plan(&doc, false);
    for change in plan.resolve(|_| false) {
        let (var, value) = match change {
            StartupEnv::Unset(var) => (var, "<unset>".to_owned()),
            StartupEnv::Override(var, value) => (var, value),
            StartupEnv::Menu(var, value) => (var.to_owned(), value),
        };
        seen.insert(format!("env {var}"), value);
    }
    seen.insert("plan heatwave_off".into(), plan.heatwave_off.to_string());
    seen.insert("plan auto_vrr".into(), plan.auto_vrr.to_string());
    seen.insert("plan stream_budget_mb".into(), format!("{:?}", plan.stream_budget_mb));
    seen.insert("plan card_budget_mb".into(), format!("{:?}", plan.card_budget_mb));
    seen.insert("plan skodar_at_start".into(), plan.skodar_at_start.to_string());
    let games = lmb_config::read_game_settings(&doc);
    seen.extend(games.iter().map(|(key, value)| (format!("game {key}"), value.clone())));
    seen.extend(lmb_config::read_menu_values(&doc).into_iter().map(|(key, value)| (format!("menu {key}"), value)));
    let (controls, bindings) = lmb_config::read_controls_entries(&doc);
    seen.extend(controls.into_iter().map(|(key, value)| (format!("controls {key}"), value)));
    seen.extend(bindings.into_iter().map(|(key, value)| (format!("bindings {key}"), value)));
    seen.insert("achievements".into(), format!("{:?}", lmb_config::read_achievements_config(&doc)));
    for stamp in boot::raw_stamps(&canonical) {
        seen.insert(format!("raw {}@{:#x}", stamp.key, stamp.at), stamp.value.to_string());
    }
    let effective = resolve_pipeline(&PipelineIntent::from_lmb(&canonical), &ALL_CAPS);
    seen.insert("pipeline".into(), effective.format_boot_receipt());
    let pipeline_env = boot::pipeline_env(&effective, Path::new("C:/larp-contract-missing"), None);
    seen.extend(pipeline_env.iter().map(|(var, value)| (format!("pipeline {var}"), value.clone())));
    seen.extend(applied(&games, &pipeline_env));
    seen.insert("load depth_of_field".into(), format!("{:?}", doc.get_bool("graphics", "depth_of_field")));
    seen.insert("load rain_fix".into(), format!("{:?}", doc.get_bool("graphics", "rain_fix")));
    seen.insert("load preset".into(), format!("{:?}", super::overlay::Preset::read(&doc)));
    seen
}

pub(super) fn changed(before: &Observation, after: &Observation) -> BTreeSet<String> {
    before
        .keys()
        .chain(after.keys())
        .filter(|key| before.get(*key) != after.get(*key))
        .cloned()
        .collect()
}

fn channel(key: &str) -> String {
    key.split(' ').next().unwrap_or(key).to_owned()
}

fn refusals(seen: &Observation) -> impl Iterator<Item = (&String, &String)> {
    seen.iter().filter(|(key, _)| key.starts_with("rejected ") || key.starts_with("unknown "))
}

pub(super) struct Sweep {
    pub(super) violations: Vec<String>,
    pub(super) channels: BTreeMap<String, BTreeSet<String>>,
    pub(super) cases: usize,
}

pub(super) fn law2_sweep(observe: &dyn Fn(&str) -> Observation, keep: &dyn Fn(usize) -> bool) -> Sweep {
    let mut sweep = Sweep { violations: Vec::new(), channels: BTreeMap::new(), cases: 0 };
    if keep(0) {
        let defaults = observe(&dense_defaults().to_toml());
        for (key, value) in refusals(&defaults) {
            sweep.violations.push(format!("dense defaults: the engine refuses them ({key} = {value})"));
        }
    }
    for (_, row) in Row::all().enumerate().filter(|(index, _)| keep(*index)) {
        let location = row.location();
        let before = observe(&row.baseline().to_toml());
        let mut effects: Vec<(String, Observation)> = Vec::new();
        let mut any_effect = false;
        for text in row.variants() {
            sweep.cases += 1;
            let after = observe(&row.with(&text).to_toml());
            let moved = changed(&before, &after);
            let case = format!("{location}={text}");
            let has_no_effect_by_design = VALUES_WITHOUT_A_RUNTIME_EFFECT.contains(&case.as_str());
            if has_no_effect_by_design && !moved.is_empty() {
                sweep.violations.push(format!("{case}: listed without a runtime effect but it changes {moved:?}"));
            }
            for (key, value) in refusals(&after).filter(|(key, _)| moved.contains(*key)) {
                sweep.violations.push(format!("{location}={text}: the engine refuses it ({key} = {value})"));
            }
            if moved.is_empty() {
                if !has_no_effect_by_design && !LAUNCHER_UI_ONLY.contains(&location.as_str()) && !METADATA_SELECTOR_ROWS.contains(&location.as_str()) {
                    sweep.violations.push(format!("{location}={text}: no observable effect"));
                }
            } else {
                any_effect = true;
                sweep.channels.entry(location.clone()).or_default().extend(moved.iter().map(|key| channel(key)));
                if let Some((twin, _)) = effects.iter().find(|(_, seen)| *seen == after) {
                    sweep.violations.push(format!("{location}: {twin} and {text} have the same effect"));
                }
            }
            effects.push((text, after));
        }
        if any_effect && LAUNCHER_UI_ONLY.contains(&location.as_str()) {
            sweep.violations.push(format!("{location}: allowlisted as launcher UI only but it has an effect"));
        }
        if let Row::Setting(def) = row
            && let Backend::GameBlock { offset, .. } = def.backend
            && !SETTINGS.iter().any(|s| s.key == def.key || matches!(s.target, Target::Field { at, .. } if at == offset))
        {
            sweep.violations.push(format!("{location}: no engine option owns block offset {offset:#x}"));
        }
    }
    sweep
}

pub(super) fn pinned(list: &[&str]) -> Vec<String> {
    list.iter().map(|line| (*line).to_owned()).collect()
}

pub(super) fn row_of(line: &str) -> usize {
    let location = line.split(['=', ':', ' ']).next().unwrap_or(line);
    Row::all().position(|row| row.location() == location).unwrap_or(0)
}

pub(super) fn pinned_for(list: &[&str], keep: &dyn Fn(usize) -> bool) -> Vec<String> {
    list.iter().filter(|line| keep(row_of(line))).map(|line| (*line).to_owned()).collect()
}

#[test]
fn law2_the_launcher_ui_allowlist_holds_no_runtime_row() {
    for location in LAUNCHER_UI_ONLY {
        let rows: Vec<&SettingDef> = REGISTRY.iter().filter(|def| format!("{}.{}", def.section, def.key) == *location).collect();
        assert_eq!(rows.len(), 1, "{location}");
        let def = rows[0];
        assert_eq!(def.surface, Surface::LauncherOnly, "{location}");
        assert_eq!(def.backend, Backend::LauncherOnly, "{location}");
        assert!(!["graphics", "display", "audio", "controls"].contains(&def.section), "{location} is a runtime section");
    }
    assert_eq!(METADATA_SELECTOR_ROWS, &["meta.profile"]);
    for location in METADATA_SELECTOR_ROWS {
        let def = REGISTRY.iter().find(|def| format!("{}.{}", def.section, def.key) == *location).expect("metadata row");
        assert_eq!(def.section, "meta", "{location}");
        assert_eq!(def.preset_scope, larp_settings_core::registry::PresetScope::UserPersonal, "{location}");
    }
}

pub(super) fn threaded_sweep(observe: &(dyn Fn(&str) -> Observation + Sync)) -> BTreeSet<String> {
    const THREADS: usize = 8;
    std::thread::scope(|scope| {
        let shards: Vec<_> = (0..THREADS)
            .map(|shard| scope.spawn(move || law2_sweep(observe, &|index| index % THREADS == shard).violations))
            .collect();
        shards.into_iter().flat_map(|shard| shard.join().expect("sweep shard")).collect()
    })
}

#[test]
fn law2_lossy_observers_are_each_caught_on_exactly_their_row() {
    let honest = threaded_sweep(&observe);
    for (section, key) in [("display", "frame_rate"), ("graphics", "upscaler_mode")] {
        let lossy = |text: &str| {
            let mut doc = LmbDoc::parse(text);
            doc.remove(section, key);
            observe(&doc.to_toml())
        };
        let caught: BTreeSet<String> = threaded_sweep(&lossy)
            .into_iter()
            .filter(|line| !honest.contains(line))
            .filter_map(|line| line.split([':', '=']).next().map(str::to_owned))
            .collect();
        assert_eq!(caught, BTreeSet::from([format!("{section}.{key}")]), "dropping {section}.{key}");
    }
}

const RAW_BOOL_FORMS: [(&str, Option<bool>); 6] = [
    ("true", Some(true)),
    ("false", Some(false)),
    ("\"on\"", Some(true)),
    ("\"off\"", Some(false)),
    ("\"true\"", Some(true)),
    ("\"false\"", Some(false)),
];

const RAW_BOOLS_REFUSED_ON_11843DA: [&str; 12] = [
    "async_compute_enabled",
    "damage_models_enabled",
    "map_msaa",
    "rt_dynamic_shadows",
    "rt_lod_light_shadows",
    "shadow_alpha_tinted_shadows",
    "shadow_long_shadows",
    "shadow_particle_shadows",
    "transfer_queues_enabled",
    "volumetrics_raymarch_resolution_unclamped",
    "vrs_enabled",
    "water_reflection_ssr",
];

const RAW_STRING_BOOL_FORMS_REFUSED: [&str; 0] = [];

fn raw_bool_findings(forms: &[(&str, Option<bool>)]) -> (Vec<String>, usize) {
    let mut findings = Vec::new();
    let mut checked = 0;
    for raw in RAW_BLOCK_REGISTRY.iter().filter(|raw| raw.kind == BlockKind::Bool) {
        for &(form, on) in forms {
            checked += 1;
            let mut doc = Row::Raw(raw).baseline();
            let written = match form.strip_prefix('"') {
                Some(quoted) => LmbValue::Str(quoted.trim_end_matches('"').to_owned()),
                None => LmbValue::Bool(form == "true"),
            };
            doc.set("raw_block", raw.key, written);
            let seen = observe(&doc.to_toml());
            let stamp = seen.get(&format!("raw {}@{:#x}", raw.key, raw.offset));
            let want = on.map(|on| f64::from(u8::from(on)).to_string());
            if stamp != want.as_ref() {
                findings.push(format!("{} = {form}: the block gets {stamp:?}, not {want:?}", raw.key));
            }
            for (key, value) in refusals(&seen).filter(|(key, _)| key.ends_with(&format!(" {}", raw.key))) {
                findings.push(format!("{} = {form}: the engine refuses it ({key} = {value})", raw.key));
            }
        }
    }
    (findings, checked)
}

fn raw_string_bools_refused() -> Vec<String> {
    let mut lines = Vec::new();
    for raw in RAW_BLOCK_REGISTRY.iter().filter(|raw| RAW_BOOLS_REFUSED_ON_11843DA.contains(&raw.key)) {
        for (form, on) in RAW_BOOL_FORMS.iter().filter(|(form, _)| RAW_STRING_BOOL_FORMS_REFUSED.contains(form)) {
            let value = if form.starts_with('"') { form.trim_matches('"').to_owned() } else { on.map_or(String::new(), |on| on.to_string()) };
            lines.push(format!("{} = {form}: the engine refuses it (rejected {} = {value})", raw.key, raw.key));
        }
    }
    lines
}

#[test]
fn law2_every_raw_block_bool_the_launcher_writes_reaches_the_block_and_only_the_pinned_ones_are_refused() {
    let (findings, checked) = raw_bool_findings(&RAW_BOOL_FORMS);
    let bools = RAW_BLOCK_REGISTRY.iter().filter(|raw| raw.kind == BlockKind::Bool).count();
    assert_eq!(checked, bools * RAW_BOOL_FORMS.len());
    assert!(bools >= RAW_BOOLS_REFUSED_ON_11843DA.len(), "{bools} raw bool rows");
    assert_eq!(findings, raw_string_bools_refused(), "{findings:#?}");
}

#[test]
fn law2_no_raw_block_bool_the_launcher_writes_is_ever_refused() {
    // Launcher writes native TOML booleans (true/false); canonical/legacy on/off strings must also succeed.
    let (findings, _) = raw_bool_findings(&RAW_BOOL_FORMS[..4]);
    assert_eq!(findings, Vec::<String>::new(), "{findings:#?}");
}


fn fresh_state() {
    *state() = Some(State {
        path: PathBuf::new(),
        file: file::File::parse(""),
        opts: SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
            .collect(),
        store: store::Store::default(),
        manager: None,
        live: false,
        applied: false,
    });
}

fn ceiling(key: &str, raw: f64, title: f64, shadows_held: bool) -> f64 {
    match key {
        "global_illumination_quality" if raw.max(title) >= 3.0 => 2.0,
        "rt_directional_shadows" if shadows_held && raw.max(title) > 0.0 => 0.0,
        "rt_local_shadows" if shadows_held => raw.min(title),
        "tree_quality" | "imposter_quality" | "alpha_transmission" => raw.min(title),
        "shadow_soft_shadows" if shadows_held && raw.max(title) > 0.0 => 0.0,
        "directional_shadow_quality" if shadows_held && raw.max(title) > 1.0 => 1.0,
        _ => raw,
    }
}

const GUARDED: [&str; 8] = [
    "global_illumination_quality",
    "rt_directional_shadows",
    "rt_local_shadows",
    "tree_quality",
    "imposter_quality",
    "alpha_transmission",
    "shadow_soft_shadows",
    "directional_shadow_quality",
];

const CLAMP_CHILD: &str = "LARP_TEST_CONTRACT_RAW_CLAMPS";
const CLAMP_OPT_INS: [&str; 7] = [
    "LARP_RT_GI_ULTRA",
    "LARP_RT_SUN_ABOVE_LOW",
    "LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL",
    "LARP_TREES_ABOVE_RETAIL",
    "LARP_THIN_LIGHT_ABOVE_RETAIL",
    "LARP_SOFT_SHADOWS_ABOVE_LOW",
    "LARP_SUN_SHADOWS_ABOVE_MEDIUM",
];

#[test]
fn law3_raw_block_writes_never_bypass_the_guarded_clamps() {
    const NAME: &str = "settings::contract::law3_raw_block_writes_never_bypass_the_guarded_clamps";
    if std::env::var_os(CLAMP_CHILD).is_none() {
        for held in [false, true] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", NAME, "--nocapture"]).env(CLAMP_CHILD, if held { "held" } else { "retail" });
            for var in CLAMP_OPT_INS.iter().chain(&["LARP_SOFT_SHADOWS_LOW", "LARP_SUN_SHADOWS_MEDIUM"]) {
                child.env_remove(var);
            }
            if held {
                child
                    .env("LARP_SOFT_SHADOWS_LOW", "1")
                    .env("LARP_SUN_SHADOWS_MEDIUM", "1")
                    .env("LARP_RT_SUN_ABOVE_LOW", "0")
                    .env("LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL", "0");
            }
            assert!(child.status().unwrap().success(), "shadows held: {held}");
        }
        return;
    }
    let held = std::env::var(CLAMP_CHILD).as_deref() == Ok("held");
    let mut cases = 0;
    let mut covered = BTreeSet::new();
    for key in GUARDED {
        let Some(owner) = SETTINGS.iter().find(|def| def.key == key) else { continue };
        let Target::Field { at, kind } = owner.target else { continue };
        for raw in RAW_BLOCK_REGISTRY.iter().filter(|raw| raw.offset == at) {
            for choice in raw.choices {
                for title in [0.0, 1.0, 2.0, 3.0] {
                    fresh_state();
                    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
                    let block = copy.as_mut_ptr().cast::<u8>();
                    unsafe { super::write(block, at, kind, title) };
                    let stamps = boot::raw_stamps(&LmbDoc::parse(&format!("[raw_block]\n{} = \"{}\"\n", raw.key, choice.text)));
                    assert_eq!(stamps.len(), 1, "{} = {}", raw.key, choice.text);
                    super::restamp(&stamps);
                    unsafe { super::apply_ours(block) }.expect("settings state");
                    let got = unsafe { super::read(block, at, kind) };
                    let most = ceiling(key, choice.value, title, held);
                    assert!(got <= most, "{} = {} over title {title}: wrote {got}, guard allows {most} (held {held})", raw.key, choice.text);
                    if !held && matches!(key, "rt_directional_shadows" | "rt_local_shadows") {
                        assert_eq!(got, choice.value, "{key} over title {title}");
                    }
                    cases += 1;
                    covered.insert(key);
                }
            }
        }
    }
    println!("law3 clamps: {cases} raw writes, guarded keys {covered:?}");
    for key in ["global_illumination_quality", "rt_directional_shadows", "rt_local_shadows"] {
        assert!(covered.contains(key), "{key} has no raw block row reaching its guard");
    }
}

#[test]
fn law3_saved_ultra_rt_rows_never_bypass_the_guards_either() {
    const NAME: &str = "settings::contract::law3_saved_ultra_rt_rows_never_bypass_the_guards_either";
    const CHILD: &str = "LARP_TEST_CONTRACT_SAVED_CLAMPS";
    if std::env::var_os(CHILD).is_none() {
        for held in [false, true] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", NAME]).env(CHILD, if held { "held" } else { "retail" });
            for var in CLAMP_OPT_INS.iter().chain(&["LARP_SOFT_SHADOWS_LOW", "LARP_SUN_SHADOWS_MEDIUM"]) {
                child.env_remove(var);
            }
            if held {
                child
                    .env("LARP_SOFT_SHADOWS_LOW", "1")
                    .env("LARP_SUN_SHADOWS_MEDIUM", "1")
                    .env("LARP_RT_SUN_ABOVE_LOW", "0")
                    .env("LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL", "0");
            }
            assert!(child.status().unwrap().success(), "shadows held: {held}");
        }
        return;
    }
    let held = std::env::var(CHILD).as_deref() == Ok("held");
    let mut covered = BTreeSet::new();
    for key in GUARDED {
        let Some(index) = SETTINGS.iter().position(|def| def.key == key) else { continue };
        let def = &SETTINGS[index];
        let Target::Field { at, kind } = def.target else { continue };
        for (pick, choice) in def.choices.iter().enumerate() {
            for title in [0.0, 1.0, 2.0, 3.0] {
                fresh_state();
                if let Some(s) = state().as_mut() {
                    s.opts[index].wanted = Some(pick);
                    s.opts[index].running = Some(pick);
                }
                let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
                let block = copy.as_mut_ptr().cast::<u8>();
                unsafe { super::write(block, at, kind, title) };
                super::restamp(&[]);
                unsafe { super::apply_ours(block) }.expect("settings state");
                let got = unsafe { super::read(block, at, kind) };
                let most = ceiling(key, choice.value, title, held);
                assert!(got <= most, "{key} = {} over title {title}: wrote {got}, guard allows {most} (held {held})", choice.text);
                if !held && matches!(key, "rt_directional_shadows" | "rt_local_shadows") {
                    assert_eq!(got, choice.value, "{key} over title {title}");
                }
                covered.insert(key);
            }
        }
    }
    assert_eq!(covered.len(), GUARDED.len(), "{covered:?}");
}
