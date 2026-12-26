use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use larp_game::settings::SETTINGS;
use larp_ingame_ui::SettingId;
use larp_settings_core::registry::{REGISTRY, Surface};
use larp_settings_core::toml::LmbDoc;

use super::super::contract::{Observation, Row, changed, dense_defaults, law2_sweep, observe, pinned, pinned_for, row_of};
use super::super::lmb_config::{self, LmbDocument};
use super::super::{Opt, State, file, store};

const SHARD: &str = "LARP_TEST_CONTRACT_SHARD";
const SHARDS: usize = 8;
use super::{Link, apply, apply_pending_lmb_edit, boot_from, link, shown, stage_lmb_persist};

const CHILD: &str = "LARP_TEST_CONTRACT_F10";
const OVERRIDES: &str = "\n[overrides]\nLARP_CONTRACT_SENTINEL = \"kept verbatim\"\nLARP_SKIP_INTRO = \"\"\n";

// All engine/F10 contract pins burned to zero!
const TITLE_OWNS_AN_UNSET_GAMMA: &[&str] = &[
    "sparse file: apply gamma",
    "sparse file: f10 Gamma",
    "sparse file: game gamma",
    "display.gamma left out: apply gamma",
    "display.gamma left out: f10 Gamma",
    "display.gamma left out: game gamma",
];
const PINNED_LAW2: &[&str] = &[];
const PINNED_F10_DISPLAY: &[&str] = &[];
const PINNED_F10_SAVES: &[&str] = &[];
const PINNED_UNOFFERED: &[&str] = &[];

fn isolated(name: &str, shards: usize, body: impl FnOnce(&Path, &dyn Fn(usize) -> bool)) {
    if std::env::var_os(CHILD).is_none() {
        let children: Vec<(usize, std::process::Child)> = (0..shards)
            .map(|shard| {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", &format!("settings::overlay::contract::{name}"), "--include-ignored", "--nocapture"]);
                for (var, _) in std::env::vars_os() {
                    if var.to_string_lossy().starts_with("LARP_") {
                        child.env_remove(var);
                    }
                }
                child.env(CHILD, name).env(SHARD, shard.to_string());
                (shard, child.spawn().unwrap())
            })
            .collect();
        for (shard, mut child) in children {
            assert!(child.wait().unwrap().success(), "{name} shard {shard} of {shards}");
        }
        return;
    }
    let shard: usize = std::env::var(SHARD).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("larp-contract-f10-{}-{name}-{shard}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    lmb_config::set_active_path(Some(dir.join("lmb.toml")));
    body(&dir, &|index| index % shards == shard);
    let _ = std::fs::remove_dir_all(&dir);
}

fn f10_state(dir: &Path, text: &str) -> State {
    std::fs::write(dir.join("lmb.toml"), text).unwrap();
    let doc = LmbDocument::from_file_text(text);
    let hud = lmb_config::read_menu_values(&doc).remove("overlay_hud");
    let mut state = State {
        path: dir.join("settings.ini"),
        file: file::File::parse(""),
        opts: SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
            .collect(),
        store: store::Store::default(),
        manager: None,
        live: true,
        applied: false,
    };
    for (key, value) in lmb_config::read_game_settings(&doc) {
        if let Some(o) = state.opts.iter_mut().find(|o| o.def.key == key)
            && super::super::take_saved(o, &value)
        {
            o.running = o.wanted;
        }
    }
    let _ = state.store.canon_doc.set(doc.canonical_doc());
    store::set_cached_value(&mut state, "overlay_hud", hud.as_deref());
    boot_fg_camera(&doc);
    state
}

fn boot_fg_camera(doc: &LmbDocument) {
    let camera = lmb_config::build_startup_plan(doc, false).resolve(|_| false).into_iter().find_map(|change| match change {
        lmb_config::StartupEnv::Menu("LARP_FG_CAMERA", camera) => Some(camera),
        _ => None,
    });
    larp_gpu::dlssfg::set_camera_mode(camera.as_deref().unwrap_or_default());
}

fn f10_seen(dir: &Path, text: &str) -> Observation {
    let settings = boot_from(&f10_state(dir, text));
    SettingId::ALL.into_iter().map(|id| (format!("f10 {id:?}"), format!("{:?}", settings.known(id)))).collect()
}

fn observe_all(dir: &Path, text: &str) -> Observation {
    let mut seen = observe(text);
    seen.extend(f10_seen(dir, text));
    seen
}

fn offered_by(row: Row) -> Vec<SettingId> {
    SettingId::ALL
        .into_iter()
        .filter(|id| id.canon().is_some_and(|canon| canon.section == row.section() && canon.key == row.key()))
        .collect()
}

fn runtime_display(id: SettingId) -> bool {
    matches!(link(id), Link::KbmEnabled | Link::KeyboardDriving | Link::Achievements | Link::Session | Link::Template)
}

#[test]
fn law2_every_value_off_its_default_has_a_distinct_effect_through_boot_and_f10() {
    isolated("law2_every_value_off_its_default_has_a_distinct_effect_through_boot_and_f10", SHARDS, |dir, keep| {
        let started = Instant::now();
        let sweep = law2_sweep(&|text| observe_all(dir, text), keep);
        println!("law2: {} cases over {} rows in {:?}", sweep.cases, Row::all().count(), started.elapsed());
        for (location, channels) in &sweep.channels {
            println!("law2 channels {location}: {}", channels.iter().cloned().collect::<Vec<_>>().join(","));
        }
        assert!(sweep.cases > 40, "{} cases", sweep.cases);
        assert_eq!(sweep.violations, pinned_for(PINNED_LAW2, keep), "{:#?}", sweep.violations);
    });
}

#[test]
fn law2_f10_shows_exactly_the_saved_value_of_every_row_it_offers() {
    isolated("law2_f10_shows_exactly_the_saved_value_of_every_row_it_offers", SHARDS, |dir, keep| {
        let mut problems = Vec::new();
        let mut checked = 0;
        let mut runtime = BTreeSet::new();
        for (_, row) in Row::all().enumerate().filter(|(index, _)| keep(*index)) {
            let ids = offered_by(row);
            if ids.is_empty() {
                continue;
            }
            for text in row.variants() {
                let state = f10_state(dir, &row.with(&text).to_toml());
                let saved = row.typed(&text);
                for id in &ids {
                    if runtime_display(*id) {
                        runtime.insert(format!("{id:?}"));
                        continue;
                    }
                    let canon = id.canon().expect("canon");
                    let matching: Vec<usize> = canon
                        .tokens
                        .iter()
                        .enumerate()
                        .filter(|(_, token)| !token.is_empty() && row.typed(token) == saved)
                        .map(|(index, _)| index)
                        .collect();
                    let got = shown(&state, *id);
                    checked += 1;
                    let fits = match got {
                        Some(v) => matching.contains(&usize::from(v)),
                        None => matching.is_empty(),
                    };
                    if !fits {
                        let token = got.and_then(|v| canon.tokens.get(usize::from(v))).copied();
                        problems.push(format!("{}={text} {id:?}: F10 shows {token:?}", row.location()));
                    }
                }
            }
        }
        println!("f10 display: {checked} checks; shown from the running game instead: {runtime:?}");
        assert!(checked > 0, "{checked}");
        problems.sort();
        let mut pins = pinned_for(PINNED_F10_DISPLAY, keep);
        pins.sort();
        assert_eq!(problems, pins, "{problems:#?}");
    });
}

#[test]
fn law2_every_row_both_surfaces_share_has_an_f10_row() {
    let unoffered: Vec<String> = REGISTRY
        .iter()
        .filter(|def| def.surface == Surface::Both && offered_by(Row::Setting(*def)).is_empty())
        .map(|def| format!("{}.{}", def.section, def.key))
        .collect();
    assert_eq!(unoffered, pinned(PINNED_UNOFFERED), "{unoffered:#?}");
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Canon,
    Kept,
    Opt,
}

fn unrelated(row: Row, route: Route) -> (SettingId, u16) {
    match route {
        Route::Canon => SettingId::ALL
            .into_iter()
            .find(|id| {
                *id != SettingId::PathTracing && matches!(link(*id), Link::Canon)
                    && id.canon().is_some_and(|canon| canon.key != row.key() && canon.tokens.get(1).is_some_and(|t| !t.is_empty()))
            })
            .map(|id| (id, 1))
            .expect("an F10 row saved through the canonical model"),
        Route::Kept if row.key() == "perf_overlay" => (SettingId::ReduceMotion, 1),
        Route::Kept => (SettingId::PerfHud, 1),
        Route::Opt if row.key() == "upscaler_mode" => (SettingId::TextureDetail, 1),
        Route::Opt => (SettingId::UpscaleQuality, 0),
    }
}

fn overrides_of(doc: &LmbDocument) -> Vec<(String, String)> {
    doc.section_entries("overrides").into_iter().map(|(key, value)| (key.to_owned(), format!("{value:?}"))).collect()
}

fn save_check(dir: &Path, lossy: &dyn Fn(String) -> String, every_variant: bool, keep: &dyn Fn(usize) -> bool) -> (Vec<String>, usize) {
    let mut problems = Vec::new();
    let mut saves = 0;
    for (_, row) in Row::all().enumerate().filter(|(index, _)| keep(*index)) {
        let variants = row.variants();
        let count = if every_variant { variants.len() } else { variants.len().min(1) };
        for text in &variants[..count] {
            let saved_text = format!("{}{OVERRIDES}", row.with(text).to_toml());
            let before = LmbDocument::from_file_text(&saved_text);
            let value = before.canonical_doc().get(row.section(), row.key()).cloned();
            let overrides = overrides_of(&before);
            let mut state = f10_state(dir, &saved_text);
            for route in [Route::Canon, Route::Kept, Route::Opt] {
                let (id, v) = unrelated(row, route);
                if matches!(route, Route::Opt) {
                    assert!(apply(&mut state, id, v).is_ok(), "{id:?}");
                }
                let edit = stage_lmb_persist(&mut state, id, v).expect("staged");
                let mut doc = before.clone();
                apply_pending_lmb_edit(&mut doc, edit, false, false);
                let after = LmbDocument::from_file_text(&lossy(doc.to_file_text()));
                saves += 1;
                let kept = after.canonical_doc().get(row.section(), row.key()).cloned();
                if kept != value {
                    problems.push(format!("{}={text} after an F10 {id:?} save: {kept:?}", row.location()));
                }
                if overrides_of(&after) != overrides {
                    problems.push(format!("{}={text} [overrides] after an F10 {id:?} save: {:?}", row.location(), overrides_of(&after)));
                }
            }
        }
    }
    (problems, saves)
}

#[test]
fn law2_an_unrelated_f10_save_keeps_every_saved_value_and_the_overrides_verbatim() {
    isolated("law2_an_unrelated_f10_save_keeps_every_saved_value_and_the_overrides_verbatim", SHARDS, |dir, keep| {
        let started = Instant::now();
        let (problems, saves) = save_check(dir, &|text| text, true, keep);
        println!("f10 saves: {saves} unrelated saves in {:?}", started.elapsed());
        assert!(saves > 1500 / SHARDS, "{saves}");
        assert_eq!(problems, pinned_for(PINNED_F10_SAVES, keep), "{problems:#?}");
    });
}

fn without(text: &str, section: &str, key: Option<&str>) -> String {
    let mut doc = LmbDoc::parse(text);
    let keys: Vec<String> = match key {
        Some(key) => vec![key.to_owned()],
        None => doc.section(section).map(|(key, _)| key.to_string()).collect(),
    };
    for key in keys {
        doc.remove(section, &key);
    }
    doc.to_toml()
}

#[test]
fn law2_lossy_saves_are_each_caught_as_exactly_their_one_loss() {
    isolated("law2_lossy_saves_are_each_caught_as_exactly_their_one_loss", 1, |dir, _| {
        let frame_rate = row_of("display.frame_rate=");
        let keep = &|index: usize| index % 16 == 0 || index == frame_rate;
        let honest: BTreeSet<String> = save_check(dir, &|text| text, false, keep).0.into_iter().collect();
        let (eaten, saves) = save_check(dir, &|text| without(&text, "overrides", None), false, keep);
        let eaten: Vec<String> = eaten.into_iter().filter(|line| !honest.contains(line)).collect();
        assert_eq!(eaten.len(), saves, "every save that eats [overrides] is caught once: {eaten:#?}");
        assert!(eaten.iter().all(|line| line.contains(" [overrides] after ")), "{eaten:#?}");
        let (reverted, _) = save_check(dir, &|text| without(&text, "display", Some("frame_rate")), false, keep);
        let rows: BTreeSet<String> = reverted
            .into_iter()
            .filter(|line| !honest.contains(line))
            .filter_map(|line| line.split('=').next().map(str::to_owned))
            .collect();
        assert_eq!(rows, BTreeSet::from(["display.frame_rate".to_owned()]));
    });
}

#[test]
fn law1_a_sparse_file_behaves_exactly_like_its_dense_defaults() {
    isolated("law1_a_sparse_file_behaves_exactly_like_its_dense_defaults", 1, |dir, _| {
        let dense = observe_all(dir, &dense_defaults().to_toml());
        let mut drift: Vec<String> = changed(&observe_all(dir, ""), &dense).into_iter().map(|key| format!("sparse file: {key}")).collect();
        for row in Row::all().filter(|row| matches!(row, Row::Setting(_))) {
            let mut left_out = dense_defaults();
            left_out.remove(row.section(), row.key());
            drift.extend(
                changed(&observe_all(dir, &left_out.to_toml()), &dense)
                    .into_iter()
                    .map(|key| format!("{} left out: {key}", row.location())),
            );
        }
        assert_eq!(drift, pinned(TITLE_OWNS_AN_UNSET_GAMMA), "{drift:#?}");
    });
}

