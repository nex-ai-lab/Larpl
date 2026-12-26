use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use larp_game::settings::{Target, When};
use larp_ingame_ui::host::LockReason;

use crate::modules::gameinput::mouse;

use super::{Pick, QUEUED, State, save, state};

#[derive(Default)]
pub(super) struct Store {
    pub(super) lock_policy: super::extra::LockPolicy,
    pub(super) startup_switches: Option<super::overlay::StartupSwitches>,
    pub(super) edited: BTreeSet<&'static str>,
    pub(super) ephemeral_opts: BTreeSet<&'static str>,
    values: Option<BTreeMap<String, String>>,
    pub(super) preset: Option<super::overlay::Preset>,
    pub(super) canon_doc: std::cell::OnceCell<larp_settings_core::toml::LmbDoc>,
    pub(super) canon_edits: BTreeMap<usize, u16>,
    pub(super) templates: std::cell::OnceCell<Vec<larp_settings_core::presets::Preset>>,
    pub(super) template: Option<u16>,
    pub(super) raw_tweaks: bool,
}

impl Store {
    pub(super) fn at_start() -> Self {
        Self {
            lock_policy: super::extra::LockPolicy::startup(),
            startup_switches: Some(super::overlay::StartupSwitches::read()),
            ..Self::default()
        }
    }

    pub(super) fn with_preset(self, preset: Option<super::overlay::Preset>) -> Self {
        Self { preset, ..self }
    }
}

/// Whether the menu is shown (the map's mouse stays out of the way while it is).
pub fn is_open() -> bool {
    larp_gpu::overlay::ingame::is_open()
}

/// F7 held at this poll; a fresh press switches `first_person`.
pub fn first_person_key(held: bool) {
    static HELD: AtomicBool = AtomicBool::new(false);
    if HELD.swap(held, Ordering::Relaxed) || !held {
        return;
    }
    if let Some(s) = state().as_mut() {
        toggle_first_person(s);
    }
}

pub(super) fn opt_lock(s: &State, index: usize) -> Option<LockReason> {
    let opt = &s.opts[index];
    let var = opt.def.env?;
    if opt.def.key == "resolution" {
        for alias in ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE"] {
            if let Some(reason) = s.store.lock_policy.reason(alias, super::extra::launch_seed(alias)) {
                return Some(reason);
            }
        }
    }
    s.store.lock_policy.reason(var, opt.env.is_some())
}

fn values(s: &State) -> BTreeMap<String, String> {
    s.store.values.clone().unwrap_or_else(|| super::menu_values(&s.path))
}

/// A value of the menu's own file.
pub(super) fn value(s: &State, key: &str) -> Option<String> {
    match &s.store.values {
        Some(v) => v.get(key).cloned(),
        None => super::menu_values(&s.path).remove(key),
    }
}

/// A value of the menu's own file set (`None`: taken out) and the file written.
pub(super) fn set_value(s: &mut State, key: &str, to: Option<&str>) {
    if let Err(e) = write_value(s, key, to) {
        println!("settings       layer key {key} not written ({e})");
    }
}

pub(super) fn set_cached_value(s: &mut State, key: &str, to: Option<&str>) {
    let mut v = values(s);
    match to {
        Some(to) => v.insert(key.to_owned(), to.to_owned()),
        None => v.remove(key),
    };
    s.store.values = Some(v);
}

pub(super) fn write_value(s: &mut State, key: &str, to: Option<&str>) -> std::io::Result<()> {
    set_cached_value(s, key, to);
    if let Some(lmb_path) = super::lmb_config::active_path() {
        return super::lmb_config::update_atomic(&lmb_path, |doc| {
            super::lmb_config::set_menu_value(doc, key, to);
        });
    }
    let text: String = s.store.values.iter().flatten().map(|(k, x)| format!("{k} = {x}\n")).collect();
    save(&super::menu_path(&s.path), &text)
}

/// The file's value of option `o` becomes `to`: written to the file at
/// once, and given to the title at once or at the next start.
pub(super) fn change(s: &mut State, o: usize, to: Pick) {
    let opt = &s.opts[o];
    if opt_lock(s, o).is_some() || (opt.env.is_none() && opt.wanted == to) {
        return;
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    let when = apply_pick(s, o, to);
    let saved = match persist_pick(s, o) {
        Ok(()) => format!("written to {}", s.path.display()),
        Err(e) => format!("not written to {} ({e})", s.path.display()),
    };
    let when = match when {
        When::Now if !def.target.in_block() => "at once, by the layer".to_owned(),
        When::Reset if !def.target.in_block() => "at the title's frame reset, which the layer asks for".to_owned(),
        When::Now => "at once".to_owned(),
        When::Reset => "at once, by the title's frame reset".to_owned(),
        When::Start(why) => format!("at the next start ({why})"),
    };
    println!("settings       {} {} -> {}, {when}; {saved}", def.key, was, s.opts[o].text(to));
}

fn first_person_opt(s: &State) -> Option<usize> {
    s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
}

pub(super) fn toggle_first_person(s: &mut State) {
    if let Some(o) = first_person_opt(s) {
        change(s, o, Some(usize::from(!crate::firstperson::on())));
    }
}

/// Controller camera-shortcut toggle: switches first-person for the current
/// session only so tapping a pad shortcut never writes `first_person = true`
/// into `lmb.toml` / `settings.ini` for the next launch.
pub(super) fn toggle_first_person_session(s: &mut State) {
    let Some(o) = first_person_opt(s) else {
        return;
    };
    if opt_lock(s, o).is_some() {
        return;
    }
    let was = s.opts[o].text(s.opts[o].wanted);
    let to = Some(usize::from(!crate::firstperson::on()));
    let _ = apply_pick(s, o, to);
    println!("settings       pad: {} {} -> {}, session only (not written)", s.opts[o].def.key, was, s.opts[o].text(to));
}

pub(super) fn apply_pick(s: &mut State, o: usize, to: Pick) -> When {
    if opt_lock(s, o).is_some() {
        return s.opts[o].when(s.live);
    }
    release_seed(&mut s.opts[o]);
    let opt = &mut s.opts[o];
    let def = opt.def;
    opt.wanted = to;
    let when = opt.when(s.live);
    match when {
        When::Now | When::Reset if !def.target.in_block() => {
            opt.running = to;
            opt.launch_value = None;
            super::ours(def.target, to.map(|i| def.choices[i].value));
        }
        When::Now | When::Reset => {
            opt.launch_value = None;
            opt.queued = Some(to);
            QUEUED.store(true, Ordering::Release);
        }
        When::Start(_) => super::await_start(def, to),
    }
    if def.key == SYNC_INTERVAL && !matches!(when, When::Start(_)) {
        larp_gpu::set_sync_interval(live_sync_interval(to.map(|i| def.choices[i].value)));
    }
    when
}

pub(super) const SYNC_INTERVAL: &str = "sync_interval";

#[cfg(test)]
pub(super) static GPU_SYNC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(super) fn live_sync_interval(refreshes: Option<f64>) -> Option<u32> {
    refreshes.filter(|n| n.is_finite() && *n >= 1.0).map(|n| n.min(4.0) as u32)
}

/// Applies an exact continuous numeric value (e.g. `frame_rate = 90`, `hdr_peak_nits = 1234`,
/// `hdr_game_nits = 240`) that may fall off F10's discrete stops.
pub(super) fn apply_continuous(s: &mut State, o: usize, value: f64) -> When {
    if opt_lock(s, o).is_some() {
        return s.opts[o].when(s.live);
    }
    release_seed(&mut s.opts[o]);
    let opt = &mut s.opts[o];
    let def = opt.def;
    let exact_pick = if def.key == "frame_rate" {
        def.choices.iter().position(|c| c.text != "unlimited" && (c.value - value).abs() < 1e-4)
    } else {
        super::choice_pick(def, value)
    };
    opt.wanted = exact_pick;
    let when = opt.when(s.live);
    match when {
        When::Now | When::Reset if !def.target.in_block() => {
            opt.running = exact_pick;
            opt.launch_value = if exact_pick.is_none() { Some(value) } else { None };
            super::ours(def.target, Some(value));
        }
        When::Now | When::Reset => {
            opt.launch_value = if exact_pick.is_none() { Some(value) } else { None };
            opt.queued = Some(exact_pick);
            QUEUED.store(true, Ordering::Release);
        }
        When::Start(_) => super::await_start(def, exact_pick),
    }
    when
}

pub(super) fn persist_pick(s: &mut State, o: usize) -> std::io::Result<()> {
    persist_picks(s, &[o])
}

pub(super) fn release_seed(opt: &mut super::Opt) {
    if let Some((_, value)) = opt.env.take() {
        opt.launch_value = Some(value);
        opt.running = super::choice_pick(opt.def, value);
    }
}

pub(super) fn persist_picks(s: &mut State, picks: &[usize]) -> std::io::Result<()> {
    let choices = picks.iter().map(|&o| {
        let opt = &s.opts[o];
        let unset = if opt.def.key == "resolution" { "match_monitor" } else { "default" };
        let text = opt.wanted.map_or(unset, |i| opt.def.choices[i].text);
        (opt.def, text)
    });
    for (def, text) in choices.clone() {
        s.file.set(def.key, text, def.page);
    }
    if let Some(lmb_path) = super::lmb_config::active_path() {
        return super::lmb_config::update_atomic(&lmb_path, |doc| {
            for (def, text) in choices {
                super::lmb_config::set_game_setting(doc, def.key, text);
            }
        });
    }
    save(&s.path, &s.file.text())
}

/// Value to persist for `mixed_input` in `settings.ini` (`None` clears the key
/// when matching the controls-mode default: `on` in Auto/Mnk, `off` in Pad).
pub(super) fn persisted_mixed_input_value(on: bool, mode: mouse::ControlsMode) -> Option<&'static str> {
    let default_on = mode != mouse::ControlsMode::Pad;
    if on == default_on {
        None
    } else if on {
        Some("on")
    } else {
        Some("off")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_input_persists_explicit_on_in_pad_mode_and_off_in_auto_mnk() {
        use mouse::ControlsMode::{Auto, Mnk, Pad};

        assert_eq!(persisted_mixed_input_value(true, Auto), None);
        assert_eq!(persisted_mixed_input_value(false, Auto), Some("off"));
        assert_eq!(persisted_mixed_input_value(true, Mnk), None);
        assert_eq!(persisted_mixed_input_value(false, Mnk), Some("off"));
        assert_eq!(persisted_mixed_input_value(true, Pad), Some("on"));
        assert_eq!(persisted_mixed_input_value(false, Pad), None);
        assert_eq!(super::super::parse_dof_value("on"), Some(true));
        assert_eq!(super::super::parse_dof_value("off"), Some(false));
    }

    #[test]
    fn pad_first_person_toggle_is_session_only_and_does_not_persist() {
        let _guard = crate::firstperson::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::firstperson::set(false);

        let mut probe = super::super::MenuProbe::new();
        let dir = std::env::temp_dir().join(format!("larp-fp-session-only-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.ini");
        probe.0.path = path.clone();

        let fp_idx = first_person_opt(&probe.0).expect("first_person option");

        toggle_first_person_session(&mut probe.0);
        assert!(crate::firstperson::on());
        assert_eq!(probe.0.opts[fp_idx].wanted, Some(1));
        assert_eq!(probe.0.opts[fp_idx].running, Some(1));
        assert!(!path.exists(), "session-only toggle must not write settings file");
        assert!(!probe.0.file.text().contains("first_person"));

        toggle_first_person_session(&mut probe.0);
        assert!(!crate::firstperson::on());
        assert_eq!(probe.0.opts[fp_idx].wanted, Some(0));
        assert!(!path.exists(), "session-only toggle off must not write settings file");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
