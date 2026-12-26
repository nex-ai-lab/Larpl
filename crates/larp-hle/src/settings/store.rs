use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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
    pub(super) menu: super::menu::Menu,
    pub(super) reset_edited: Option<Instant>,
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
    super::menu_open() || larp_gpu::overlay::ingame::is_open()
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
            if when == When::Reset {
                s.store.reset_edited = Some(Instant::now());
            }
            QUEUED.store(true, Ordering::Release);
        }
        When::Start(_) => super::await_start(def, to),
    }
    if def.key == SYNC_INTERVAL && !matches!(when, When::Start(_)) {
        larp_gpu::set_sync_interval(live_sync_interval(to.map(|i| def.choices[i].value)));
    }
    when
}

const RESET_REST: Duration = Duration::from_millis(900);

pub(super) struct Due {
    pub(super) picks: Vec<(usize, Pick)>,
    pub(super) resting: bool,
}

pub(super) fn take_due(s: &mut State, now: Instant) -> Due {
    let rest = s.store.reset_edited.is_some_and(|at| now.saturating_duration_since(at) < RESET_REST);
    let mut due = Due { picks: Vec::new(), resting: false };
    for (i, opt) in s.opts.iter_mut().enumerate() {
        let Some(pick) = opt.queued else { continue };
        if rest && opt.when_for(s.live, pick) == When::Reset {
            due.resting = true;
            continue;
        }
        opt.queued = None;
        due.picks.push((i, pick));
    }
    if !due.resting {
        s.store.reset_edited = None;
    }
    due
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
    use std::mem::offset_of;

    use larp_game::settings::BLOCK_SIZE;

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

    #[repr(C)]
    struct Title {
        vtable: *const usize,
        pending: u8,
        restart: u8,
        sets: u32,
        current: [u8; BLOCK_SIZE],
        given: [u8; BLOCK_SIZE],
    }

    extern "system" fn set(manager: usize, block: usize) -> u8 {
        // SAFETY: `Menu::frame` passes its own `Title` and a block of BLOCK_SIZE bytes.
        unsafe {
            let title = &mut *(manager as *mut Title);
            title.sets += 1;
            std::ptr::copy_nonoverlapping(block as *const u8, title.given.as_mut_ptr(), BLOCK_SIZE);
        }
        1
    }

    struct Menu {
        state: std::sync::Mutex<Option<State>>,
        title: Box<Title>,
        _slots: Box<[usize; 1]>,
        dir: std::path::PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Menu {
        fn open(name: &str) -> Self {
            let lock = super::super::inbox::tests::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let dir = std::env::temp_dir().join(format!("larp-reset-rest-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let none = larp_game::hooks::Function { rva: 0, entry: &[], rip_relative: &[] };
            let mut state = super::super::MenuProbe::new().0;
            state.path = dir.join("settings.ini");
            state.manager = Some(Box::leak(Box::new(larp_game::hooks::SettingsManager {
                apply: none,
                update: none,
                needs_update: none,
                current_at: offset_of!(Title, current),
                pending_flag_at: offset_of!(Title, pending),
                restart_flag_at: offset_of!(Title, restart),
                set_slot: 0,
            })));
            let slots = Box::new([set as *const () as usize]);
            let title = Box::new(Title {
                vtable: slots.as_ptr(),
                pending: 0,
                restart: 0,
                sets: 0,
                current: [0; BLOCK_SIZE],
                given: [0; BLOCK_SIZE],
            });
            Self { state: std::sync::Mutex::new(Some(state)), title, _slots: slots, dir, _lock: lock }
        }

        fn step(&mut self, key: &str, text: &str) {
            let s = self.state.get_mut().unwrap().as_mut().unwrap();
            let o = s.opts.iter().position(|o| o.def.key == key).unwrap();
            let pick = s.opts[o].def.choices.iter().position(|c| c.text == text);
            assert!(pick.is_some(), "{key} {text}");
            change(s, o, pick);
        }

        fn state(&mut self) -> &mut State {
            self.state.get_mut().unwrap().as_mut().unwrap()
        }

        fn rests_from(&mut self) -> Instant {
            self.state().store.reset_edited.expect("a reset rests")
        }

        fn frame(&mut self, now: Instant) -> u32 {
            let manager = &raw mut *self.title as usize;
            // SAFETY: a manager laid out as the state's table says, with its set in slot 0.
            unsafe { super::super::give_due(manager, self.state.lock().unwrap(), now) };
            self.title.sets
        }

        fn title_applies(&mut self, block: &mut [u8; BLOCK_SIZE]) {
            unsafe { super::super::put_ours(self.state(), block.as_mut_ptr()) };
            self.title.current = *block;
        }

        fn take(&mut self) {
            assert_eq!(self.title.sets, 1);
            self.title.sets = 0;
            let mut block = self.title.given;
            self.title_applies(&mut block);
        }

        fn given(&self, key: &str) -> f64 {
            let def = larp_game::settings::SETTINGS.iter().find(|s| s.key == key).unwrap();
            // SAFETY: a block of BLOCK_SIZE bytes.
            unsafe { super::super::get(self.title.given.as_ptr(), def.target) }.unwrap()
        }
    }

    impl Drop for Menu {
        fn drop(&mut self) {
            QUEUED.store(false, Ordering::Release);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    const ALMOST: Duration = Duration::from_millis(899);

    fn word(block: &[u8; BLOCK_SIZE], at: usize) -> u32 {
        u32::from_le_bytes(block[at..at + 4].try_into().unwrap())
    }

    fn block_with(words: &[(usize, u32)]) -> [u8; BLOCK_SIZE] {
        let mut block = [0; BLOCK_SIZE];
        for &(at, word) in words {
            block[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        block
    }

    fn alone(name: &str) -> bool {
        const CHILD: &str = "LARP_TEST_STORE_ALONE";
        if std::env::var_os(CHILD).is_some() {
            return false;
        }
        let exact = format!("settings::store::tests::{name}");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        assert!(child.args(["--exact", &exact, "--nocapture"]).env(CHILD, "1").status().unwrap().success());
        true
    }

    #[test]
    fn a_block_row_set_back_to_default_gives_the_title_its_own_value_back() {
        use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY, When};
        if alone("a_block_row_set_back_to_default_gives_the_title_its_own_value_back") {
            return;
        }
        let mut menu = Menu::open("default-stock");
        let rows: Vec<_> = RAW_BLOCK_REGISTRY
            .iter()
            .filter(|raw| raw.kind == BlockKind::I32 && raw.when != When::Restart && raw.key != "global_illumination_quality")
            .collect();
        assert!(rows.len() > 20, "{}", rows.len());
        let stock: Vec<_> = rows.iter().enumerate().map(|(i, raw)| (raw.offset, 40 + i as u32)).collect();
        menu.title_applies(&mut block_with(&stock));
        for raw in &rows {
            super::super::set_raw_override(raw.offset, raw.kind, Some(3.0));
        }
        assert_eq!(menu.frame(Instant::now()), 1);
        menu.take();
        for raw in &rows {
            assert_eq!(word(&menu.title.current, raw.offset), 3, "{}", raw.key);
            super::super::set_raw_override(raw.offset, raw.kind, None);
        }
        let mut stale = menu.title.current;
        menu.title_applies(&mut stale.clone());
        assert_eq!(menu.frame(Instant::now()), 1);
        menu.title_applies(&mut stale);
        menu.take();
        let left: Vec<_> = rows.iter().map(|raw| (raw.offset, word(&menu.title.current, raw.offset))).collect();
        assert_eq!(left, stock);

        let changed_by_the_title: Vec<_> = stock.iter().map(|&(at, v)| (at, v + 100)).collect();
        menu.title_applies(&mut block_with(&changed_by_the_title));
        super::super::set_raw_override(rows[0].offset, rows[0].kind, Some(1.0));
        super::super::set_raw_override(rows[0].offset, rows[0].kind, None);
        assert_eq!(menu.frame(Instant::now()), 1);
        assert_eq!(word(&menu.title.given, rows[0].offset), 140);
    }

    #[test]
    fn an_explicit_lod_scale_outranks_view_distance_and_default_writes_one_once() {
        use larp_settings_core::registry::BlockKind;
        const AT: usize = 0x524;
        if alone("an_explicit_lod_scale_outranks_view_distance_and_default_writes_one_once") {
            return;
        }
        let mut menu = Menu::open("lod");
        let mut world = 1.0f32;
        super::super::lod_scale_at(&raw mut world as usize);
        let seen = |world: &f32| unsafe { std::ptr::from_ref(world).read_volatile() };
        menu.title_applies(&mut block_with(&[(AT, 1.0f32.to_bits())]));
        let step = |menu: &mut Menu| {
            menu.frame(Instant::now());
            menu.take();
            super::super::lod_scale_once();
        };

        super::super::set_lod_default(Some(1.5));
        step(&mut menu);
        assert_eq!((seen(&world), word(&menu.title.current, AT)), (1.5, 1.5f32.to_bits()));
        super::super::set_raw_override(AT, BlockKind::F32, Some(2.0));
        step(&mut menu);
        assert_eq!((seen(&world), word(&menu.title.current, AT)), (2.0, 2.0f32.to_bits()));
        super::super::set_lod_default(Some(0.75));
        step(&mut menu);
        assert_eq!((seen(&world), word(&menu.title.current, AT)), (2.0, 2.0f32.to_bits()));
        super::super::set_raw_override(AT, BlockKind::F32, None);
        step(&mut menu);
        assert_eq!((seen(&world), word(&menu.title.current, AT)), (0.75, 0.75f32.to_bits()));
        super::super::set_lod_default(Some(1.0));
        step(&mut menu);
        assert_eq!((seen(&world), word(&menu.title.current, AT)), (1.0, 1.0f32.to_bits()));

        world = 0.5;
        super::super::lod_scale_once();
        assert_eq!(seen(&world), 0.5, "the title's own scale is left alone after the one release");
        super::super::lod_scale_at(0);
    }

    #[test]
    fn ultra_gi_switches_the_title_between_its_own_quality_and_ultra() {
        use larp_settings_core::registry::BlockKind;
        const AT: usize = 0x4a8;
        if alone("ultra_gi_switches_the_title_between_its_own_quality_and_ultra") {
            return;
        }
        let mut menu = Menu::open("ultra-gi");
        let _ready = crate::rtultra::testing::q3_ready();
        menu.title_applies(&mut block_with(&[(AT, 1)]));
        for _ in 0..2 {
            super::super::ask_gi_ultra(true).unwrap();
            assert_eq!(menu.frame(Instant::now()), 1);
            menu.take();
            assert_eq!(word(&menu.title.current, AT), 3);
            super::super::ask_gi_ultra(false).unwrap();
            assert_eq!(menu.frame(Instant::now()), 1);
            menu.take();
            assert_eq!(word(&menu.title.current, AT), 1);
        }
        super::super::set_raw_override(AT, BlockKind::I32, Some(2.0));
        super::super::ask_gi_ultra(true).unwrap();
        assert_eq!(menu.frame(Instant::now()), 1);
        menu.take();
        assert_eq!(word(&menu.title.current, AT), 2, "a saved global illumination quality stays the user's");
        assert!(super::super::gi_ultra_held_by_quality(menu.state()), "and F10 says so");
        super::super::set_raw_override(AT, BlockKind::I32, None);
        super::super::ask_gi_ultra(false).unwrap();
        menu.frame(Instant::now());
    }

    #[test]
    fn rapid_reset_edits_become_one_submission_once_they_rest() {
        let mut menu = Menu::open("coalesce");
        menu.step("mirror_quality", "low");
        let first = menu.rests_from();
        std::thread::sleep(Duration::from_millis(5));
        for text in ["medium", "high", "ultra"] {
            menu.step("mirror_quality", text);
        }
        menu.step("subsurface_scatter_quality", "high");
        super::super::overlay::apply(menu.state(), larp_ingame_ui::SettingId::MotionBlur, 2).unwrap();
        let last = menu.rests_from();
        assert!(last > first);
        assert_eq!(menu.frame(first + RESET_REST), 1, "only the live blur strength");
        assert_eq!(menu.given("mirror_quality"), 0.0);
        assert_eq!(menu.frame(last), 1);
        assert_eq!(menu.frame(last + ALMOST), 1);
        assert!(QUEUED.load(Ordering::Acquire));
        assert_eq!(menu.frame(last + RESET_REST), 2);
        assert_eq!(menu.given("mirror_quality"), 3.0);
        assert_eq!(menu.given("subsurface_scatter_quality"), 2.0);
        assert_eq!(menu.given("motion_blur"), 1.0);
        assert_eq!(menu.state().store.reset_edited, None);
        assert_eq!(menu.frame(last + RESET_REST * 2), 2);
    }

    #[test]
    fn live_edits_go_at_once_and_do_not_lengthen_the_rest() {
        let mut menu = Menu::open("live");
        menu.step("gamma", "20");
        assert_eq!(menu.state().store.reset_edited, None);
        assert_eq!(menu.frame(Instant::now()), 1);
        assert_eq!(menu.given("gamma"), 20.0);

        menu.step("mirror_quality", "ultra");
        let last = menu.rests_from();
        menu.step("gamma", "10");
        menu.step("motion_blur_scale", "2");
        menu.step("sun_shadow_sharpness", "1000");
        let sun = menu.state().opts.iter().find(|o| o.def.key == "sun_shadow_sharpness").unwrap();
        assert_eq!((sun.running, sun.queued), (sun.wanted, None));
        assert_eq!(menu.rests_from(), last);
        assert_eq!(menu.frame(last), 2);
        assert_eq!(menu.given("gamma"), 10.0);
        assert_eq!(menu.given("motion_blur_scale"), 2.0);
        assert_eq!(menu.given("mirror_quality"), 0.0);
        assert_eq!(menu.frame(last + RESET_REST), 3);
        assert_eq!(menu.given("mirror_quality"), 3.0);
        crate::sunreach::ask(None);
    }

    #[test]
    fn a_busy_manager_gets_the_rested_resets_when_it_is_free() {
        let mut menu = Menu::open("busy");
        menu.step("mirror_quality", "high");
        let last = menu.rests_from();
        menu.title.restart = 1;
        assert_eq!(menu.frame(last + RESET_REST), 0);
        menu.title.restart = 0;
        menu.title.pending = 1;
        assert_eq!(menu.frame(last + RESET_REST * 2), 0);
        assert!(QUEUED.load(Ordering::Acquire));
        menu.title.pending = 0;
        assert_eq!(menu.frame(last + RESET_REST * 3), 1);
        assert_eq!(menu.given("mirror_quality"), 2.0);
        assert_eq!(menu.frame(last + RESET_REST * 4), 1);
    }
}
