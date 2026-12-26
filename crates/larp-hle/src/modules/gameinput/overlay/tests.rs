use larp_ingame_ui::settings::value;
use larp_ingame_ui::showcase::{RecordingHost, display_4k};
use larp_ingame_ui::input::PadButton;
use larp_ingame_ui::{GamePauseState, InputEvent, OverlayShell, Replays, Routed, SettingId, Settings, SheetState};

use super::super::{A, B, DOWN, KeyState, MENU, PADS, PadState, RIGHT_SHOULDER, VIEW, menu_held, menu_reads};
use super::{Bridge, Router, live, tick_classic};
use crate::settings::MenuProbe;

struct Rig {
    shell: OverlayShell,
    host: RecordingHost,
    t: f64,
    bench: bool,
    taken: usize,
}

impl Router for Rig {
    fn route(&mut self, ev: InputEvent) -> Option<Routed> {
        Some(self.shell.handle(ev, &mut self.host))
    }

    fn tick(&mut self) -> Replays {
        self.shell.tick(self.t, &mut self.host)
    }

    fn set_pause(&mut self, pause: GamePauseState) {
        self.shell.set_pause_state(pause, self.t);
    }

    fn chord_enabled(&self) -> bool {
        !self.bench && self.shell.settings().is_on(SettingId::PadChord)
    }

    fn sheet_open(&self) -> bool {
        self.shell.sheet_state() == SheetState::Open
    }

    fn now(&self) -> f64 {
        self.t
    }

    fn handing_off(&self) -> bool {
        classic_picks(&self.host) > self.taken
    }
}

struct Game {
    rig: Rig,
    bridge: Bridge,
    pause: GamePauseState,
}

impl Game {
    fn new(pause: GamePauseState, chord: bool) -> Self {
        Self::booted(pause, chord, false)
    }

    fn booted(pause: GamePauseState, chord: bool, bench: bool) -> Self {
        let boot = Settings::defaults().with(SettingId::BootHint, value::OFF).with(SettingId::PadChord, u16::from(chord));
        let rig = Rig { shell: OverlayShell::new(boot, display_4k(), 0.0), host: RecordingHost::default(), t: 0.0, bench, taken: 0 };
        Self { rig, bridge: Bridge::default(), pause }
    }

    fn tap(&mut self, t: f64, held: u32, button: u32) -> f64 {
        self.game_buttons(t, held | button);
        self.game_buttons(t + 0.05, held);
        t + 0.1
    }

    fn flip_pad_chord(&mut self, mut t: f64, held: u32) -> f64 {
        while self.rig.shell.tab() != SettingId::PadChord.spec().home {
            assert!(t < 50.0, "RB reaches the chord row's tab");
            t = self.tap(t, held, RIGHT_SHOULDER);
        }
        while self.rig.shell.focused() != Some(SettingId::PadChord) {
            assert!(t < 50.0, "Down reaches the chord row");
            t = self.tap(t, held, DOWN);
        }
        self.tap(t, held, A)
    }

    fn reach_menu_style(&mut self, mut t: f64) -> f64 {
        while self.rig.shell.tab() != SettingId::OverlayStyle.spec().home {
            assert!(t < 50.0, "RB reaches the menu style's tab");
            t = self.tap(t, 0, RIGHT_SHOULDER);
        }
        while self.rig.shell.focused() != Some(SettingId::OverlayStyle) {
            assert!(t < 50.0, "Down reaches the menu style row");
            t = self.tap(t, 0, DOWN);
        }
        t
    }

    fn chord_on(&self) -> bool {
        self.rig.shell.settings().is_on(SettingId::PadChord)
    }

    fn poll(&mut self, t: f64, buttons: u32, vks: &[u8]) -> (u32, Vec<u8>) {
        let (pads, keys) = self.poll_pads(t, &[Some(buttons)], vks);
        (pads[0].unwrap_or(0), keys)
    }

    fn poll_pads(&mut self, t: f64, held: &[Option<u32>], vks: &[u8]) -> ([Option<u32>; PADS], Vec<u8>) {
        self.rig.t = t;
        self.rig.taken = classic_picks(&self.rig.host);
        let mut pads = pads_of(held);
        let mut keys = keys_of(vks);
        self.bridge.poll(&mut self.rig, &mut pads, &keys, self.pause, true);
        self.bridge.filter_keys(&mut keys);
        (pads.map(|p| p.map(|p| p.buttons)), keys.iter().map(|k| k.virtual_key).collect())
    }

    fn game_buttons(&mut self, t: f64, buttons: u32) -> u32 {
        self.poll(t, buttons, &[]).0
    }

    fn open(&self) -> bool {
        self.rig.shell.sheet_state() == SheetState::Open
    }
}

fn classic_picks(host: &RecordingHost) -> usize {
    host.persisted.iter().filter(|&&(id, v)| id == SettingId::OverlayStyle && v == value::OVERLAY_STYLE_CLASSIC).count()
}

fn pads_of(held: &[Option<u32>]) -> [Option<PadState>; PADS] {
    let mut pads: [Option<PadState>; PADS] = [None; PADS];
    for (slot, buttons) in held.iter().enumerate() {
        pads[slot] = buttons.map(|buttons| PadState { buttons, ..PadState::default() });
    }
    pads
}

fn keys_of(vks: &[u8]) -> Vec<KeyState> {
    vks.iter().map(|&virtual_key| KeyState { scan_code: 0, code_point: 0, virtual_key, dead_key: false }).collect()
}

#[test]
fn focus_sampling_is_idle_until_an_open_sheet_or_input_needs_it() {
    let mut g = Game::new(GamePauseState::Playing, true);
    let idle = pads_of(&[Some(0)]);
    assert!(!g.bridge.needs_focus(false, true, &[], &idle));
    assert!(g.bridge.needs_focus(true, true, &[], &idle));
    assert!(g.bridge.needs_focus(false, true, &keys_of(&[0x41]), &idle));
    assert!(g.bridge.needs_focus(false, true, &[], &pads_of(&[Some(MENU)])));
    for chord_button in [MENU, VIEW, MENU | VIEW] {
        assert!(!g.bridge.needs_focus(false, false, &[], &pads_of(&[Some(chord_button)])), "with the chord off Start and Select never ask for focus");
    }
    assert!(g.bridge.needs_focus(false, false, &[], &pads_of(&[Some(A)])));

    g.poll(1.0, 0, &[0x41]);
    assert!(g.bridge.needs_focus(false, true, &[], &idle), "the last key release still needs routing");
    g.poll(1.1, 0, &[]);
    assert!(!g.bridge.needs_focus(false, true, &[], &idle));

    g.game_buttons(2.0, MENU);
    assert!(g.bridge.needs_focus(false, true, &[], &pads_of(&[None])), "the owner can disconnect");
    g.game_buttons(2.1, 0);
    assert!(!g.bridge.needs_focus(false, true, &[], &idle));
}

#[test]
fn with_the_chord_off_by_default_start_and_select_reach_the_game_in_the_same_poll() {
    assert!(Settings::defaults().is_on(SettingId::PadChord), "PadChord stays on by default in catalog");
    for pause in [GamePauseState::Playing, GamePauseState::NativePauseMenu, GamePauseState::Frontend] {
        let mut g = Game::booted(pause, false, false);
        assert!(!g.chord_on(), "the chord is off when disabled");
        assert_eq!(g.game_buttons(1.00, MENU), MENU, "{pause:?}: Start is not held back");
        assert_eq!(g.game_buttons(1.05, MENU | VIEW), MENU | VIEW, "{pause:?}: Start+Select is the game's");
        assert!(!g.open(), "{pause:?}: and opens nothing");
        assert_eq!(g.game_buttons(1.10, 0), 0, "{pause:?}: nothing is replayed");
        assert_eq!(g.game_buttons(2.00, VIEW), VIEW, "{pause:?}: Select alone opens the map at once");
        assert_eq!(g.game_buttons(2.05, 0), 0, "{pause:?}: and is not replayed after release");
        assert_eq!(g.game_buttons(2.50, 0), 0);
        assert!(g.bridge.owner.is_none() && g.bridge.masked == [0; PADS], "{pause:?}: nothing is claimed or masked");
        let input = g.rig.shell.input();
        assert!(input.pending_deadline().is_none(), "{pause:?}: nothing waits in the overlay");
        assert!(input.pad_owner(PadButton::Start).is_none() && input.pad_owner(PadButton::Select).is_none(), "{pause:?}: the overlay never saw them");
    }
}

#[test]
fn with_the_chord_off_f10_opens_the_sheet_and_the_pad_still_drives_it() {
    let mut g = Game::new(GamePauseState::Playing, false);
    g.poll(1.0, 0, &[0x79]);
    g.poll(1.05, 0, &[]);
    assert!(g.open(), "F10 opens the sheet");
    let tab = g.rig.shell.tab();
    let t = g.tap(1.1, 0, RIGHT_SHOULDER);
    assert_ne!(g.rig.shell.tab(), tab, "RB changes tab");
    let focus = g.rig.shell.focused();
    let t = g.tap(t, 0, DOWN);
    assert_ne!(g.rig.shell.focused(), focus, "Down moves the focus");
    assert_eq!(g.game_buttons(t, MENU), 0, "Start pressed into the open sheet is the overlay's");
    assert_eq!(g.game_buttons(t + 0.05, 0), 0);
    assert_eq!(g.game_buttons(t + 0.1, B), 0, "B closes the sheet");
    assert_eq!(g.game_buttons(t + 0.15, 0), 0);
    assert!(!g.open());
    assert_eq!(g.game_buttons(t + 0.2, MENU), MENU, "after closing, Start is the game's at once");
    assert_eq!(g.game_buttons(t + 0.25, 0), 0);
}

#[test]
fn the_controls_toggle_turns_the_chord_on_and_off_live() {
    let mut g = Game::new(GamePauseState::Playing, false);
    g.poll(1.0, 0, &[0x79]);
    g.poll(1.05, 0, &[]);
    let t = g.flip_pad_chord(1.1, 0);
    assert!(g.chord_on(), "A on the row turns the chord on");
    assert_eq!(g.rig.host.persisted.last(), Some(&(SettingId::PadChord, value::ON)));
    let t = g.tap(t, 0, B);
    assert!(!g.open());

    assert_eq!(g.game_buttons(t, MENU), MENU, "solo Start passes immediately with 0 ms lag even with chord on");
    assert_eq!(g.game_buttons(t + 0.05, 0), 0);
    assert_eq!(g.game_buttons(t + 0.1, MENU | VIEW), 0, "simultaneous Start+Select suppresses both buttons");
    assert!(g.open(), "Start+Select opens the sheet without a restart");
    assert_eq!(g.game_buttons(t + 0.15, 0), 0);

    let t = g.flip_pad_chord(t + 0.2, 0);
    assert!(!g.chord_on(), "A again turns it off");
    let t = g.tap(t, 0, B);
    assert!(!g.open());
    assert_eq!(g.game_buttons(t, MENU), MENU, "Start is the game's again at once");
    assert_eq!(g.game_buttons(t + 0.05, MENU | VIEW), MENU | VIEW);
    assert!(!g.open());
    assert_eq!(g.game_buttons(t + 0.1, 0), 0);
}

#[test]
fn start_held_while_the_chord_is_turned_off_is_released_and_never_sticks() {
    let mut g = Game::new(GamePauseState::Playing, true);
    g.poll(1.0, 0, &[0x79]);
    g.poll(1.05, 0, &[]);
    assert_eq!(g.game_buttons(1.1, MENU), 0, "Start pressed into the open sheet is the overlay's");
    let t = g.flip_pad_chord(1.2, MENU);
    assert!(!g.chord_on());
    let t = g.tap(t, MENU, B);
    assert!(!g.open());
    assert_eq!(g.game_buttons(t, MENU), 0, "the held Start stays the overlay's until released");
    assert_eq!(g.game_buttons(t + 0.05, 0), 0);
    assert_eq!(g.game_buttons(t + 0.1, MENU), MENU, "the next Start reaches the game");
    assert_eq!(g.game_buttons(t + 0.15, 0), 0);
    assert!(g.bridge.owner.is_none() && g.bridge.masked == [0; PADS]);
}

#[test]
fn a_lone_start_while_playing_passes_immediately_and_select_replays_after_window() {
    let mut g = Game::new(GamePauseState::Playing, true);
    assert_eq!(g.game_buttons(1.00, MENU), MENU, "solo Start reaches the game on the exact same poll");
    assert_eq!(g.game_buttons(1.10, MENU), MENU, "and stays held while held");
    assert_eq!(g.game_buttons(1.20, 0), 0, "released with the button");

    assert_eq!(g.game_buttons(2.00, VIEW), 0, "Select waits up to 80 ms for Start");
    assert_eq!(g.game_buttons(2.05, VIEW), 0);
    assert_eq!(g.game_buttons(2.10, VIEW), VIEW, "Select is handed back once the 80 ms window passes");
    assert_eq!(g.game_buttons(2.20, 0), 0);

    assert_eq!(g.game_buttons(3.00, VIEW), 0);
    assert_eq!(g.game_buttons(3.04, 0), VIEW, "a quick Select tap is replayed immediately on release");
    assert_eq!(g.game_buttons(3.10, 0), 0, "and is not left held");
    assert!(!g.open());
}

#[test]
fn pause_then_sheet_then_a_lone_start_goes_straight_back_to_the_pause_menu() {
    let mut g = Game::new(GamePauseState::NativePauseMenu, true);
    assert_eq!(g.game_buttons(1.00, MENU), MENU, "in the pause menu a lone Start is not held back");
    assert_eq!(g.game_buttons(1.05, MENU | VIEW), MENU, "Select joining makes the chord");
    assert!(g.open(), "Start+Select over the pause menu opens the sheet");
    assert_eq!(g.game_buttons(1.30, 0), 0, "nothing of the chord reaches the game after release");

    assert_eq!(g.game_buttons(1.50, B), 0, "B closes the sheet and is the overlay's");
    assert_eq!(g.game_buttons(1.60, 0), 0);
    assert!(!g.open());

    assert_eq!(g.game_buttons(2.00, MENU), MENU, "a lone Start goes to the pause menu at once");
    assert_eq!(g.game_buttons(2.05, 0), 0, "and nothing is left held");
    assert!(!g.open());
}

#[test]
fn the_chord_while_playing_opens_the_sheet_and_the_game_sees_neither_button() {
    let mut g = Game::new(GamePauseState::Playing, true);
    assert_eq!(g.game_buttons(1.00, VIEW), 0);
    assert_eq!(g.game_buttons(1.05, MENU | VIEW), 0);
    assert!(g.open());
    assert_eq!(g.game_buttons(1.40, MENU | VIEW), 0, "held chord buttons stay the overlay's");
    assert_eq!(g.game_buttons(1.50, 0), 0);
    assert_eq!(g.game_buttons(2.00, MENU), 0, "Start while the sheet is open is the overlay's");
    assert_eq!(g.game_buttons(2.30, 0), 0);
    assert!(g.open());
}

#[test]
fn f10_toggles_the_sheet_and_keys_held_into_a_close_stay_masked_until_released() {
    let mut g = Game::new(GamePauseState::Playing, true);
    let (_, keys) = g.poll(1.0, 0, &[0x79]);
    assert!(keys.is_empty(), "F10 is the overlay's");
    assert!(g.open());
    let (_, keys) = g.poll(1.1, 0, &[0x79, 0x41]);
    assert!(keys.is_empty(), "keys typed into the open sheet are the overlay's");
    let (_, keys) = g.poll(1.2, 0, &[0x41]);
    assert!(keys.is_empty());
    g.poll(1.3, 0, &[0x41, 0x79]);
    assert!(!g.open(), "F10 again closes it");
    let (_, keys) = g.poll(1.4, 0, &[0x41]);
    assert!(keys.is_empty(), "a key pressed into the sheet stays masked while held");
    let (_, keys) = g.poll(1.5, 0, &[]);
    assert!(keys.is_empty());
    let (_, keys) = g.poll(1.6, 0, &[0x41]);
    assert_eq!(keys, [0x41], "once released, the next press is the game's");
}

#[test]
fn a_bench_run_passes_start_untouched() {
    let mut g = Game::booted(GamePauseState::Playing, true, true);
    assert!(g.chord_on(), "even with the chord saved on");
    assert_eq!(g.game_buttons(1.00, MENU), MENU, "no chord wait under a bench run");
    assert_eq!(g.game_buttons(1.05, MENU | VIEW), MENU | VIEW);
    assert!(!g.open());
    assert_eq!(g.game_buttons(1.10, 0), 0);
}


#[test]
fn a_second_pad_dropping_out_keeps_the_first_pads_select_waiting_and_then_delivered() {
    let mut g = Game::new(GamePauseState::Playing, true);
    assert_eq!(g.poll_pads(1.00, &[Some(VIEW), Some(0)], &[]).0[0], Some(0), "Select waits for a possible Start");
    assert_eq!(g.poll_pads(1.04, &[Some(VIEW), None], &[]).0[0], Some(0), "pad 1 leaving does not drop it");
    assert_eq!(g.poll_pads(1.10, &[Some(VIEW), None], &[]).0[0], Some(VIEW), "pad 0 gets its Select");
    assert_eq!(g.poll_pads(1.15, &[Some(0), None], &[]).0[0], Some(0));

    assert_eq!(g.poll_pads(2.00, &[Some(VIEW), Some(0)], &[]).0[0], Some(0));
    assert_eq!(g.poll_pads(2.02, &[Some(VIEW), None], &[]).0[0], Some(0));
    assert_eq!(g.poll_pads(2.05, &[Some(0), None], &[]).0[0], Some(VIEW), "a tap is replayed to the pad that made it");
    assert_eq!(g.poll_pads(2.10, &[Some(0), None], &[]).0[0], Some(0));
    assert!(!g.open());
}

#[test]
fn two_pads_never_make_one_chord() {
    let mut g = Game::new(GamePauseState::Playing, true);
    assert_eq!(g.poll_pads(1.00, &[Some(VIEW), Some(0)], &[]).0, [Some(0), Some(0), None, None]);
    let (pads, _) = g.poll_pads(1.05, &[Some(VIEW), Some(MENU)], &[]);
    assert_eq!(pads[1], Some(MENU), "pad 1's Start is the game's while pad 0 owns the overlay");
    assert!(!g.open(), "Select on one pad and Start on another is no chord");
    assert_eq!(g.poll_pads(1.10, &[Some(VIEW), Some(MENU)], &[]).0[0], Some(VIEW));
    g.poll_pads(1.15, &[Some(0), Some(0)], &[]);

    g.poll_pads(2.00, &[Some(0), Some(VIEW)], &[]);
    g.poll_pads(2.05, &[Some(0), Some(MENU | VIEW)], &[]);
    assert!(g.open(), "pad 1 alone makes the chord once pad 0 let go");
}

#[test]
fn picking_classic_closes_the_sheet_and_hands_over_to_the_classic_menu() {
    let mut g = Game::new(GamePauseState::Playing, true);
    g.poll(1.0, 0, &[0x79]);
    g.poll(1.1, 0, &[]);
    let t = g.reach_menu_style(2.0);
    let (buttons, keys) = g.poll(t, A, &[]);
    assert_eq!(classic_picks(&g.rig.host), 1, "Classic is saved before the hand-off");
    assert!(g.rig.handing_off());
    assert!(!g.open(), "the modern sheet closes when Classic is picked");
    assert_eq!((buttons, keys), (0, vec![]), "the game never sees the press");
}

struct Host {
    game: Game,
    full: MenuProbe,
    stood_down: bool,
}

impl Host {
    fn poll(&mut self, t: f64, vks: &[u8]) {
        self.poll_with(t, 0, vks);
    }

    fn poll_with(&mut self, t: f64, buttons: u32, vks: &[u8]) {
        let host = (pads_of(&[Some(buttons)]), keys_of(vks));
        let (mut pads, mut keys) = (host.0, host.1.clone());
        let overlay = live(true, self.full.open());
        if overlay {
            if std::mem::take(&mut self.stood_down) {
                self.game.bridge = Bridge::seeded(&host.0, &host.1);
            }
            let g = &mut self.game;
            g.rig.t = t;
            g.rig.taken = classic_picks(&g.rig.host);
            g.bridge.poll(&mut g.rig, &mut pads, &keys, g.pause, true);
            g.bridge.filter_keys(&mut keys);
        } else {
            self.stood_down = true;
        }
        let handed = self.game.rig.handing_off() && self.full.hand_over();
        self.game.rig.taken = classic_picks(&self.game.rig.host);
        let (menu_pads, menu_keys) = menu_reads(handed, (&host.0, host.1.as_slice()), (&pads, keys.as_slice()));
        self.full.poll(menu_held(menu_pads, menu_keys, overlay, self.full.open()));
    }
}

#[test]
fn the_classic_pick_held_into_the_classic_menu_fires_nothing_there_and_a_fresh_f10_closes_it() {
    let mut h = Host { game: Game::new(GamePauseState::Playing, true), full: MenuProbe::new(), stood_down: false };
    h.poll(1.0, &[0x79]);
    h.poll(1.1, &[]);
    let t = h.game.reach_menu_style(2.0);
    h.poll_with(t, A, &[]);
    assert_eq!(classic_picks(&h.game.rig.host), 1);
    assert!(h.full.open() && !h.game.open(), "the classic menu takes over in the poll Classic is picked");
    assert!(crate::settings::legacy_open(), "the bridge stands down while the classic menu is open");
    h.poll_with(t + 0.1, A, &[]);
    h.poll_with(t + 0.2, A, &[]);
    assert!(h.full.open(), "A held across the hand-off fires nothing in the classic menu");
    h.poll(t + 0.3, &[]);
    assert!(h.full.open());
    assert!(crate::settings::is_open(), "the mouse stays sealed from the title while the classic menu is open");
    assert!(h.full.poll(0), "the title gets no pad or keyboard input while the classic menu is open");
    h.poll(t + 0.4, &[0x79]);
    assert!(!h.full.open(), "a fresh F10 closes the classic menu");
    assert!(!crate::settings::legacy_open());
    assert_eq!(classic_picks(&h.game.rig.host), 1);
}

#[test]
fn a_bridge_made_while_input_is_held_fires_nothing_until_it_is_let_go() {
    let mut g = Game::new(GamePauseState::Playing, true);
    g.bridge = Bridge::seeded(&pads_of(&[Some(MENU | VIEW)]), &keys_of(&[0x79]));
    let (pads, keys) = g.poll_pads(1.00, &[Some(MENU | VIEW)], &[0x79]);
    assert!(!g.open(), "a held chord or F10 does not open the sheet");
    assert_eq!((pads[0], keys), (Some(MENU | VIEW), vec![0x79]));
    g.poll_pads(1.10, &[Some(0)], &[]);
    g.poll(1.20, 0, &[0x79]);
    assert!(g.open(), "the next press is the overlay's");
}

#[test]
fn the_quick_sheet_stands_down_while_the_full_menu_is_open() {
    assert!(live(true, false));
    assert!(!live(true, true), "never both menus at once");
    assert!(!live(false, false));
}

#[test]
fn the_classic_menu_forwards_the_end_of_loading_and_raises_the_storage_warning() {
    use larp_ingame_ui::ToastKind;
    let mut rig = Game::new(GamePauseState::Loading, true).rig;
    rig.shell.set_prewarm_only(true);
    rig.shell.queue_storage_warning();
    let mut poll = |t: f64, pause: GamePauseState| {
        rig.t = t;
        let followed = rig.shell.pause_state() == pause;
        tick_classic(&mut rig, pause, followed);
        (rig.shell.pause_state(), rig.host.toasts.clone())
    };
    assert_eq!(poll(0.0, GamePauseState::Loading), (GamePauseState::Loading, vec![]));
    assert_eq!(poll(30.0, GamePauseState::Loading), (GamePauseState::Loading, vec![]));
    assert_eq!(poll(30.1, GamePauseState::Playing), (GamePauseState::Playing, vec![ToastKind::StorageWarning]));
    assert_eq!(poll(30.2, GamePauseState::Playing), (GamePauseState::Playing, vec![ToastKind::StorageWarning]));
}

#[test]
fn either_shift_key_modifies_f9() {
    for shift in [0x10, 0xA0, 0xA1] {
        assert!(super::shift_held(&keys_of(&[shift, 0x78])));
    }
    assert!(!super::shift_held(&keys_of(&[0x78])));
}

#[test]
fn frontend_start_select_opens_the_sheet_and_f9_cycles_the_hud() {
    let mut g = Game::new(GamePauseState::Frontend, true);
    g.poll(0.0, 0, &[]);
    assert!(g.poll(0.1, 0, &[0x78]).1.is_empty());
    assert_eq!(g.rig.shell.settings().get(SettingId::PerfHud), value::HUD_EXPANDED);
    assert_eq!(g.game_buttons(0.2, MENU | VIEW), 0);
    assert!(g.open());
    assert!(!g.rig.shell.hint_visible());
}

#[test]
fn frontend_f10_opens_only_the_quick_sheet_and_passes_start_through_when_closed() {
    let mut h = Host { game: Game::new(GamePauseState::Loading, true), full: MenuProbe::new(), stood_down: false };
    h.poll(0.0, &[]);
    h.poll(0.1, &[0x79]);
    assert!(h.game.open() && !h.full.open());
    h.poll(0.2, &[]);
    h.poll(0.3, &[0x79]);
    assert!(!h.game.open() && !h.full.open());
    assert_eq!(h.game.game_buttons(0.4, MENU), MENU);
}
