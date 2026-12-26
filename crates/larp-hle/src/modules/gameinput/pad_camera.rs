use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use super::{DOWN, LEFT_STICK, PADS, PadConnection, PadState, RIGHT_STICK, X};

const SQUARE_DPAD_DOWN: u32 = X | DOWN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bind {
    Off,
    SquareDpadDown,
    StickClicks,
    SteamGrip,
}

const UNREAD: u8 = u8::MAX;
static BIND: AtomicU8 = AtomicU8::new(UNREAD);

impl Bind {
    const ALL: [Self; 4] = [
        Self::Off,
        Self::SquareDpadDown,
        Self::StickClicks,
        Self::SteamGrip,
    ];

    fn from_choice(choice: u8) -> Option<Self> {
        Self::ALL.get(usize::from(choice)).copied()
    }

    fn choice(self) -> u8 {
        self as u8
    }

    fn from_text(text: &str) -> Self {
        match text.trim().to_ascii_lowercase().as_str() {
            "square_dpad_down" | "square+dpad_down" | "x_dpad_down" | "3" => {
                Self::SquareDpadDown
            }
            "off" | "0" | "false" | "no" | "none" => Self::Off,
            "stick_clicks" | "1" => Self::StickClicks,
            "steam_grip" | "2" => Self::SteamGrip,
            _ => Self::Off,
        }
    }
}

pub(super) fn binding() -> Bind {
    if let Some(bind) = Bind::from_choice(BIND.load(Ordering::Relaxed)) {
        return bind;
    }
    let start = Bind::from_text(&std::env::var("LARP_PAD_FIRST_PERSON").unwrap_or_default());
    let _ = BIND.compare_exchange(UNREAD, start.choice(), Ordering::Relaxed, Ordering::Relaxed);
    Bind::from_choice(BIND.load(Ordering::Relaxed)).unwrap_or(start)
}

pub(super) fn set_binding(choice: u8) {
    if let Some(bind) = Bind::from_choice(choice) {
        BIND.store(bind.choice(), Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Edge {
    connection: Option<PadConnection>,
    held: bool,
    suppress: u32,
}

impl Edge {
    fn step(&mut self, connection: Option<PadConnection>, down: bool, in_play: bool) -> bool {
        let fire =
            connection.is_some() && self.connection == connection && !self.held && down && in_play;
        self.connection = connection;
        self.held = down;
        fire
    }

    fn step_with_mask(
        &mut self,
        bind: Bind,
        connection: Option<PadConnection>,
        pad: Option<PadState>,
        grips: u8,
        in_play: bool,
    ) -> (bool, u32) {
        let (down, blocked_by_trigger) = pad.map_or((false, false), |p| {
            (held(bind, p, grips), trigger_blocks(bind, p))
        });
        if connection.is_none()
            || self.connection != connection
            || !in_play
            || bind != Bind::SquareDpadDown
        {
            self.suppress = 0;
        }
        let fire = self.step(connection, down, in_play && !blocked_by_trigger);
        if bind == Bind::SquareDpadDown && in_play {
            let raw_buttons = pad.map_or(0, |p| p.buttons);
            if fire {
                self.suppress = SQUARE_DPAD_DOWN;
            } else {
                self.suppress &= raw_buttons;
            }
        }
        (fire, self.suppress)
    }
}

fn held(bind: Bind, pad: PadState, grips: u8) -> bool {
    match bind {
        Bind::Off => false,
        Bind::SquareDpadDown => pad.buttons & SQUARE_DPAD_DOWN == SQUARE_DPAD_DOWN,
        Bind::StickClicks => pad.buttons & (LEFT_STICK | RIGHT_STICK) == (LEFT_STICK | RIGHT_STICK),
        Bind::SteamGrip => grips & 1 != 0,
    }
}

/// `PadPressure` uses `L3 + R3` while either trigger is fully held (`>= 1.0`).
/// Keep both `Bind::StickClicks` and `Bind::SquareDpadDown` from firing while
/// RT/LT triggers are fully held.
fn trigger_blocks(bind: Bind, pad: PadState) -> bool {
    matches!(bind, Bind::StickClicks | Bind::SquareDpadDown)
        && (pad.left_trigger >= 1.0 || pad.right_trigger >= 1.0)
}

/// VIEW and MENU are never changed. The independent bind fires once per press.
/// When `Bind::SquareDpadDown` fires, its chord buttons (`X | DOWN`) are masked
/// from `pads` until released so the character wheel or jump/action do not leak.
pub(super) fn poll(
    bind: Bind,
    connections: [Option<PadConnection>; PADS],
    raw_pads: [Option<PadState>; PADS],
    pads: &mut [Option<PadState>; PADS],
    grips: [u8; PADS],
    in_play: bool,
) -> bool {
    static EDGES: Mutex<[Edge; PADS]> = Mutex::new(
        [const {
            Edge {
                connection: None,
                held: false,
                suppress: 0,
            }
        }; PADS],
    );
    let mut edges = super::lock(&EDGES);
    let mut toggled = false;
    for slot in 0..PADS {
        let (fire, mask) =
            edges[slot].step_with_mask(bind, connections[slot], raw_pads[slot], grips[slot], in_play);
        toggled |= fire;
        if mask != 0
            && let Some(pad) = pads[slot].as_mut()
        {
            pad.buttons &= !mask;
        }
    }
    toggled
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::gameinput::{A, MENU, VIEW};

    #[test]
    fn view_and_pause_go_through_immediately_and_only_the_separate_bind_toggles() {
        let mut edge = Edge::default();
        let id = Some(PadConnection::XInput);
        assert!(!edge.step(id, false, true));
        let tap = PadState {
            buttons: VIEW | MENU,
            ..PadState::default()
        };
        assert!(!edge.step(id, held(Bind::StickClicks, tap, 0), true));
        assert_eq!(tap.buttons, VIEW | MENU);
        let both = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            ..PadState::default()
        };
        let down = held(Bind::StickClicks, both, 0);
        assert!(!edge.step(id, down, false));
        assert!(!edge.step(id, down, true));
        assert!(!edge.step(id, false, true));
        assert!(edge.step(id, down, true));
        assert!(!edge.step(id, down, true));
        assert!(held(Bind::SteamGrip, PadState::default(), 1));
        assert!(!held(Bind::SteamGrip, PadState::default(), 2));
    }

    #[test]
    fn the_camera_bind_follows_the_menu_without_a_restart() {
        for (choice, bind) in [
            (3, Bind::SteamGrip),
            (2, Bind::StickClicks),
            (1, Bind::SquareDpadDown),
            (0, Bind::Off),
        ] {
            set_binding(choice);
            assert_eq!(binding(), bind);
        }
        set_binding(9);
        assert_eq!(binding(), Bind::Off);
        for square_bind in ["square_dpad_down", "square+dpad_down", "x_dpad_down", "3"] {
            assert_eq!(Bind::from_text(square_bind), Bind::SquareDpadDown, "{square_bind:?}");
        }
        assert_eq!(Bind::from_text(" Steam_Grip "), Bind::SteamGrip);
        assert_eq!(Bind::from_text("2"), Bind::SteamGrip);
        assert_eq!(Bind::from_text("stick_clicks"), Bind::StickClicks);
        assert_eq!(Bind::from_text("1"), Bind::StickClicks);
        for off in ["", " ", "default", "DEFAULT", "off", " OFF ", "0", "false", "no", "none", "unknown"] {
            assert_eq!(Bind::from_text(off), Bind::Off, "{off}");
        }
    }

    #[test]
    fn square_dpad_down_toggles_once_suppresses_chord_and_leaves_focus_untouched() {
        let mut edge = Edge::default();
        let id = Some(PadConnection::XInput);
        // Connect idle.
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(PadState::default()), 0, true),
            (false, 0)
        );
        // Focus mode (L3 + R3) never fires or gets masked under SquareDpadDown.
        let focus = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            ..PadState::default()
        };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(focus), 0, true),
            (false, 0)
        );
        // Single button presses pass through unmasked.
        let just_x = PadState { buttons: X, ..PadState::default() };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(just_x), 0, true),
            (false, 0)
        );
        let just_down = PadState { buttons: DOWN, ..PadState::default() };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(just_down), 0, true),
            (false, 0)
        );
        // Pressing X/Square + D-Pad Down fires once and masks both bits while keeping unrelated buttons.
        let chord = PadState { buttons: X | DOWN | A, ..PadState::default() };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(chord), 0, true),
            (true, X | DOWN)
        );
        // Held chord does not re-fire and stays masked.
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(chord), 0, true),
            (false, X | DOWN)
        );
        // Asymmetric release: X released while DOWN still held keeps DOWN masked (no character-wheel leak).
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(just_down), 0, true),
            (false, DOWN)
        );
        // Full release clears suppression so subsequent presses pass through cleanly.
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(PadState::default()), 0, true),
            (false, 0)
        );
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(just_down), 0, true),
            (false, 0)
        );
    }

    #[test]
    fn square_dpad_down_does_not_fire_while_trigger_is_fully_held() {
        let mut edge = Edge::default();
        let id = Some(PadConnection::XInput);
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(PadState::default()), 0, true),
            (false, 0)
        );

        let lt_chord = PadState {
            buttons: X | DOWN,
            left_trigger: 1.0,
            ..PadState::default()
        };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(lt_chord), 0, true),
            (false, 0)
        );
        // Releasing LT while still holding X+DOWN must not fire either.
        let chord_only = PadState {
            buttons: X | DOWN,
            ..PadState::default()
        };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(chord_only), 0, true),
            (false, 0)
        );
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(PadState::default()), 0, true),
            (false, 0)
        );

        let rt_chord = PadState {
            buttons: X | DOWN,
            right_trigger: 1.0,
            ..PadState::default()
        };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(rt_chord), 0, true),
            (false, 0)
        );
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(PadState::default()), 0, true),
            (false, 0)
        );

        // Partial trigger (< 1.0) still toggles cleanly.
        let partial_lt = PadState {
            buttons: X | DOWN,
            left_trigger: 0.5,
            ..PadState::default()
        };
        assert_eq!(
            edge.step_with_mask(Bind::SquareDpadDown, id, Some(partial_lt), 0, true),
            (true, X | DOWN)
        );
    }

    #[test]
    fn stick_clicks_does_not_fire_while_trigger_is_fully_held() {
        let mut edge = Edge::default();
        let id = Some(PadConnection::XInput);
        let step = |edge: &mut Edge, bind: Bind, pad: PadState, grips: u8| {
            edge.step(id, held(bind, pad, grips), !trigger_blocks(bind, pad))
        };
        assert!(!step(&mut edge, Bind::StickClicks, PadState::default(), 0));

        // Left trigger fully held (PadPressure chord): must not fire, even if trigger releases first.
        let lt_chord = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            left_trigger: 1.0,
            ..PadState::default()
        };
        assert!(!step(&mut edge, Bind::StickClicks, lt_chord, 0));
        let sticks_only = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            ..PadState::default()
        };
        assert!(!step(&mut edge, Bind::StickClicks, sticks_only, 0));
        assert!(!step(&mut edge, Bind::StickClicks, PadState::default(), 0));

        // Right trigger fully held: must not fire either.
        let rt_chord = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            right_trigger: 1.0,
            ..PadState::default()
        };
        assert!(!step(&mut edge, Bind::StickClicks, rt_chord, 0));
        assert!(!step(&mut edge, Bind::StickClicks, PadState::default(), 0));

        // Partial trigger (< 1.0) or clean stick click fires once.
        let partial_lt = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            left_trigger: 0.5,
            ..PadState::default()
        };
        assert!(step(&mut edge, Bind::StickClicks, partial_lt, 0));
        assert!(!step(&mut edge, Bind::StickClicks, PadState::default(), 0));

        // SteamGrip is unaffected by triggers.
        let grip_with_lt = PadState {
            left_trigger: 1.0,
            ..PadState::default()
        };
        assert!(step(&mut edge, Bind::SteamGrip, grip_with_lt, 1));
    }
}
