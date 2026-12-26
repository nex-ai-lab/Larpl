use larp_ui::primitives::Stamp;

use crate::host::GamePauseState;

pub const CHORD_WINDOW_S: f64 = 0.080;
pub const REPEAT_DELAY_S: f64 = 0.320;
pub const REPEAT_SLOW_S: f64 = 0.095;
pub const REPEAT_FAST_S: f64 = 0.045;
pub const REPEAT_RAMP_S: f64 = 1.2;
pub const STICK_DEADZONE: f32 = 0.30;
pub const STICK_PRESS: f32 = 0.55;
pub const STICK_RELEASE: f32 = 0.40;
const MAX_REPEATS_PER_TICK: u32 = 4;
const NAMED_KEYS: usize = 16;
const OWNER_WORDS: usize = (NAMED_KEYS + 256).div_ceil(64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    F9,
    F10,
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
    Tab,
    BackTab,
    M,
    X,
    ShiftF10,
    Other(u8),
}

impl Key {
    fn index(self) -> usize {
        match self {
            Key::F9 => 0,
            Key::F10 => 1,
            Key::Up => 2,
            Key::Down => 3,
            Key::Left => 4,
            Key::Right => 5,
            Key::Enter => 6,
            Key::Escape => 7,
            Key::Tab => 8,
            Key::BackTab => 9,
            Key::M => 10,
            Key::X => 11,
            Key::ShiftF10 => 12,
            Key::Other(code) => NAMED_KEYS + code as usize,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadButton {
    Start,
    Select,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    Other(u8),
}

impl PadButton {
    fn index(self) -> usize {
        match self {
            PadButton::Start => 0,
            PadButton::Select => 1,
            PadButton::DpadUp => 2,
            PadButton::DpadDown => 3,
            PadButton::DpadLeft => 4,
            PadButton::DpadRight => 5,
            PadButton::A => 6,
            PadButton::B => 7,
            PadButton::X => 8,
            PadButton::Y => 9,
            PadButton::Lb => 10,
            PadButton::Rb => 11,
            PadButton::Other(code) => NAMED_KEYS + code as usize,
        }
    }

    fn partner(self) -> Option<PadButton> {
        match self {
            PadButton::Start => Some(PadButton::Select),
            PadButton::Select => Some(PadButton::Start),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadFamily {
    Xbox,
    PlayStation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Xbox,
    PlayStation,
    Keyboard,
}

impl From<PadFamily> for Device {
    fn from(f: PadFamily) -> Self {
        match f {
            PadFamily::Xbox => Device::Xbox,
            PadFamily::PlayStation => Device::PlayStation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputKind {
    Key {
        key: Key,
        down: bool,
    },
    Pad {
        button: PadButton,
        down: bool,
        family: PadFamily,
    },
    Stick {
        x: f32,
        y: f32,
        family: PadFamily,
    },
    PointerMove {
        x: f32,
        y: f32,
    },
    PointerButton {
        x: f32,
        y: f32,
        down: bool,
        displayed: Stamp,
    },
    Wheel {
        notches: i8,
    },
    FocusLost,
    ControllerDisconnected,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputEvent {
    pub t: f64,
    pub kind: InputKind,
}

impl InputEvent {
    pub fn focus_lost(t: f64) -> Self {
        Self {
            t,
            kind: InputKind::FocusLost,
        }
    }

    pub fn controller_disconnected(t: f64) -> Self {
        Self {
            t,
            kind: InputKind::ControllerDisconnected,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Consume,
    Defer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    ToggleSheet,
    CycleHud,
    Nav(Dir),
    Activate,
    Back,
    PrevTab,
    NextTab,
    FixOrUndo,
    ToggleMode,
    Scroll(i8),
    Click { x: f32, y: f32, displayed: Stamp },
    Hover { x: f32, y: f32 },
    Device(Device),
    Search,
    Type(u8),
}

/// The backspace byte [`Action::Type`] carries to remove the query's last character.
pub const BACKSPACE: u8 = 0x08;
const SLASH: u8 = 0xBF;
pub(crate) const SPACE: Key = Key::Other(0x20);

const ACTIONS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Actions {
    buf: [Action; ACTIONS],
    len: usize,
}

impl Default for Actions {
    fn default() -> Self {
        Self {
            buf: [Action::Back; ACTIONS],
            len: 0,
        }
    }
}

impl Actions {
    fn push(&mut self, a: Action) {
        if self.len < ACTIONS {
            self.buf[self.len] = a;
            self.len += 1;
        }
    }

    fn retain_panel_shortcuts(&mut self) {
        let mut kept = 0;
        for i in 0..self.len {
            let action = self.buf[i];
            if matches!(action, Action::ToggleSheet | Action::CycleHud | Action::Device(_)) {
                self.buf[kept] = action;
                kept += 1;
            }
        }
        self.len = kept;
    }

    pub fn as_slice(&self) -> &[Action] {
        &self.buf[..self.len]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replay {
    pub button: PadButton,
    pub family: PadFamily,
}

pub const REPLAYS: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replays {
    buf: [Replay; REPLAYS],
    len: usize,
}

impl Default for Replays {
    fn default() -> Self {
        Self {
            buf: [Replay {
                button: PadButton::Other(0),
                family: PadFamily::Xbox,
            }; REPLAYS],
            len: 0,
        }
    }
}

impl Replays {
    fn one(r: Replay) -> Self {
        let mut out = Self::default();
        out.buf[0] = r;
        out.len = 1;
        out
    }

    pub fn as_slice(&self) -> &[Replay] {
        &self.buf[..self.len]
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Routed {
    pub verdict: Verdict,
    pub replays: Replays,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteCtx {
    pub sheet_open: bool,
    pub pause: GamePauseState,
    pub searching: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Game,
    Overlay,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Owners {
    game: [u64; OWNER_WORDS],
    overlay: [u64; OWNER_WORDS],
}

impl Owners {
    fn mask(i: usize) -> (usize, u64) {
        (i / 64, 1 << (i % 64))
    }

    fn get(&self, i: usize) -> Option<Owner> {
        let (w, b) = Self::mask(i);
        if self.game[w] & b != 0 {
            Some(Owner::Game)
        } else if self.overlay[w] & b != 0 {
            Some(Owner::Overlay)
        } else {
            None
        }
    }

    fn claim(&mut self, i: usize, verdict: Verdict) {
        let (w, b) = Self::mask(i);
        self.game[w] &= !b;
        self.overlay[w] &= !b;
        match verdict {
            Verdict::Pass => self.game[w] |= b,
            Verdict::Consume => self.overlay[w] |= b,
            Verdict::Defer => {}
        }
    }

    fn release(&mut self, i: usize) -> Verdict {
        let owner = self.get(i);
        self.claim(i, Verdict::Defer);
        match owner {
            Some(Owner::Overlay) => Verdict::Consume,
            _ => Verdict::Pass,
        }
    }

    fn game_held(&self) -> bool {
        self.game.iter().any(|&w| w != 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Key(Key),
    Pad(PadButton),
    Stick,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Repeat {
    dir: Dir,
    source: Source,
    t_down: f64,
    next: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    button: PadButton,
    family: PadFamily,
    t: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InputController {
    device: Device,
    pending: Option<Pending>,
    held: [Option<f64>; 2],
    keys: Owners,
    pads: Owners,
    pointer: Option<Owner>,
    repeat: Option<Repeat>,
    stick: Option<Dir>,
    space_peek: bool,
    start_peek: Option<f64>,
}

impl Default for InputController {
    fn default() -> Self {
        Self::new()
    }
}

pub fn repeat_interval(held: f64) -> f64 {
    let u = ((held - REPEAT_DELAY_S) / REPEAT_RAMP_S).clamp(0.0, 1.0);
    let smooth = u * u * (3.0 - 2.0 * u);
    REPEAT_SLOW_S + (REPEAT_FAST_S - REPEAT_SLOW_S) * smooth
}

fn chord_slot(b: PadButton) -> usize {
    match b {
        PadButton::Start => 0,
        _ => 1,
    }
}

fn pad_dir(b: PadButton) -> Option<Dir> {
    match b {
        PadButton::DpadUp => Some(Dir::Up),
        PadButton::DpadDown => Some(Dir::Down),
        PadButton::DpadLeft => Some(Dir::Left),
        PadButton::DpadRight => Some(Dir::Right),
        _ => None,
    }
}

fn typed(key: Key) -> Option<u8> {
    match key {
        Key::M => Some(b'm'),
        Key::X => Some(b'x'),
        Key::Other(code @ 0x41..=0x5A) => Some(code.to_ascii_lowercase()),
        Key::Other(code @ (0x30..=0x39 | 0x20 | BACKSPACE)) => Some(code),
        Key::Other(0xBD) => Some(b'-'),
        _ => None,
    }
}

fn key_dir(k: Key) -> Option<Dir> {
    match k {
        Key::Up => Some(Dir::Up),
        Key::Down => Some(Dir::Down),
        Key::Left => Some(Dir::Left),
        Key::Right => Some(Dir::Right),
        _ => None,
    }
}

pub fn stick_dir(x: f32, y: f32, current: Option<Dir>) -> Option<Dir> {
    let m = (x * x + y * y).sqrt();
    if m < STICK_DEADZONE {
        return None;
    }
    let dominant = if x.abs() > y.abs() {
        if x > 0.0 { Dir::Right } else { Dir::Left }
    } else if y > 0.0 {
        Dir::Up
    } else {
        Dir::Down
    };
    match current {
        Some(d) if m >= STICK_RELEASE && d == dominant => Some(d),
        _ if m >= STICK_PRESS => Some(dominant),
        Some(d) if m >= STICK_RELEASE => Some(d),
        _ => None,
    }
}

fn open_verdict(ctx: RouteCtx) -> Verdict {
    if ctx.sheet_open {
        Verdict::Consume
    } else {
        Verdict::Pass
    }
}

impl InputController {
    pub fn new() -> Self {
        Self {
            device: Device::Keyboard,
            pending: None,
            held: [None; 2],
            keys: Owners::default(),
            pads: Owners::default(),
            pointer: None,
            repeat: None,
            stick: None,
            space_peek: false,
            start_peek: None,
        }
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn key_owner(&self, key: Key) -> Option<Owner> {
        self.keys.get(key.index())
    }

    pub fn pad_owner(&self, button: PadButton) -> Option<Owner> {
        self.pads.get(button.index())
    }

    pub fn game_holds_anything(&self) -> bool {
        self.keys.game_held() || self.pads.game_held() || self.pointer == Some(Owner::Game)
    }

    pub fn reset_held(&mut self) {
        self.repeat = None;
    }

    pub(crate) fn cancel_peek(&mut self) {
        self.space_peek = false;
        self.start_peek = None;
    }

    pub(crate) fn peeking(&self, t: f64) -> bool {
        self.space_peek || self.start_peek.is_some_and(|start| t - start > CHORD_WINDOW_S)
    }

    fn peek_requested(&self) -> bool {
        self.space_peek || self.start_peek.is_some()
    }

    pub fn repeating(&self) -> bool {
        self.repeat.is_some()
    }

    fn note_device(&mut self, d: Device, out: &mut Actions) {
        if self.device != d {
            self.device = d;
            out.push(Action::Device(d));
        }
    }

    fn flush_pending(&mut self) -> Replays {
        match self.pending.take() {
            Some(p) => {
                self.pads.claim(p.button.index(), Verdict::Pass);
                Replays::one(Replay {
                    button: p.button,
                    family: p.family,
                })
            }
            None => Replays::default(),
        }
    }

    fn start_repeat(&mut self, dir: Dir, source: Source, t: f64) {
        self.repeat = Some(Repeat {
            dir,
            source,
            t_down: t,
            next: t + REPEAT_DELAY_S,
        });
    }

    fn stop_repeat(&mut self, source: Source) {
        if self.repeat.is_some_and(|r| r.source == source) {
            self.repeat = None;
        }
    }

    fn focus_lost(&mut self) {
        self.cancel_peek();
        self.reset_held();
        if let Some(p) = self.pending.take() {
            self.pads.claim(p.button.index(), Verdict::Consume);
        }
        self.held = [None; 2];
    }

    /// Forgets every held key, button and pointer press and returns a deferred Start or Select to the game.
    pub fn release_all(&mut self) -> Replays {
        self.cancel_peek();
        let replays = self.flush_pending();
        self.reset_held();
        self.held = [None; 2];
        self.keys = Owners::default();
        self.pads = Owners::default();
        self.pointer = None;
        self.stick = None;
        replays
    }

    fn controller_disconnected(&mut self) {
        self.start_peek = None;
        self.reset_held();
        self.pending = None;
        self.held = [None; 2];
        self.pads = Owners::default();
        self.stick = None;
    }

    pub fn route(&mut self, ev: InputEvent, ctx: RouteCtx) -> (Routed, Actions) {
        let mut out = Actions::default();
        let mut replays = Replays::default();
        let verdict = match ev.kind {
            InputKind::Key { key, down } => {
                self.note_device(Device::Keyboard, &mut out);
                self.route_key(key, down, ev.t, ctx, &mut out)
            }
            InputKind::Pad {
                button,
                down,
                family,
            } => {
                self.note_device(family.into(), &mut out);
                let (v, r) = self.route_pad(button, down, family, ev.t, ctx, &mut out);
                replays = r;
                v
            }
            InputKind::Stick { x, y, family } => {
                if (x * x + y * y).sqrt() >= STICK_DEADZONE {
                    self.note_device(family.into(), &mut out);
                }
                self.route_stick(x, y, ev.t, ctx, &mut out)
            }
            InputKind::PointerMove { x, y } => {
                self.note_device(Device::Keyboard, &mut out);
                if ctx.sheet_open {
                    out.push(Action::Hover { x, y });
                }
                open_verdict(ctx)
            }
            InputKind::PointerButton {
                x,
                y,
                down,
                displayed,
            } => {
                self.note_device(Device::Keyboard, &mut out);
                self.route_pointer(x, y, down, displayed, ctx, &mut out)
            }
            InputKind::Wheel { notches } => {
                self.note_device(Device::Keyboard, &mut out);
                if ctx.sheet_open && notches != 0 {
                    out.push(Action::Scroll(notches));
                }
                open_verdict(ctx)
            }
            InputKind::FocusLost => {
                self.focus_lost();
                Verdict::Pass
            }
            InputKind::ControllerDisconnected => {
                self.controller_disconnected();
                Verdict::Pass
            }
        };
        if self.peek_requested() {
            self.reset_held();
            out.retain_panel_shortcuts();
        }
        (Routed { verdict, replays }, out)
    }

    fn route_pointer(
        &mut self,
        x: f32,
        y: f32,
        down: bool,
        displayed: Stamp,
        ctx: RouteCtx,
        out: &mut Actions,
    ) -> Verdict {
        if !down {
            return match self.pointer.take() {
                Some(Owner::Overlay) => Verdict::Consume,
                _ => Verdict::Pass,
            };
        }
        if let Some(Owner::Game) = self.pointer {
            return Verdict::Pass;
        }
        if !ctx.sheet_open {
            self.pointer = Some(Owner::Game);
            return Verdict::Pass;
        }
        self.pointer = Some(Owner::Overlay);
        out.push(Action::Click { x, y, displayed });
        Verdict::Consume
    }

    fn route_key(
        &mut self,
        key: Key,
        down: bool,
        t: f64,
        ctx: RouteCtx,
        out: &mut Actions,
    ) -> Verdict {
        let i = key.index();
        if !down {
            if key == SPACE {
                self.space_peek = false;
            }
            self.stop_repeat(Source::Key(key));
            return self.keys.release(i);
        }
        match self.keys.get(i) {
            Some(Owner::Game) => return Verdict::Pass,
            Some(Owner::Overlay) => return Verdict::Consume,
            None => {}
        }
        let v = self.press_key(key, t, ctx, out);
        self.keys.claim(i, v);
        v
    }

    fn press_key(&mut self, key: Key, t: f64, ctx: RouteCtx, out: &mut Actions) -> Verdict {
        match key {
            Key::F9 => {
                out.push(Action::CycleHud);
                return Verdict::Consume;
            }
            Key::F10 | Key::ShiftF10 if ctx.sheet_open || ctx.pause.allows_sheet() => {
                out.push(Action::ToggleSheet);
                return Verdict::Consume;
            }
            _ => {}
        }
        if !ctx.sheet_open {
            return Verdict::Pass;
        }
        if ctx.searching
            && let Some(c) = typed(key)
        {
            out.push(Action::Type(c));
            return Verdict::Consume;
        }
        if key == SPACE {
            self.space_peek = true;
            return Verdict::Consume;
        }
        if key == Key::Other(SLASH) {
            out.push(Action::Search);
            return Verdict::Consume;
        }
        if let Some(d) = key_dir(key) {
            out.push(Action::Nav(d));
            self.start_repeat(d, Source::Key(key), t);
            return Verdict::Consume;
        }
        let action = match key {
            Key::Enter => Some(Action::Activate),
            Key::Escape => Some(Action::Back),
            Key::Tab => Some(Action::NextTab),
            Key::BackTab => Some(Action::PrevTab),
            Key::M => Some(Action::ToggleMode),
            Key::X => Some(Action::FixOrUndo),
            _ => None,
        };
        if let Some(a) = action {
            out.push(a);
        }
        Verdict::Consume
    }

    fn route_pad(
        &mut self,
        button: PadButton,
        down: bool,
        family: PadFamily,
        t: f64,
        ctx: RouteCtx,
        out: &mut Actions,
    ) -> (Verdict, Replays) {
        if !down {
            return self.release_pad(button);
        }
        let i = button.index();
        match self.pads.get(i) {
            Some(Owner::Game) => return (Verdict::Pass, Replays::default()),
            Some(Owner::Overlay) => return (Verdict::Consume, Replays::default()),
            None if self.pending.is_some_and(|p| p.button == button) => {
                return (Verdict::Defer, Replays::default());
            }
            None => {}
        }
        let (v, replays) = match button.partner() {
            Some(partner) => self.press_chord_button(button, partner, family, t, ctx, out),
            None => {
                let replays = self.flush_pending();
                (self.press_pad(button, t, ctx, out), replays)
            }
        };
        self.pads.claim(i, v);
        (v, replays)
    }

    fn press_pad(
        &mut self,
        button: PadButton,
        t: f64,
        ctx: RouteCtx,
        out: &mut Actions,
    ) -> Verdict {
        if !ctx.sheet_open {
            return Verdict::Pass;
        }
        if let Some(d) = pad_dir(button) {
            out.push(Action::Nav(d));
            self.start_repeat(d, Source::Pad(button), t);
            return Verdict::Consume;
        }
        let action = match button {
            PadButton::A => Some(Action::Activate),
            PadButton::B => Some(Action::Back),
            PadButton::X => Some(Action::FixOrUndo),
            PadButton::Y => Some(Action::ToggleMode),
            PadButton::Lb => Some(Action::PrevTab),
            PadButton::Rb => Some(Action::NextTab),
            _ => None,
        };
        if let Some(a) = action {
            out.push(a);
        }
        Verdict::Consume
    }

    fn release_pad(&mut self, button: PadButton) -> (Verdict, Replays) {
        if button == PadButton::Start {
            self.start_peek = None;
        }
        self.stop_repeat(Source::Pad(button));
        if button.partner().is_some() {
            self.held[chord_slot(button)] = None;
        }
        let replays = if self.pending.is_some_and(|p| p.button == button) {
            self.flush_pending()
        } else {
            Replays::default()
        };
        (self.pads.release(button.index()), replays)
    }

    fn press_chord_button(
        &mut self,
        button: PadButton,
        partner: PadButton,
        family: PadFamily,
        t: f64,
        ctx: RouteCtx,
        out: &mut Actions,
    ) -> (Verdict, Replays) {
        let partner_t = self.held[chord_slot(partner)];
        self.held[chord_slot(button)] = Some(t);
        let chord = match button {
            // Holding Select and pressing Start triggers the chord at any hold duration.
            PadButton::Start => partner_t.is_some(),
            // Pressing Select shortly after Start still triggers if within CHORD_WINDOW_S.
            PadButton::Select => partner_t.is_some_and(|p| t - p <= CHORD_WINDOW_S),
            _ => false,
        };
        if ctx.sheet_open {
            if chord {
                self.cancel_peek();
                out.push(Action::ToggleSheet);
            } else if button == PadButton::Start && !ctx.searching {
                // Give Select the same opportunity to complete the closing chord.
                self.start_peek = Some(t);
            }
            return (Verdict::Consume, self.flush_pending());
        }
        if !ctx.pause.allows_sheet() || ctx.pause == GamePauseState::Loading {
            return (Verdict::Pass, self.flush_pending());
        }
        if ctx.pause == GamePauseState::NativePauseMenu {
            let replays = self.flush_pending();
            if chord {
                out.push(Action::ToggleSheet);
                return (Verdict::Consume, replays);
            }
            return (Verdict::Pass, replays);
        }
        // Reclaim a pending partner (Select pressed simultaneously or <= CHORD_WINDOW_S ago)
        // so neither button leaks to the game.
        if let Some(p) = self.pending {
            if p.button == partner && t - p.t <= CHORD_WINDOW_S {
                self.pending = None;
                self.pads.claim(partner.index(), Verdict::Consume);
                out.push(Action::ToggleSheet);
                return (Verdict::Consume, Replays::default());
            }
        }
        // Partner already held (e.g. Select held > CHORD_WINDOW_S + Start tap): toggle cleanly
        // while keeping the forwarded partner owned by the game for its eventual release.
        if chord {
            let replays = self.flush_pending();
            out.push(Action::ToggleSheet);
            return (Verdict::Consume, replays);
        }
        // Never defer solo Start: pass straight to the title with 0 ms latency.
        if button == PadButton::Start {
            return (Verdict::Pass, self.flush_pending());
        }
        // Solo Select defers briefly (<= CHORD_WINDOW_S = 80 ms) so simultaneous Start+Select
        // or Select+Start suppresses both buttons cleanly.
        let replays = self.flush_pending();
        self.pending = Some(Pending { button, family, t });
        (Verdict::Defer, replays)
    }

    fn route_stick(&mut self, x: f32, y: f32, t: f64, ctx: RouteCtx, out: &mut Actions) -> Verdict {
        let next = stick_dir(x, y, self.stick);
        if next != self.stick {
            self.stop_repeat(Source::Stick);
            self.stick = next;
            if let (Some(d), true) = (next, ctx.sheet_open) {
                out.push(Action::Nav(d));
                self.start_repeat(d, Source::Stick, t);
            }
        }
        open_verdict(ctx)
    }

    pub fn tick(&mut self, t: f64, ctx: RouteCtx) -> (Actions, Replays) {
        let mut out = Actions::default();
        let replays = if self.pending.is_some_and(|p| t - p.t > CHORD_WINDOW_S) {
            self.flush_pending()
        } else {
            Replays::default()
        };
        if !ctx.sheet_open || self.peek_requested() {
            self.repeat = None;
            return (out, replays);
        }
        if let Some(mut r) = self.repeat {
            let mut fired = 0;
            while r.next <= t && fired < MAX_REPEATS_PER_TICK {
                out.push(Action::Nav(r.dir));
                r.next += repeat_interval(r.next - r.t_down);
                fired += 1;
            }
            if r.next <= t {
                r.next = t + repeat_interval(t - r.t_down);
            }
            self.repeat = Some(r);
        }
        (out, replays)
    }

    pub fn pending_deadline(&self) -> Option<f64> {
        self.pending.map(|p| p.t + CHORD_WINDOW_S)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const PLAYING: RouteCtx = RouteCtx {
        sheet_open: false,
        pause: GamePauseState::Playing,
        searching: false,
    };
    const OPEN: RouteCtx = RouteCtx {
        sheet_open: true,
        pause: GamePauseState::Playing,
        searching: false,
    };
    const PAUSED: RouteCtx = RouteCtx {
        sheet_open: false,
        pause: GamePauseState::NativePauseMenu,
        searching: false,
    };

    fn pad(t: f64, button: PadButton, down: bool) -> InputEvent {
        InputEvent {
            t,
            kind: InputKind::Pad {
                button,
                down,
                family: PadFamily::Xbox,
            },
        }
    }

    fn key(t: f64, key: Key, down: bool) -> InputEvent {
        InputEvent {
            t,
            kind: InputKind::Key { key, down },
        }
    }

    fn pointer(t: f64, down: bool) -> InputEvent {
        InputEvent {
            t,
            kind: InputKind::PointerButton {
                x: 10.0,
                y: 10.0,
                down,
                displayed: Stamp::default(),
            },
        }
    }

    fn verdict(c: &mut InputController, ev: InputEvent, ctx: RouteCtx) -> Verdict {
        c.route(ev, ctx).0.verdict
    }

    fn toggles(a: &Actions) -> usize {
        a.as_slice()
            .iter()
            .filter(|a| **a == Action::ToggleSheet)
            .count()
    }

    fn replayed(r: &Replays) -> Vec<PadButton> {
        r.as_slice().iter().map(|r| r.button).collect()
    }

    #[test]
    fn solo_start_passes_with_zero_deferral_while_pad_chord_stays_on_by_default() {
        let defaults = crate::settings::Settings::defaults();
        assert!(
            defaults.is_on(crate::settings::SettingId::PadChord),
            "PadChord stays ON by default for Start+Select"
        );
        for ctx in [PLAYING, PAUSED] {
            let mut c = InputController::new();
            let (r, a) = c.route(pad(1.0, PadButton::Start, true), ctx);
            assert_eq!(r.verdict, Verdict::Pass, "{ctx:?}: solo Start must never defer");
            assert!(r.replays.is_empty());
            assert_eq!(toggles(&a), 0);
            assert_eq!(c.pending_deadline(), None);
            let (r_rel, _) = c.route(pad(1.05, PadButton::Start, false), ctx);
            assert_eq!(r_rel.verdict, Verdict::Pass);
            assert!(r_rel.replays.is_empty());
            assert!(!c.game_holds_anything());
        }
    }

    #[test]
    fn chord_opens_cleanly_on_simultaneous_or_select_held_plus_start() {
        // Simultaneous Start+Select (Select routed first at identical timestamp)
        // and Select followed by Start within CHORD_WINDOW_S suppress both buttons.
        for dt in [0.0, 0.05, 0.079] {
            let mut c = InputController::new();
            assert_eq!(
                verdict(&mut c, pad(1.0, PadButton::Select, true), PLAYING),
                Verdict::Defer
            );
            let (r, a) = c.route(pad(1.0 + dt, PadButton::Start, true), PLAYING);
            assert_eq!(r.verdict, Verdict::Consume);
            assert!(r.replays.is_empty());
            assert_eq!(toggles(&a), 1);
            assert!(c.tick(2.0, OPEN).1.is_empty());
            assert_eq!(
                verdict(&mut c, pad(1.3, PadButton::Select, false), OPEN),
                Verdict::Consume
            );
            assert_eq!(
                verdict(&mut c, pad(1.3, PadButton::Start, false), OPEN),
                Verdict::Consume
            );
            assert!(!c.game_holds_anything());
        }

        // Hold Select past CHORD_WINDOW_S, then tap Start while Select stays held.
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(1.0, PadButton::Select, true), PLAYING),
            Verdict::Defer
        );
        let (_, rep) = c.tick(1.081, PLAYING);
        assert_eq!(replayed(&rep), [PadButton::Select]);
        let (r, a) = c.route(pad(1.25, PadButton::Start, true), PLAYING);
        assert_eq!(r.verdict, Verdict::Consume);
        assert_eq!(toggles(&a), 1);
        assert_eq!(
            verdict(&mut c, pad(1.30, PadButton::Start, false), OPEN),
            Verdict::Consume
        );
        assert_eq!(
            verdict(&mut c, pad(1.35, PadButton::Select, false), OPEN),
            Verdict::Pass,
            "forwarded Select still releases to the game"
        );
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn a_late_partner_after_release_is_two_native_presses_not_a_chord() {
        // Start pressed alone passes immediately; Select arriving after CHORD_WINDOW_S defers alone.
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(1.0, PadButton::Start, true), PLAYING),
            Verdict::Pass
        );
        assert_eq!(c.pad_owner(PadButton::Start), Some(Owner::Game));
        let (r, a) = c.route(pad(1.081, PadButton::Select, true), PLAYING);
        assert_eq!(r.verdict, Verdict::Defer);
        assert_eq!(toggles(&a), 0);

        // Select pressed and released past CHORD_WINDOW_S followed by Start is two native presses.
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(1.0, PadButton::Select, true), PLAYING),
            Verdict::Defer
        );
        let (a, r) = c.tick(1.079, PLAYING);
        assert!(a.as_slice().is_empty() && r.is_empty());
        let (_, r) = c.tick(1.081, PLAYING);
        assert_eq!(replayed(&r), [PadButton::Select]);
        assert_eq!(verdict(&mut c, pad(1.082, PadButton::Select, false), PLAYING), Verdict::Pass);
        let (r, a) = c.route(pad(1.085, PadButton::Start, true), PLAYING);
        assert_eq!(r.verdict, Verdict::Pass);
        assert_eq!(toggles(&a), 0);
    }

    #[test]
    fn a_lone_select_tap_replays_its_press_ahead_of_its_release() {
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(2.0, PadButton::Select, true), PLAYING),
            Verdict::Defer
        );
        let (r, _) = c.route(pad(2.05, PadButton::Select, false), PLAYING);
        assert_eq!(r.verdict, Verdict::Pass);
        assert_eq!(replayed(&r.replays), [PadButton::Select]);
        assert_eq!(c.pending_deadline(), None);
        assert!(c.tick(3.0, PLAYING).1.is_empty());
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn another_button_replays_a_deferred_select_ahead_of_itself() {
        let mut c = InputController::new();
        c.route(pad(0.0, PadButton::Select, true), PLAYING);
        let (r, _) = c.route(pad(0.05, PadButton::A, true), PLAYING);
        assert_eq!(r.verdict, Verdict::Pass);
        assert_eq!(replayed(&r.replays), [PadButton::Select]);
        assert_eq!(c.pad_owner(PadButton::Select), Some(Owner::Game));
    }

    #[test]
    fn repeated_lone_taps_deliver_start_immediately_and_replay_select_once() {
        let mut c = InputController::new();
        let mut t = 0.0;
        let mut downs = 0;
        for i in 0..32 {
            let b = if i % 2 == 0 {
                PadButton::Start
            } else {
                PadButton::Select
            };
            let (r, _) = c.route(pad(t, b, true), PLAYING);
            if b == PadButton::Start {
                assert_eq!(r.verdict, Verdict::Pass);
                downs += 1;
            } else {
                assert_eq!(r.verdict, Verdict::Defer);
                downs += r.replays.as_slice().len();
            }
            t += 0.3;
            let (_, rep) = c.tick(t, PLAYING);
            downs += rep.as_slice().len();
            let (r, _) = c.route(pad(t, b, false), PLAYING);
            downs += r.replays.as_slice().len();
            assert_eq!(r.verdict, Verdict::Pass);
            t += 0.3;
        }
        assert_eq!(downs, 32);
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn native_pause_menu_input_always_passes_through() {
        let mut c = InputController::new();
        for b in [
            PadButton::Start,
            PadButton::A,
            PadButton::B,
            PadButton::DpadDown,
            PadButton::Lb,
        ] {
            assert_eq!(
                verdict(&mut c, pad(0.0, b, true), PAUSED),
                Verdict::Pass,
                "{b:?}"
            );
            assert_eq!(
                verdict(&mut c, pad(0.5, b, false), PAUSED),
                Verdict::Pass,
                "{b:?}"
            );
        }
        assert_eq!(
            verdict(&mut c, key(1.0, Key::Escape, true), PAUSED),
            Verdict::Pass
        );
        assert_eq!(
            verdict(
                &mut c,
                InputEvent {
                    t: 1.0,
                    kind: InputKind::Stick {
                        x: 0.0,
                        y: -1.0,
                        family: PadFamily::Xbox
                    }
                },
                PAUSED
            ),
            Verdict::Pass
        );
    }

    #[test]
    fn the_pause_menu_chord_returns_the_forwarded_select_release_to_the_game() {
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(0.0, PadButton::Select, true), PAUSED),
            Verdict::Pass
        );
        let (r, a) = c.route(pad(0.1, PadButton::Start, true), PAUSED);
        assert_eq!(r.verdict, Verdict::Consume);
        assert_eq!(toggles(&a), 1);
        assert_eq!(
            verdict(&mut c, pad(0.3, PadButton::Select, false), OPEN),
            Verdict::Pass
        );
        assert_eq!(
            verdict(&mut c, pad(0.3, PadButton::Start, false), OPEN),
            Verdict::Consume
        );
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn a_gameplay_key_held_across_f10_releases_to_the_game() {
        let w = Key::Other(0x57);
        let mut c = InputController::new();
        assert_eq!(verdict(&mut c, key(0.0, w, true), PLAYING), Verdict::Pass);
        assert_eq!(
            verdict(&mut c, key(0.1, Key::Other(0x41), true), PLAYING),
            Verdict::Pass
        );
        let (r, a) = c.route(key(0.2, Key::F10, true), PLAYING);
        assert_eq!((r.verdict, toggles(&a)), (Verdict::Consume, 1));
        assert_eq!(verdict(&mut c, key(0.25, w, true), OPEN), Verdict::Pass);
        assert_eq!(verdict(&mut c, key(0.3, w, false), OPEN), Verdict::Pass);
        assert_eq!(
            verdict(&mut c, key(0.3, Key::Other(0x41), false), OPEN),
            Verdict::Pass
        );
        assert_eq!(
            verdict(&mut c, key(0.4, Key::Other(0x44), true), OPEN),
            Verdict::Consume
        );
        assert_eq!(
            verdict(&mut c, key(0.5, Key::Other(0x44), false), PLAYING),
            Verdict::Consume
        );
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn a_pad_button_and_the_pointer_held_across_the_chord_release_to_the_game() {
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(0.0, PadButton::A, true), PLAYING),
            Verdict::Pass
        );
        assert_eq!(verdict(&mut c, pointer(0.0, true), PLAYING), Verdict::Pass);
        c.route(pad(0.1, PadButton::Select, true), PLAYING);
        let (r, a) = c.route(pad(0.15, PadButton::Start, true), PLAYING);
        assert_eq!((r.verdict, toggles(&a)), (Verdict::Consume, 1));
        assert_eq!(
            verdict(&mut c, pad(0.3, PadButton::A, false), OPEN),
            Verdict::Pass
        );
        assert_eq!(verdict(&mut c, pointer(0.3, false), OPEN), Verdict::Pass);
        assert_eq!(verdict(&mut c, pointer(0.4, true), OPEN), Verdict::Consume);
        assert_eq!(
            verdict(&mut c, pointer(0.5, false), PLAYING),
            Verdict::Consume
        );
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn loading_accepts_f10_but_neither_loading_nor_cutscenes_delay_the_pad() {
        for pause in [GamePauseState::Cutscene, GamePauseState::Loading] {
            let ctx = RouteCtx {
                sheet_open: false,
                pause,
                searching: false,
            };
            let mut c = InputController::new();
            let (r, a) = c.route(key(0.0, Key::F10, true), ctx);
            let loading = pause == GamePauseState::Loading;
            assert_eq!(r.verdict, if loading { Verdict::Consume } else { Verdict::Pass });
            assert_eq!(toggles(&a), usize::from(loading));
            assert_eq!(
                verdict(&mut c, pad(0.0, PadButton::Start, true), ctx),
                Verdict::Pass
            );
            let (r, a) = c.route(pad(0.05, PadButton::Select, true), ctx);
            assert_eq!(r.verdict, Verdict::Pass);
            assert_eq!(toggles(&a), 0);
            let (r, a) = c.route(key(0.0, Key::F9, true), ctx);
            assert_eq!(r.verdict, Verdict::Consume);
            assert_eq!(a.as_slice().last(), Some(&Action::CycleHud));
        }
    }

    #[test]
    fn f10_toggles_and_its_release_is_swallowed() {
        let mut c = InputController::new();
        let (r, a) = c.route(key(0.0, Key::F10, true), PLAYING);
        assert_eq!((r.verdict, toggles(&a)), (Verdict::Consume, 1));
        assert_eq!(
            verdict(&mut c, key(0.1, Key::F10, false), OPEN),
            Verdict::Consume
        );
        assert_eq!(
            verdict(&mut c, key(0.2, Key::Escape, true), OPEN),
            Verdict::Consume
        );
        assert_eq!(
            verdict(&mut c, key(0.3, Key::Escape, false), PLAYING),
            Verdict::Consume
        );
        assert_eq!(
            verdict(&mut c, key(0.4, Key::Escape, true), PLAYING),
            Verdict::Pass
        );
    }

    #[test]
    fn shift_f10_toggles_the_drawer_like_f10() {
        for ctx in [PLAYING, OPEN, PAUSED] {
            let mut c = InputController::new();
            let (r, a) = c.route(key(0.0, Key::ShiftF10, true), ctx);
            assert_eq!(r.verdict, Verdict::Consume);
            assert_eq!(a.as_slice(), &[Action::ToggleSheet]);
            assert_eq!(toggles(&a), 1);
            assert_eq!(verdict(&mut c, key(0.1, Key::ShiftF10, false), ctx), Verdict::Consume);
        }
        let cutscene = RouteCtx {
            sheet_open: false,
            pause: GamePauseState::Cutscene,
            searching: false,
        };
        let mut c = InputController::new();
        let (r, a) = c.route(key(0.0, Key::ShiftF10, true), cutscene);
        assert_eq!((r.verdict, a.as_slice()), (Verdict::Pass, &[][..]));
    }

    #[test]
    fn release_all_forgets_every_owner_and_returns_a_deferred_select_to_the_game() {
        let mut c = InputController::new();
        assert_eq!(verdict(&mut c, key(0.0, Key::Escape, true), OPEN), Verdict::Consume);
        assert_eq!(verdict(&mut c, pointer(0.0, true), OPEN), Verdict::Consume);
        assert_eq!(verdict(&mut c, pad(0.0, PadButton::A, true), OPEN), Verdict::Consume);
        assert_eq!(verdict(&mut c, pad(0.1, PadButton::Select, true), PLAYING), Verdict::Defer);
        let replays = c.release_all();
        assert_eq!(replayed(&replays), vec![PadButton::Select]);
        assert_eq!(c.key_owner(Key::Escape), None);
        assert_eq!(c.pad_owner(PadButton::A), None);
        assert_eq!(c.pad_owner(PadButton::Select), None);
        assert_eq!(c.pending_deadline(), None);
        assert_eq!(verdict(&mut c, key(0.2, Key::Escape, true), PLAYING), Verdict::Pass);
        assert_eq!(verdict(&mut c, pointer(0.2, true), PLAYING), Verdict::Pass);
        assert!(c.release_all().is_empty());
    }

    #[test]
    fn an_os_repeat_of_a_held_key_is_not_a_new_press() {
        let mut c = InputController::new();
        let (_, a) = c.route(key(0.0, Key::F9, true), PLAYING);
        assert_eq!(a.as_slice().last(), Some(&Action::CycleHud));
        let (r, a) = c.route(key(0.5, Key::F9, true), PLAYING);
        assert_eq!(r.verdict, Verdict::Consume);
        assert!(a.as_slice().is_empty());
    }

    #[test]
    fn hold_to_repeat_accelerates_from_320_ms_through_95_to_45() {
        let mut c = InputController::new();
        let (_, a) = c.route(pad(0.0, PadButton::DpadDown, true), OPEN);
        assert_eq!(
            a.as_slice(),
            &[Action::Device(Device::Xbox), Action::Nav(Dir::Down)]
        );
        let mut times = Vec::new();
        let mut t = 0.0;
        while t < 3.0 {
            t += 1.0 / 1000.0;
            for a in c.tick(t, OPEN).0.as_slice() {
                assert_eq!(*a, Action::Nav(Dir::Down));
                times.push(t);
            }
        }
        assert!((times[0] - 0.320).abs() < 0.0015, "{}", times[0]);
        let first_gap = times[1] - times[0];
        assert!((first_gap - 0.095).abs() < 0.0015, "{first_gap}");
        let last_gap = times[times.len() - 1] - times[times.len() - 2];
        assert!((last_gap - 0.045).abs() < 0.0015, "{last_gap}");
        for w in times.windows(3) {
            assert!(w[2] - w[1] <= w[1] - w[0] + 0.0015);
        }
        c.route(pad(3.0, PadButton::DpadDown, false), OPEN);
        assert!(c.tick(4.0, OPEN).0.as_slice().is_empty());
    }

    #[test]
    fn repeat_needs_an_accepted_press() {
        let mut c = InputController::new();
        assert_eq!(
            verdict(&mut c, pad(0.0, PadButton::DpadDown, true), PLAYING),
            Verdict::Pass
        );
        assert!(c.tick(1.0, OPEN).0.as_slice().is_empty());
    }

    #[test]
    fn a_hitch_never_bursts_more_than_four_repeats() {
        let mut c = InputController::new();
        c.route(key(0.0, Key::Down, true), OPEN);
        assert_eq!(c.tick(5.0, OPEN).0.as_slice().len(), 4);
        assert!(c.tick(5.01, OPEN).0.as_slice().is_empty());
    }

    fn navs(c: &mut InputController, from: f64, ticks: usize, ctx: RouteCtx) -> usize {
        (1..=ticks)
            .map(|i| c.tick(from + i as f64 * 0.1, ctx).0.as_slice().len())
            .sum()
    }

    #[test]
    fn focus_loss_and_reset_held_stop_repeat_at_once() {
        for lose in 0..3 {
            let mut c = InputController::new();
            c.route(key(0.0, Key::Right, true), OPEN);
            c.route(pad(0.0, PadButton::Start, true), PLAYING);
            match lose {
                0 => {
                    c.route(InputEvent::focus_lost(0.05), OPEN);
                }
                1 => c.reset_held(),
                _ => {
                    c.route(InputEvent::controller_disconnected(0.05), OPEN);
                }
            }
            assert!(!c.repeating());
            assert_eq!(navs(&mut c, 0.05, 10, OPEN), 0, "{lose}");
            assert_eq!(
                verdict(&mut c, key(2.0, Key::Right, false), OPEN),
                Verdict::Consume
            );
        }
    }

    #[test]
    fn a_deferred_select_lost_to_focus_never_reaches_the_game_on_either_edge() {
        let mut c = InputController::new();
        c.route(pad(0.0, PadButton::Select, true), PLAYING);
        let (r, _) = c.route(InputEvent::focus_lost(0.05), PLAYING);
        assert!(r.replays.is_empty());
        assert!(c.tick(1.0, PLAYING).1.is_empty());
        assert_eq!(
            verdict(&mut c, pad(1.1, PadButton::Select, false), PLAYING),
            Verdict::Consume
        );
        assert!(!c.game_holds_anything());
    }

    #[test]
    fn a_controller_disconnect_drops_stick_and_pad_state_but_keeps_keys() {
        let mut c = InputController::new();
        c.route(key(0.0, Key::Other(0x57), true), PLAYING);
        c.route(pad(0.0, PadButton::A, true), PLAYING);
        let stick = InputEvent {
            t: 0.0,
            kind: InputKind::Stick {
                x: 0.9,
                y: 0.0,
                family: PadFamily::Xbox,
            },
        };
        c.route(stick, OPEN);
        assert!(c.repeating());
        c.route(InputEvent::controller_disconnected(0.1), OPEN);
        assert!(!c.repeating());
        assert_eq!(c.pad_owner(PadButton::A), None);
        assert_eq!(c.key_owner(Key::Other(0x57)), Some(Owner::Game));
        let (_, a) = c.route(InputEvent { t: 0.2, ..stick }, OPEN);
        assert_eq!(a.as_slice().last(), Some(&Action::Nav(Dir::Right)));
    }

    #[test]
    fn stick_uses_a_radial_deadzone_with_hysteresis() {
        assert_eq!(stick_dir(0.2, 0.2, None), None);
        assert_eq!(stick_dir(0.5, 0.0, None), None);
        assert_eq!(stick_dir(0.6, 0.1, None), Some(Dir::Right));
        assert_eq!(stick_dir(0.45, 0.0, Some(Dir::Right)), Some(Dir::Right));
        assert_eq!(stick_dir(0.35, 0.0, Some(Dir::Right)), None);
        assert_eq!(stick_dir(0.1, -0.9, Some(Dir::Right)), Some(Dir::Down));
        assert_eq!(stick_dir(0.0, 0.7, None), Some(Dir::Up));
    }

    #[test]
    fn the_wheel_scrolls_only_an_open_sheet_and_otherwise_reaches_the_game() {
        let mut c = InputController::new();
        let wheel = |notches| InputEvent {
            t: 0.0,
            kind: InputKind::Wheel { notches },
        };
        let (r, a) = c.route(wheel(-2), OPEN);
        assert_eq!(r.verdict, Verdict::Consume);
        assert!(a.as_slice().contains(&Action::Scroll(-2)));
        let (r, a) = c.route(wheel(1), PLAYING);
        assert_eq!(r.verdict, Verdict::Pass);
        assert!(!a.as_slice().iter().any(|a| matches!(a, Action::Scroll(_))));
        let (_, a) = c.route(wheel(0), OPEN);
        assert!(!a.as_slice().iter().any(|a| matches!(a, Action::Scroll(_))));
    }

    #[test]
    fn the_last_touched_device_drives_prompts() {
        let mut c = InputController::new();
        let (_, a) = c.route(
            InputEvent {
                t: 0.0,
                kind: InputKind::Pad {
                    button: PadButton::A,
                    down: true,
                    family: PadFamily::PlayStation,
                },
            },
            OPEN,
        );
        assert_eq!(a.as_slice()[0], Action::Device(Device::PlayStation));
        let (_, a) = c.route(
            InputEvent {
                t: 0.1,
                kind: InputKind::PointerMove { x: 1.0, y: 1.0 },
            },
            OPEN,
        );
        assert_eq!(a.as_slice(), &[Action::Device(Device::Keyboard), Action::Hover { x: 1.0, y: 1.0 }]);
        let (_, a) = c.route(
            InputEvent {
                t: 0.2,
                kind: InputKind::Stick {
                    x: 0.1,
                    y: 0.1,
                    family: PadFamily::Xbox,
                },
            },
            OPEN,
        );
        assert!(a.as_slice().is_empty());
        assert_eq!(c.device(), Device::Keyboard);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum Phys {
        Key(Key),
        Pad(PadButton),
        Pointer,
    }

    #[derive(Default)]
    struct Game {
        held: HashSet<Phys>,
        downs: usize,
    }

    impl Game {
        fn down(&mut self, p: Phys) {
            assert!(self.held.insert(p), "{p:?} pressed twice in the game");
            self.downs += 1;
        }

        fn up(&mut self, p: Phys) {
            assert!(self.held.remove(&p), "{p:?} released without a press");
        }

        fn take(&mut self, replays: &Replays) {
            for r in replays.as_slice() {
                self.down(Phys::Pad(r.button));
            }
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    #[test]
    fn every_press_the_game_sees_is_released_and_none_is_released_twice() {
        let inputs = [
            Phys::Key(Key::F9),
            Phys::Key(Key::F10),
            Phys::Key(Key::Right),
            Phys::Key(Key::Down),
            Phys::Key(Key::Enter),
            Phys::Key(Key::Escape),
            Phys::Key(Key::X),
            Phys::Key(Key::Other(0x41)),
            Phys::Key(Key::Other(0x57)),
            Phys::Pad(PadButton::Start),
            Phys::Pad(PadButton::Select),
            Phys::Pad(PadButton::DpadRight),
            Phys::Pad(PadButton::A),
            Phys::Pad(PadButton::B),
            Phys::Pad(PadButton::Other(3)),
            Phys::Pointer,
        ];
        let pauses = [
            GamePauseState::Playing,
            GamePauseState::NativePauseMenu,
            GamePauseState::Cutscene,
            GamePauseState::Loading,
        ];
        let mut total_downs = 0;
        for seed in 1..=24u64 {
            let mut rng = Lcg(seed);
            let mut c = InputController::new();
            let mut game = Game::default();
            let mut held: HashSet<Phys> = HashSet::new();
            let mut ctx = PLAYING;
            let mut t = 0.0;
            for _ in 0..4000 {
                t += [0.0, 0.01, 0.05, 0.12, 0.2, 0.4][rng.next(6)];
                match rng.next(40) {
                    0 => {
                        ctx.pause = pauses[rng.next(4)];
                        if ctx.pause != GamePauseState::Playing {
                            ctx.sheet_open = false;
                        }
                        c.reset_held();
                        continue;
                    }
                    1 => {
                        c.route(InputEvent::focus_lost(t), ctx);
                        continue;
                    }
                    2 => {
                        c.route(InputEvent::controller_disconnected(t), ctx);
                        held.retain(|p| !matches!(p, Phys::Pad(_)));
                        game.held.retain(|p| !matches!(p, Phys::Pad(_)));
                        continue;
                    }
                    3..=8 => {
                        let (actions, replays) = c.tick(t, ctx);
                        game.take(&replays);
                        apply(&mut ctx, &actions);
                        continue;
                    }
                    _ => {}
                }
                let p = inputs[rng.next(inputs.len())];
                let down = !held.contains(&p);
                if down {
                    held.insert(p);
                } else {
                    held.remove(&p);
                }
                let kind = match p {
                    Phys::Key(key) => InputKind::Key { key, down },
                    Phys::Pad(button) => InputKind::Pad {
                        button,
                        down,
                        family: PadFamily::Xbox,
                    },
                    Phys::Pointer => InputKind::PointerButton {
                        x: 0.0,
                        y: 0.0,
                        down,
                        displayed: Stamp::default(),
                    },
                };
                let (routed, actions) = c.route(InputEvent { t, kind }, ctx);
                game.take(&routed.replays);
                if routed.verdict == Verdict::Pass {
                    if down {
                        game.down(p);
                    } else {
                        game.up(p);
                    }
                }
                apply(&mut ctx, &actions);
            }
            for p in held.drain() {
                let kind = match p {
                    Phys::Key(key) => InputKind::Key { key, down: false },
                    Phys::Pad(button) => InputKind::Pad {
                        button,
                        down: false,
                        family: PadFamily::Xbox,
                    },
                    Phys::Pointer => InputKind::PointerButton {
                        x: 0.0,
                        y: 0.0,
                        down: false,
                        displayed: Stamp::default(),
                    },
                };
                let (routed, _) = c.route(InputEvent { t, kind }, ctx);
                game.take(&routed.replays);
                if routed.verdict == Verdict::Pass {
                    game.up(p);
                }
            }
            game.take(&c.tick(t + 1.0, ctx).1);
            assert!(game.held.is_empty(), "seed {seed}: {:?}", game.held);
            assert!(!c.game_holds_anything(), "seed {seed}");
            total_downs += game.downs;
        }
        assert!(total_downs > 1000, "{total_downs}");
    }

    fn apply(ctx: &mut RouteCtx, actions: &Actions) {
        for a in actions.as_slice() {
            match a {
                Action::ToggleSheet if ctx.sheet_open => ctx.sheet_open = false,
                Action::ToggleSheet if ctx.pause.allows_sheet() => ctx.sheet_open = true,
                Action::Back if ctx.sheet_open => ctx.sheet_open = false,
                _ => {}
            }
        }
    }
}
