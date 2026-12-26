//! `gameinput.dll`: input devices from the host. Gamepads (host slots 0-3)
//! come from SDL3 when available, otherwise XInput. Both can share slots
//! with the native PlayStation HID backend;
//! while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect. `LARP_INPUT_SCRIPT`
//! plays a script of presses on host slot 0 (`script`).
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

mod band;
mod feedback;
mod feel;
pub(crate) use feel::ps5_feel_choice;
pub mod mouse;
mod overlay;
pub mod haptics;

pub(crate) use feedback::set_feedback_strength;
use feedback::{Feedback, Motors};
mod taps;
pub mod playstation;
pub mod prompted;
mod ps5_trigger;
pub mod script;
mod sdl;
mod stats;
mod touchpad;
mod pad_camera;

/// Whether a PlayStation pad (DualSense, DualSense Edge, or DualShock 4) is connected over HID.
pub fn playstation_pad_present() -> bool {
    if script::physical_input_locked() {
        return false;
    }
    playstation::present()
}

pub(crate) fn set_touchpad_map(on: bool) {
    touchpad::set_enabled(on);
}

pub(crate) fn set_pad_first_person(choice: u8) {
    pad_camera::set_binding(choice);
}

/// Stops rumble and releases DualSense adaptive trigger resistance on all open
/// PlayStation pads before process exit (#875).
pub fn stop_playstation_rumble() -> bool {
    #[cfg(windows)]
    {
        playstation::stop_rumble()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether an XInput pad (an Xbox pad, or one a remapper shows as one) is in
/// any of the four slots right now. Asked once at start for the prompt style:
/// an empty slot can take up to ~67 ms to answer.
#[cfg(windows)]
pub fn xinput_pad_present() -> bool {
    if script::physical_input_locked() {
        return false;
    }
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    (0..4u32).any(|slot| {
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        unsafe { XInputGetState(slot, &mut state) == 0 }
    })
}

#[cfg(not(windows))]
pub fn xinput_pad_present() -> bool {
    false
}

/// Installs the DualSense adaptive-trigger, R2 vehicle notch, PS5 rumble curve,
/// dynamic lightbar, and USB PadHaptics audio hooks, and registers a console
/// control handler so Ctrl+C / console close releases active triggers cleanly.
pub fn install_dualsense_triggers() {
    if script::physical_input_locked() {
        return;
    }
    #[cfg(windows)]
    {
        playstation::install_hook();
        haptics::install();
        install_console_ctrl_handler();
    }
}

pub use haptics::DUALSENSE_MOD;

/// Leaves the haptics, the pad speaker and the PS5 feel to that mod; call
/// before [`install_dualsense_triggers`] when it will load.
pub fn defer_dualsense_haptics_to_mod() {
    haptics::defer_to_mod();
}

#[cfg(windows)]
pub(crate) use playstation::set_adaptive_triggers;
#[cfg(windows)]
pub(crate) use haptics::set_haptics;

/// Releases DualSense adaptive triggers (`0x05`), stops rumble motors on all
/// connected PlayStation and XInput pads, and stops USB PadHaptics streaming.
/// Safe to call from any exit path (`lifecycle::end`, `kernel::exit`, crashes).
pub fn shutdown() {
    #[cfg(windows)]
    {
        haptics::stop();
        playstation::stop_rumble();
        host::stop_xinput_rumble();
    }
}

#[cfg(windows)]
pub fn install_console_ctrl_handler() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe extern "system" fn on_ctrl(ctrl_type: u32) -> i32 {
        // CTRL_C_EVENT (0), CTRL_BREAK_EVENT (1), CTRL_CLOSE_EVENT (2).
        if ctrl_type <= 2 {
            shutdown();
        }
        0 // FALSE: continue to default handler after pads are released.
    }
    INSTALLED.call_once(|| {
        // SAFETY: valid process-lifetime console control handler.
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    });
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(2);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

impl PadState {
    /// Whether anything on the pad is pressed or held off its rest.
    fn pressed(&self) -> bool {
        self.buttons != 0
            || [self.left_trigger, self.right_trigger, self.left_x, self.left_y, self.right_x, self.right_y]
                .iter()
                .any(|v| v.abs() > 0.25)
    }
}

/// Active input device kind for mixed-input auto-switching and button prompt
/// glyph updates (`LARP_MIXED_INPUT=1|0`, #66).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastInput {
    /// Keyboard key, mouse button/wheel, or deliberate raw mouse motion.
    KeyboardMouse,
    /// Xbox / generic controller via XInput or SDL.
    Pad,
    /// DualSense / DualSense Edge / DualShock 4 via native HID or SDL.
    PlayStationPad,
    /// Steam Controller or Steam Deck through SDL HIDAPI.
    SteamPad,
}

impl LastInput {
    const fn code(self) -> u8 {
        match self {
            Self::KeyboardMouse => 1,
            Self::Pad => 2,
            Self::PlayStationPad => 3,
            Self::SteamPad => 4,
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::KeyboardMouse),
            2 => Some(Self::Pad),
            3 => Some(Self::PlayStationPad),
            4 => Some(Self::SteamPad),
            _ => None,
        }
    }
}

static LAST_INPUT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static MIXED_INPUT_INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIXED_INPUT_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static INPUT_SOURCE_HOOK: Mutex<Option<fn(LastInput)>> = Mutex::new(None);

pub(crate) fn parse_mixed_input_env(raw: Option<&str>, mode: mouse::ControlsMode) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => true,
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => false,
        _ => mode != mouse::ControlsMode::Pad,
    }
}

fn ensure_mixed_input_init() {
    if !MIXED_INPUT_INIT.load(Ordering::Acquire) {
        let on = parse_mixed_input_env(
            std::env::var("LARP_MIXED_INPUT").ok().as_deref(),
            mouse::controls_mode(),
        );
        MIXED_INPUT_ENABLED.store(on, Ordering::Relaxed);
        MIXED_INPUT_INIT.store(true, Ordering::Release);
    }
}

/// Whether mixed-input auto-switching between controller and KB+M is enabled
/// (`LARP_MIXED_INPUT=1|0` or F10 toggle, #66).
pub fn mixed_input_enabled() -> bool {
    ensure_mixed_input_init();
    MIXED_INPUT_ENABLED.load(Ordering::Relaxed)
}

/// Updates mixed-input auto-switching live (used by F10 menu and tests, #66).
pub fn set_mixed_input_enabled(on: bool) {
    MIXED_INPUT_ENABLED.store(on, Ordering::Relaxed);
    MIXED_INPUT_INIT.store(true, Ordering::Release);
}

/// The kind of input device the player used last (`None` until real input is seen, #66).
pub fn last_input() -> Option<LastInput> {
    LastInput::from_code(LAST_INPUT.load(Ordering::Relaxed))
}

/// Registers a callback invoked whenever the active input source changes between
/// KB+M, Xbox/generic pad, and PlayStation pad (for prompt glyph switching, #66).
pub fn set_input_source_hook(hook: fn(LastInput)) {
    *lock(&INPUT_SOURCE_HOOK) = Some(hook);
    if let Some(current) = last_input() {
        hook(current);
    }
}

pub(crate) fn note_input(input: LastInput) {
    let prev = LAST_INPUT.swap(input.code(), Ordering::Relaxed);
    if prev != input.code() {
        let hook = *lock(&INPUT_SOURCE_HOOK);
        if let Some(hook) = hook {
            hook(input);
        }
    }
}

pub(super) fn note_kbm_activity() {
    if !mouse::mnk_enabled() || !mixed_input_enabled() {
        return;
    }
    ACTIVITY.clear_all();
    note_input(LastInput::KeyboardMouse);
}

fn note_pad_activity(slot: usize, pad: &PadState, kind: LastInput) {
    ACTIVITY.observe(slot, pad, now());
    if pad.pressed() {
        if !HOST_PAD_USED.load(Ordering::Relaxed) {
            HOST_PAD_USED.store(true, Ordering::Relaxed);
            tracing::debug!(slot, "input: first activity on a host pad");
        }
        if mixed_input_enabled() {
            note_input(kind);
        }
    }
}

/// A pad of the host's (not the script, not the keyboard) has pressed
/// something since the start.
static HOST_PAD_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct PadActivity([AtomicU64; PADS]);

impl PadActivity {
    const fn new() -> Self { Self([const { AtomicU64::new(0) }; PADS]) }

    fn observe(&self, slot: usize, pad: &PadState, now: u64) {
        if pad.pressed() {
            self.0[slot].store(now.saturating_add(300_000), Ordering::Relaxed);
        }
    }

    fn gone(&self, slot: usize) { self.0[slot].store(0, Ordering::Relaxed); }

    fn clear_all(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    fn any_recent(&self, now: u64) -> bool {
        self.0.iter().any(|until| now < until.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    fn maps_keys(&self, mode: mouse::ControlsMode, ever_used: bool, now: u64) -> bool {
        match mode {
            mouse::ControlsMode::Auto => !self.any_recent(now),
            mouse::ControlsMode::Mnk => true,
            // Preserve the legacy keyboard stand-in in pad mode.
            mouse::ControlsMode::Pad => !ever_used,
        }
    }
}

fn mixed_maps_keys(mode: mouse::ControlsMode, mixed: bool, pad_recent: bool, ever_used: bool) -> bool {
    match mode {
        mouse::ControlsMode::Auto => mixed || !pad_recent,
        mouse::ControlsMode::Mnk => true,
        mouse::ControlsMode::Pad => !ever_used,
    }
}

static ACTIVITY: PadActivity = PadActivity::new();

static ACTIVE_LOOK_PAD: AtomicU64 = AtomicU64::new(0);
static LATE_STICK_POLLING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LIVE_STICK: [(AtomicU64, AtomicU64); PADS] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; PADS];

fn publish_stick(slot: usize, pad: Option<&PadState>) {
    let [x, y] = pad.map_or([0.0; 2], |pad| [pad.right_x, pad.right_y]);
    let packed = u64::from(x.to_bits()) | (u64::from(y.to_bits()) << 32);
    LIVE_STICK[slot].0.store(packed, Ordering::Relaxed);
    LIVE_STICK[slot].1.store(now().max(1), Ordering::Release);
}

fn select_late_stick(pads: &[Option<PadState>; PADS], blocked: bool) {
    let active = ACTIVE_LOOK_PAD.load(Ordering::Relaxed);
    let slot = pads.iter().enumerate().filter_map(|(i, pad)| Some((i, pad.as_ref()?)))
        .max_by(|(a, pa), (b, pb)| {
            pa.right_x.hypot(pa.right_y).total_cmp(&pb.right_x.hypot(pb.right_y))
                .then_with(|| ((1 + *a) as u64 == active).cmp(&((1 + *b) as u64 == active)))
        }).map(|(i, _)| i);
    let slot = slot.filter(|_| !blocked && !script::physical_input_locked());
    ACTIVE_LOOK_PAD.store(slot.map_or(0, |index| index as u64 + 1), Ordering::Release);
}

pub(crate) fn late_stick() -> ([f64; 2], u64) {
    let Some(index) = ACTIVE_LOOK_PAD.load(Ordering::Acquire).checked_sub(1) else { return ([0.0; 2], 0); };
    let (packed, time) = &LIVE_STICK[index as usize];
    let time = time.load(Ordering::Acquire);
    let packed = packed.load(Ordering::Relaxed);
    let stick = if time == 0 || late_stick_age(time) > 30_000 {
        [0.0; 2]
    } else {
        [f64::from(f32::from_bits(packed as u32)), f64::from(f32::from_bits((packed >> 32) as u32))]
    };
    (stick, time)
}

pub(crate) fn late_stick_age(time: u64) -> u64 { now().saturating_sub(time) }

pub fn start_late_stick() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let started = std::thread::Builder::new().name("larp-late-look".into()).spawn(|| {
            loop {
                let active = ACTIVE_LOOK_PAD.load(Ordering::Acquire).checked_sub(1).map(|i| i as usize);
                if let Some(slot) = active && let Some(pad) = host::late_pad(slot) {
                    publish_stick(slot, Some(&pad));
                }
                std::thread::sleep(Duration::from_millis(if active.is_some() { 1 } else { 8 }));
            }
        });
        match started {
            Ok(_) => LATE_STICK_POLLING.store(true, Ordering::Release),
            Err(error) => tracing::warn!(%error, "frame warp: using the standard controller input poll"),
        }
    });
}


fn maps_keys() -> bool {
    if mouse::live_disabled_by_user() {
        return false;
    }
    mixed_maps_keys(
        mouse::controls_mode(),
        mixed_input_enabled(),
        ACTIVITY.any_recent(now()),
        HOST_PAD_USED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
#[test]
fn idle_or_disconnected_pads_hand_mapped_input_back_without_stealing_it_from_another_pad() {
    use mouse::ControlsMode::{Auto, Mnk, Pad};
    let activity = PadActivity::new();
    let pressed = PadState { buttons: A, ..Default::default() };
    activity.observe(0, &PadState { left_x: 0.1, ..Default::default() }, 10);
    assert!(activity.maps_keys(Auto, false, 10));
    activity.observe(0, &pressed, 100);
    assert!(!activity.maps_keys(Auto, true, 101));
    assert!(activity.maps_keys(Mnk, true, 101));
    // Polling a held, unchanged packet renews its priority.
    activity.observe(0, &pressed, 290_100);
    activity.observe(1, &pressed, 300_000);
    activity.gone(0);
    assert!(!activity.maps_keys(Auto, true, 599_999));
    assert!(activity.maps_keys(Auto, true, 600_000));
    activity.observe(1, &pressed, 610_000);
    activity.gone(1);
    assert!(activity.maps_keys(Auto, true, 610_001));
    assert!(!activity.maps_keys(Pad, true, 610_001));
}
/// Per host slot: the times the host's state for it changed (its packet
/// number), since the last report.
static HOST_PACKETS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];
/// Per host slot: by how much its packet number rose, since the last
/// report (above [`HOST_PACKETS`]: the host's state changed more than once
/// between two polls).
static HOST_PACKET_STEPS: [AtomicU64; PADS] = [const { AtomicU64::new(0) }; PADS];

/// What a read of a host slot with a pad feeds besides its state, for
/// either host source: the counts of its packet number ([`HOST_PACKETS`],
/// [`HOST_PACKET_STEPS`]), a debug line per press and release, and
/// [`HOST_PAD_USED`].
#[derive(Default)]
struct Packets {
    /// The packet number last seen per slot.
    packet: [Option<u32>; PADS],
    /// Per slot, what was down when last read: XInput's button bits, and
    /// above them the two triggers past half way.
    down: [u32; PADS],
}

impl Packets {
    /// A read of `slot`: its packet number (a count of the host state's
    /// changes), what is down (in [`Packets::down`]'s layout), its state.
    fn read(&mut self, slot: usize, packet: u32, down: u32, pad: &PadState) {
        self.read_kind(slot, packet, down, pad, LastInput::Pad);
    }

    fn read_kind(
        &mut self,
        slot: usize,
        packet: u32,
        down: u32,
        pad: &PadState,
        kind: LastInput,
    ) {
        let steps = self.packet[slot].map_or(0, |before| packet.wrapping_sub(before));
        if self.packet[slot] != Some(packet) {
            self.packet[slot] = Some(packet);
            stats::host_packet(slot, steps);
        }
        // A line per press and release, with the log's own time: beside
        // the kernel's time for the same event (`evtest` on the pad) it
        // gives the delay below this read.
        if down != self.down[slot] {
            tracing::debug!(
                "input edge: host slot {slot} buttons {:#06x} -> {:#06x}, triggers down (left, right) {:?} -> {:?}, \
                 packet number up {steps}",
                self.down[slot] & 0xffff,
                down & 0xffff,
                (self.down[slot] >> 16 & 1, self.down[slot] >> 17 & 1),
                (down >> 16 & 1, down >> 17 & 1),
            );
            self.down[slot] = down;
        }
        note_pad_activity(slot, pad, kind);
    }

    /// `slot` was found empty: the next pad there starts a count of its own.
    fn gone(&mut self, slot: usize) {
        if self.packet[slot].take().is_some() { ACTIVITY.gone(slot); }
        self.down[slot] = 0;
    }
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// The host's input.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Identity of the connection sampled by the preceding `pad(slot)` call.
    fn connection(&self, _: usize) -> PadConnection {
        PadConnection::Synthetic
    }
    fn fingers(&self, _: usize) -> touchpad::Fingers {
        [None; 2]
    }
    fn grips(&self, _: usize) -> u8 {
        0
    }
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// What sets a pad's motor speeds on the host (slot; low frequency,
    /// left; high frequency, right). Apart from the source: the host's call
    /// can block, and must not hold up the readings.
    fn rumbler(&self) -> Rumbler;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PadConnection {
    Synthetic,
    XInput,
    Hid(u64),
    Sdl(u64),
}

type Rumbler = Box<dyn FnMut(usize, u16, u16) + Send>;

fn fallback(keys: &[KeyState], seat: mouse::SeatContext) -> PadState {
    if mouse::live_disabled_by_user() {
        return PadState::default();
    }
    if mouse::mnk_enabled() {
        return mouse::mnk_pad(keys, seat);
    }
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// A pad with the keyboard's stand-in state on top: its buttons added, and
/// a trigger or stick the keys drive taking the keys' value while held.
fn with_keys(pad: PadState, keys: &PadState) -> PadState {
    let or = |pad: f32, key: f32| if key != 0.0 { key } else { pad };
    PadState {
        buttons: pad.buttons | keys.buttons,
        left_trigger: or(pad.left_trigger, keys.left_trigger),
        right_trigger: or(pad.right_trigger, keys.right_trigger),
        left_x: or(pad.left_x, keys.left_x),
        left_y: or(pad.left_y, keys.left_y),
        right_x: or(pad.right_x, keys.right_x),
        right_y: or(pad.right_y, keys.right_y),
    }
}

/// The screenshot key, F11 (`larp_gpu::hdrshot`): active in both SDR and HDR unless `LARP_F11_SCREENSHOT=0`.
fn hdr_shot_key(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    if !larp_gpu::hdrshot::hotkey_enabled() {
        return keys;
    }
    const F11: u8 = 0x7A;
    let held = keys.iter().any(|k| k.virtual_key == F11);
    larp_gpu::hdrshot::key_state(held);
    keys.retain(|k| k.virtual_key != F11);
    keys
}

/// The bug bundle key, Ctrl+F12 (`larp_gpu::bug_bundle`): the title loses F12 only while Ctrl is held. Off in a bench run.
fn bug_bundle_key(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    use larp_ingame_ui::bundle::{Chord, VK_F12, is_ctrl};
    static BENCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static CHORD: std::sync::Mutex<Chord> = std::sync::Mutex::new(Chord::new());
    let bench = *BENCH.get_or_init(|| {
        larp_gpu::overlay::ingame::bench_mode(
            std::env::vars_os().map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())),
        )
    });
    if bench {
        return keys;
    }
    let pressed = CHORD.lock().unwrap_or_else(|e| e.into_inner()).poll(keys.iter().map(|k| k.virtual_key));
    if pressed {
        larp_gpu::overlay::ingame::bug_bundle_key();
    }
    if keys.iter().any(|k| is_ctrl(k.virtual_key)) {
        keys.retain(|k| k.virtual_key != VK_F12);
    }
    keys
}

/// The performance panel's key, F9 (`larp_gpu::overlay::perf`): each
/// press shows the next size or hides the panel.
/// The title is not given the key.
fn perf_key(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    const F9: u8 = 0x78;
    let held = keys.iter().any(|k| k.virtual_key == F9);
    larp_gpu::overlay::perf::key(held, held && overlay::shift_held(&keys));
    keys.retain(|k| k.virtual_key != F9);
    keys
}

/// Diagnostics: F7 captures the next frame with its targets
/// (`larp_gpu::capture::key`); F8, while the pass recorder is on
/// (`larp_gpu::passrec`), starts or stops its continuous recording. The
/// title is not given a key taken here.
#[cfg(feature = "diagnostics")]
fn record_keys(mut keys: Vec<KeyState>) -> Vec<KeyState> {
    const KEYS: [u8; 2] = [0x76, 0x77];
    static HELD: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
    let taken = [true, larp_gpu::passrec::on()];
    for (i, key) in KEYS.into_iter().enumerate() {
        if !taken[i] {
            continue;
        }
        let held = keys.iter().any(|k| k.virtual_key == key);
        if HELD[i].swap(held, Ordering::Relaxed) != held && held {
            if i == 0 {
                larp_gpu::capture::key();
            } else {
                larp_gpu::passrec::key();
            }
        }
    }
    keys.retain(|k| !KEYS.iter().zip(taken).any(|(&key, taken)| taken && k.virtual_key == key));
    keys
}

/// The settings menu's share of a poll (`crate::settings`): the actions
/// held on the host's pads and keyboard. While the menu takes the input
/// the title gets pads at rest and no keys.
#[inline(never)]
fn menu_input(pads: &[Option<PadState>; PADS], keys: &[KeyState], overlay: bool) -> bool {
    use crate::settings as menu;
    let held = menu_held(pads, keys, overlay, menu::legacy_open());
    let pad_pressed = pads.iter().flatten().any(PadState::pressed);
    if pad_pressed || !keys.is_empty() {
        menu::from_pad(pad_pressed && keys.is_empty());
    }
    let raw_vks: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
    let anything = !keys.is_empty() || pad_pressed;
    menu::input_with_keys(held, anything, &raw_vks)
}

#[inline(never)]
fn overlay_input(pads: &mut [Option<PadState>; PADS], keys: &mut Vec<KeyState>) -> bool {
    let (overlay, handed_reads) = overlay::frame(pads, keys);
    let reads = (pads as &_, keys.as_slice());
    let host = handed_reads.as_ref().map_or(reads, |(pads, keys)| (pads, keys.as_slice()));
    let (menu_pads, menu_keys) = menu_reads(handed_reads.is_some(), host, reads);
    menu_input(menu_pads, menu_keys, overlay) || larp_gpu::overlay::ingame::is_open()
}

fn menu_held(pads: &[Option<PadState>; PADS], keys: &[KeyState], overlay: bool, legacy_open: bool) -> u32 {
    use crate::settings as menu;
    // Virtual keys: F10, F7, the arrows, Enter, Escape, Tab, Page Up, Page Down,
    // Q and E (the tabs of the new look), Space and F (back to the default:
    // the row, the tab).
    const KEYS: [(u8, u32); 16] = [
        (0x79, menu::TOGGLE),
        (0x76, menu::FIRST_PERSON),
        (0x26, menu::UP),
        (0x28, menu::DOWN),
        (0x25, menu::LEFT),
        (0x27, menu::RIGHT),
        (0x0D, menu::CONFIRM),
        (0x1B, menu::BACK),
        (0x09, menu::NEXT_PAGE),
        (0x21, menu::PREV_PAGE),
        (0x22, menu::NEXT_PAGE),
        (0x51, menu::PREV_PAGE),
        (0x45, menu::NEXT_PAGE),
        (0x20, menu::RESET),
        (0x46, menu::RESET_ALL),
        (0x4D, menu::SWITCH_LOOK),
    ];
    const BUTTONS: [(u32, u32); 10] = [
        (UP, menu::UP),
        (DOWN, menu::DOWN),
        (LEFT, menu::LEFT),
        (RIGHT, menu::RIGHT),
        (A, menu::CONFIRM),
        (B, menu::BACK),
        (LEFT_SHOULDER, menu::PREV_PAGE),
        (RIGHT_SHOULDER, menu::NEXT_PAGE),
        (X, menu::RESET),
        (Y, menu::RESET_ALL),
    ];
    let mut held = KEYS
        .iter()
        .filter(|(vk, _)| keys.iter().any(|k| k.virtual_key == *vk))
        .fold(0, |all, (_, action)| all | action);
    let chord = larp_gpu::overlay::ingame::chord_enabled();
    for pad in pads.iter().flatten() {
        // Controller toggle for the F10 settings menu (Issue #32):
        // View + Menu (Back+Start / Create+Options) or LB + RB + View.
        const CHORD_VIEW_MENU: u32 = VIEW | MENU;
        const CHORD_BUMPERS_VIEW: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | VIEW;
        if chord
            && ((pad.buttons & CHORD_VIEW_MENU) == CHORD_VIEW_MENU
                || (pad.buttons & CHORD_BUMPERS_VIEW) == CHORD_BUMPERS_VIEW)
        {
            held |= menu::TOGGLE;
        }
        held |= BUTTONS.iter().filter(|(bit, _)| pad.buttons & bit != 0).fold(0, |all, (_, action)| all | action);
        // The left stick as a d-pad.
        for (on, action) in [(pad.left_y > 0.5, menu::UP), (pad.left_y < -0.5, menu::DOWN), (pad.left_x < -0.5, menu::LEFT), (pad.left_x > 0.5, menu::RIGHT)] {
            if on {
                held |= action;
            }
        }
    }
    if (overlay || larp_gpu::overlay::ingame::bench()) && !legacy_open {
        held &= !menu::TOGGLE;
    }
    held
}

type Reads<'a> = (&'a [Option<PadState>; PADS], &'a [KeyState]);

fn menu_reads<'a>(handed: bool, host: Reads<'a>, left: Reads<'a>) -> Reads<'a> {
    if handed { host } else { left }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"larp");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency, plus trigger motors when DualSense
            // adaptive triggers are not explicitly disabled (allows late-connected
            // PlayStation pads to receive trigger rumble fallback too).
            rumble_motors: if index < PADS {
                if playstation::hooks_enabled() { 0xF } else { 0x3 }
            } else {
                0
            },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(Debug, PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    connection: Option<PadConnection>,
    sequence: u64,
    history: VecDeque<Ref>,
    pressure: mouse::PadPressure,
}

struct State {
    mapped: bool,
    taps: [taps::Taps; FALLBACK + 1],
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Registration>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// Virtual key codes held on the previous poll (for fresh-press edge detection, #66).
    prev_vks: Vec<u8>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// Sets motor speeds on the host; taken by the rumble thread alone.
    rumbler: Mutex<Rumbler>,
    /// The motor levels the title asked for last on each pad and the rumble
    /// thread has not set yet, packed as [`Motors`] with the active [`Feedback`]
    /// generation so muting invalidates queued rumble immediately (#17).
    rumble: [AtomicU64; PADS],
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumbler: Mutex::new(source.rumbler()),
            rumble: [const { AtomicU64::new(0) }; PADS],
            source: Mutex::new(source),
            state: Mutex::new(State {
                mapped: true,
                taps: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            prev_vks: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        larp_gpu::on_every_report(stats::report);
        larp_gpu::queue::on_present(stats::presented);
        hub.poll();
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: poll");
            super::placement::title_thread();
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        std::thread::spawn(move || {
            larp_tracy::thread_name("gameinput: rumble");
            let mut seen = [Feedback::current(); PADS];
            loop {
                std::thread::sleep(POLL);
                hub.rumble(&mut seen);
            }
        });
        hub
    }

    /// Sets on the host the motor levels the title asked for since the last
    /// time, the newest per pad; on a feedback mute edge sends one explicit
    /// `(0, 0)` stop to every slot even if the title stops calling `SetRumble`.
    fn rumble(&self, seen: &mut [Feedback; PADS]) {
        let now = Feedback::current();
        for (slot, wanted) in self.rumble.iter().enumerate() {
            let req = Motors(wanted.swap(0, Ordering::Relaxed));
            if req.needs_send(&mut seen[slot], now) {
                let (low, high) = req.speeds();
                (lock(&self.rumbler))(slot, low, high);
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    #[inline(never)]
    fn poll(&self) {
        stats::poll_begins();
        let touch_enabled = touchpad::enabled();
        let camera_bind = pad_camera::binding();
        let (mut pads, connections, keys, fingers, grips) = {
            let asked = Instant::now();
            let mut source = lock(&self.source);
            let wait = asked.elapsed();
            let mut connections = [None; PADS];
            let mut pads: [_; PADS] = std::array::from_fn(|slot| {
                let pad = source.pad(slot)?;
                connections[slot] = Some(source.connection(slot));
                Some(pad)
            });
            // `LARP_TRAINER=1`: publish host pad buttons to the trainer shared page and hold menu buttons while open.
            let all_buttons = pads.iter().flatten().fold(0u32, |b, p| b | p.buttons);
            let held_by_trainer = menu_share::exchange(all_buttons);
            if held_by_trainer != 0 {
                for pad in pads.iter_mut().flatten() {
                    pad.buttons &= !held_by_trainer;
                }
            }
            let typed = Instant::now();
            let keys = source.keys();
            stats::poll_host(wait, typed.elapsed());
            let fingers = std::array::from_fn(|slot| {
                if !touch_enabled {
                    return [None; 2];
                }
                match connections[slot] {
                    Some(PadConnection::Hid(id)) => playstation::fingers(id),
                    Some(PadConnection::Sdl(_)) => source.fingers(slot),
                    _ => [None; 2],
                }
            });
            let grips = std::array::from_fn(|slot| {
                if camera_bind == pad_camera::Bind::SteamGrip { source.grips(slot) } else { 0 }
            });
            (pads, connections, keys, fingers, grips)
        };
        #[cfg(feature = "diagnostics")]
        let keys = record_keys(keys);
        let keys = perf_key(keys);
        let keys = hdr_shot_key(keys);
        let mut keys = bug_bundle_key(keys);
        let raw_pads = pads;
        let blocked = overlay_input(&mut pads, &mut keys) || larp_gpu::pipeline::holding_input();
        if touch_enabled {
            let touch = touchpad::contact(connections, fingers);
            if let Some(touch) = touch {
                if !blocked && !script::host_input_isolated() && mouse::game_window_focused()
                    && crate::mapmouse::is_map_active()
                {
                    touchpad::poll(Some(touch));
                } else {
                    touchpad::reset();
                }
            } else {
                touchpad::poll(None);
            }
        }
        if !blocked
            && !script::host_input_isolated()
            && mouse::game_window_focused()
            && crate::mapmouse::is_map_active()
            && connections.iter().zip(raw_pads.iter()).any(|(conn, pad)| {
                conn.is_some()
                    && pad.as_ref().is_some_and(|p| {
                        [p.left_x, p.left_y, p.right_x, p.right_y]
                            .iter()
                            .any(|v| v.abs() > 0.25)
                    })
            })
        {
            crate::mapmouse::on_pad_stick();
        }
        if camera_bind != pad_camera::Bind::Off {
            let in_play = !blocked && !script::host_input_isolated() && mouse::game_window_focused()
                && crate::mousehook::pause_state() == larp_ingame_ui::GamePauseState::Playing;
            if pad_camera::poll(camera_bind, connections, raw_pads, &mut pads, grips, in_play) {
                crate::settings::toggle_first_person_session();
            }
        }
        #[cfg(windows)]
        mouse::refresh_overlay_cursor();
        if larp_gpu::framewarp::wanted() {
            select_late_stick(&pads, blocked);
        }
        let replaced = self.state().disconnect_replaced(&self.devices, connections);
        self.deliver(replaced);
        let isolated = script::host_input_isolated();
        let menu_enter = isolated && larp_gpu::menu_accept_window() && host_menu_enter_pressed();
        let native_kbm = !isolated && mouse::native_kbm_active();
        let truekeys = !isolated && mouse::truekeys_active();
        let mnk_disabled = mouse::live_disabled_by_user();
        let events = self.state().poll_with_mode(
            &self.devices,
            pads,
            keys,
            blocked,
            isolated,
            menu_enter,
            mnk_disabled,
            truekeys,
            native_kbm,
        );
        stats::polled();
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

#[cfg(windows)]
fn host_menu_enter_pressed() -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    // SAFETY: Win32 foreground-window and key-state queries are thread-safe.
    unsafe {
        let mut process = 0u32;
        GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
        process == GetCurrentProcessId() && GetAsyncKeyState(0x0D) < 0
    }
}

#[cfg(not(windows))]
fn host_menu_enter_pressed() -> bool {
    false
}

impl State {
    /// SDL/HID can replace a pad before the next hub poll. Notify the title
    /// while the slot is disconnected, before publishing the new connection.
    fn disconnect_replaced(
        &mut self,
        devices: &[Device; DEVICES],
        connections: [Option<PadConnection>; PADS],
    ) -> Vec<Event> {
        let mut events = Vec::new();
        for (index, connection) in connections.into_iter().enumerate() {
            let old = std::mem::replace(&mut self.slots[index].connection, connection);
            if connection.is_some() && old.is_some() && old != connection {
                self.update(devices, index, None, now(), &mut events);
            }
        }
        events
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn poll_with_controls(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        blocked: bool,
        isolated: bool,
        menu_enter: bool,
        mnk_disabled: bool,
    ) -> Vec<Event> {
        self.poll_with_mode(devices, pads, keys, blocked, isolated, menu_enter, mnk_disabled, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn poll_with_mode(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        blocked: bool,
        isolated: bool,
        menu_enter: bool,
        mnk_disabled: bool,
        truekeys: bool,
        native_kbm: bool,
    ) -> Vec<Event> {
        let truekeys = truekeys || native_kbm;
        let mnk_disabled = mnk_disabled || native_kbm;
        let now = now();
        let mut events = Vec::new();
        if blocked {
            keys.clear();
        }
        if isolated {
            // Belt-and-suspenders ingress quarantine: suppress physical slots 1..3
            // and host keys before composition even if a caller passes non-empty host state.
            for slot in 1..PADS {
                pads[slot] = None;
            }
            keys.clear();
            if menu_enter && !blocked {
                // Strictly pre-world menu accept (`menu_accept_window()` + title window foreground):
                // pass only Enter -> pad A on slot 0 so harness boot fallback never stalls.
                let slot0 = pads[0].get_or_insert_with(PadState::default);
                slot0.buttons |= A;
                larp_gpu::record_bench_input_activity(false, false);
            }
        }
        if mnk_disabled {
            // F10 M&K disabled (#86): release latched virtual pad / tap state immediately.
            // Clear title keyboard keys for non-TrueKeys sessions so stock title keyboard
            // binds cannot stay active, while preserving unstripped keyboard keys whenever
            // TrueKeys owns native PC keyboard input (#117).
            if !truekeys {
                keys.clear();
            }
            self.taps = Default::default();
            if mouse::mouse_captured() {
                mouse::clear_latched_input();
            }
        }
        let any_pad = pads.iter().any(Option::is_some);
        let pad_pressed_now = !isolated
            && !blocked
            && pads.iter().flatten().any(PadState::pressed);
        let kbm_key_active = !isolated
            && !blocked
            && !mnk_disabled
            && !pad_pressed_now
            && keys.iter().any(|k| {
                let newly_pressed = !self.prev_vks.contains(&k.virtual_key);
                mouse::triggers_kbm_switch(k.virtual_key, newly_pressed, truekeys)
            });
        self.prev_vks.clear();
        self.prev_vks.extend(keys.iter().map(|k| k.virtual_key));
        if kbm_key_active {
            note_kbm_activity();
        }
        let mapped = !isolated && !blocked && !mnk_disabled && maps_keys();
        if std::mem::replace(&mut self.mapped, mapped) != mapped {
            // Relative mouse packets received during the other device's turn
            // must not all become one turn of the camera on hand-off.
            if mapped {
                mouse::discard_motion();
            } else {
                if mnk_disabled {
                    mouse::clear_latched_input();
                } else {
                    // Mixed-input pad hand-off while M&K stays enabled: clear
                    // latched buttons/motion but keep mouse capture intact so
                    // returning to mouse look works immediately without eating LMB (#66).
                    mouse::clear_latched_state();
                }
                self.taps = Default::default();
            }
        }
        let seat = if mapped && mouse::mnk_enabled() {
            mouse::seat_now()
        } else {
            mouse::SeatContext::default()
        };
        let typed = if mapped { fallback(&keys, seat) } else { PadState::default() };
        // Keep #48 duplicate-action stripping active for standard LMB KB+M,
        // but yield completely when TrueKeys is active so E/Tab/F/etc. reach
        // the title keyboard just like v0.5.0 (#117).
        if mapped && mouse::mnk_enabled() && !truekeys {
            mouse::strip_pad_keys(&mut keys, seat);
        }
        let capture = mapped && mouse::mouse_captured();
        let fallback = (!isolated && !any_pad).then(PadState::default);
        // Remove the old choice first. A device callback can select a pad;
        // a late disconnect for the stand-in must not undo a new selection.
        for (slot, pad) in pads.iter().chain([&fallback]).enumerate() {
            if pad.is_none() {
                self.update(devices, slot, None, now, &mut events);
            }
        }
        for (slot, pad) in pads.into_iter().chain([fallback]).enumerate() {
            let Some(pad) = pad else { continue };
            let pad = if slot < PADS && !isolated {
                self.slots[slot].pressure.apply(pad, mouse::pad_partial_trigger_mode(), blocked)
            } else {
                pad
            };
            let pad = if blocked { PadState::default() } else { pad };
            let pad = if isolated || mnk_disabled {
                pad
            } else {
                // The keyboard also presses every connected pad: hosts list
                // pads that press nothing (a keyboard's analog-joystick
                // interface, a virtual copy of a pad), and with one listed the
                // stand-in is gone, so a title waiting on "its" pad (at its
                // start screen) never heard the keyboard.
                let keys = self.taps[slot].poll(typed, capture, now);
                with_keys(pad, &keys)
            };
            self.update(devices, slot, Some(Value::Pad(pad)), now, &mut events);
        }
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        let mut enumerated = Vec::new();
        for registration in self.pending.drain(..) {
            for (index, slot) in self.slots.iter().enumerate() {
                if slot.connected
                    && registration.matches(devices, index)
                    && !events.iter().any(|e| e.registration.token == registration.token && e.device == index)
                {
                    enumerated.push(registration.event(index, now, STATUS_CONNECTED, 0));
                }
            }
        }
        enumerated.append(&mut events);
        enumerated
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    #[inline(never)]
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if was && !slot.connected {
            slot.history.clear();
            slot.pressure = mouse::PadPressure::default();
            self.taps[index] = taps::Taps::default();
        }
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if let Value::Pad(pad) = &value {
                stats::changed(index, slot.sequence, now, pad);
            }
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::debug!(device = index, connected = !was, "input device: connection changed");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| {
                        r.matches(devices, index)
                            && r.status & STATUS_CONNECTED != 0
                            && (!was || !self.pending.iter().any(|p| p.token == r.token))
                    })
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

/// SDL or XInput for standard pads, with native PlayStation HID and
/// keyboard input available through either source.
fn host() -> Box<dyn Source> {
    match sdl::start() {
        Ok(sdl) => sdl,
        Err(why) => {
            tracing::warn!("host pads: from XInput and native PlayStation HID: {why}");
            Box::new(host::Host::default())
        }
    }
}

struct NullHost;

impl Source for NullHost {
    fn pad(&mut self, _: usize) -> Option<PadState> { None }
    fn keys(&mut self) -> Vec<KeyState> { Vec::new() }
    fn rumbler(&self) -> Rumbler { Box::new(|_, _, _| {}) }
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| {
    Hub::start(script::init_source(host, || Box::new(NullHost)))
});

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::debug!("GameInputCreate: called");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input: QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    stats::timestamp();
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    larp_gpu::reflex::input_sampled();
    let hub = hub(this);
    stats::call(stats::Call::Current, hub.index(device));
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "input: current reading"
    );
    counted(&state, hub.index(device), found, true);
    let seen = found.and_then(|r| match r.value {
        Value::Pad(p) => Some((hub.index(r.device)?, p)),
        _ => None,
    });
    let result = hand(out, found);
    if result == S_OK && let Some((slot, pad)) = seen { state.taps[slot].read(pad); }
    result
}

/// Counts what a reading call on `device` answers (`stats`).
fn counted(state: &State, device: Option<usize>, found: Option<&Ref>, current: bool) {
    match found {
        Some(r) if matches!(r.value, Value::Pad(_)) => {
            // SAFETY: our readings name one of the hub's devices.
            let index = unsafe { (*r.device).index };
            let newest = state.slots[index].sequence;
            stats::pad_reading(index, r.sequence, r.timestamp, newest, current);
        }
        Some(_) => {}
        None => stats::failed(device, false),
    }
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let call = if forward {
        stats::Call::Next
    } else {
        stats::Call::Previous
    };
    stats::call(call, hub.index(reference.device));
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if !state.slots[index].connected {
        return fail(out, DEVICE_DISCONNECTED);
    }
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        stats::failed(Some(index), true);
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    counted(&state, Some(index), found, false);
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    stats::call(stats::Call::Temporal, hub.index(device));
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    if !state.slots[index].connected {
        return fail(out, DEVICE_DISCONNECTED);
    }
    let history = &state.slots[index].history;
    let found = history.iter().rev().find(|r| r.timestamp <= time);
    counted(&state, Some(index), found, false);
    hand(out, found)
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input: reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if !out.is_null() {
            // SAFETY: the caller supplied storage. Publish before poll can
            // invoke this registration, including its asynchronous enumeration.
            unsafe { out.write(registration.token) };
        }
        if enumeration == ASYNC_ENUMERATION && status & STATUS_CONNECTED != 0 {
            state.pending.push(registration);
        } else if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::debug!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input: device callback registered"
        );
        state.callbacks.push(registration);
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|r| r.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input: dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("input: aggregate device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped. XInput has none; SDL drives them
// (`SDL_RumbleGamepadTriggers`) on pads that have them, and is not asked to.
// The title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let feedback = Feedback::current();
    if !feedback.enabled() {
        return;
    }
    let [low, high, left_trigger, right_trigger] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    if playstation::enabled() {
        playstation::set_levels(feedback, left_trigger, right_trigger);
    }
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // The call returns at once, as the API's does: the levels are left for
    // the rumble thread, which sets the newest on the host. The title calls
    // this from its input update; the host's call can block, and under the
    // source's lock it held up the readings as well.
    let asked = Instant::now();
    let wanted = feedback.motors(speed(low), speed(high));
    device.hub().rumble[device.index].store(wanted.0, Ordering::Relaxed);
    stats::rumble(asked.elapsed());
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device: method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow (up to 67 ms),
    /// so a thread of its own does it, this often
    /// ([`empty_slots`]); the poll thread asks only about slots with a pad.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
    /// Per host slot: a pad was there when it was last asked about.
    static CONNECTED: [std::sync::atomic::AtomicBool; PADS] = [const { std::sync::atomic::AtomicBool::new(false) }; PADS];
    /// A trigger pressed past this counts as down in the edge lines.
    const TRIGGER_DOWN: u8 = 128;

    /// Asks XInput about every slot that had no pad when last asked.
    fn empty_slots() {
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.load(Ordering::Relaxed) {
                continue;
            }
            let mut state = XINPUT_STATE::default();
            let asked = Instant::now();
            // SAFETY: room for the state.
            let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
            stats::get_state(asked.elapsed(), false);
            connected.store(found, Ordering::Relaxed);
        }
    }

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    /// Our button bits as XInput's.
    pub(super) fn xinput_buttons(buttons: u32) -> u16 {
        BUTTONS.iter().filter(|(_, bit)| buttons & bit != 0).fold(0, |all, (host, _)| all | host)
    }

    /// Native PlayStation HID pad IDs currently assigned to each slot.
    static PS_SLOT_IDS: [AtomicU64; PADS] = [const { AtomicU64::new(u64::MAX) }; PADS];

    /// Reads only the active slot, without the hub's lock or event delivery.
    pub(super) fn late_pad(slot: usize) -> Option<PadState> {
        if PS_SLOT_IDS[slot].load(Ordering::Relaxed) != u64::MAX || !CONNECTED[slot].load(Ordering::Relaxed) {
            return None;
        }
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the active controller's state.
        let connected = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
        Some(if connected { convert(&state.Gamepad) } else { PadState::default() })
    }

    pub(super) fn late_hid(id: u64, pad: Option<&PadState>) {
        if !larp_gpu::framewarp::wanted() { return; }
        if let Some(slot) = PS_SLOT_IDS.iter().position(|active| active.load(Ordering::Relaxed) == id) {
            super::publish_stick(slot, pad);
        }
    }

    fn ps_slot(slot: usize, id: u64) {
        if PS_SLOT_IDS[slot].load(Ordering::Relaxed) != id {
            ACTIVITY.gone(slot);
            if larp_gpu::framewarp::wanted() { super::LIVE_STICK[slot].1.store(0, Ordering::Release); }
            PS_SLOT_IDS[slot].store(id, Ordering::Relaxed);
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        packets: Packets,
        ps_cache: Vec<(u64, PadState)>,
        ps_slots: [Option<u64>; PADS],
        xinput_only: bool,
    }

    impl Host {
        pub(super) fn xinput_only() -> Self {
            Self { xinput_only: true, ..Self::default() }
        }

        pub(super) fn place_playstation(&mut self, xinput: [bool; PADS], hid: Vec<(u64, PadState)>) {
            self.ps_slots = super::sdl::assign_native_slots(self.ps_slots, xinput, &hid);
            self.ps_cache = hid;
        }

        pub(super) fn playstation_pad(&self, slot: usize) -> Option<(u64, PadState)> {
            let id = self.ps_slots[slot]?;
            self.ps_cache.iter().find(|(pad, _)| *pad == id).copied()
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // The slots are asked about once here, so that the first poll
            // sees the pads there are, then by a thread of their own.
            static EMPTY: std::sync::Once = std::sync::Once::new();
            EMPTY.call_once(|| {
                empty_slots();
                std::thread::spawn(|| {
                    larp_tracy::thread_name("gameinput: empty slots");
                    loop {
                        std::thread::sleep(EMPTY_SLOT_RECHECK);
                        empty_slots();
                    }
                });
            });
            if slot == 0 {
                let hid = if self.xinput_only
                    || super::playstation::mode() == super::playstation::Mode::Off
                {
                    Vec::new()
                } else {
                    super::playstation::pads()
                };
                let xinput = std::array::from_fn(|i| CONNECTED[i].load(Ordering::Relaxed));
                self.place_playstation(xinput, hid);
            }
            if CONNECTED[slot].load(Ordering::Relaxed) {
                let mut state = XINPUT_STATE::default();
                let asked = Instant::now();
                // SAFETY: room for the state.
                let failed = unsafe { XInputGetState(slot as u32, &mut state) } != 0;
                stats::get_state(asked.elapsed(), !failed);
                if !failed {
                    ps_slot(slot, u64::MAX);
                    let down = u32::from(state.Gamepad.wButtons)
                        | (u32::from(state.Gamepad.bLeftTrigger >= TRIGGER_DOWN) << 16)
                        | (u32::from(state.Gamepad.bRightTrigger >= TRIGGER_DOWN) << 17);
                    let pad = convert(&state.Gamepad);
                    if larp_gpu::framewarp::wanted() && !super::LATE_STICK_POLLING.load(Ordering::Relaxed) {
                        super::publish_stick(slot, Some(&pad));
                    }
                    self.packets.read(slot, state.dwPacketNumber, down, &pad);
                    return Some(pad);
                }
                CONNECTED[slot].store(false, Ordering::Relaxed);
                self.packets.gone(slot);
            }
            // Fall back to native PlayStation HID pads (DualSense / DualShock 4) in empty slots.
            if let Some((ps_id, ps_pad)) = self.playstation_pad(slot) {
                ps_slot(slot, ps_id);
                note_pad_activity(slot, &ps_pad, super::LastInput::PlayStationPad);
                if larp_gpu::framewarp::wanted() && super::LIVE_STICK[slot].1.load(Ordering::Relaxed) == 0 {
                    super::publish_stick(slot, Some(&ps_pad));
                }
                return Some(ps_pad);
            }
            ps_slot(slot, u64::MAX);
            None
        }

        fn keys(&mut self) -> Vec<KeyState> {
            keys()
        }

        fn connection(&self, slot: usize) -> PadConnection {
            match PS_SLOT_IDS[slot].load(Ordering::Relaxed) {
                u64::MAX => PadConnection::XInput,
                id => PadConnection::Hid(id),
            }
        }

        fn rumbler(&self) -> Rumbler {
            Box::new(|slot, low, high| {
                let ps_id = PS_SLOT_IDS[slot].load(Ordering::Relaxed);
                if ps_id != u64::MAX {
                    super::playstation::rumble(ps_id, low, high);
                    return;
                }
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: low,
                    wRightMotorSpeed: high,
                };
                let asked = Instant::now();
                // SAFETY: a valid vibration; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &speeds) };
                stats::set_state(asked.elapsed());
            })
        }
    }

    /// Stops motors on any connected XInput pad on exit (idempotent; no-op when
    /// no XInput slot was marked connected).
    pub(super) fn stop_xinput_rumble() {
        let zero = XINPUT_VIBRATION {
            wLeftMotorSpeed: 0,
            wRightMotorSpeed: 0,
        };
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.swap(false, Ordering::AcqRel) {
                // SAFETY: plain struct; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &zero) };
            }
        }
    }

    /// Keys held down while our process has focus, none without it.
    pub(super) fn keys() -> Vec<KeyState> {
        let mut down = Vec::new();
        if focused() {
            // Left/right modifier keys only, as devices report them; no
            // mouse buttons (below 0x08).
            let held: Vec<u8> = (0x08..=0xFE_u8)
                .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                // SAFETY: plain queries.
                .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                .collect();
            down.extend(held);
        }
        down.into_iter()
            .map(|vk| KeyState {
                // SAFETY: plain query.
                scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
                virtual_key: vk,
                // shortcut: no characters (code point 0);
                // the title reads scan codes and virtual keys only.
                ..Default::default()
            })
            .collect()
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

}

/// `LARP_TRAINER=1` (off by default): a page shared with a mod menu running inside the title
/// (external trainer menu). We publish the host pads' buttons there, and while the menu says it is
/// open, the buttons that drive it (D-pad, A, B, LB, RB) are held back from the title, so they
/// move the menu and not the game. The menu writes a heartbeat; one that stops (the menu gone)
/// ends the hold within a second. Without the switch no page is mapped and nothing changes.
///
/// Shared controller-hold protocol for external trainer menus (GPL-3.0-or-later).
mod menu_share {
    use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, RIGHT, RIGHT_SHOULDER, UP};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::{Duration, Instant};

    /// "ZROX" in the address, 64 KiB aligned; the menu looks for the page here.
    pub const ADDRESS: usize = 0x5A52_4F58_0000;
    const MAGIC: u32 = 0x5A52_4F58;
    const MENU_BUTTONS: u32 = UP | DOWN | LEFT | RIGHT | A | B | LEFT_SHOULDER | RIGHT_SHOULDER;

    #[repr(C)]
    struct Page {
        magic: AtomicU32,
        version: AtomicU32,
        buttons: AtomicU32,
        menu_open: AtomicU32,
        heartbeat: AtomicU32,
    }

    static PAGE: LazyLock<Option<&'static Page>> =
        LazyLock::new(|| if super::super::trainer() { map() } else { None });
    static BEAT: Mutex<(u32, Option<Instant>)> = Mutex::new((0, None));

    #[cfg(windows)]
    fn map() -> Option<&'static Page> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh committed page at a fixed address, or null if it is taken.
        let at = unsafe { VirtualAlloc(ADDRESS as *const _, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if at as usize != ADDRESS {
            tracing::info!("trainer menu page not mapped (address taken)");
            return None;
        }
        // SAFETY: committed, zeroed, ours for the process' life; only atomics live there.
        let page = unsafe { &*(at as *const Page) };
        page.version.store(1, Ordering::Relaxed);
        page.magic.store(MAGIC, Ordering::Release);
        tracing::info!("trainer menu page mapped (LARP_TRAINER=1)");
        Some(page)
    }

    #[cfg(not(windows))]
    fn map() -> Option<&'static Page> {
        None
    }

    /// Publishes the host pads' `buttons`; returns the buttons to hold back from the title.
    pub fn exchange(buttons: u32) -> u32 {
        let Some(page) = *PAGE else { return 0 };
        page.buttons.store(buttons, Ordering::Release);
        if page.menu_open.load(Ordering::Acquire) != 1 {
            return 0;
        }
        let beat = page.heartbeat.load(Ordering::Acquire);
        let mut last = BEAT.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if last.0 != beat || last.1.is_none() {
            *last = (beat, Some(now));
        }
        if last.1.is_some_and(|t| now.duration_since(t) > Duration::from_secs(1)) {
            return 0;
        }
        MENU_BUTTONS
    }
}

#[cfg(test)]
mod hotplug_tests {
    use super::*;

    extern "system" fn capture_status(
        _: u64,
        context: *mut c_void,
        device: *const Device,
        _: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test owns this log throughout the registration.
        let log = unsafe { &*context.cast::<Mutex<Vec<(usize, u32, u32, u32)>>>() };
        lock(log).push((unsafe { (*device).index }, previous, current, device_status(device)));
    }

    #[test]
    fn controller_reconnect_retires_the_standin_and_starts_a_fresh_stream() {
        let hub = Hub::new(Box::new(NullHost));
        let mut out = std::ptr::null::<c_void>();
        let log = Mutex::new(Vec::<(usize, u32, u32, u32)>::new());
        assert_eq!(
            register_device(
                &hub.object, std::ptr::null(), GAMEPAD_KIND, 1, ASYNC_ENUMERATION,
                (&raw const log).cast_mut().cast(), Some(capture_status), std::ptr::null_mut(),
            ),
            S_OK
        );
        let poll = |pad| {
            let events = hub.state().poll_with_controls(
                &hub.devices, [pad, None, None, None], Vec::new(), false, false, false, true,
            );
            hub.deliver(events);
        };
        let controller = PadState { buttons: A, ..PadState::default() };
        poll(None);
        poll(Some(controller));
        assert_eq!(current_reading(&hub.object, GAMEPAD_KIND, &hub.devices[0], &mut out), S_OK);
        let old = out.cast::<Reading>();
        poll(None);
        assert_eq!(device_status(&hub.devices[0]), 0);
        assert_eq!(temporal_reading(&hub.object, now(), &hub.devices[0], &mut out), DEVICE_DISCONNECTED);
        poll(Some(controller));
        assert_eq!(
            *lock(&log),
            [
                (FALLBACK, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (FALLBACK, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (0, STATUS_CONNECTED, 0, 0),
                (FALLBACK, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (FALLBACK, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
            ]
        );
        assert_eq!(relative(&hub.object, old, GAMEPAD_KIND, &hub.devices[0], &mut out, true), REFERENCE_TOO_OLD);
        assert_eq!(current_reading(&hub.object, GAMEPAD_KIND, std::ptr::null(), &mut out), S_OK);
        let fresh = out.cast::<Reading>();
        assert!(std::ptr::eq(reading(fresh).device, &hub.devices[0]));
        assert_eq!(reading(fresh).value, Value::Pad(controller));
        assert!(reading(fresh).sequence > reading(old).sequence);
        reading_release(old);
        reading_release(fresh);
    }

    #[test]
    fn a_backend_replacement_between_polls_notifies_disconnect_before_connect() {
        let hub = Hub::new(Box::new(NullHost));
        let log = Mutex::new(Vec::<(usize, u32, u32, u32)>::new());
        let mut token = 0;
        assert_eq!(
            register_device(
                &hub.object, &hub.devices[0], GAMEPAD_KIND, 1, 0,
                (&raw const log).cast_mut().cast(), Some(capture_status), &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        let publish = |connection| {
            let replaced = hub.state().disconnect_replaced(&hub.devices, [Some(connection), None, None, None]);
            hub.deliver(replaced);
            let events = hub.state().poll_with_controls(
                &hub.devices, [Some(PadState::default()), None, None, None],
                Vec::new(), false, false, false, true,
            );
            hub.deliver(events);
        };
        publish(PadConnection::Sdl(1));
        publish(PadConnection::Sdl(1));
        publish(PadConnection::Sdl(2));
        publish(PadConnection::Hid(1));
        publish(PadConnection::XInput);
        assert_eq!(
            *lock(&log),
            [
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (0, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (0, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (0, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
            ]
        );
        assert_eq!(hub.state().slots[0].history.len(), 1);
        assert_eq!(hub.state().slots[0].sequence, 4);
    }

    #[test]
    fn every_backend_reconnect_goes_neutral_then_resumes_readings() {
        let held = PadState { buttons: A, right_trigger: 1.0, ..PadState::default() };
        let resumed = PadState { buttons: B, left_x: 0.5, ..PadState::default() };
        for (first, second, third) in [
            (PadConnection::XInput, PadConnection::XInput, PadConnection::XInput),
            (PadConnection::Sdl(1), PadConnection::Sdl(2), PadConnection::Sdl(3)),
            (PadConnection::Hid(1), PadConnection::Hid(2), PadConnection::Hid(3)),
        ] {
            let hub = Hub::new(Box::new(NullHost));
            let log = Mutex::new(Vec::<(usize, u32, u32, u32)>::new());
            let mut token = 0;
            assert_eq!(
                register_device(
                    &hub.object, &hub.devices[0], GAMEPAD_KIND, 1, 0,
                    (&raw const log).cast_mut().cast(), Some(capture_status), &mut token,
                ),
                S_OK
            );
            let poll = |pad: Option<PadState>, connection: Option<PadConnection>| {
                let replaced = hub.state().disconnect_replaced(&hub.devices, [connection, None, None, None]);
                hub.deliver(replaced);
                let events = hub.state().poll_with_controls(
                    &hub.devices, [pad, None, None, None], Vec::new(), false, false, false, true,
                );
                hub.deliver(events);
            };
            let newest = |device: *const Device| {
                let mut out = std::ptr::null::<c_void>();
                let result = current_reading(&hub.object, GAMEPAD_KIND, device, &mut out);
                if result != S_OK {
                    return Err(result);
                }
                let found = out.cast::<Reading>();
                let pad = match reading(found).value {
                    Value::Pad(pad) => Some(pad),
                    Value::Keys(_) => None,
                };
                let seen = (reading(found).device, pad);
                reading_release(found);
                Ok(seen)
            };
            poll(Some(held), Some(first));
            assert_eq!(newest(&hub.devices[0]).map(|r| r.1), Ok(Some(held)), "{first:?}");
            poll(None, None);
            assert_eq!(device_status(&hub.devices[0]), 0, "{first:?}");
            assert_eq!(newest(&hub.devices[0]).map(|r| r.1), Err(DEVICE_DISCONNECTED), "{first:?}");
            assert!(hub.state().slots[0].history.is_empty(), "{first:?}");
            let standin = newest(std::ptr::null()).expect("the stand-in answers while the pad is gone");
            assert!(std::ptr::eq(standin.0, &hub.devices[FALLBACK]), "{first:?}");
            assert_eq!(standin.1, Some(PadState::default()), "{first:?}");
            poll(Some(PadState::default()), Some(second));
            poll(Some(resumed), Some(second));
            assert_eq!(device_status(&hub.devices[0]), STATUS_CONNECTED, "{first:?}");
            let back = newest(std::ptr::null()).expect("the pad answers again");
            assert!(std::ptr::eq(back.0, &hub.devices[0]), "{first:?}");
            assert_eq!(back.1, Some(resumed), "{first:?}");
            poll(Some(resumed), Some(third));
            assert_eq!(newest(&hub.devices[0]).map(|r| r.1), Ok(Some(resumed)), "{first:?}");
            let reconnect = [
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
                (0, STATUS_CONNECTED, 0, 0),
                (0, 0, STATUS_CONNECTED, STATUS_CONNECTED),
            ];
            let replaced: &[_] = if second == third {
                &[]
            } else {
                &[(0, STATUS_CONNECTED, 0, 0), (0, 0, STATUS_CONNECTED, STATUS_CONNECTED)]
            };
            assert_eq!(*lock(&log), [&reconnect[..], replaced].concat(), "{first:?}");
            assert_eq!(hub.state().slots[0].history.len(), if second == third { 2 } else { 1 }, "{first:?}");
        }
    }

    #[test]
    fn the_xinput_host_keeps_a_surviving_playstation_pad_in_its_slot() {
        let pad = |buttons| PadState { buttons, ..PadState::default() };
        let placed = |host: &host::Host| -> [Option<u64>; PADS] {
            std::array::from_fn(|slot| host.playstation_pad(slot).map(|(id, _)| id))
        };
        let xbox_in_slot_1 = [false, true, false, false];
        let mut host = host::Host::default();
        host.place_playstation(xbox_in_slot_1, vec![(7, pad(A)), (8, pad(B))]);
        assert_eq!(placed(&host), [Some(7), None, Some(8), None]);
        host.place_playstation(xbox_in_slot_1, vec![(8, pad(B))]);
        assert_eq!(placed(&host), [None, None, Some(8), None]);
        assert_eq!(host.playstation_pad(2), Some((8, pad(B))));
        host.place_playstation(xbox_in_slot_1, vec![(8, pad(B)), (9, pad(X))]);
        assert_eq!(placed(&host), [Some(9), None, Some(8), None]);
        assert_eq!(host.playstation_pad(0), Some((9, pad(X))));
        host.place_playstation([false; PADS], vec![(8, pad(B)), (9, pad(X))]);
        assert_eq!(placed(&host), [Some(9), None, Some(8), None]);
    }
}

#[cfg(test)]
mod bench_lock_tests {
    use super::*;

    #[test]
    fn isolated_poll_quarantines_hotplugged_slots_held_buttons_and_keys_while_normal_play_passes() {
        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let mut state = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let held_pad = PadState {
            buttons: A | RIGHT_SHOULDER,
            left_x: 0.75,
            right_x: -0.5,
            left_trigger: 0.9,
            ..PadState::default()
        };
        let host_key = KeyState {
            scan_code: 0x11,
            code_point: 0,
            virtual_key: 0x57, // 'W'
            dead_key: false,
        };

        // Locked / isolated mode with synthetic neutral slot 0 + hotplugged hostile physical slot 1 + host key:
        let _ = state.poll_with_controls(
            &devices,
            [Some(PadState::default()), Some(held_pad), Some(held_pad), None],
            vec![host_key],
            false,
            true,
            false,
            false,
        );
        assert!(state.slots[0].connected, "synthetic slot 0 must stay connected");
        assert!(
            state.slots[0].history.back().map(|r| &r.value) == Some(&Value::Pad(PadState::default())),
            "slot 0 must remain clean neutral (no keyboard/mouse bleed)"
        );
        assert!(!state.slots[1].connected, "hotplugged physical slot 1 must be suppressed");
        assert!(!state.slots[2].connected, "hotplugged physical slot 2 must be suppressed");
        assert!(!state.slots[3].connected);
        assert!(!state.slots[FALLBACK].connected);
        assert!(
            state.slots[KEYBOARD].history.back().map(|r| &r.value) == Some(&Value::Keys(Vec::new())),
            "physical keyboard keys must be cleared under bench lock"
        );

        // Normal play (isolated=false): physical slots, held buttons, and host keys flow through untouched!
        let _ = state.poll_with_controls(
            &devices,
            [Some(held_pad), Some(held_pad), None, None],
            vec![host_key],
            false,
            false,
            false,
            false,
        );
        assert!(state.slots[1].connected, "normal play must expose connected physical slot 1");
        let p1 = match state.slots[1].history.back().map(|r| &r.value) {
            Some(Value::Pad(p)) => *p,
            _ => panic!("expected Pad on slot 1"),
        };
        assert_eq!(p1.buttons & (A | RIGHT_SHOULDER), A | RIGHT_SHOULDER);
        assert_eq!(p1.left_x, 0.75);
        assert!(
            state.slots[KEYBOARD].history.back().map(|r| &r.value) == Some(&Value::Keys(vec![host_key])),
            "normal play must preserve host keyboard keys"
        );

        // Pre-3D-world menu accept (`menu_enter = true`) allows ONLY pad A on slot 0
        // while keeping slots 1..3, keyboard device, and fallback pad hermetically sealed.
        let mut menu_state = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let _ = menu_state.poll_with_controls(
            &devices,
            [Some(PadState::default()), Some(held_pad), None, None],
            vec![host_key],
            false,
            true,
            true,
            false,
        );
        assert!(menu_state.slots[0].connected);
        assert!(
            menu_state.slots[0].history.back().map(|r| &r.value)
                == Some(&Value::Pad(PadState { buttons: A, ..PadState::default() }))
        );
        assert!(!menu_state.slots[1].connected);
        assert!(!menu_state.slots[FALLBACK].connected);
        assert!(
            menu_state.slots[KEYBOARD].history.back().map(|r| &r.value) == Some(&Value::Keys(Vec::new()))
        );
    }

    #[test]
    fn disabling_mnk_immediately_releases_held_forward_key_and_stops_keyboard_controls() {
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let mut state = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let w_key = KeyState {
            scan_code: 0x11,
            code_point: 0,
            virtual_key: b'W',
            dead_key: false,
        };

        // Holding W while M&K is enabled drives forward movement on the stand-in pad.
        let _ = state.poll_with_controls(&devices, [None; PADS], vec![w_key], false, false, false, false);
        let moving = match state.slots[FALLBACK].history.back().map(|r| &r.value) {
            Some(Value::Pad(p)) => *p,
            other => panic!("expected Pad on fallback slot, got {other:?}"),
        };
        assert!(moving.left_y > 0.5, "expected forward movement while W held: {moving:?}");

        // Toggling M&K OFF in F10 while W is still held must immediately emit a
        // neutral stand-in pad and empty keyboard state (no stuck forward movement, #86).
        let _ = state.poll_with_controls(&devices, [None; PADS], vec![w_key], false, false, false, true);
        let stopped = match state.slots[FALLBACK].history.back().map(|r| &r.value) {
            Some(Value::Pad(p)) => *p,
            other => panic!("expected Pad on fallback slot, got {other:?}"),
        };
        assert_eq!(stopped, PadState::default(), "disabling M&K must zero stand-in pad immediately");
        assert_eq!(
            state.slots[KEYBOARD].history.back().map(|r| &r.value),
            Some(&Value::Keys(Vec::new())),
            "disabling M&K must release all title-visible keyboard keys"
        );
        assert!(!state.mapped);

        // Even with a connected physical pad, disabling M&K keeps physical pad
        // working while ignoring held keyboard keys completely.
        let pad_right = PadState { left_x: 0.8, ..PadState::default() };
        let _ = state.poll_with_controls(
            &devices,
            [Some(pad_right), None, None, None],
            vec![w_key],
            false,
            false,
            false,
            true,
        );
        let p0 = match state.slots[0].history.back().map(|r| &r.value) {
            Some(Value::Pad(p)) => *p,
            other => panic!("expected Pad on slot 0, got {other:?}"),
        };
        assert_eq!(p0, pad_right, "physical pad stays clean with zero W bleed");
    }

    #[test]
    fn mixed_input_env_deadzone_and_auto_switching_contract() {
        use mouse::ControlsMode::{Auto, Mnk, Pad};

        // LARP_MIXED_INPUT contract with launcher (#66).
        assert!(parse_mixed_input_env(Some("1"), Pad));
        assert!(parse_mixed_input_env(Some("on"), Pad));
        assert!(!parse_mixed_input_env(Some("0"), Mnk));
        assert!(!parse_mixed_input_env(Some("off"), Auto));
        assert!(parse_mixed_input_env(None, Auto));
        assert!(parse_mixed_input_env(None, Mnk));
        assert!(!parse_mixed_input_env(None, Pad));

        // Stick drift below 0.25 deadzone must not count as controller input.
        let drift = PadState { left_x: 0.20, right_y: -0.24, left_trigger: 0.10, ..Default::default() };
        assert!(!drift.pressed());
        let active = PadState { left_x: 0.35, ..Default::default() };
        assert!(active.pressed());

        assert!(mixed_maps_keys(Mnk, true, true, true));
        assert!(mixed_maps_keys(Auto, true, true, true));
        assert!(mixed_maps_keys(Auto, true, false, false));
        assert!(!mixed_maps_keys(Pad, true, false, true));
        assert!(mixed_maps_keys(Pad, true, false, false));
        // Mixed-input OFF: Mnk stays locked to KB+M, Pad stays locked once used.
        assert!(mixed_maps_keys(Mnk, false, true, true));
        assert!(!mixed_maps_keys(Pad, false, false, true));
        assert!(!mixed_maps_keys(Auto, false, true, true));
        assert!(mixed_maps_keys(Auto, false, false, true));

        // Live hook notification fires on source transitions AFTER releasing INPUT_SOURCE_HOOK.
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static SEEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        fn hook(src: LastInput) {
            assert!(
                INPUT_SOURCE_HOOK.try_lock().is_ok(),
                "note_input must release INPUT_SOURCE_HOOK before invoking callback"
            );
            SEEN.store(src.code(), Ordering::Relaxed);
        }
        let prev_mixed = mixed_input_enabled();
        let prev_last = LAST_INPUT.load(Ordering::Relaxed);
        set_mixed_input_enabled(true);
        set_input_source_hook(hook);
        note_input(LastInput::PlayStationPad);
        assert_eq!(last_input(), Some(LastInput::PlayStationPad));
        assert_eq!(SEEN.load(Ordering::Relaxed), LastInput::PlayStationPad.code());
        note_input(LastInput::KeyboardMouse);
        assert_eq!(last_input(), Some(LastInput::KeyboardMouse));
        assert_eq!(SEEN.load(Ordering::Relaxed), LastInput::KeyboardMouse.code());
        *lock(&INPUT_SOURCE_HOOK) = None;
        LAST_INPUT.store(prev_last, Ordering::Relaxed);
        set_mixed_input_enabled(prev_mixed);
    }

    static MIXED_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn mixed_input_pad_handoff_keeps_capture_and_held_ptt_does_not_flap_while_mnk_disable_releases() {
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mixed = mixed_input_enabled();
        let prev_last = LAST_INPUT.load(Ordering::Relaxed);
        let prev_cap = mouse::mouse_captured();
        set_mixed_input_enabled(true);
        LAST_INPUT.store(LastInput::KeyboardMouse.code(), Ordering::Relaxed);
        ACTIVITY.clear_all();
        mouse::set_captured_for_test(true);

        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let mut state = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let mk_key = |vk: u8| KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: vk,
            dead_key: false,
        };
        let active_pad = PadState { left_x: 0.75, ..PadState::default() };
        let idle_pad = PadState::default();

        note_pad_activity(0, &active_pad, LastInput::Pad);
        let _ = state.poll_with_controls(
            &devices,
            [Some(active_pad), None, None, None],
            vec![mk_key(b'T'), mk_key(b'V')],
            false,
            false,
            false,
            false,
        );
        assert_eq!(last_input(), Some(LastInput::Pad));
        assert!(state.mapped, "an active pad must not take KB+M mapping away in mixed mode");
        assert!(mouse::mouse_captured(), "pad hand-off in mixed mode must keep mouse capture intact (#66)");

        // Pad momentarily goes idle while 'T' (unbound) and 'V' (held non-movement) remain held:
        // source MUST stay on Pad and NOT flap back to KeyboardMouse.
        let _ = state.poll_with_controls(
            &devices,
            [Some(idle_pad), None, None, None],
            vec![mk_key(b'T'), mk_key(b'V')],
            false,
            false,
            false,
            false,
        );
        assert_eq!(last_input(), Some(LastInput::Pad), "held non-movement/PTT keys must not flap source to KB+M");
        assert!(state.mapped);

        // Pressing movement key 'W' cleanly switches back to KB+M immediately.
        let _ = state.poll_with_controls(
            &devices,
            [Some(idle_pad), None, None, None],
            vec![mk_key(b'W')],
            false,
            false,
            false,
            false,
        );
        assert_eq!(last_input(), Some(LastInput::KeyboardMouse));
        assert!(state.mapped);
        assert!(mouse::mouse_captured());

        // Actually disabling M&K via F10 (#86) MUST release capture and zero stand-in pad.
        let _ = state.poll_with_controls(
            &devices,
            [Some(idle_pad), None, None, None],
            vec![mk_key(b'W')],
            false,
            false,
            false,
            true,
        );
        assert!(!state.mapped);
        assert!(!mouse::mouse_captured(), "disabling M&K (#86) must release mouse capture");
        #[cfg(windows)]
        assert!(
            mouse::take_need_cursor_sync_for_test(),
            "off-thread capture release on M&K disable must schedule cursor sync"
        );

        mouse::set_captured_for_test(prev_cap);
        ACTIVITY.clear_all();
        LAST_INPUT.store(prev_last, Ordering::Relaxed);
        set_mixed_input_enabled(prev_mixed);
    }

    #[test]
    fn mixed_input_merges_held_pad_stick_with_kbm() {
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mixed = mixed_input_enabled();
        let prev_last = LAST_INPUT.load(Ordering::Relaxed);
        let prev_cap = mouse::mouse_captured();
        set_mixed_input_enabled(true);
        LAST_INPUT.store(LastInput::KeyboardMouse.code(), Ordering::Relaxed);
        ACTIVITY.clear_all();
        mouse::set_captured_for_test(true);

        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let mut state = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let stick = PadState { left_x: 0.6, ..PadState::default() };
        let poll = |state: &mut State, blocked: bool, isolated: bool| -> (PadState, Vec<KeyState>) {
            mouse::feed_mouse_for_test(true, 40);
            note_pad_activity(0, &stick, LastInput::Pad);
            let space = KeyState { virtual_key: 0x20, ..KeyState::default() };
            let _ = state.poll_with_controls(
                &devices,
                [Some(stick), None, None, None],
                vec![space],
                blocked,
                isolated,
                false,
                false,
            );
            let pad = match state.slots[0].history.back().map(|r| &r.value) {
                Some(Value::Pad(p)) => *p,
                other => panic!("expected Pad on slot 0, got {other:?}"),
            };
            let keys = match state.slots[KEYBOARD].history.back().map(|r| &r.value) {
                Some(Value::Keys(k)) => k.clone(),
                other => panic!("expected Keys on the keyboard slot, got {other:?}"),
            };
            (pad, keys)
        };

        let (merged, _) = poll(&mut state, false, false);
        assert!(state.mapped, "a held stick must not take KB+M mapping away in mixed mode");
        assert_eq!(last_input(), Some(LastInput::Pad));
        assert_eq!(merged.left_x, 0.6, "pad stick must survive the KB+M merge");
        assert_ne!(merged.buttons & X, 0, "Space must still press X with the stick held");
        assert_eq!(merged.right_trigger, 1.0, "LMB must still fire with the stick held");
        assert_ne!(merged.right_x, 0.0, "mouse look must still turn with the stick held");

        note_kbm_activity();
        assert_eq!(last_input(), Some(LastInput::KeyboardMouse));
        let (reclaimed, _) = poll(&mut state, false, false);
        assert!(state.mapped, "the pad re-claiming the source must not flip mapping");
        assert_eq!(last_input(), Some(LastInput::Pad));
        assert_eq!(reclaimed.left_x, 0.6);
        assert_eq!(reclaimed.right_trigger, 1.0);
        assert_ne!(reclaimed.right_x, 0.0, "mouse motion must not be discarded when the source flips");

        let (sealed, keys) = poll(&mut state, true, false);
        assert!(!state.mapped);
        assert_eq!(sealed, PadState::default(), "F10 open must seal both pad and KB+M");
        assert!(keys.is_empty());

        let (bench, keys) = poll(&mut state, false, true);
        assert!(!state.mapped);
        assert_eq!(bench, stick, "isolated input must carry no KB+M on slot 0");
        assert!(keys.is_empty());

        set_mixed_input_enabled(false);
        let (exclusive, _) = poll(&mut state, false, false);
        assert!(!state.mapped, "mixed input off must hand an active pad exclusive control");
        assert_eq!(exclusive, stick);
        note_kbm_activity();
        let (still_exclusive, _) = poll(&mut state, false, false);
        assert!(!state.mapped);
        assert_eq!(still_exclusive, stick);

        mouse::feed_mouse_for_test(false, 0);
        mouse::set_captured_for_test(prev_cap);
        ACTIVITY.clear_all();
        LAST_INPUT.store(prev_last, Ordering::Relaxed);
        set_mixed_input_enabled(prev_mixed);
    }

    #[test]
    fn disabling_mnk_in_f10_releases_held_input_and_leaves_physical_pad_live() {
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_last = LAST_INPUT.load(Ordering::Relaxed);
        LAST_INPUT.store(LastInput::KeyboardMouse.code(), Ordering::Relaxed);
        ACTIVITY.clear_all();
        let hub = Hub::new(Box::new(NullHost));
        let held = vec![
            KeyState { virtual_key: b'W', ..KeyState::default() },
            KeyState { virtual_key: b'Z', ..KeyState::default() },
        ];
        let neutral = PadState::default();
        let host_input = PadState { left_y: 0.4, right_trigger: 0.25, ..neutral };
        let poll = |pad, keys, blocked, disabled| {
            hub.state().poll_with_controls(
                &hub.devices, [pad, None, None, None], keys, blocked, false, false, disabled,
            );
        };
        let current = |slot, kind| {
            let mut out = std::ptr::null();
            assert_eq!(current_reading(&hub.object, kind, &hub.devices[slot], &mut out), S_OK);
            let value = match &reading(out.cast()).value {
                Value::Pad(pad) => Value::Pad(*pad),
                Value::Keys(keys) => Value::Keys(keys.clone()),
            };
            reading_release(out.cast());
            value
        };

        poll(Some(neutral), held.clone(), false, false);
        assert_eq!(
            current(0, GAMEPAD_KIND),
            Value::Pad(PadState { left_y: 1.0, left_trigger: 1.0, ..neutral }),
        );
        poll(Some(host_input), held.clone(), true, false);
        assert_eq!(current(0, GAMEPAD_KIND), Value::Pad(neutral));
        poll(Some(host_input), held.clone(), true, true);
        poll(Some(host_input), held.clone(), false, true);
        assert_eq!(current(0, GAMEPAD_KIND), Value::Pad(host_input));
        assert_eq!(current(KEYBOARD, KEYBOARD_KIND), Value::Keys(Vec::new()));

        poll(None, held, false, true);
        assert_eq!(current(FALLBACK, GAMEPAD_KIND), Value::Pad(neutral));
        poll(None, Vec::new(), false, false);
        assert_eq!(current(FALLBACK, GAMEPAD_KIND), Value::Pad(neutral));
        LAST_INPUT.store(prev_last, Ordering::Relaxed);
    }

    #[test]
    fn truekeys_preserves_interaction_keys_on_title_keyboard_with_mnk_on_and_off() {
        let _guard = MIXED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let mk_key = |vk: u8| KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: vk,
            dead_key: false,
        };
        let held = vec![mk_key(b'W'), mk_key(b'E'), mk_key(0x09), mk_key(b'F')]; // W, E, Tab, F

        // 1. Standard non-TrueKeys session with M&K ON: #48 strips virtual-pad keys (E, Tab, F)
        //    from the title keyboard while keeping movement (W).
        let mut stock = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let _ = stock.poll_with_mode(&devices, [None; PADS], held.clone(), false, false, false, false, false, false);
        assert_eq!(
            stock.slots[KEYBOARD].history.back().map(|r| &r.value),
            Some(&Value::Keys(vec![mk_key(b'W')])),
            "non-TrueKeys M&K must keep stripping E/Tab/F (#48)"
        );

        // 2. TrueKeys active with M&K ON (default v0.5.0-compatible setup, #117):
        //    ZERO keys are stripped from the title keyboard (W, E, Tab, F all pass through).
        let mut tk_on = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let _ = tk_on.poll_with_mode(&devices, [None; PADS], held.clone(), false, false, false, false, true, false);
        assert_eq!(
            tk_on.slots[KEYBOARD].history.back().map(|r| &r.value),
            Some(&Value::Keys(held.clone())),
            "TrueKeys with M&K ON must pass W, E, Tab, F unstripped to title keyboard (#117)"
        );

        // 3. TrueKeys active with M&K OFF (`Enabled = 0` / F10 disabled, #117a):
        //    Virtual pad stays completely neutral AND all keys pass unstripped to title keyboard.
        let mut tk_off = State {
            mapped: true,
            taps: Default::default(),
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            prev_vks: Vec::new(),
        };
        let _ = tk_off.poll_with_mode(&devices, [None; PADS], held.clone(), false, false, false, true, true, false);
        assert_eq!(
            tk_off.slots[FALLBACK].history.back().map(|r| &r.value),
            Some(&Value::Pad(PadState::default())),
            "virtual pad must remain neutral when M&K is disabled under TrueKeys"
        );
        assert_eq!(
            tk_off.slots[KEYBOARD].history.back().map(|r| &r.value),
            Some(&Value::Keys(held)),
            "TrueKeys with M&K OFF must pass W, E, Tab, F unstripped to title keyboard (#117)"
        );
        assert!(!tk_off.mapped);
    }

    #[test]
    fn a_native_kbm_mod_gets_the_keyboard_and_physical_pads_without_virtual_presses() {
        const CHILD: &str = "LARP_TEST_NATIVE_KBM_POLL";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        let devices: [Device; DEVICES] = std::array::from_fn(Device::new);
        let held: Vec<_> = [b'W', b'R', 0x20, b'E']
            .map(|virtual_key| KeyState { scan_code: 0, code_point: 0, virtual_key, dead_key: false })
            .into();
        let physical = PadState { buttons: B | LEFT_SHOULDER, left_x: 0.5, right_trigger: 0.75, ..PadState::default() };
        let run = |pad: Option<PadState>, truekeys: bool, native_kbm: bool| {
            mouse::set_captured_for_test(true);
            mouse::feed_mouse_for_test(true, 40);
            let mut state = State {
                mapped: true,
                taps: Default::default(),
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                prev_vks: Vec::new(),
            };
            let mut pads = [None; PADS];
            pads[0] = pad;
            let _ = state.poll_with_mode(
                &devices, pads, held.clone(), false, false, false, false, truekeys, native_kbm,
            );
            let read = |slot: usize| &state.slots[slot].history.back().unwrap().value;
            match (read(if pad.is_some() { 0 } else { FALLBACK }), read(KEYBOARD)) {
                (Value::Pad(pad), Value::Keys(keys)) => (*pad, keys.clone(), mouse::mouse_captured()),
                _ => panic!("one pad reading and one keyboard reading"),
            }
        };

        for truekeys in [false, true] {
            assert_eq!(run(Some(physical), truekeys, true), (physical, held.clone(), false));
            assert_eq!(run(None, truekeys, true), (PadState::default(), held.clone(), false));
        }

        let (stand_in, title_keys, captured) = run(None, false, false);
        assert!(captured);
        assert_ne!(stand_in.buttons, 0);
        assert_eq!(stand_in.left_y, 1.0);
        assert!(title_keys.len() < held.len());
    }
}
