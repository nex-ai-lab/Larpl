//! Host pads through SDL3's gamepad API and, for supported PlayStation
//! pads, the native HID backend that also drives their effects.
//! `SDL3.dll` is loaded at run time from the folder `LARP_SDL_PATH` names,
//! else from beside the executable; without it, or when SDL's gamepads do
//! not start, the pads come from XInput (`super::host`). The keyboard is
//! read as with XInput (`host::keys`).
//!
//! One thread owns SDL. It starts it, then every [`TICK`] updates the pads,
//! opens those that came and closes those that went, writes each slot's
//! state into a snapshot, and applies the motor speeds the title asked for.
//! [`Sdl::pad`] reads the snapshot and never calls SDL. Pads take the lowest
//! free slot in the order SDL lists them (the order they connected); a slot
//! is free again when its pad goes. A pad beyond the slots gets one when
//! one is free.
//!
//! SDL has no packet number: the thread counts the changes of each pad's
//! state it sees, and that count stands in for XInput's in the counters and
//! the edge lines ([`super::Packets`]): it rises by more than one between
//! two polls when the pad changed more than once between them.
//!
//! SDL's video subsystem is not started, so SDL makes no window to show;
//! its joystick code makes message-only windows, which no enumeration of
//! windows lists.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::mpsc::{RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage,
};

use super::{
    A, B, DOWN, KeyState, LastInput, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, Packets, PadConnection, PadState, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, Rumbler, Source, UP, VIEW, X, Y, host, lock, playstation,
};

/// The thread's period. XInput is read at each poll (`super::POLL`, 8 ms);
/// a snapshot is at most this much older than SDL's state when a poll
/// reads it.
const TICK: Duration = Duration::from_millis(1);
/// How long the hub's start waits for SDL to start before it gives up on it.
const START_WAIT: Duration = Duration::from_secs(10);
/// SDL runs a rumble for a duration; the title, as XInput, sets a speed
/// that holds until the next. A speed is sent for this long and sent again
/// after [`RUMBLE_RESEND`] (SDL then only moves its end), so it holds until
/// the title changes it, and ends by itself should this thread stop.
const RUMBLE_HOLD_MS: u32 = 2000;
const RUMBLE_RESEND: Duration = Duration::from_secs(1);
const REOPEN_FIRST: Duration = Duration::from_millis(500);
const REOPEN_MAX: Duration = Duration::from_secs(8);
/// A trigger at least this far down (of 32767) counts as down in the edge
/// lines: half way, as XInput's 128 of 255.
const TRIGGER_DOWN: i16 = 16384;

const SDL_INIT_GAMEPAD: u32 = 0x2000;
const SDL_HINT_OVERRIDE: c_int = 2;
const PLAYSTATION_HINTS: [&CStr; 2] =
    [c"SDL_JOYSTICK_HIDAPI_PS4", c"SDL_JOYSTICK_HIDAPI_PS5"];

const SDL_GAMEPAD_TYPE_STEAM: c_int = 12;
const STEAM_HINTS: [&CStr; 3] = [
    c"SDL_JOYSTICK_HIDAPI_STEAM",
    c"SDL_JOYSTICK_HIDAPI_STEAMDECK",
    c"SDL_JOYSTICK_HIDAPI_STEAM_HORI",
];
// Right and left primary grip, followed by right and left secondary grip.
const STEAM_GRIPS: [c_int; 4] = [16, 17, 18, 19];
const TOUCHPAD_CLICK: c_int = 20;

fn input_kind(vendor: u16, product: u16, gamepad_type: c_int) -> LastInput {
    if vendor == 0x28de || gamepad_type == SDL_GAMEPAD_TYPE_STEAM {
        LastInput::SteamPad
    } else if playstation::Sony::of(vendor, product).is_some() {
        LastInput::PlayStationPad
    } else {
        LastInput::Pad
    }
}

/// `SDL_GamepadButton` by position (south: Xbox A, PlayStation cross), and
/// our bit for it. Not given to the title: guide, touchpad, paddles, misc.
const BUTTONS: [(c_int, u32); 14] = [
    (0, A), // south
    (1, B), // east
    (2, X), // west
    (3, Y), // north
    (4, VIEW),
    (6, MENU), // start
    (7, LEFT_STICK),
    (8, RIGHT_STICK),
    (9, LEFT_SHOULDER),
    (10, RIGHT_SHOULDER),
    (11, UP),
    (12, DOWN),
    (13, LEFT),
    (14, RIGHT),
];
/// `SDL_GamepadAxis`: left x and y, right x and y, left and right trigger.
const AXES: usize = 6;

/// SDL's hints for a process that is not SDL's app, set before it starts
/// (`SDL_hints.h`).
const HINTS: [(&CStr, &CStr); 3] = [
    // SDL would set the system timer to 1 ms for the process: the title's
    // timing would then differ with SDL3.dll there or not.
    (c"SDL_TIMER_RESOLUTION", c"0"),
    // SDL would turn SIGINT and SIGTERM into a quit event nobody here reads
    // (documented for POSIX; set wherever).
    (c"SDL_NO_SIGNAL_HANDLERS", c"1"),
    // The pads are read whatever window has focus, as XInput reads them;
    // focus is the layer's to judge (the keyboard's).
    (c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", c"1"),
];

type Gamepad = *mut c_void;
type Export = unsafe extern "system" fn() -> isize;

/// The SDL functions used, with their signatures from SDL 3.4's headers.
macro_rules! api {
    ($($field:ident: $name:literal => $ty:ty,)*) => {
        struct Api {
            $($field: $ty,)*
        }

        impl Api {
            fn bind(find: impl Fn(&CStr) -> Result<Export, String>) -> Result<Api, String> {
                Ok(Api {
                    $($field: {
                        let f = find($name)?;
                        // SAFETY: SDL's export of that name, of that signature.
                        unsafe { std::mem::transmute::<Export, $ty>(f) }
                    },)*
                })
            }
        }
    };
}

api! {
    get_version: c"SDL_GetVersion" => unsafe extern "C" fn() -> c_int,
    set_main_ready: c"SDL_SetMainReady" => unsafe extern "C" fn(),
    set_hint: c"SDL_SetHint" => unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    set_hint_with_priority: c"SDL_SetHintWithPriority" => unsafe extern "C" fn(*const c_char, *const c_char, c_int) -> bool,
    init: c"SDL_Init" => unsafe extern "C" fn(u32) -> bool,
    quit: c"SDL_Quit" => unsafe extern "C" fn(),
    get_error: c"SDL_GetError" => unsafe extern "C" fn() -> *const c_char,
    free: c"SDL_free" => unsafe extern "C" fn(*mut c_void),
    set_joystick_events_enabled: c"SDL_SetJoystickEventsEnabled" => unsafe extern "C" fn(bool),
    set_gamepad_events_enabled: c"SDL_SetGamepadEventsEnabled" => unsafe extern "C" fn(bool),
    update_gamepads: c"SDL_UpdateGamepads" => unsafe extern "C" fn(),
    get_gamepads: c"SDL_GetGamepads" => unsafe extern "C" fn(*mut c_int) -> *mut u32,
    vendor: c"SDL_GetGamepadVendorForID" => unsafe extern "C" fn(u32) -> u16,
    product: c"SDL_GetGamepadProductForID" => unsafe extern "C" fn(u32) -> u16,
    open_gamepad: c"SDL_OpenGamepad" => unsafe extern "C" fn(u32) -> Gamepad,
    close_gamepad: c"SDL_CloseGamepad" => unsafe extern "C" fn(Gamepad),
    gamepad_connected: c"SDL_GamepadConnected" => unsafe extern "C" fn(Gamepad) -> bool,
    gamepad_type: c"SDL_GetGamepadType" => unsafe extern "C" fn(Gamepad) -> c_int,
    num_touchpads: c"SDL_GetNumGamepadTouchpads" => unsafe extern "C" fn(Gamepad) -> c_int,
    num_fingers: c"SDL_GetNumGamepadTouchpadFingers" => unsafe extern "C" fn(Gamepad, c_int) -> c_int,
    touchpad_finger: c"SDL_GetGamepadTouchpadFinger" => unsafe extern "C" fn(Gamepad, c_int, c_int, *mut bool, *mut f32, *mut f32, *mut f32) -> bool,
    get_gamepad_name: c"SDL_GetGamepadName" => unsafe extern "C" fn(Gamepad) -> *const c_char,
    get_gamepad_button: c"SDL_GetGamepadButton" => unsafe extern "C" fn(Gamepad, c_int) -> bool,
    get_gamepad_axis: c"SDL_GetGamepadAxis" => unsafe extern "C" fn(Gamepad, c_int) -> i16,
    rumble_gamepad: c"SDL_RumbleGamepad" => unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool,
}

impl Api {
    /// `SDL3.dll` from `LARP_SDL_PATH`'s folder or the executable's, and its
    /// path.
    fn load() -> Result<(Api, PathBuf), String> {
        let folder = match std::env::var_os("LARP_SDL_PATH").filter(|p| !p.is_empty()) {
            Some(folder) => PathBuf::from(folder),
            None => std::env::current_exe()
                .map_err(|e| format!("no SDL3.dll: the executable's folder is not known ({e})"))?
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default(),
        };
        let path = folder.join("SDL3.dll");
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(format!(
                "SDL3.dll not loaded from {} ({}; LARP_SDL_PATH names its folder)",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let api = Api::bind(|name| {
            // SAFETY: a loaded module and a terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .ok_or_else(|| format!("{} has no {}", path.display(), name.to_string_lossy()))
        })?;
        Ok((api, path))
    }

    /// SDL's message for the last error on this thread.
    fn error(&self) -> String {
        // SAFETY: SDL's own string, valid until its next call on this thread.
        unsafe { text((self.get_error)()) }
    }

    /// The pads SDL lists now, in the order they connected; `None` when SDL
    /// fails to say.
    fn gamepads(&self) -> Option<Vec<u32>> {
        let mut count = 0;
        // SAFETY: room for the count.
        let list = unsafe { (self.get_gamepads)(&mut count) };
        if list.is_null() {
            return None;
        }
        // SAFETY: SDL's array of `count` ids, freed with SDL_free.
        let ids = unsafe { std::slice::from_raw_parts(list, count.max(0) as usize) }.to_vec();
        // SAFETY: as above.
        unsafe { (self.free)(list.cast()) };
        Some(ids)
    }
}

/// A C string of SDL's, or "" for none.
///
/// # Safety
/// `s` is null or a terminated string.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        // SAFETY: the caller's.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

/// A slot's pad as the poll reads it.
#[derive(Clone, Copy)]
struct Snapshot {
    state: PadState,
    connection: PadConnection,
    /// What is down, in [`Packets`]' layout.
    down: u32,
    /// The changes of the slot's state the thread has seen.
    changes: u32,
    kind: LastInput,
    grips: u8,
    touchpads: [super::touchpad::Fingers; 2],
}

/// Between the thread and the source.
struct Shared {
    pads: Mutex<[Option<Snapshot>; PADS]>,
    xinput_active: AtomicBool,
    /// The motor speeds the title asked for last per slot (low, high) that
    /// the thread has not sent yet.
    rumble: Mutex<[Option<(u16, u16)>; PADS]>,
}

/// The source: SDL's pads, the keyboard as with XInput.
pub(super) struct Sdl {
    shared: Arc<Shared>,
    packets: Packets,
    sampled: [Option<Snapshot>; PADS],
    xinput: host::Host,
}

impl Source for Sdl {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            let sampled = *lock(&self.shared.pads);
            for (slot, (previous, next)) in self.sampled.into_iter().zip(sampled).enumerate() {
                if previous.map(|pad| pad.connection) != next.map(|pad| pad.connection) {
                    self.packets.gone(slot);
                }
            }
            self.sampled = sampled;
            let use_xinput = self.sampled.iter().all(Option::is_none);
            self.shared.xinput_active.store(use_xinput, Ordering::Release);
        }
        let Some(pad) = self.sampled[slot] else {
            self.packets.gone(slot);
            return if self.shared.xinput_active.load(Ordering::Relaxed) {
                self.xinput.pad(slot)
            } else {
                None
            };
        };
        self.packets.read_kind(slot, pad.changes, pad.down, &pad.state, pad.kind);
        if pad.kind == LastInput::SteamPad
            && super::mixed_input_enabled()
            && (pad.grips != 0 || pad.touchpads.into_iter().flatten().any(|finger| finger.is_some()))
        {
            super::note_input(LastInput::SteamPad);
        }
        Some(pad.state)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        host::keys()
    }

    fn connection(&self, slot: usize) -> PadConnection {
        self.sampled[slot].map_or(PadConnection::XInput, |pad| pad.connection)
    }

    fn fingers(&self, slot: usize) -> super::touchpad::Fingers {
        self.sampled[slot].filter(|pad| pad.kind == LastInput::PlayStationPad)
            .map_or([None; 2], |pad| pad.touchpads[0])
    }

    fn grips(&self, slot: usize) -> u8 {
        self.sampled[slot].map_or(0, |pad| pad.grips)
    }

    /// Leaves the speeds for the thread, which owns SDL.
    fn rumbler(&self) -> Rumbler {
        let shared = self.shared.clone();
        let mut xinput = self.xinput.rumbler();
        Box::new(move |slot, low, high| {
            if shared.xinput_active.load(Ordering::Acquire) {
                xinput(slot, low, high);
            } else {
                lock(&shared.rumble)[slot] = Some((low, high));
            }
        })
    }
}

/// Starts SDL on a thread of its own and, once its gamepads run and the pads
/// there are open, the source over them; why not, when it does not start.
pub(super) fn start() -> Result<Box<dyn Source>, String> {
    let shared = Arc::new(Shared {
        pads: Mutex::new([None; PADS]),
        xinput_active: AtomicBool::new(false),
        rumble: Mutex::new([None; PADS]),
    });
    // Unbuffered: a thread that starts after the wait gave up finds no one
    // to tell, and stops SDL.
    let (ready, started) = std::sync::mpsc::sync_channel(0);
    let theirs = shared.clone();
    std::thread::spawn(move || {
        larp_tracy::thread_name("gameinput: sdl");
        run(ready, &theirs);
    });
    match started.recv_timeout(START_WAIT) {
        Ok(Ok(what)) => {
            tracing::info!("host pads: from {what}");
            Ok(Box::new(Sdl {
                shared,
                packets: Packets::default(),
                sampled: [None; PADS],
                xinput: host::Host::xinput_only(),
            }))
        }
        Ok(Err(why)) => Err(why),
        Err(RecvTimeoutError::Timeout) => Err(format!(
            "SDL's gamepads did not start within {} s",
            START_WAIT.as_secs()
        )),
        Err(RecvTimeoutError::Disconnected) => Err("SDL's thread ended before SDL started".into()),
    }
}

/// SDL loaded, its hints set and its gamepads started.
fn sdl(native_playstation: bool) -> Result<(Api, String), String> {
    let (api, path) = Api::load()?;
    // SAFETY: SDL's functions, called on the one thread that calls SDL, with
    // terminated strings.
    unsafe {
        // SDL_Init refuses a process whose entry point is not SDL's without it.
        (api.set_main_ready)();
        for (name, value) in HINTS {
            (api.set_hint)(name.as_ptr(), value.as_ptr());
        }
        for name in STEAM_HINTS {
            (api.set_hint)(name.as_ptr(), c"1".as_ptr());
        }
        for name in PLAYSTATION_HINTS {
            (api.set_hint)(name.as_ptr(), c"1".as_ptr());
        }
        if native_playstation {
            // SDL's HIDAPI opens its devices during discovery. Reserve these
            // handles before initialization, even when SDL's hints came from env.
            for name in PLAYSTATION_HINTS {
                (api.set_hint_with_priority)(name.as_ptr(), c"0".as_ptr(), SDL_HINT_OVERRIDE);
            }
        }
        if !(api.init)(SDL_INIT_GAMEPAD) {
            let why = api.error();
            (api.quit)();
            return Err(format!("SDL's gamepads did not start: {why}"));
        }
        // Nothing reads SDL's events here: the state is read from the pads.
        (api.set_joystick_events_enabled)(false);
        (api.set_gamepad_events_enabled)(false);
    }
    // SAFETY: as above.
    let version = unsafe { (api.get_version)() };
    let what = format!(
        "SDL {}.{}.{} ({})",
        version / 1_000_000,
        version / 1000 % 1000,
        version % 1000,
        path.display()
    );
    Ok((api, what))
}

/// A pad SDL opened, in a slot.
struct Pad {
    id: u32,
    connection: u64,
    gamepad: Gamepad,
    name: String,
    kind: LastInput,
    touch_counts: [c_int; 2],
    raw: Raw,
    /// The speeds being held, and when they were last sent.
    rumble: Option<((u16, u16), Instant)>,
}

/// A pad's state as SDL gives it: our button bits, the axes.
#[derive(Clone, Copy, Default, PartialEq)]
struct Raw {
    buttons: u32,
    axes: [i16; AXES],
    grips: u8,
    touchpads: [super::touchpad::Fingers; 2],
}

impl Raw {
    fn read(api: &Api, gamepad: Gamepad, kind: LastInput, touch_counts: [c_int; 2]) -> Raw {
        // SAFETY: the owning thread has an open gamepad. SDL reports each touchpad's own finger count.
        unsafe {
            let mut buttons = BUTTONS.iter()
                .filter(|&&(button, _)| (api.get_gamepad_button)(gamepad, button))
                .fold(0, |all, (_, bit)| all | bit);
            if kind == LastInput::PlayStationPad && (api.get_gamepad_button)(gamepad, TOUCHPAD_CLICK) {
                buttons |= VIEW;
            }
            let mut grips = 0;
            if kind == LastInput::SteamPad {
                for (index, button) in STEAM_GRIPS.into_iter().enumerate() {
                    if (api.get_gamepad_button)(gamepad, button) {
                        grips |= 1 << index;
                    }
                }
            }
            let touchpads = std::array::from_fn(|pad| {
                std::array::from_fn(|finger| {
                    if finger as c_int >= touch_counts[pad] {
                        return None;
                    }
                    let (mut down, mut x, mut y) = (false, 0.0, 0.0);
                    let read = (api.touchpad_finger)(
                        gamepad, pad as c_int, finger as c_int, &mut down, &mut x, &mut y, std::ptr::null_mut()
                    );
                    (read && down && x.is_finite() && y.is_finite()).then_some(super::touchpad::Finger {
                        id: finger as u8,
                        at: [x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)],
                    })
                })
            });
            Raw {
                buttons,
                axes: std::array::from_fn(|axis| (api.get_gamepad_axis)(gamepad, axis as c_int)),
                grips,
                touchpads,
            }
        }
    }

    /// Raw values, no dead zone, as XInput's (`host::convert`): sticks -1
    /// to 1 with up positive (SDL's y is positive down), triggers 0 to 1.
    fn state(&self) -> PadState {
        let [
            left_x,
            left_y,
            right_x,
            right_y,
            left_trigger,
            right_trigger,
        ] = self.axes.map(f32::from);
        let stick = |v: f32| (v / 32767.0).clamp(-1.0, 1.0);
        let trigger = |v: f32| (v / 32767.0).clamp(0.0, 1.0);
        PadState {
            buttons: self.buttons,
            left_trigger: trigger(left_trigger),
            right_trigger: trigger(right_trigger),
            left_x: stick(left_x),
            left_y: stick(-left_y),
            right_x: stick(right_x),
            right_y: stick(-right_y),
        }
    }

    /// What is down, in [`Packets`]' layout: XInput's button bits, the
    /// triggers past half way above them.
    fn down(&self) -> u32 {
        u32::from(host::xinput_buttons(self.buttons))
            | u32::from(self.axes[4] >= TRIGGER_DOWN) << 16
            | u32::from(self.axes[5] >= TRIGGER_DOWN) << 17
    }
}

/// SDL may still list the pad through a different driver after HIDAPI is disabled.
fn sdl_owns_pad(native_playstation: bool, vendor: u16, product: u16) -> bool {
    !native_playstation || playstation::Sony::of(vendor, product).is_none()
}

/// Keeps native connections in their slots until they go. SDL and HID IDs
/// belong to separate backends, so only slot occupancy is shared.
pub(super) fn assign_native_slots(
    previous: [Option<u64>; PADS],
    sdl_slots: [bool; PADS],
    connected: &[(u64, PadState)],
) -> [Option<u64>; PADS] {
    let mut slots = std::array::from_fn(|slot| {
        previous[slot].filter(|id| !sdl_slots[slot] && connected.iter().any(|pad| pad.0 == *id))
    });
    for &(id, _) in connected {
        if slots.contains(&Some(id)) {
            continue;
        }
        let Some(slot) = (0..PADS).find(|&slot| !sdl_slots[slot] && slots[slot].is_none()) else {
            break;
        };
        slots[slot] = Some(id);
    }
    slots
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Retry {
    failures: u32,
    at: Instant,
}

#[derive(Default)]
struct Refused(Vec<(u32, Option<Retry>)>);

impl Refused {
    fn forget_unlisted(&mut self, listed: &[u32]) {
        self.0.retain(|(id, _)| listed.contains(id));
    }

    fn waiting(&self, id: u32, now: Instant) -> bool {
        self.0
            .iter()
            .any(|(refused, retry)| *refused == id && retry.is_none_or(|retry| now < retry.at))
    }

    fn leave_to_native(&mut self, id: u32) {
        self.opened(id);
        self.0.push((id, None));
    }

    fn failed(&mut self, id: u32, now: Instant) -> u32 {
        let failures = match self.0.iter().find(|(refused, _)| *refused == id) {
            Some((_, Some(retry))) => retry.failures.saturating_add(1),
            _ => 1,
        };
        self.opened(id);
        self.0.push((id, Some(Retry { failures, at: now + reopen_wait(failures) })));
        failures
    }

    fn opened(&mut self, id: u32) {
        self.0.retain(|(refused, _)| *refused != id);
    }
}

fn reopen_wait(failures: u32) -> Duration {
    REOPEN_FIRST
        .saturating_mul(1 << failures.saturating_sub(1).min(16))
        .min(REOPEN_MAX)
}

/// What the thread keeps across ticks.
struct Thread<'a> {
    api: Api,
    shared: &'a Shared,
    pads: [Option<Pad>; PADS],
    native_slots: [Option<u64>; PADS],
    next_native_poll: Option<Instant>,
    /// Per slot, the changes of its state seen, a pad coming counting as
    /// one: it only rises, whichever pad is in the slot.
    changes: [u32; PADS],
    next_connection: u64,
    refused: Refused,
    /// SDL refused a rumble (said once).
    rumble_refused: bool,
}

/// The thread that owns SDL: starts it, tells `ready` how it went, then
/// ticks for as long as the process runs.
fn run(ready: SyncSender<Result<String, String>>, shared: &Shared) {
    let native_playstation = playstation::mode() != playstation::Mode::Off;
    let (api, what) = match sdl(native_playstation) {
        Ok(started) => started,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    let mut thread = Thread {
        api,
        shared,
        pads: [const { None }; PADS],
        native_slots: [None; PADS],
        next_native_poll: native_playstation.then(Instant::now),
        changes: [0; PADS],
        next_connection: 0,
        refused: Refused::default(),
        rumble_refused: false,
    };
    // The first poll sees the pads there are.
    thread.tick();
    if ready.send(Ok(what)).is_err() {
        thread.stop();
        return;
    }
    loop {
        std::thread::sleep(TICK);
        thread.tick();
    }
}

impl Thread<'_> {
    fn tick(&mut self) {
        pump();
        // SAFETY: SDL's call, on its thread.
        unsafe { (self.api.update_gamepads)() };
        self.plug();
        self.poll_native();
        self.read();
        self.rumble();
    }

    /// Closes the pads that went, opens those that came.
    fn plug(&mut self) {
        let listed = self.api.gamepads();
        for slot in 0..PADS {
            let Some(pad) = &self.pads[slot] else {
                continue;
            };
            // SAFETY: an open gamepad.
            if listed.as_ref().is_none_or(|ids| ids.contains(&pad.id))
                && unsafe { (self.api.gamepad_connected)(pad.gamepad) }
            {
                continue;
            }
            tracing::info!(slot, "host pads: disconnected: {}", pad.name);
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
            self.pads[slot] = None;
            lock(&self.shared.pads)[slot] = None;
            lock(&self.shared.rumble)[slot] = None;
        }
        let Some(listed) = listed else { return };
        self.refused.forget_unlisted(&listed);
        let now = Instant::now();
        for id in listed {
            if self.refused.waiting(id, now) || self.pads.iter().flatten().any(|p| p.id == id) {
                continue;
            }
            // SAFETY: an id SDL listed, on the thread that owns SDL.
            let vendor = unsafe { (self.api.vendor)(id) };
            let product = unsafe { (self.api.product)(id) };
            if !sdl_owns_pad(self.next_native_poll.is_some(), vendor, product) {
                self.refused.leave_to_native(id);
                continue;
            }
            let Some(slot) = (0..PADS).find(|&slot| self.pads[slot].is_none() && self.native_slots[slot].is_none()) else {
                return;
            };
            // SAFETY: an id SDL listed.
            let gamepad = unsafe { (self.api.open_gamepad)(id) };
            if gamepad.is_null() {
                let failures = self.refused.failed(id, now);
                if failures == 1 {
                    tracing::warn!(
                        id,
                        "host pads: SDL did not open a pad, trying again: {}",
                        self.api.error()
                    );
                } else {
                    tracing::debug!(id, failures, "host pads: SDL still does not open a pad: {}", self.api.error());
                }
                continue;
            }
            self.refused.opened(id);
            // SAFETY: an open gamepad; its name or null.
            let name = unsafe { text((self.api.get_gamepad_name)(gamepad)) };
            tracing::info!(slot, "host pads: connected: {name}");
            // SAFETY: SDL owns the open gamepad on this thread.
            let (kind, touch_counts) = unsafe {
                let kind = input_kind(vendor, product, (self.api.gamepad_type)(gamepad));
                let len = (self.api.num_touchpads)(gamepad);
                let touch_counts = std::array::from_fn(|pad| {
                    if (pad as c_int) < len { (self.api.num_fingers)(gamepad, pad as c_int) } else { 0 }
                });
                (kind, touch_counts)
            };
            let raw = Raw::read(&self.api, gamepad, kind, touch_counts);
            self.next_connection += 1;
            self.pads[slot] = Some(Pad {
                id,
                connection: self.next_connection,
                gamepad,
                name,
                kind,
                touch_counts,
                raw,
                rumble: None,
            });
            self.changes[slot] = self.changes[slot].wrapping_add(1);
            lock(&self.shared.pads)[slot] = Some(Snapshot {
                state: raw.state(),
                connection: PadConnection::Sdl(self.next_connection),
                down: raw.down(),
                changes: self.changes[slot],
                kind,
                grips: raw.grips,
                touchpads: raw.touchpads,
            });
        }
    }

    /// Starts the native HID reader and publishes its latest states at the
    /// GameInput poll rate. The same slot map routes ordinary rumble back.
    fn poll_native(&mut self) {
        let now = Instant::now();
        if !self.next_native_poll.is_some_and(|next| now >= next) {
            return;
        }
        self.next_native_poll = Some(now + super::POLL);
        let connected = playstation::pads();
        let sdl_slots = std::array::from_fn(|slot| self.pads[slot].is_some());
        let assigned = assign_native_slots(self.native_slots, sdl_slots, &connected);
        let mut snapshot = lock(&self.shared.pads);
        for (slot, id) in assigned.into_iter().enumerate() {
            let previous = self.native_slots[slot];
            if previous != id {
                lock(&self.shared.rumble)[slot] = None;
                snapshot[slot] = None;
            }
            let Some(id) = id else { continue };
            let Some((_, state)) = connected.iter().find(|(pad, _)| *pad == id) else {
                continue;
            };
            if snapshot[slot].is_some_and(|old| old.state == *state) {
                continue;
            }
            self.changes[slot] = self.changes[slot].wrapping_add(1);
            snapshot[slot] = Some(Snapshot {
                state: *state,
                connection: PadConnection::Hid(id),
                down: u32::from(host::xinput_buttons(state.buttons))
                    | u32::from(state.left_trigger >= 0.5) << 16
                    | u32::from(state.right_trigger >= 0.5) << 17,
                changes: self.changes[slot],
                kind: LastInput::PlayStationPad,
                grips: 0,
                touchpads: [[None; 2]; 2],
            });
        }
        self.native_slots = assigned;
    }

    /// The open pads' states into the snapshot.
    fn read(&mut self) {
        let mut changed = [None; PADS];
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            let raw = Raw::read(&self.api, pad.gamepad, pad.kind, pad.touch_counts);
            if raw != pad.raw {
                pad.raw = raw;
                self.changes[slot] = self.changes[slot].wrapping_add(1);
                changed[slot] = Some(Snapshot {
                    state: raw.state(),
                    connection: PadConnection::Sdl(pad.connection),
                    down: raw.down(),
                    changes: self.changes[slot],
                    kind: pad.kind,
                    grips: raw.grips,
                    touchpads: raw.touchpads,
                });
            }
        }
        if changed.iter().any(Option::is_some) {
            let mut snapshot = lock(&self.shared.pads);
            for (slot, pad) in changed.into_iter().enumerate() {
                if pad.is_some() {
                    snapshot[slot] = pad;
                }
            }
        }
    }

    /// Sends the speeds the title asked for, and again those held (a request
    /// for an empty slot is dropped, as XInput's fails); 0, 0 stops.
    fn rumble(&mut self) {
        let asked = std::mem::take(&mut *lock(&self.shared.rumble));
        for (id, speeds) in self.native_slots.into_iter().zip(asked) {
            if let (Some(id), Some((low, high))) = (id, speeds) {
                playstation::rumble(id, low, high);
            }
        }
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            let held = pad
                .rumble
                .filter(|(_, sent)| sent.elapsed() >= RUMBLE_RESEND)
                .map(|(speeds, _)| speeds);
            let Some(speeds @ (low, high)) = asked[slot].or(held) else {
                continue;
            };
            let stop = speeds == (0, 0);
            // SAFETY: an open gamepad.
            let sent = unsafe {
                (self.api.rumble_gamepad)(
                    pad.gamepad,
                    low,
                    high,
                    if stop { 0 } else { RUMBLE_HOLD_MS },
                )
            };
            if !sent && !self.rumble_refused {
                self.rumble_refused = true;
                tracing::warn!(
                    slot,
                    "host pads: SDL refused a rumble, the pad stays still: {}",
                    self.api.error()
                );
            }
            pad.rumble = (!stop).then(|| (speeds, Instant::now()));
        }
    }

    /// Closes the pads and stops SDL.
    fn stop(&mut self) {
        for pad in self.pads.iter_mut().filter_map(Option::take) {
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
        }
        // SAFETY: SDL's call, on the thread that started it.
        unsafe { (self.api.quit)() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_valve_and_sdl_steam_devices_choose_steam_prompts() {
        for product in [0x1102, 0x1142, 0x1106, 0x1205, 0x1303] {
            assert_eq!(input_kind(0x28de, product, 0), LastInput::SteamPad);
        }
        assert_eq!(input_kind(0x0f0d, 0, 12), LastInput::SteamPad);
        assert_eq!(input_kind(0x0f0d, 0, 11), LastInput::Pad);
        assert_eq!(input_kind(0x054c, 0x0ce6, 0), LastInput::PlayStationPad);
        assert_eq!(input_kind(0x045e, 0, 3), LastInput::Pad);
    }

    #[test]
    fn sdl_leaves_supported_sony_pads_to_native_hid() {
        for product in [0x05c4, 0x09cc, 0x0ba0, 0x0ce6, 0x0df2] {
            assert!(!sdl_owns_pad(true, 0x054c, product));
            assert!(sdl_owns_pad(false, 0x054c, product));
        }
        assert!(sdl_owns_pad(true, 0x045e, 0x0ce6));
        assert!(sdl_owns_pad(true, 0x054c, 0xffff));
    }

    #[test]
    fn a_pad_sdl_failed_to_open_is_tried_again_after_a_growing_wait() {
        let start = Instant::now();
        let mut refused = Refused::default();
        assert!(!refused.waiting(7, start));
        assert_eq!(refused.failed(7, start), 1);
        assert!(refused.waiting(7, start));
        assert!(refused.waiting(7, start + REOPEN_FIRST - Duration::from_millis(1)));
        assert!(!refused.waiting(7, start + REOPEN_FIRST));
        let later = start + REOPEN_FIRST;
        assert_eq!(refused.failed(7, later), 2);
        assert!(refused.waiting(7, later + REOPEN_FIRST));
        assert!(!refused.waiting(7, later + REOPEN_FIRST * 2));
        refused.opened(7);
        assert!(!refused.waiting(7, later));
        assert_eq!(refused.failed(7, later), 1);
    }

    #[test]
    fn a_replugged_pad_is_forgotten_and_a_sony_pad_stays_with_native_hid() {
        let now = Instant::now();
        let mut refused = Refused::default();
        refused.failed(3, now);
        refused.leave_to_native(4);
        refused.forget_unlisted(&[4, 5]);
        assert!(!refused.waiting(3, now));
        assert!(refused.waiting(4, now + Duration::from_secs(3600)));
        refused.forget_unlisted(&[5]);
        assert!(!refused.waiting(4, now));
    }

    #[test]
    fn the_reopen_wait_doubles_up_to_its_cap() {
        let waits: Vec<_> = (1..=7).map(reopen_wait).collect();
        assert_eq!(
            waits,
            [500, 1000, 2000, 4000, 8000, 8000, 8000].map(Duration::from_millis)
        );
        assert_eq!(reopen_wait(u32::MAX), REOPEN_MAX);
    }

    #[test]
    fn native_pads_share_slots_with_sdl_and_keep_their_slot() {
        let sony = |id| (id, PadState::default());
        let initial = assign_native_slots([None; PADS], [true, false, false, false], &[sony(1), sony(2)]);
        assert_eq!(initial, [None, Some(1), Some(2), None]);
        let reconnected = assign_native_slots(initial, [true, false, false, false], &[sony(2), sony(3)]);
        assert_eq!(reconnected, [None, Some(3), Some(2), None]);
        assert_eq!(
            assign_native_slots(reconnected, [false; PADS], &[sony(2), sony(3)]),
            reconnected
        );
    }
}

/// The messages of this thread's windows: any window SDL made on it gets
/// them here, as an app's event loop would give them.
fn pump() {
    // SAFETY: room for a message; a message taken is handed on as is.
    unsafe {
        let mut message: MSG = std::mem::zeroed();
        while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}
