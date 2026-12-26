//! Full Mouse & Keyboard support for `larp` (`LARP_CONTROLS=auto|mnk|pad`).
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`LARP_WHEEL_SENS`, `LARP_WHEEL_SCROLL_INVERT`)
//! - Natural PC action-game keybinds + customizable `controls.ini` beside `larp`
//! - Auto cursor capture on window click (when in `mnk` mode or no controller used),
//!   auto release on focus loss, `F10` menu open, or `Alt+Tab`
//! - In gamepad-only mode, hide the OS cursor only over the client area while
//!   the game window is foreground; keep title-bar and resize cursors visible
//! - While captured, the OS cursor is centre-locked (`ClipCursor` 1×1) so relative
//!   Raw Input look does not stall at the window edges (#1063)
//! - On the world map the mouse is let go and drives the map (`crate::mapmouse`:
//!   click = waypoint, drag = pan, wheel = zoom); it is taken back when the map closes.
//!   With `LARP_MAP_MOUSE=wheel` it stays captured there (no cursor): the wheel
//!   zooms and the buttons press what they press in play

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK,
    UP, VIEW, X, Y, KeyState,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ControlsMode {
    Auto,
    Mnk,
    Pad,
}

pub fn controls_mode() -> ControlsMode {
    static MODE: OnceLock<ControlsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_CONTROLS")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match v.as_str() {
            "mnk" | "kbm" | "kb" | "mouse" | "keyboard" => ControlsMode::Mnk,
            "pad" | "controller" | "gamepad" => ControlsMode::Pad,
            _ => ControlsMode::Auto,
        }
    })
}

pub fn mnk_enabled() -> bool {
    !native_kbm_claimed() && mnk_preferred()
}

fn mnk_preferred() -> bool {
    if super::script::physical_input_locked() {
        return false;
    }
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

/// True when the user explicitly disabled Mouse & Keyboard via F10 or
/// `controls.ini` (`enabled = 0`), as distinct from `LARP_CONTROLS=pad` (#86).
pub(super) fn live_disabled_by_user() -> bool {
    if controls_mode() == ControlsMode::Pad {
        return false;
    }
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    !MNK_LIVE_ENABLED.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum NativeKbmMod {
    TrueKeys = 1,
    JfPcNativeControls = 2,
    AskedFor = 3,
}

impl NativeKbmMod {
    fn name(self) -> &'static str {
        match self {
            Self::TrueKeys => "TrueKeys",
            Self::JfPcNativeControls => "JF PC Native Controls",
            Self::AskedFor => "native keyboard and mouse mod",
        }
    }
}

const NATIVE_KBM_LIBRARIES: &[(&str, NativeKbmMod)] = &[
    ("truekeys.dll", NativeKbmMod::TrueKeys),
    ("truekeys.asi", NativeKbmMod::TrueKeys),
    ("native-truekeys.dll", NativeKbmMod::TrueKeys),
    ("native_truekeys.dll", NativeKbmMod::TrueKeys),
    ("tkc-controls.dll", NativeKbmMod::TrueKeys),
    ("native_input.dll", NativeKbmMod::JfPcNativeControls),
];

const TRUEKEYS_DISPLACED_LOADER: &str = "amd_fidelityfx_loader_xbox_original.dll";
const TRUEKEYS_COMPANIONS: &[&str] = &["truekeys.ini", "input_icons_truekeys.gfx"];

static NATIVE_KBM_CLAIM: AtomicU8 = AtomicU8::new(0);

pub(crate) fn native_kbm_claimed() -> bool {
    NATIVE_KBM_CLAIM.load(Ordering::Relaxed) != 0
}

fn claim_native_kbm(claim: &AtomicU8, kbm: NativeKbmMod, marker: &str) -> bool {
    let first = claim.compare_exchange(0, kbm as u8, Ordering::Relaxed, Ordering::Relaxed).is_ok();
    if first {
        tracing::info!(
            native_mod = kbm.name(),
            marker,
            "input: native keyboard and mouse mod detected; built-in virtual-pad and mouse injection suppressed, title keyboard and physical pads untouched (LARP_NATIVE_KBM_PASSTHROUGH=0 restores the built-in keyboard and mouse)"
        );
    }
    first
}

#[derive(Clone, Copy, Debug, Default)]
struct NativeKbmPolicy {
    passthrough: Option<bool>,
    truekeys: Option<bool>,
}

impl NativeKbmPolicy {
    fn from_env() -> Self {
        let read = |name: &str| parse_truekeys_env(std::env::var(name).ok().as_deref());
        Self { passthrough: read("LARP_NATIVE_KBM_PASSTHROUGH"), truekeys: read("LARP_TRUEKEYS") }
    }

    fn asked_for(self) -> Option<(NativeKbmMod, &'static str)> {
        match (self.passthrough, self.truekeys) {
            (Some(true), _) => Some((NativeKbmMod::AskedFor, "LARP_NATIVE_KBM_PASSTHROUGH")),
            (None, Some(true)) => Some((NativeKbmMod::TrueKeys, "LARP_TRUEKEYS")),
            _ => None,
        }
    }

    fn detects(self, kbm: NativeKbmMod) -> bool {
        self.passthrough != Some(false)
            && !(kbm == NativeKbmMod::TrueKeys && self.truekeys == Some(false))
    }
}

fn jf_phone_only(options: &str) -> bool {
    options
        .lines()
        .filter_map(|line| line.split(['#', ';']).next()?.split_once('='))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("PhoneOnly"))
        .is_some_and(|(_, value)| parse_truekeys_env(Some(value)) == Some(true))
}

fn native_kbm_library(path: &Path) -> Option<(NativeKbmMod, &'static str)> {
    let file = path.file_name()?;
    let &(name, kbm) = NATIVE_KBM_LIBRARIES.iter().find(|(name, _)| file.eq_ignore_ascii_case(name))?;
    if kbm == NativeKbmMod::JfPcNativeControls {
        let options = path.with_file_name("native-input").join("native-input.ini");
        if std::fs::read_to_string(options).is_ok_and(|text| jf_phone_only(&text)) {
            return None;
        }
    }
    Some((kbm, name))
}

fn truekeys_replaces_title_loader(title_dir: &Path) -> bool {
    title_dir.join(TRUEKEYS_DISPLACED_LOADER).is_file()
        && TRUEKEYS_COMPANIONS.iter().any(|name| title_dir.join(name).is_file())
}

fn find_native_kbm<'a>(
    policy: NativeKbmPolicy,
    title_dir: &Path,
    libraries: impl IntoIterator<Item = &'a Path>,
) -> Option<(NativeKbmMod, &'static str)> {
    policy
        .asked_for()
        .or_else(|| {
            libraries
                .into_iter()
                .filter_map(native_kbm_library)
                .find(|&(kbm, _)| policy.detects(kbm))
        })
        .or_else(|| {
            (policy.detects(NativeKbmMod::TrueKeys) && truekeys_replaces_title_loader(title_dir))
                .then_some((NativeKbmMod::TrueKeys, TRUEKEYS_DISPLACED_LOADER))
        })
}

pub fn detect_native_kbm_mod<'a>(title_dir: &Path, libraries: impl IntoIterator<Item = &'a Path>) {
    if let Some((kbm, marker)) = find_native_kbm(NativeKbmPolicy::from_env(), title_dir, libraries) {
        claim_native_kbm(&NATIVE_KBM_CLAIM, kbm, marker);
    }
}

#[cfg(windows)]
fn loaded_library_path(name: &str) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};

    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if module.is_null() {
        return None;
    }
    let mut path = vec![0u16; 32768];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    (len != 0 && len < path.len()).then(|| std::ffi::OsString::from_wide(&path[..len]).into())
}

#[cfg(not(windows))]
fn loaded_library_path(_name: &str) -> Option<PathBuf> {
    None
}

fn loaded_native_kbm(policy: NativeKbmPolicy) -> Option<(NativeKbmMod, &'static str)> {
    NATIVE_KBM_LIBRARIES
        .iter()
        .filter(|&&(_, kbm)| policy.detects(kbm))
        .filter_map(|&(name, _)| loaded_library_path(name))
        .find_map(|path| native_kbm_library(&path))
}

pub(super) fn native_kbm_active() -> bool {
    static LATE: std::sync::LazyLock<TrueKeysProbe> = std::sync::LazyLock::new(TrueKeysProbe::default);
    native_kbm_claimed()
        || LATE.active(super::now(), crate::runtime::main_image, |_| Some(false), || {
            loaded_native_kbm(NativeKbmPolicy::from_env())
                .is_some_and(|(kbm, marker)| claim_native_kbm(&NATIVE_KBM_CLAIM, kbm, marker))
        })
}

/// Marker files dropped by TrueKeys (`FiveNine/truekeys` / `native-truekeys`)
/// into mod folders or the game folder. Never matches `bindings.ini` comments.
const TRUEKEYS_MOD_MARKERS: &[&str] = &[
    "truekeys.ini",
    "truekeys.dll",
    "truekeys.asi",
    "native-truekeys.dll",
    "native_truekeys.dll",
];

/// Additional markers placed exclusively in the title/game directory by TrueKeys
/// (proxy `amd_fidelityfx_loader_xbox.dll` renames the original DLL to `*_original.dll`).
const TRUEKEYS_GAME_MARKERS: &[&str] = &[
    "input_icons_truekeys.gfx",
    "amd_fidelityfx_loader_xbox_original.dll",
];

/// Parses `LARP_TRUEKEYS` (`1`/`on`/`true` forces TrueKeys keyboard passthrough;
/// `0`/`off`/`false` opts out of auto-detection; unset/`auto` auto-detects).
fn parse_truekeys_env(raw: Option<&str>) -> Option<bool> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// Checks whether `dir` contains any TrueKeys marker file (case-insensitively).
fn dir_has_truekeys_markers(dir: &Path, include_game_markers: bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let matched = TRUEKEYS_MOD_MARKERS
            .iter()
            .any(|m| name.eq_ignore_ascii_case(m))
            || (include_game_markers
                && TRUEKEYS_GAME_MARKERS
                    .iter()
                    .any(|m| name.eq_ignore_ascii_case(m)));
        if matched && entry.path().is_file() {
            return true;
        }
    }
    false
}

fn truekeys_module_loaded() -> bool {
    let named_title_dll = [
        "amd_fidelityfx_loader_xbox_original.dll",
        "truekeys.dll",
        "truekeys.asi",
        "native-truekeys.dll",
        "native_truekeys.dll",
    ]
    .iter()
    .any(|name| crate::runtime::image_named(name).is_some());
    if named_title_dll {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        for name in [
            "truekeys.dll",
            "truekeys.asi",
            "native-truekeys.dll",
            "native_truekeys.dll",
        ] {
            let wide: Vec<u16> = std::ffi::OsStr::new(name)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: NUL-terminated UTF-16 module name.
            if !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null() {
                return true;
            }
        }
    }
    false
}

fn detect_truekeys_in(game_dirs: &[PathBuf], mod_dirs: &[PathBuf]) -> bool {
    if game_dirs
        .iter()
        .any(|d| dir_has_truekeys_markers(d, true) || dir_has_truekeys_markers(&d.join("mods"), false))
    {
        return true;
    }
    mod_dirs.iter().any(|d| dir_has_truekeys_markers(d, false))
}

fn detect_truekeys_markers(base: usize) -> Option<bool> {
    let image = crate::runtime::image_path(base)?;
    let mut game_dirs = Vec::new();
    if let Some(title_dir) = image.parent() {
        game_dirs.push(title_dir.to_path_buf());
    }
    if let Some(dir) = std::env::var_os("LARP_GAME_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir);
        if !game_dirs.contains(&p) {
            game_dirs.push(p);
        }
    }
    let mut mod_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            mod_dirs.push(bin.to_path_buf());
            mod_dirs.push(bin.join("mods"));
            if let Some(root) = bin.parent() {
                mod_dirs.push(root.to_path_buf());
                mod_dirs.push(root.join("mods"));
            }
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        mod_dirs.push(PathBuf::from(local).join("larp").join("mods"));
    }
    Some(detect_truekeys_in(&game_dirs, &mod_dirs))
}

#[derive(Default)]
struct TrueKeysRetry {
    next_check: u64,
    deadline: Option<u64>,
    pending_scan: Option<usize>,
}

#[derive(Default)]
struct TrueKeysProbe {
    result: OnceLock<bool>,
    retry: Mutex<TrueKeysRetry>,
}

impl TrueKeysProbe {
    const RETRY_US: u64 = 1_000_000;
    const WINDOW_US: u64 = 30_000_000;

    fn active(
        &self,
        now: u64,
        main_image: impl FnOnce() -> Option<usize>,
        scan_markers: impl FnOnce(usize) -> Option<bool>,
        module_loaded: impl FnOnce() -> bool,
    ) -> bool {
        if let Some(&active) = self.result.get() {
            return active;
        }
        let mut retry = self.retry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&active) = self.result.get() {
            return active;
        }
        if retry.deadline.is_some_and(|deadline| now >= deadline) {
            let _ = self.result.set(false);
            return false;
        }
        if now < retry.next_check {
            return false;
        }
        retry.next_check = now + Self::RETRY_US;

        if retry.deadline.is_none() {
            let Some(base) = main_image() else { return false };
            retry.deadline = Some(now + Self::WINDOW_US);
            retry.pending_scan = Some(base);
        }
        let mut markers_found = false;
        if let Some(base) = retry.pending_scan
            && let Some(found) = scan_markers(base)
        {
            retry.pending_scan = None;
            markers_found = found;
        }
        if markers_found || module_loaded() {
            let _ = self.result.set(true);
            return true;
        }
        false
    }
}

/// TrueKeys owns native keyboard readings when detected or explicitly enabled.
pub(super) fn truekeys_active() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    static PROBE: std::sync::LazyLock<TrueKeysProbe> = std::sync::LazyLock::new(TrueKeysProbe::default);
    if let Some(forced) = *FORCED.get_or_init(|| {
        let forced = parse_truekeys_env(std::env::var("LARP_TRUEKEYS").ok().as_deref());
        if forced == Some(true) {
            tracing::info!(
                "input: TrueKeys compatibility forced on via LARP_TRUEKEYS — keeping title keyboard keys unstripped (#117)"
            );
        }
        forced
    }) {
        return forced;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let active = PROBE.active(
        super::now(),
        crate::runtime::main_image,
        detect_truekeys_markers,
        truekeys_module_loaded,
    );
    if active {
        SAID.call_once(|| {
            tracing::info!("input: TrueKeys mod detected; title keyboard passthrough enabled (#117)");
        });
    }
    active
}

static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
#[cfg(windows)]
static OVERLAY_WHEEL: AtomicI32 = AtomicI32::new(0);
static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
static REGISTERED: AtomicBool = AtomicBool::new(false);
/// True once the dedicated high-priority Raw Input thread (`larp-rawinput`) owns `WM_INPUT`.
static RAWINPUT_THREAD_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Thread ID of the title's Win32 window procedure (for `LARP_MOUSE_DIAG=1`).
static WNDPROC_TID: AtomicU32 = AtomicU32::new(0);
static STORE_INIT: AtomicBool = AtomicBool::new(false);
static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
static SENS_BITS: AtomicU32 = AtomicU32::new(0);
static INVERT_Y: AtomicBool = AtomicBool::new(false);
static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// `lmb_melee` / `LARP_LMB_MELEE` (off by default): on foot and unarmed, the
/// left mouse button also presses X (melee). Needs the weapon read
/// (`crate::vehicle::is_unarmed`, build 1.0.2.1).
static LMB_MELEE: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `LARP_ADS_SENS` (1.0 by default: no change): the look
/// sensitivity multiplier while aiming a weapon on foot (stick and direct camera).
static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot now (set by `mnk_pad`).
static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
/// `walk_scale` / `LARP_WALK_SCALE`: the left stick's length while the walk key is held.
static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
const DEFAULT_WALK_SCALE: f32 = 0.4;
static PARTIAL_TRIGGER_BITS: AtomicU32 = AtomicU32::new(DEFAULT_PARTIAL_TRIGGER.to_bits());
static PARTIAL_KEYS_HELD: AtomicU32 = AtomicU32::new(0);
const DEFAULT_PARTIAL_TRIGGER: f32 = 0.5;
static SHIFT_SPRINT_TOGGLE_ENABLED: AtomicBool = AtomicBool::new(false);
static SHIFT_SPRINT_PREV_HELD: AtomicBool = AtomicBool::new(false);
static SHIFT_SPRINT_ACTIVE: AtomicBool = AtomicBool::new(false);

fn step_shift_sprint_toggle(
    enabled: bool,
    shift_held: bool,
    moving: bool,
    prev_held: &AtomicBool,
    active: &AtomicBool,
) -> bool {
    if !enabled {
        prev_held.store(false, Ordering::Relaxed);
        active.store(false, Ordering::Relaxed);
        return false;
    }
    let was_held = prev_held.swap(shift_held, Ordering::Relaxed);
    if shift_held && !was_held {
        let next = !active.load(Ordering::Relaxed);
        active.store(next, Ordering::Relaxed);
    }
    if !moving {
        active.store(false, Ordering::Relaxed);
    }
    active.load(Ordering::Relaxed)
}
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `LARP_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly.
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `LARP_KEYBOARD_DRIVING` (off by default; `crate::vehicle`).
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the world map opened; taken back when it closes.
static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static USER_RELEASED: AtomicBool = AtomicBool::new(false);
/// Refresh cursor ownership on the window thread after an off-thread release.
#[cfg(windows)]
static NEED_CURSOR_SYNC: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static CURSOR_REFRESH_MESSAGE: OnceLock<u32> = OnceLock::new();
#[cfg(windows)]
static CURSOR_HWND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// True while the player holds `right_stick_mouse` (default Alt) under
/// `LARP_MOUSE_CAMERA=direct` to steer the 360-degree Right Stick with the mouse.
static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` packets
/// avoid calling `mapmouse::is_map_active()` during live captured gameplay (with
/// a 50 ms staleness guard for hybrid `HOST_PAD_USED` sessions).
static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
const MAP_HINT_MAX_AGE_US: u64 = 50_000;

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

pub(crate) const MIN_SENS: f32 = 0.05;
pub(crate) const MAX_SENS: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) aliases: &'static [&'static str],
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

/// Ordered list of controls editable live in `F10 -> Controls`.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "move_up",
        aliases: &["moveup"],
        label: "Move forward / Gas",
        about: "Move forward on foot, or accelerate in a vehicle.",
        default_text: "W",
    },
    ControlMeta {
        key: "move_down",
        aliases: &["movedown"],
        label: "Move backward / Brake",
        about: "Move backward on foot, or brake/reverse in a vehicle.",
        default_text: "S",
    },
    ControlMeta {
        key: "move_left",
        aliases: &["moveleft"],
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "move_right",
        aliases: &["moveright"],
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "sprint",
        aliases: &["a"],
        label: "Sprint / Handbrake (A)",
        about: "Xbox A: sprint on foot, handbrake in vehicles, confirm in menus.",
        default_text: "Shift",
    },
    ControlMeta {
        key: "jump",
        aliases: &["x"],
        label: "Jump / Melee (X)",
        about: "Xbox X: jump/climb/melee on foot, switch weapon in vehicles.",
        default_text: "Space",
    },
    ControlMeta {
        key: "reload",
        aliases: &["b"],
        label: "Reload / Cancel (B)",
        about: "Xbox B: reload weapon, melee/cancel, back in menus.",
        default_text: "R",
    },
    ControlMeta {
        key: "enter_vehicle",
        aliases: &["y"],
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "interact",
        aliases: &[],
        label: "Interact (D-pad Right)",
        about: "Context interact action (also drives D-pad Right).",
        default_text: "E",
    },
    ControlMeta {
        key: "weapon_wheel",
        aliases: &["lb"],
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "cover",
        aliases: &["rb"],
        label: "Cover / Car fire (RB)",
        about: "Right bumper: take cover on foot, fire weapon from vehicle.",
        default_text: "Q",
    },
    ControlMeta {
        key: "crouch",
        aliases: &["ls", "walkrunsprint", "walk_run_sprint"],
        label: "Crouch / Horn (LS)",
        about: "Left stick click: crouch/stealth on foot, horn in vehicles.",
        default_text: "Ctrl",
    },
    ControlMeta {
        key: "look_behind",
        aliases: &["rs"],
        label: "Look behind (RS)",
        about: "Right stick click: look behind you (MMB also triggers RS).",
        default_text: "C",
    },
    ControlMeta {
        key: "focus",
        aliases: &[],
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (CapsLock, Mouse4, Mouse5, or any key).",
        default_text: "CapsLock",
    },
    ControlMeta {
        key: "menu",
        aliases: &["start"],
        label: "Pause / Menu (Start)",
        about: "Open the pause menu.",
        default_text: "Esc",
    },
    ControlMeta {
        key: "view",
        aliases: &["back", "select"],
        label: "Camera / View (Back)",
        about: "Cycle camera distance or view mode.",
        default_text: "V",
    },
    ControlMeta {
        key: "dpad_up",
        aliases: &["dpadup"],
        label: "D-pad Up (Phone)",
        about: "D-pad Up: phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "dpad_down",
        aliases: &["dpaddown"],
        label: "D-pad Down",
        about: "D-pad Down: character switch / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "dpad_left",
        aliases: &["dpadleft"],
        label: "D-pad Left",
        about: "D-pad Left: context action / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "dpad_right",
        aliases: &["dpadright"],
        label: "D-pad Right",
        about: "D-pad Right: interact / menu right.",
        default_text: "Right",
    },
    ControlMeta {
        key: "shoot_key",
        aliases: &["rt"],
        label: "Shoot fallback (RT)",
        about: "Keyboard fallback for Right Trigger (LMB always fires/accelerates).",
        default_text: "X",
    },
    ControlMeta {
        key: "aim_key",
        aliases: &["lt"],
        label: "Aim fallback (LT)",
        about: "Keyboard fallback for Left Trigger (RMB always aims/brakes).",
        default_text: "Z",
    },
    ControlMeta {
        key: "partial_trigger",
        aliases: &["half_trigger", "halftrigger"],
        label: "Half / partial trigger",
        about: "Hold with aim or shoot for ~50% analog trigger pressure (gym/drill minigames). Use mouse wheel or D-pad Up/Down while held to adjust.",
        default_text: "N",
    },
    ControlMeta {
        key: "vehicle_throttle",
        aliases: &["input_veh_accelerate", "input_veh_car_accelerate"],
        label: "Throttle (in vehicle)",
        about: "Driver seat with keyboard driving enabled. Defaults to the Move Forward binding.",
        default_text: "W",
    },
    ControlMeta {
        key: "vehicle_brake",
        aliases: &["input_veh_brake", "input_veh_car_brake"],
        label: "Brake / reverse (in vehicle)",
        about: "Driver seat with keyboard driving enabled. Defaults to the Move Back binding.",
        default_text: "S",
    },
    ControlMeta {
        key: "handbrake",
        aliases: &[],
        label: "Driving handbrake (A)",
        about: "Vehicle handbrake when keyboard_driving=1 (yields to X in Cinematic Camera for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "right_stick_mouse",
        aliases: &["rightstickmouse"],
        label: "Mouse -> Right stick",
        about: "Hold under LARP_MOUSE_CAMERA=direct to steer the 360-degree Right Stick with mouse (minigames).",
        default_text: "Alt",
    },
    ControlMeta {
        key: "walk",
        aliases: &[],
        label: "Walk (hold)",
        about: "Hold to walk slowly: the left stick is shortened to walk_scale (LARP_WALK_SCALE, 0.4). Unbound unless set here or by LARP_WALK_KEY.",
        default_text: "none",
    },
    ControlMeta {
        key: "horn",
        aliases: &[],
        label: "Horn (in vehicle)",
        about: "Hold to sound the horn while driving (presses LS; needs keyboard_driving). Replaces that key's on-foot action in a vehicle. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "radio_wheel",
        aliases: &[],
        label: "Radio / vehicle menu (in vehicle)",
        about: "While driving (keyboard_driving): D-pad Left, which is radio on foot and the indicator / vehicle menu at the wheel. Replaces that key's on-foot action in a vehicle. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "headlights",
        aliases: &[],
        label: "Headlights (in vehicle)",
        about: "While driving (keyboard_driving): toggles headlights (presses B; also duck if held). Replaces that key's on-foot action in a vehicle. Unbound by default.",
        default_text: "none",
    },
    ControlMeta {
        key: "left_stick_drag",
        aliases: &[],
        label: "Puzzle drag: left stick (hold)",
        about: "Hold and move the mouse: the left stick follows the mouse and stays where you leave it (slide / drag / turn puzzles). Released: centered. The camera pauses meanwhile. Unbound by default (Classic PC profile: Mouse4).",
        default_text: "none",
    },
    ControlMeta {
        key: "right_stick_drag",
        aliases: &[],
        label: "Puzzle drag: right stick (hold)",
        about: "Hold and move the mouse: the right stick follows the mouse and stays where you leave it (dials, lock picks, rotate puzzles). Released: centered. The camera pauses meanwhile. Unbound by default (Classic PC profile: Mouse5).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_up",
        aliases: &[],
        label: "Aircraft: throttle up / climb",
        about: "Pilot seat only: plane throttle, helicopter climb (Right Trigger). Replaces the key's normal action while flying. Unbound by default (Classic PC profile: Num+).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_throttle_down",
        aliases: &[],
        label: "Aircraft: throttle down / descend",
        about: "Pilot seat only: plane brake / reverse, helicopter descend (Left Trigger). Unbound by default (Classic PC profile: Num-).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_left",
        aliases: &[],
        label: "Aircraft: yaw left (X)",
        about: "Pilot seat only: yaw / rudder left (sends X, the game's aircraft scheme). Unbound by default (Classic PC profile: Q, Num7).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_yaw_right",
        aliases: &[],
        label: "Aircraft: yaw right (B)",
        about: "Pilot seat only: yaw / rudder right (sends B, the game's aircraft scheme). Unbound by default (Classic PC profile: E, Num9).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_down",
        aliases: &[],
        label: "Aircraft: pitch forward (nose down)",
        about: "Pilot seat only: left stick forward. Unbound by default (Classic PC profile: W, Num8).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_pitch_up",
        aliases: &[],
        label: "Aircraft: pitch back (nose up)",
        about: "Pilot seat only: left stick back (lift off / climb). Unbound by default (Classic PC profile: S, Num5).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_left",
        aliases: &[],
        label: "Aircraft: roll left",
        about: "Pilot seat only: left stick left. Unbound by default (Classic PC profile: A, Num4).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_roll_right",
        aliases: &[],
        label: "Aircraft: roll right",
        about: "Pilot seat only: left stick right. Unbound by default (Classic PC profile: D, Num6).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_fire",
        aliases: &[],
        label: "Aircraft: fire (RB)",
        about: "Pilot seat only: fire the aircraft's weapons (sends RB, the game's aircraft scheme). Unbound by default (Classic PC profile: Space, Num0).",
        default_text: "none",
    },
    ControlMeta {
        key: "flight_gear",
        aliases: &[],
        label: "Aircraft: landing gear (L3)",
        about: "Pilot seat only: landing gear (sends Left Stick click). Unbound by default (Classic PC profile: G).",
        default_text: "none",
    },
];

/// The keys that fly an aircraft from the pilot's seat (`flight_*`,
/// `flight_gear` in `controls.ini`). All unbound by default (the Modern PC
/// profile): mouse & keyboard then flies as before, through the on-foot keys.
#[derive(Clone, Debug, Default, PartialEq)]
struct FlightBinds {
    throttle_up: Vec<u8>,
    throttle_down: Vec<u8>,
    yaw_left: Vec<u8>,
    yaw_right: Vec<u8>,
    pitch_down: Vec<u8>,
    pitch_up: Vec<u8>,
    roll_left: Vec<u8>,
    roll_right: Vec<u8>,
    fire: Vec<u8>,
    gear: Vec<u8>,
}

impl FlightBinds {
    fn all(&self) -> impl Iterator<Item = u8> + '_ {
        [
            &self.throttle_up,
            &self.throttle_down,
            &self.yaw_left,
            &self.yaw_right,
            &self.pitch_down,
            &self.pitch_up,
            &self.roll_left,
            &self.roll_right,
            &self.fire,
            &self.gear,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Any flight key is bound: only then is the pilot's seat read and flown.
    fn any(&self) -> bool {
        self.all().next().is_some()
    }

    fn claims(&self, vk: u8) -> bool {
        self.all().any(|k| k == vk)
    }
}

const MB_LEFT: u32 = 1 << 0;
const MB_RIGHT: u32 = 1 << 1;
const MB_MIDDLE: u32 = 1 << 2;
const MB_X1: u32 = 1 << 3;
const MB_X2: u32 = 1 << 4;

#[derive(Clone, Debug, PartialEq)]
struct Bindings {
    // Map of virtual key code -> button bit
    buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS simultaneously (Focus / Special).
    focus_vks: Vec<u8>,
    left_trigger_vk: u8,
    right_trigger_vk: u8,
    move_up: u8,
    move_down: u8,
    move_left: u8,
    move_right: u8,
    vehicle_throttle: Vec<u8>,
    vehicle_brake: Vec<u8>,
    /// Vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A,
    /// yielding back to Xbox X in Cinematic Camera so holding Space enables Auto Drive).
    handbrake_vk: u8,
    /// Modifier held under `LARP_MOUSE_CAMERA=direct` to steer the analog Right Stick
    /// with the mouse (carjacking, lockpicking, fishing; default Alt).
    right_stick_mouse_vk: u8,
    /// Held: walk (the left stick shortened to `walk_scale`). None unless
    /// `walk` in controls.ini or `LARP_WALK_KEY` names keys.
    walk_vks: Vec<u8>,
    /// Held while driving (`keyboard_driving`): sounds the horn (presses LS). None by default.
    horn_vks: Vec<u8>,
    /// Held while driving: radio / vehicle menu (presses D-pad Left). None by default.
    radio_vks: Vec<u8>,
    /// Held while driving: headlights (presses B). None by default.
    headlights_vks: Vec<u8>,
    /// Held: the mouse places the left / right stick (puzzle drag). None by default.
    left_drag_vks: Vec<u8>,
    right_drag_vks: Vec<u8>,
    partial_trigger_vks: Vec<u8>,
    /// Pilot-seat keys. None by default.
    flight: FlightBinds,
}

fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        if let Ok(v) = u8::from_str_radix(hex, 16) {
            return Some(v);
        }
    }
    match s.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => Some(0x01),
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => Some(0x02),
        "MOUSE3" | "MMB" => Some(0x04),
        "MOUSE4" | "XBUTTON1" => Some(0x05),
        "MOUSE5" | "XBUTTON2" => Some(0x06),
        "SPACE" | "SPACEBAR" => Some(0x20),
        "SHIFT" => Some(0x10),
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => Some(0xA0),
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => Some(0xA1),
        "CTRL" | "CONTROL" => Some(0x11),
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => Some(0xA2),
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => Some(0xA3),
        "ALT" | "MENU" => Some(0x12),
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => Some(0xA4),
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => Some(0xA5),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "BACKSPACE" | "BACK" => Some(0x08),
        "UP" | "ARROW_UP" => Some(0x26),
        "DOWN" | "ARROW_DOWN" => Some(0x28),
        "LEFT" | "ARROW_LEFT" => Some(0x25),
        "RIGHT" | "ARROW_RIGHT" => Some(0x27),
        "CAPSLOCK" | "CAPS" => Some(0x14),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" | "PGUP" => Some(0x21),
        "PAGEDOWN" | "PGDN" => Some(0x22),
        "F1" => Some(0x70),
        "F2" => Some(0x71),
        "F3" => Some(0x72),
        "F4" => Some(0x73),
        "F5" => Some(0x74),
        "F6" => Some(0x75),
        "F7" => Some(0x76),
        "F8" => Some(0x77),
        "F9" => Some(0x78),
        "F10" => Some(0x79),
        "F11" => Some(0x7A),
        "F12" => Some(0x7B),
        "NUM0" | "NUMPAD0" => Some(0x60),
        "NUM1" | "NUMPAD1" => Some(0x61),
        "NUM2" | "NUMPAD2" => Some(0x62),
        "NUM3" | "NUMPAD3" => Some(0x63),
        "NUM4" | "NUMPAD4" => Some(0x64),
        "NUM5" | "NUMPAD5" => Some(0x65),
        "NUM6" | "NUMPAD6" => Some(0x66),
        "NUM7" | "NUMPAD7" => Some(0x67),
        "NUM8" | "NUMPAD8" => Some(0x68),
        "NUM9" | "NUMPAD9" => Some(0x69),
        "NUMMULTIPLY" | "NUMPADMULTIPLY" | "NUM*" => Some(0x6A),
        "NUMADD" | "NUMPADADD" | "NUMPLUS" | "NUM+" => Some(0x6B),
        "NUMSUBTRACT" | "NUMPADSUBTRACT" | "NUMMINUS" | "NUM-" => Some(0x6D),
        "NUMDECIMAL" | "NUMPADDECIMAL" | "NUM." => Some(0x6E),
        "NUMDIVIDE" | "NUMPADDIVIDE" | "NUM/" => Some(0x6F),
        "MINUS" | "-" => Some(0xBD),
        "EQUALS" | "PLUS" | "=" => Some(0xBB),
        "COMMA" | "," => Some(0xBC),
        "PERIOD" | "DOT" | "." => Some(0xBE),
        "SLASH" | "/" => Some(0xBF),
        "SEMICOLON" | ";" => Some(0xBA),
        "LBRACKET" | "[" => Some(0xDB),
        "RBRACKET" | "]" => Some(0xDD),
        "BACKSLASH" | "\\" => Some(0xDC),
        "GRAVE" | "TILDE" | "`" => Some(0xC0),
        "QUOTE" | "'" => Some(0xDE),
        _ => None,
    }
}

fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        0x01 => "Mouse1".to_owned(),
        0x02 => "Mouse2".to_owned(),
        0x04 => "Mouse3".to_owned(),
        0x05 => "Mouse4".to_owned(),
        0x06 => "Mouse5".to_owned(),
        0x20 => "Space".to_owned(),
        0x10 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        0x11 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        0x12 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x09 => "Tab".to_owned(),
        0x0D => "Enter".to_owned(),
        0x1B => "Esc".to_owned(),
        0x08 => "Backspace".to_owned(),
        0x26 => "Up".to_owned(),
        0x28 => "Down".to_owned(),
        0x25 => "Left".to_owned(),
        0x27 => "Right".to_owned(),
        0x14 => "CapsLock".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x24 => "Home".to_owned(),
        0x23 => "End".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x6A => "NumMultiply".to_owned(),
        0x6B => "NumAdd".to_owned(),
        0x6D => "NumSubtract".to_owned(),
        0x6E => "NumDecimal".to_owned(),
        0x6F => "NumDivide".to_owned(),
        0xBD => "Minus".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xBA => "Semicolon".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDE => "Quote".to_owned(),
        other => format!("0x{other:02X}"),
    }
}

fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // LShift / RShift -> Shift
        0xA2 | 0xA3 => 0x11, // LCtrl / RCtrl -> Ctrl
        0xA4 | 0xA5 => 0x12, // LAlt / RAlt -> Alt
        other => other,
    }
}

fn parse_ini_text(text: &str) -> HashMap<String, String> {
    let mut custom = HashMap::new();
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().trim_start_matches('\u{FEFF}').to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                custom.insert(key, val);
            }
        }
    }
    custom
}

/// The text of the `controls.ini` at `path`, or none when it cannot be read:
/// UTF-16 by its byte order mark (LE or BE), else UTF-8 with any byte that
/// is not (a code page's accented letter in a comment) replaced. The keys
/// and values are ASCII, so no binding is lost to the encoding.
fn read_controls(path: &Path) -> Option<String> {
    std::fs::read(path)
        .ok()
        .map(|bytes| decode_controls(&bytes))
}

/// A `controls.ini`'s bytes as text, as [`read_controls`] decodes them.
pub(crate) fn decode_controls(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], word: fn([u8; 2]) -> u16| {
        let words = rest.chunks_exact(2).map(|c| word([c[0], c[1]]));
        char::decode_utf16(words)
            .map(|c| c.unwrap_or('\u{FFFD}'))
            .collect()
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    keys.iter().any(|k| vk_matches(vk, k.virtual_key))
}

fn vk_matches(bound: u8, vk: u8) -> bool {
    // `gameinput::host::keys()` intentionally omits generic VK_SHIFT/CONTROL/MENU
    // (0x10..=0x12) and reports left/right virtual keys (0xA0..=0xA5) instead.
    match bound {
        0 => false,
        0x10 => matches!(vk, 0x10 | 0xA0 | 0xA1),
        0x11 => matches!(vk, 0x11 | 0xA2 | 0xA3),
        0x12 => matches!(vk, 0x12 | 0xA4 | 0xA5),
        _ => vk == bound,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SeatContext {
    driving: bool,
    cinematic: bool,
    ui_or_wheel: bool,
    flying: bool,
}

fn seat_context(cfg: &Bindings) -> SeatContext {
    let keyboard_driving = crate::vehicle::keyboard_driving();
    let flight_keys = cfg.flight.any();
    let seat = if !FORCE_ON_FOOT_MODE.load(Ordering::Relaxed) && (keyboard_driving || flight_keys) {
        crate::vehicle::seat()
    } else {
        crate::vehicle::Seat::None
    };
    let driving = keyboard_driving && seat == crate::vehicle::Seat::Driver;
    let ui_or_wheel = driving && crate::mousehook::refresh_ui_or_wheel_cache();
    SeatContext {
        driving,
        cinematic: driving && crate::vehicle::is_cinematic_camera_active(),
        ui_or_wheel,
        flying: flight_keys && seat == crate::vehicle::Seat::AircraftPilot,
    }
}

impl Bindings {
    fn vehicle_pedal_keys(&self) -> impl Iterator<Item = u8> + '_ {
        self.vehicle_throttle.iter().chain(&self.vehicle_brake).copied()
    }

    fn presses_pad(&self, vk: u8, seat: SeatContext) -> bool {
        let handbrake =
            (seat.driving && !seat.cinematic && !seat.ui_or_wheel).then_some(self.handbrake_vk);
        let vehicle_keys: [&[u8]; 3] = if seat.driving && !seat.ui_or_wheel {
            [&self.horn_vks, &self.radio_vks, &self.headlights_vks]
        } else {
            [&[]; 3]
        };
        let gas_brake_lean = (seat.driving && !seat.ui_or_wheel)
            .then(|| self.vehicle_pedal_keys().chain([0x10, 0x11]))
            .into_iter()
            .flatten();
        let flight_keys = seat.flying.then(|| self.flight.all()).into_iter().flatten();
        self.buttons
            .iter()
            .map(|&(bound, _)| bound)
            .chain(self.focus_vks.iter().copied())
            .chain(self.partial_trigger_vks.iter().copied())
            .chain([self.left_trigger_vk, self.right_trigger_vk])
            .chain(handbrake)
            .chain(vehicle_keys.into_iter().flatten().copied())
            .chain(gas_brake_lean)
            .chain(flight_keys)
            .any(|bound| vk_matches(bound, vk))
    }

    fn strip_pad_keys(&self, keys: &mut Vec<KeyState>, seat: SeatContext) {
        keys.retain(|k| !self.presses_pad(k.virtual_key, seat));
    }
}

pub(super) fn seat_now() -> SeatContext {
    seat_context(&load_config())
}

pub(super) fn strip_pad_keys(keys: &mut Vec<KeyState>, seat: SeatContext) {
    load_config().strip_pad_keys(keys, seat);
}

struct LiveStore {
    path: PathBuf,
    #[cfg_attr(test, allow(dead_code))]
    bindings_path: Option<PathBuf>,
    raw_text: String,
    entries: HashMap<String, String>,
    bindings: Arc<Bindings>,
    sens: f32,
    invert_y: bool,
    wheel_invert: bool,
    vehicle_auto_center: AutoCenterMode,
    keyboard_driving: bool,
    enabled: bool,
    profile: Profile,
    ephemeral_enabled: Option<bool>,
    ephemeral_keyboard_driving: Option<bool>,
    ephemeral_profile: Option<Profile>,
}

impl LiveStore {
    fn effective_enabled(&self) -> bool {
        self.ephemeral_enabled.unwrap_or(self.enabled)
    }

    fn effective_keyboard_driving(&self) -> bool {
        self.ephemeral_keyboard_driving.unwrap_or(self.keyboard_driving)
    }

    fn effective_profile(&self) -> Profile {
        self.ephemeral_profile.unwrap_or(self.profile)
    }

    fn rebuild_bindings(&mut self) {
        if self.ephemeral_enabled.is_none()
            && self.ephemeral_keyboard_driving.is_none()
            && self.ephemeral_profile.is_none()
        {
            self.bindings = Arc::new(build_bindings(&self.entries));
            return;
        }
        let mut eff = self.entries.clone();
        if let Some(p) = self.ephemeral_profile {
            let mut scratch_raw = String::new();
            apply_profile_to(&mut scratch_raw, &mut eff, p);
        }
        if let Some(on) = self.ephemeral_enabled {
            eff.insert("enabled".to_owned(), if on { "1" } else { "0" }.to_owned());
        }
        if let Some(on) = self.ephemeral_keyboard_driving {
            eff.insert(
                "keyboard_driving".to_owned(),
                if on { "1" } else { "0" }.to_owned(),
            );
        }
        self.bindings = Arc::new(build_bindings(&eff));
    }
}

fn default_controls_save_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            if bin
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                && let Some(root) = bin.parent()
            {
                return root.join("controls.ini");
            }
            return bin.join("controls.ini");
        }
    }
    PathBuf::from("controls.ini")
}

/// The walk keys: `walk` in controls.ini, else `LARP_WALK_KEY`, else none.
fn walk_keys(custom: &HashMap<String, String>) -> Vec<u8> {
    let raw = custom
        .get("walk")
        .cloned()
        .or_else(|| std::env::var("LARP_WALK_KEY").ok())
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("unbound")
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        if let Some(vk) = parse_vk(part.trim())
            && !out.contains(&vk)
        {
            out.push(vk);
        }
    }
    out
}

fn build_bindings(custom: &HashMap<String, String>) -> Bindings {
    let key_for = |names: &[&str], default: u8| -> Vec<u8> {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return Vec::new();
                }
                let parsed: Vec<u8> = trimmed
                    .split(',')
                    .filter_map(|part| parse_vk(part.trim()))
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        vec![default]
    };

    // Supports both larp controls.ini names (sprint, jump, enter_vehicle, ...)
    // and extended bindings.ini names (A, X, Y, B, LB, RB, LS, RS, Menu, View, DpadUp, MoveUp, ...),
    // including comma-separated multi-key binds (e.g. `A = Shift, Enter`).
    let mut buttons: Vec<(u8, u32)> = Vec::new();
    let mut push_bind = |names: &[&str], default: u8, bit: u32| {
        for vk in key_for(names, default) {
            buttons.push((vk, bit));
        }
    };
    push_bind(&["menu", "start"], 0x1B, MENU);
    push_bind(&["pause"], b'P', MENU);
    push_bind(&["view", "back", "select"], b'V', VIEW);
    push_bind(&["map"], b'M', MENU);
    push_bind(&["a", "sprint"], 0x10, A);
    push_bind(&["confirm"], 0x0D, A);
    push_bind(&["x", "jump"], 0x20, X);
    push_bind(&["b", "reload"], b'R', B);
    push_bind(&["cancel"], 0x08, B);
    push_bind(&["y", "enter_vehicle"], b'F', Y);
    push_bind(&["interact"], b'E', RIGHT);
    push_bind(&["lb", "weapon_wheel"], 0x09, LEFT_SHOULDER);
    push_bind(&["rb", "cover"], b'Q', RIGHT_SHOULDER);
    push_bind(&["ls", "walkrunsprint", "walk_run_sprint", "crouch"], 0x11, LEFT_STICK);
    push_bind(&["rs", "look_behind"], b'C', RIGHT_STICK);
    push_bind(&["dpadup", "dpad_up"], 0x26, UP);
    push_bind(&["dpaddown", "dpad_down"], 0x28, DOWN);
    push_bind(&["dpadleft", "dpad_left"], 0x25, LEFT);
    push_bind(&["dpadright", "dpad_right"], 0x27, RIGHT);
    // `melee`: more keys for X beside jump's, none by default.
    for vk in key_for(&["melee"], 0) {
        if vk != 0 {
            buttons.push((vk, X));
        }
    }
    for (vk, bit) in [(b'1', UP), (b'2', DOWN), (b'3', LEFT), (b'4', RIGHT)] {
        if !buttons.iter().any(|&(k, _)| k == vk) {
            buttons.push((vk, bit));
        }
    }

    let single_key = |names: &[&str], default: u8| -> u8 {
        for &name in names {
            if let Some(raw) = custom.get(name) {
                let trimmed = raw.trim();
                if trimmed.eq_ignore_ascii_case("none")
                    || trimmed.eq_ignore_ascii_case("unbound")
                {
                    return 0;
                }
                if let Some(vk) = trimmed.split(',').find_map(|part| parse_vk(part.trim())) {
                    return vk;
                }
            }
        }
        default
    };

    // Keys that are unbound unless the file names them.
    let optional_keys = |names: &[&str]| -> Vec<u8> {
        key_for(names, 0).into_iter().filter(|&vk| vk != 0).collect()
    };

    let configured_handbrake = single_key(&["handbrake", "input_veh_handbrake"], 0x20);
    let handbrake_key = normalize_rebind_vk(configured_handbrake);
    let holds_handbrake_key = |names: &[&str]| {
        optional_keys(names)
            .into_iter()
            .any(|vk| normalize_rebind_vk(vk) == handbrake_key)
    };
    let vehicle_action_holds_handbrake_key = VEHICLE_ONLY_BINDS
        .iter()
        .any(|names| holds_handbrake_key(names))
        || (handbrake_key == 0x20
            && CONTROLS
                .iter()
                .filter(|m| is_dual_use_wheel_control(m.key))
                .any(|m| holds_handbrake_key(&lookup_order(m))));
    let handbrake_vk = if vehicle_action_holds_handbrake_key {
        0
    } else {
        configured_handbrake
    };
    let move_up = single_key(&["moveup", "move_up"], b'W');
    let move_down = single_key(&["movedown", "move_down"], b'S');

    Bindings {
        buttons,
        focus_vks: key_for(&["focus"], 0x14),
        left_trigger_vk: single_key(&["lt", "aim_key"], b'Z'),
        right_trigger_vk: single_key(&["rt", "shoot_key"], b'X'),
        move_up,
        move_down,
        move_left: single_key(&["moveleft", "move_left"], b'A'),
        move_right: single_key(&["moveright", "move_right"], b'D'),
        vehicle_throttle: key_for(
            &["input_veh_accelerate", "input_veh_car_accelerate", "vehicle_throttle"],
            move_up,
        ),
        vehicle_brake: key_for(
            &["input_veh_brake", "input_veh_car_brake", "vehicle_brake"],
            move_down,
        ),
        handbrake_vk,
        right_stick_mouse_vk: single_key(&["rightstickmouse", "right_stick_mouse"], 0x12),
        walk_vks: walk_keys(custom),
        horn_vks: optional_keys(&["horn", "input_veh_horn"]),
        radio_vks: optional_keys(&["radio_wheel"]),
        headlights_vks: optional_keys(&["headlights", "input_veh_headlight_next"]),
        left_drag_vks: optional_keys(&["left_stick_drag"]),
        right_drag_vks: optional_keys(&["right_stick_drag"]),
        partial_trigger_vks: key_for(&["partial_trigger", "half_trigger", "halftrigger"], b'N'),
        flight: FlightBinds {
            throttle_up: optional_keys(&["flight_throttle_up", "flightthrottleup"]),
            throttle_down: optional_keys(&["flight_throttle_down", "flightthrottledown"]),
            yaw_left: optional_keys(&["flight_yaw_left", "flightyawleft"]),
            yaw_right: optional_keys(&["flight_yaw_right", "flightyawright"]),
            pitch_down: optional_keys(&["flight_pitch_down", "flightpitchdown"]),
            pitch_up: optional_keys(&["flight_pitch_up", "flightpitchup"]),
            roll_left: optional_keys(&["flight_roll_left", "flightrollleft"]),
            roll_right: optional_keys(&["flight_roll_right", "flightrollright"]),
            fire: optional_keys(&["flight_fire", "flightfire"]),
            gear: optional_keys(&["flight_gear", "flightgear"]),
        },
    }
}

/// Updates `key = value` inside an INI text in place while preserving comments,
/// sections, and unrelated lines. Removes duplicate `aliases` so old alias keys
/// cannot shadow a newly edited value.
fn upsert_ini_key(text: &str, key: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| -> bool {
        k.eq_ignore_ascii_case(key) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = raw_line.trim();
        let code = trimmed.split([';', '#']).next().unwrap_or("").trim();
        if !code.is_empty()
            && !code.starts_with('[')
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        if out_lines.is_empty() {
            out_lines.push("# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned());
        }
        out_lines.push(format!("{key} = {value}"));
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
}

fn save_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            // On Windows, AV/indexer locks can reject atomic rename over an existing file;
            // fall back to direct overwrite so settings such as keyboard_driving persist.
            let write_res = std::fs::write(path, text);
            let _ = std::fs::remove_file(&tmp);
            write_res.or(Err(rename_err))
        }
    }
}

fn sync_atomics(s: &LiveStore) {
    let kb_driving = s.effective_keyboard_driving();
    let enabled = s.effective_enabled();
    SENS_BITS.store(s.sens.to_bits(), Ordering::Relaxed);
    INVERT_Y.store(s.invert_y, Ordering::Relaxed);
    WHEEL_INVERT.store(s.wheel_invert, Ordering::Relaxed);
    VEHICLE_AUTO_CENTER_MODE.store(s.vehicle_auto_center as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(s.vehicle_auto_center);
    KEYBOARD_DRIVING.store(kb_driving, Ordering::Relaxed);
    crate::vehicle::set_keyboard_driving(kb_driving);
    MNK_LIVE_ENABLED.store(enabled, Ordering::Relaxed);
    CONFIG_REV.fetch_add(1, Ordering::Release);
    STORE_INIT.store(true, Ordering::Release);
}

/// Normalizes a `bindings.ini` value into the comma-separated key list used by
/// `build_bindings`: strips `@ ACTION` context tags and leading `none,`
/// unbind prefixes while preserving explicit `none` / `unbound`.
fn clean_bindings_ini_value(raw: &str) -> Option<String> {
    let before_ctx = raw.split('@').next().unwrap_or("").trim();
    if before_ctx.is_empty() {
        return None;
    }
    let parts: Vec<&str> = before_ctx
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return None;
    }
    let kept: Vec<&str> = parts
        .iter()
        .copied()
        .filter(|p| !p.eq_ignore_ascii_case("none") && !p.eq_ignore_ascii_case("unbound"))
        .collect();
    if kept.is_empty() {
        Some("none".to_owned())
    } else {
        Some(kept.join(", "))
    }
}

fn parse_on_off(v: &str) -> bool {
    let t = v.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

/// Detects `# Scheme = default` vs `# Scheme = classic` header comments in `bindings.ini`.
/// Under the title's Default Xbox control scheme (`packaging/frontier-launcher/bindings.ini`),
/// `A` jumps, `B` crouches, `X` reloads/melees, and `LS` runs/sprints; under Classic/standard
/// `controls.ini` naming, `A` sprints, `X` jumps, `B` reloads, and `LS` crouches.
fn detect_bindings_scheme_is_default(text: &str) -> bool {
    for line in text.trim_start_matches('\u{FEFF}').lines().take(16) {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix('#').or_else(|| trimmed.strip_prefix(';')) else {
            continue;
        };
        if let Some((k, v)) = rest.split_once('=')
            && k.trim().eq_ignore_ascii_case("scheme")
        {
            return v.trim().eq_ignore_ascii_case("default");
        }
    }
    false
}

/// Maps a title `INPUT_*` action name (lowercased) to its `controls.ini` target key.
/// Returns `None` for unknown or context-only mouse actions (e.g. `INPUT_FRONTEND_ACCEPT = Mouse1`)
/// whose keys would conflict with gameplay triggers if flattened onto pad face buttons.
fn map_title_input_action(key_lc: &str, default_scheme: bool) -> Option<&'static str> {
    match key_lc {
        // Scheme-dependent face/stick bindings:
        "input_reload" => Some(if default_scheme { "x" } else { "reload" }),
        "input_jump" => Some(if default_scheme { "a" } else { "jump" }),
        "input_sprint" => Some(if default_scheme { "ls" } else { "sprint" }),
        "input_duck" => Some(if default_scheme { "b" } else { "crouch" }),
        // Scheme-invariant on-foot / general actions:
        "input_enter" | "input_veh_exit" => Some("enter_vehicle"),
        "input_cover" => Some("cover"),
        "input_aim" => Some("aim_key"),
        "input_attack" | "input_attack2" => Some("shoot_key"),
        "input_melee_attack_light"
        | "input_melee_attack_heavy"
        | "input_melee_attack_alternate" => Some("melee"),
        "input_select_weapon" => Some("weapon_wheel"),
        "input_look_behind" => Some("look_behind"),
        "input_interact" | "input_context" => Some("interact"),
        "input_phone" => Some("dpad_up"),
        "input_character_wheel" => Some("dpad_down"),
        "input_detonate" => Some("dpad_right"),
        "input_frontend_pause" | "input_frontend_pause_alternate" => Some("menu"),
        "input_next_camera" | "input_switch_camera" | "input_veh_cin_cam" => Some("view"),
        "input_special_ability" | "input_special_ability_secondary" => Some("focus"),
        "input_move_up_only" => Some("move_up"),
        "input_move_down_only" => Some("move_down"),
        "input_move_left_only" => Some("move_left"),
        "input_move_right_only" => Some("move_right"),
        // Vehicle driving & radio actions:
        "input_veh_accelerate" => Some("input_veh_accelerate"),
        "input_veh_car_accelerate" => Some("input_veh_car_accelerate"),
        "input_veh_boat_accelerate"
        | "input_veh_oar_driven_boat_accelerate"
        | "input_veh_undock_from_accelerate" => Some("vehicle_throttle"),
        "input_veh_brake" => Some("input_veh_brake"),
        "input_veh_car_brake" => Some("input_veh_car_brake"),
        "input_veh_boat_brake" | "input_veh_undock_from_reverse" => Some("vehicle_brake"),
        "input_veh_handbrake" => Some("handbrake"),
        "input_veh_headlight_next" => Some("headlights"),
        "input_veh_horn" => Some("horn"),
        "input_veh_radio_wheel" => Some("radio_wheel"),
        _ => None,
    }
}

/// Finds an existing key in `entries` belonging to the same `ControlMeta` group as `target`
/// (e.g. `x` <-> `jump`, `b` <-> `reload`, `view` <-> `back`/`select`).
fn existing_control_group_key(entries: &HashMap<String, String>, target: &str) -> Option<String> {
    if entries.contains_key(target) {
        return Some(target.to_owned());
    }
    let meta = CONTROLS
        .iter()
        .chain(HIDDEN_BINDS)
        .find(|m| m.key == target || m.aliases.contains(&target))?;
    if entries.contains_key(meta.key) {
        return Some(meta.key.to_owned());
    }
    meta.aliases
        .iter()
        .find(|&&alias| entries.contains_key(alias))
        .map(|&alias| alias.to_owned())
}

/// Appends parseable keys from `extra` onto `base`, deduplicating by normalized VK.
fn merge_unique_key_lists(base: &str, extra: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut seen_vks: Vec<u8> = Vec::new();
    for src in [base, extra] {
        for raw in src.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if let Some(vk) = parse_vk(raw) {
                let norm = normalize_rebind_vk(vk);
                if !seen_vks.contains(&norm) {
                    seen_vks.push(norm);
                    parts.push(raw.to_owned());
                }
            }
        }
    }
    if parts.is_empty() {
        base.to_owned()
    } else {
        parts.join(", ")
    }
}

/// Parses an extended `bindings.ini` file into normalized `controls.ini`
/// key-value entries, ignoring `Axis` / `Alias` / unknown `INPUT_*` rows
/// while preserving standard pad controls, scalar options, and title `INPUT_*`
/// action bindings.
///
/// Precedence:
/// 1. Explicit pad-button / `controls.ini` keys (`A`, `B`, `X`, `Y`, `View`, ...) are
///    applied first and are never clobbered or unbound by `INPUT_*` rows.
/// 2. `INPUT_*` rows targeting an unbound control set it directly.
/// 3. `INPUT_*` rows targeting a multi-key control that already has an explicit pad-button
///    entry (e.g. `X = F` + `INPUT_RELOAD = R`, or `View = M` + `INPUT_NEXT_CAMERA = V`)
///    append any new valid keys without removing the explicit pad-button keys.
/// 4. For single-key controls (`move_*`, `shoot_key`, `aim_key`, `handbrake`,
///    `right_stick_mouse`), an explicit pad-button entry takes precedence.
fn parse_bindings_ini_entries(text: &str) -> HashMap<String, String> {
    let default_scheme = detect_bindings_scheme_is_default(text);
    let mut out = HashMap::new();
    let mut input_actions: Vec<(&'static str, String)> = Vec::new();
    let is_scalar = |k: &str| {
        matches!(
            k,
            "sensitivity"
                | "mouse_sensitivity"
                | "invert_y"
                | "wheel_invert"
                | "vehicle_auto_center"
                | "keyboard_driving"
                | "enabled"
                | "lmb_melee"
                | "ads_sensitivity"
                | "walk_scale"
                | "flight_mouse"
                | "stick_drag_range"
                | "partial_trigger_level"
                | "profile"
        )
    };

    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        let Some((lhs, rhs)) = t.split_once('=') else {
            continue;
        };
        let raw_key = lhs.trim().trim_start_matches('\u{FEFF}');
        // Ignore `Axis ...` and `Alias ...` lines (not pad-button bindings).
        if raw_key.contains(char::is_whitespace) {
            continue;
        }
        let key_lc = raw_key.to_ascii_lowercase();
        if key_lc == "inverty" {
            let v = rhs.trim();
            if !v.is_empty() {
                out.insert("invert_y".to_owned(), v.to_owned());
            }
            continue;
        }
        if is_scalar(&key_lc) {
            let v = rhs.trim();
            if !v.is_empty() {
                out.insert(key_lc, v.to_owned());
            }
            continue;
        }
        if key_lc == "shift_sprint_toggle" {
            if let Some(cleaned) = clean_bindings_ini_value(rhs) {
                out.insert(key_lc, cleaned);
            }
            continue;
        }
        if matches!(key_lc.as_str(), "halftrigger" | "half_trigger") {
            if let Some(cleaned) = clean_bindings_ini_value(rhs) {
                out.insert("partial_trigger".to_owned(), cleaned);
            }
            continue;
        }
        if matches!(key_lc.as_str(), "walkrunsprint" | "walk_run_sprint") {
            if let Some(cleaned) = clean_bindings_ini_value(rhs) {
                out.insert("crouch".to_owned(), cleaned);
            }
            continue;
        }
        if key_lc.starts_with("input_") {
            let Some(target) = map_title_input_action(&key_lc, default_scheme) else {
                continue;
            };
            let Some(cleaned) = clean_bindings_ini_value(rhs) else {
                continue;
            };
            input_actions.push((target, cleaned));
            continue;
        }
        if CONTROLS
            .iter()
            .chain(HIDDEN_BINDS)
            .any(|m| m.key == key_lc.as_str() || m.aliases.contains(&key_lc.as_str()))
        {
            if let Some(cleaned) = clean_bindings_ini_value(rhs) {
                out.insert(key_lc, cleaned);
            }
        }
    }

    for (target, cleaned) in input_actions {
        let is_none = cleaned.eq_ignore_ascii_case("none");
        let valid_vks = parse_rebind_vks(&cleaned);
        if !is_none && valid_vks.is_empty() {
            // Skip wheel-only or unrecognized tokens (e.g. `WheelUp`, `WheelDown`).
            continue;
        }
        // Keep exact alias key for vehicle pedal aliases (`input_veh_accelerate`,
        // `input_veh_car_accelerate`, `input_veh_brake`, `input_veh_car_brake`) so
        // `build_bindings` alias precedence works identically to prior behavior.
        if matches!(
            target,
            "input_veh_accelerate"
                | "input_veh_car_accelerate"
                | "input_veh_brake"
                | "input_veh_car_brake"
        ) {
            out.entry(target.to_owned()).or_insert(cleaned);
            continue;
        }
        let canonical = CONTROLS
            .iter()
            .chain(HIDDEN_BINDS)
            .find(|m| m.key == target || m.aliases.contains(&target))
            .map_or(target, |m| m.key);
        let is_single = SINGLE_KEY_CONTROLS.contains(&canonical);
        if let Some(existing_key) = existing_control_group_key(&out, target) {
            // Explicit pad-button or earlier binding exists:
            // - Never unbind it via `INPUT_* = none`.
            // - Never clobber single-key controls (`move_*`, `rt`, `lt`, `handbrake`).
            // - For multi-key button controls, append unique VKs so e.g.
            //   `X = F` + `INPUT_RELOAD = R` yields `x = F, R`.
            if !is_none && !is_single {
                if let Some(cur) = out.get(&existing_key).cloned() {
                    if cur.eq_ignore_ascii_case("none") {
                        out.insert(existing_key, cleaned);
                    } else {
                        out.insert(existing_key, merge_unique_key_lists(&cur, &cleaned));
                    }
                }
            }
        } else {
            out.insert(target.to_owned(), cleaned);
        }
    }
    out
}

/// Merges `bindings.ini` (base layer) with `controls.ini` (override layer, written
/// by F10 Controls). Controls in `controls.ini` strip conflicting aliases from
/// `bindings.ini` so F10 edits always take effect, and unconfigured legacy secondary
/// defaults (`interact=E`, `map=M`, `confirm=Enter`, `cancel=Backspace`, `pause=P`)
/// are suppressed when `bindings.ini` explicitly binds their pad buttons or keys (#95).
fn merge_bindings_and_controls(
    bindings_entries: &HashMap<String, String>,
    controls_entries: &HashMap<String, String>,
) -> HashMap<String, String> {
    let inherits_bindings = controls_entries.get("inherit_bindings").is_none_or(|v| v != "0");
    let named_profile = controls_entries
        .get("profile")
        .or_else(|| controls_entries.get("preset"))
        .and_then(|v| Profile::parse(v));
    let explicit_builtin_profile =
        named_profile.is_some_and(|p| matches!(p, Profile::Modern | Profile::Vodka | Profile::Classic));

    let mut merged = bindings_entries.clone();
    if explicit_builtin_profile || !inherits_bindings {
        let names = binding_key_names();
        merged.retain(|k, _| !names.contains(&k.as_str()));
    } else if !bindings_entries.is_empty() {
        // Collect every VK explicitly bound by `bindings.ini` so secondary defaults
        // like `interact = E` or `map = M` do not double-fire alongside `Y = E` / `View = M`.
        let mut bound_vks: Vec<u8> = Vec::new();
        for (k, v) in bindings_entries {
            if CONTROLS
                .iter()
                .chain(HIDDEN_BINDS)
                .any(|m| m.key == k.as_str() || m.aliases.contains(&k.as_str()))
            {
                bound_vks.extend(parse_rebind_vks(v));
            }
        }
        let suppress_if_unlisted = |merged: &mut HashMap<String, String>,
                                    key: &str,
                                    parent_keys: &[&str],
                                    default_vk: u8| {
            if merged.contains_key(key) || controls_entries.contains_key(key) {
                return;
            }
            let parent_set = parent_keys.iter().any(|p| bindings_entries.contains_key(*p));
            if parent_set || bound_vks.contains(&default_vk) {
                merged.insert(key.to_owned(), "none".to_owned());
            }
        };
        suppress_if_unlisted(&mut merged, "interact", &[], b'E');
        suppress_if_unlisted(&mut merged, "map", &["view", "back", "select"], b'M');
        suppress_if_unlisted(&mut merged, "confirm", &["a", "sprint"], 0x0D);
        suppress_if_unlisted(&mut merged, "cancel", &["b", "reload"], 0x08);
        suppress_if_unlisted(&mut merged, "pause", &["menu", "start"], b'P');
    }

    let mut overrides = HashMap::new();
    for (k, v) in controls_entries {
        let key = match k.as_str() {
            "preset" => "profile",
            "inverty" => "invert_y",
            "input_veh_handbrake" => "handbrake",
            "input_veh_headlight_next" => "headlights",
            "input_veh_horn" => "horn",
            other => other,
        };
        if let Some(meta) = CONTROLS
            .iter()
            .chain(HIDDEN_BINDS)
            .find(|m| m.key == key || m.aliases.contains(&key))
        {
            merged.remove(meta.key);
            for &alias in meta.aliases {
                merged.remove(alias);
            }
        }
        if key == k || !controls_entries.contains_key(key) {
            overrides.insert(key.to_owned(), v.clone());
        }
    }
    merged.extend(overrides);
    if let Some(p) = named_profile
        && !p.preset().is_empty()
    {
        for &(k, v) in p.preset() {
            let already_set = merged.contains_key(k)
                || CONTROLS
                    .iter()
                    .chain(HIDDEN_BINDS)
                    .find(|m| m.key == k)
                    .is_some_and(|m| m.aliases.iter().any(|a| merged.contains_key(*a)));
            if !already_set {
                merged.insert(k.to_owned(), v.to_owned());
            }
        }
    }
    merged
}

fn bindings_ini_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for env_key in ["LARP_BINDINGS_INI", "LARP_MNK_BINDINGS"] {
        if let Ok(explicit) = std::env::var(env_key) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()) {
            candidates.push(root.join("bindings.ini"));
            push_title_data_files(&root.join("data"), "bindings.ini", &mut candidates);
        }
        if let Some(bin) = exe.parent() {
            candidates.push(bin.join("bindings.ini"));
        }
    }
    if let Some(data_dir) = std::env::var_os("LARP_DATA_DIR").filter(|v| !v.is_empty()) {
        let data = PathBuf::from(data_dir);
        push_title_data_files(&data, "bindings.ini", &mut candidates);
        candidates.push(data.join("bindings.ini"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("bindings.ini"));
    }
    candidates
}

fn push_title_data_files(data_dir: &Path, file: &str, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(data_dir) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|s| s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            })
            .collect();
        dirs.sort();
        for d in dirs {
            out.push(d.join(file));
        }
    }
}

fn controls_ini_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("LARP_CONTROLS_INI") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()) {
            candidates.push(root.join("controls.ini"));
            push_title_data_files(&root.join("data"), "controls.ini", &mut candidates);
        }
        if let Some(bin) = exe.parent() {
            candidates.push(bin.join("controls.ini"));
        }
    }
    if let Some(data_dir) = std::env::var_os("LARP_DATA_DIR").filter(|v| !v.is_empty()) {
        let data = PathBuf::from(data_dir);
        push_title_data_files(&data, "controls.ini", &mut candidates);
        candidates.push(data.join("controls.ini"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("controls.ini"));
    }
    candidates
}

/// Debounced watcher state for external edits to `bindings.ini` / `controls.ini`
/// during play: waits for two
/// identical disk snapshots 300 ms apart so partial writes never apply mid-save.
#[derive(Default)]
struct BindingWatch {
    applied: (Option<String>, Option<String>),
    pending: Option<((Option<String>, Option<String>), Instant)>,
    seen_rev: u64,
}

impl BindingWatch {
    const SETTLE: std::time::Duration = std::time::Duration::from_millis(300);

    fn new(applied: (Option<String>, Option<String>), rev: u64) -> Self {
        Self { applied, pending: None, seen_rev: rev }
    }

    fn poll(
        &mut self,
        disk: (Option<String>, Option<String>),
        rev: u64,
        now: Instant,
    ) -> Option<(Option<String>, Option<String>)> {
        if rev != self.seen_rev {
            // An in-process F10 edit happened; re-baseline on the new disk state.
            self.seen_rev = rev;
            self.applied = disk;
            self.pending = None;
            return None;
        }
        if disk == self.applied {
            self.pending = None;
            return None;
        }
        match &self.pending {
            Some((prev, since)) if *prev == disk => {
                if now.duration_since(*since) >= Self::SETTLE {
                    self.applied = disk.clone();
                    self.pending = None;
                    Some(disk)
                } else {
                    None
                }
            }
            _ => {
                self.pending = Some((disk, now));
                None
            }
        }
    }
}

fn controls_enabled(mode: ControlsMode, entries: &HashMap<String, String>) -> bool {
    mode != ControlsMode::Pad && !entries.get("enabled").is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
    })
}

fn apply_scalar_options_from(
    custom: &HashMap<String, String>,
    sens: &mut f32,
    invert_y: &mut bool,
    wheel_inv: &mut bool,
    auto_center: &mut AutoCenterMode,
    keyboard_driving: &mut bool,
) {
    let on_off = parse_on_off;
    if let Some(v) = custom
        .get("sensitivity")
        .or_else(|| custom.get("mouse_sensitivity"))
        .and_then(|s| s.parse::<f32>().ok())
        && v.is_finite()
        && v >= 0.01
    {
        *sens = v;
    }
    if let Some(v) = custom.get("invert_y").or_else(|| custom.get("inverty")) {
        *invert_y = on_off(v);
    }
    if let Some(v) = custom.get("wheel_invert") {
        *wheel_inv = on_off(v);
    }
    if let Some(v) = custom.get("vehicle_auto_center")
        && let Some(mode) = AutoCenterMode::parse(v)
    {
        *auto_center = mode;
    }
    if let Some(v) = custom.get("keyboard_driving") {
        *keyboard_driving = on_off(v);
    }
}

fn is_toml_controls_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
}

/// Format revision written under `[controls] bindings_rev` once `mutate_and_save` clears stale
/// `[controls.bindings]` keys on preset switches. Pre-v0.7.1 `lmb.toml` files without this marker
/// could leave abandoned custom bindings behind when switching back to a built-in preset.
const LMB_CONTROLS_BINDINGS_REV: i64 = 2;

fn parse_lmb_controls_doc(
    doc: &crate::settings::lmb_config::LmbDocument,
) -> (HashMap<String, String>, HashMap<String, String>) {
    let (lmb_controls, lmb_bindings) = crate::settings::lmb_config::read_controls_entries(doc);
    let pseudo_bindings: String = lmb_bindings
        .iter()
        .map(|(k, v)| format!("{k} = {v}\n"))
        .collect();
    let b_entries = parse_bindings_ini_entries(&pseudo_bindings);
    let explicit_builtin = lmb_controls
        .get("profile")
        .and_then(|v| Profile::parse(v))
        .is_some_and(|p| matches!(p, Profile::Modern | Profile::Vodka | Profile::Classic));
    let has_clean_bindings_rev =
        doc.get_i64("controls", "bindings_rev").unwrap_or(0) >= LMB_CONTROLS_BINDINGS_REV;
    if explicit_builtin && !has_clean_bindings_rev {
        // Legacy pre-v0.7.1 `lmb.toml` files lacked `clear_section("controls.bindings")` when
        // switching from Custom back to a built-in preset (`default`/`vodka`/`classic`). Keep
        // `[controls.bindings]` in the base layer so `merge_bindings_and_controls` discards stale
        // binding keys instead of resurrecting abandoned custom layouts; built-in `vodka`/`classic`
        // layouts are still seeded cleanly from `named_profile.preset()`.
        let mut c_entries = HashMap::with_capacity(lmb_controls.len());
        for (k, v) in lmb_controls {
            c_entries.insert(k, v);
        }
        return (b_entries, c_entries);
    }
    let mut c_entries = HashMap::with_capacity(lmb_controls.len() + b_entries.len());
    // `[controls.bindings]` lives inside `lmb.toml` itself (not a separate legacy `bindings.ini`),
    // so apply it into the authoritative `controls_entries` layer: aliases first, canonical keys
    // second so explicit canonical overrides (e.g. `jump`, `reload`, `enter_vehicle`) always win
    // over stale Xbox alias keys (`X`, `B`, `Y`) and are preserved when `bindings_rev >= 2` or
    // `preset = "custom"`.
    let mut canonical_bindings = Vec::new();
    for (k, v) in b_entries {
        if let Some(meta) = CONTROLS
            .iter()
            .chain(HIDDEN_BINDS)
            .find(|m| m.key == k.as_str() || m.aliases.contains(&k.as_str()))
        {
            if meta.key == k.as_str() {
                canonical_bindings.push((meta.key.to_owned(), v));
            } else {
                c_entries.insert(meta.key.to_owned(), v);
            }
        } else {
            c_entries.insert(k, v);
        }
    }
    for (k, v) in canonical_bindings {
        c_entries.insert(k, v);
    }
    for (k, v) in lmb_controls {
        c_entries.insert(k, v);
    }
    (HashMap::new(), c_entries)
}

#[cfg_attr(test, allow(dead_code))]
fn reload_from_disk_texts(
    s: &mut LiveStore,
    bindings_text: Option<&str>,
    controls_text: Option<&str>,
) {
    let (b_entries, c_entries) = if is_toml_controls_path(&s.path) {
        let parsed = controls_text
            .map(|text| {
                let doc = crate::settings::lmb_config::LmbDocument::parse(text);
                parse_lmb_controls_doc(&doc)
            })
            .unwrap_or_default();
        s.raw_text.clear();
        parsed
    } else {
        let b = bindings_text.map(parse_bindings_ini_entries).unwrap_or_default();
        let c = controls_text.map(parse_ini_text).unwrap_or_default();
        s.raw_text = controls_text.unwrap_or_default().to_owned();
        (b, c)
    };
    let mut merged = merge_bindings_and_controls(&b_entries, &c_entries);
    let was_enabled = s.effective_enabled();
    s.ephemeral_enabled = None;
    s.ephemeral_keyboard_driving = None;
    s.ephemeral_profile = None;
    s.enabled = controls_enabled(controls_mode(), &merged);
    s.invert_y = std::env::var("LARP_MOUSE_INVERT_Y").is_ok_and(|v| parse_on_off(&v));
    s.wheel_invert = std::env::var("LARP_WHEEL_SCROLL_INVERT").is_ok_and(|v| parse_on_off(&v));
    s.vehicle_auto_center = std::env::var("LARP_VEHICLE_AUTO_CENTER")
        .ok()
        .and_then(|v| AutoCenterMode::parse(&v))
        .unwrap_or(AutoCenterMode::On);
    s.keyboard_driving = std::env::var("LARP_KEYBOARD_DRIVING").is_ok_and(|v| parse_on_off(&v));
    apply_scalar_options_from(
        &merged,
        &mut s.sens,
        &mut s.invert_y,
        &mut s.wheel_invert,
        &mut s.vehicle_auto_center,
        &mut s.keyboard_driving,
    );
    let profile = infer_profile(&merged);
    merged = with_preset_additions(&merged, profile);
    let pressure = partial_trigger_level_from(&merged);
    if pressure != partial_trigger_level_from(&s.entries) {
        PARTIAL_TRIGGER_BITS.store(pressure.to_bits(), Ordering::Relaxed);
    }
    s.profile = profile;
    s.bindings = Arc::new(build_bindings(&merged));
    s.entries = merged;
    sync_atomics(s);
    if was_enabled && !s.effective_enabled() {
        clear_latched_input();
    }
}

#[cfg(not(test))]
fn spawn_binding_watcher() {
    static STARTED: OnceLock<()> = OnceLock::new();
    let _ = STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("larp-bindings-watch".into())
            .spawn(|| {
                let (controls_path, bindings_path, init_disk, init_rev) = {
                    let s = store().lock().unwrap_or_else(|e| e.into_inner());
                    let b_text = s.bindings_path.as_deref().and_then(read_controls);
                    let c_text = read_controls(&s.path);
                    (
                        s.path.clone(),
                        s.bindings_path.clone(),
                        (b_text, c_text),
                        CONFIG_REV.load(Ordering::Acquire),
                    )
                };
                let mut watch = BindingWatch::new(init_disk, init_rev);
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let b_path = if is_toml_controls_path(&controls_path) {
                        None
                    } else {
                        bindings_path
                            .clone()
                            .or_else(|| bindings_ini_candidates().into_iter().find(|p| p.is_file()))
                    };
                    let disk = (
                        b_path.as_deref().and_then(read_controls),
                        read_controls(&controls_path),
                    );
                    let rev = CONFIG_REV.load(Ordering::Acquire);
                    if let Some((b_text, c_text)) = watch.poll(disk, rev, Instant::now()) {
                        let mut s = store().lock().unwrap_or_else(|e| e.into_inner());
                        if CONFIG_REV.load(Ordering::Acquire) != rev {
                            continue;
                        }
                        if s.bindings_path.is_none() {
                            s.bindings_path = b_path;
                        }
                        reload_from_disk_texts(&mut s, b_text.as_deref(), c_text.as_deref());
                        watch.seen_rev = CONFIG_REV.load(Ordering::Acquire);
                        tracing::info!(
                            binds = s.bindings.buttons.len(),
                            "reloaded keyboard bindings from disk"
                        );
                    }
                }
            });
    });
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    let st = STORE.get_or_init(|| {
        let mut sens = std::env::var("LARP_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.05)
            .unwrap_or(1.0);
        let mut invert_y = std::env::var("LARP_MOUSE_INVERT_Y")
            .is_ok_and(|v| parse_on_off(&v));
        let mut wheel_inv = std::env::var("LARP_WHEEL_SCROLL_INVERT")
            .is_ok_and(|v| parse_on_off(&v));
        let mut auto_center = std::env::var("LARP_VEHICLE_AUTO_CENTER")
            .ok()
            .and_then(|v| AutoCenterMode::parse(&v))
            .unwrap_or(AutoCenterMode::On);
        let mut keyboard_driving =
            std::env::var("LARP_KEYBOARD_DRIVING").is_ok_and(|v| parse_on_off(&v));

        let mut bindings_entries: HashMap<String, String> = HashMap::new();
        let mut bindings_path: Option<PathBuf> = None;
        let mut controls_entries: HashMap<String, String> = HashMap::new();
        let mut raw_text = String::new();
        let mut loaded_path: Option<PathBuf> = None;
        let mut tried: Vec<String> = Vec::new();

        if let Some(lmb_path) = crate::settings::lmb_config::active_path() {
            tried.push(lmb_path.display().to_string());
            if let Ok(doc) = crate::settings::lmb_config::LmbDocument::load_file(&lmb_path) {
                (bindings_entries, controls_entries) = parse_lmb_controls_doc(&doc);
                loaded_path = Some(lmb_path.clone());
                tracing::info!(
                    path = %lmb_path.display(),
                    controls = controls_entries.len(),
                    bindings = bindings_entries.len(),
                    "loaded controls from lmb.toml"
                );
            } else {
                loaded_path = Some(lmb_path);
            }
        } else {
            let b_candidates = bindings_ini_candidates();
            for path in &b_candidates {
                if let Some(text) = read_controls(path) {
                    bindings_entries = parse_bindings_ini_entries(&text);
                    bindings_path = Some(path.clone());
                    tracing::info!(
                        path = %path.display(),
                        entries = bindings_entries.len(),
                        "loaded bindings.ini"
                    );
                    break;
                }
            }

            let candidates = controls_ini_candidates();
            for path in &candidates {
                tried.push(path.display().to_string());
                if let Some(text) = read_controls(path) {
                    controls_entries = parse_ini_text(&text);
                    raw_text = text;
                    loaded_path = Some(path.clone());
                    tracing::info!(
                        path = %path.display(),
                        entries = controls_entries.len(),
                        "loaded custom controls.ini"
                    );
                    break;
                }
            }
        }
        let mut custom = merge_bindings_and_controls(&bindings_entries, &controls_entries);
        if custom.is_empty() {
            tracing::warn!(
                searched = %tried.join("; "),
                "no controls.ini or bindings.ini found (default keybinds in use). To customise keys, edit bindings.ini or controls.ini in your Larp folder, or set LARP_CONTROLS_INI / LARP_BINDINGS_INI"
            );
        }

        apply_scalar_options_from(
            &custom,
            &mut sens,
            &mut invert_y,
            &mut wheel_inv,
            &mut auto_center,
            &mut keyboard_driving,
        );
        let enabled = controls_enabled(controls_mode(), &custom);
        if controls_mode() == ControlsMode::Mnk && !enabled {
            tracing::warn!(
                "mouse & keyboard disabled by `enabled = 0` in controls.ini despite LARP_CONTROLS=mnk (re-enable in F10 -> Controls or remove `enabled = 0`)"
            );
        }

        let on_off = |v: &str| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on");
        let env_f32 = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };
        let lmb_melee = custom
            .get("lmb_melee")
            .map(|v| on_off(v))
            .unwrap_or_else(|| std::env::var("LARP_LMB_MELEE").is_ok_and(|v| on_off(v.trim())));
        let ads_sens = custom
            .get("ads_sensitivity")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_ADS_SENS"))
            .unwrap_or(1.0)
            .clamp(0.1, 2.0);
        let walk_scale = custom
            .get("walk_scale")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_WALK_SCALE"))
            .unwrap_or(DEFAULT_WALK_SCALE)
            .clamp(0.1, 0.95);
        let flight_mouse = custom
            .get("flight_mouse")
            .map(|v| on_off(v))
            .unwrap_or_else(|| std::env::var("LARP_FLIGHT_MOUSE").is_ok_and(|v| on_off(v.trim())));
        let drag_range = custom
            .get("stick_drag_range")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| env_f32("LARP_STICK_DRAG_RANGE"))
            .unwrap_or(DEFAULT_DRAG_RANGE)
            .clamp(50.0, 5000.0);
        FLIGHT_MOUSE.store(flight_mouse, Ordering::Relaxed);
        DRAG_RANGE_BITS.store(drag_range.to_bits(), Ordering::Relaxed);
        LMB_MELEE.store(lmb_melee, Ordering::Relaxed);
        ADS_SENS_BITS.store(ads_sens.to_bits(), Ordering::Relaxed);
        WALK_SCALE_BITS.store(walk_scale.to_bits(), Ordering::Relaxed);
        PARTIAL_TRIGGER_BITS.store(partial_trigger_level_from(&custom).to_bits(), Ordering::Relaxed);

        // If `lmb.toml` / `controls.ini` names a built-in preset (`vodka`, `classic`) without
        // enumerating every binding key, seed missing bindings from that preset first.
        if let Some(named_profile) = custom.get("profile").and_then(|v| Profile::parse(v)) {
            if !named_profile.preset().is_empty() {
                for &(k, v) in named_profile.preset() {
                    custom.entry(k.to_owned()).or_insert_with(|| v.to_owned());
                }
            }
        }
        let profile = infer_profile(&custom);
        let shift_toggle = custom
            .get("shift_sprint_toggle")
            .map(|v| on_off(v))
            .unwrap_or(profile == Profile::Vodka);
        SHIFT_SPRINT_TOGGLE_ENABLED.store(shift_toggle, Ordering::Relaxed);
        // A profile file from before a preset gained keys: take the new ones
        // (in memory, and in the text written on the next save).
        let filled = with_preset_additions(&custom, profile);
        if filled.len() != custom.len() {
            for &k in PRESET_ADDITIONS {
                if !custom.contains_key(k)
                    && let Some(v) = filled.get(k)
                {
                    raw_text = upsert_ini_key(&raw_text, k, &[], v);
                }
            }
            tracing::info!(
                profile = profile.as_str(),
                added = filled.len() - custom.len(),
                "controls profile: new preset bindings taken (puzzle drag, flight keys)"
            );
            custom = filled;
        }
        let bindings = Arc::new(build_bindings(&custom));
        if lmb_melee || ads_sens != 1.0 || !bindings.walk_vks.is_empty() {
            tracing::info!(
                lmb_melee,
                ads_sensitivity = ads_sens,
                walk_keys = ?bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>(),
                walk_scale,
                "mouse & keyboard extras on"
            );
        }
        if bindings.flight.any() || !bindings.left_drag_vks.is_empty() || !bindings.right_drag_vks.is_empty() {
            let names = |vks: &[u8]| vks.iter().map(|&vk| vk_name(vk)).collect::<Vec<_>>();
            tracing::info!(
                left_stick_drag = ?names(&bindings.left_drag_vks),
                right_stick_drag = ?names(&bindings.right_drag_vks),
                stick_drag_range = drag_range,
                flight_keys = bindings.flight.any(),
                flight_mouse,
                "mouse & keyboard: puzzle drag / pilot-seat flight keys"
            );
        }
        tracing::info!(
            sensitivity = sens,
            invert_y,
            wheel_invert = wheel_inv,
            binds = bindings.buttons.len(),
            profile = profile.as_str(),
            "mouse & keyboard config ready"
        );

        let save_path = loaded_path
            .or_else(|| {
                bindings_path
                    .as_deref()
                    .and_then(Path::parent)
                    .map(|dir| dir.join("controls.ini"))
            })
            .unwrap_or_else(default_controls_save_path);
        let live = LiveStore {
            path: save_path,
            bindings_path,
            raw_text,
            entries: custom,
            bindings,
            sens,
            invert_y,
            wheel_invert: wheel_inv,
            vehicle_auto_center: auto_center,
            keyboard_driving,
            enabled,
            profile,
            ephemeral_enabled: None,
            ephemeral_keyboard_driving: None,
            ephemeral_profile: None,
        };
        sync_atomics(&live);
        Mutex::new(live)
    });
    #[cfg(not(test))]
    spawn_binding_watcher();
    st
}

/// Returns the active bindings snapshot (cached per thread via `CONFIG_REV` so
/// the 8 ms poll never contends on `store()` unless settings were edited).
fn load_config() -> Arc<Bindings> {
    if !STORE_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Ordering::Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Arc::clone(b);
        }
        let guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard.bindings);
        let cur_rev = CONFIG_REV.load(Ordering::Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        b
    })
}

fn mutate_in_memory(f: impl FnOnce(&mut LiveStore)) {
    let disabled = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let was_enabled = guard.effective_enabled();
        f(&mut guard);
        guard.rebuild_bindings();
        sync_atomics(&guard);
        was_enabled && !guard.effective_enabled()
    };
    if disabled {
        clear_latched_input();
    }
}

fn mutate_and_save(f: impl FnOnce(&mut LiveStore)) -> Result<PathBuf, String> {
    let (path, text, disabled, lmb_snapshot) = {
        let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
        let was_enabled = guard.effective_enabled();
        f(&mut guard);
        guard.rebuild_bindings();
        sync_atomics(&guard);
        // Serialize ONLY the persisted fields (`enabled`, `keyboard_driving`, `profile`, `entries`,
        // `raw_text`) so ephemeral inbox overrides can never leak to `lmb.toml` or `controls.ini`.
        let snap = crate::settings::lmb_config::active_path().map(|p| {
            (
                p,
                guard.enabled,
                guard.keyboard_driving,
                guard.sens,
                guard.invert_y,
                guard.wheel_invert,
                guard.vehicle_auto_center.ini_value(),
                guard.profile.as_str(),
                guard.entries.clone(),
            )
        });
        (
            guard.path.clone(),
            guard.raw_text.clone(),
            was_enabled && !guard.effective_enabled(),
            snap,
        )
    };
    if disabled {
        clear_latched_input();
    }
    let res = if let Some((lmb_path, enabled, kb_driving, sens, invert_y, wheel_inv, auto_center, profile, entries)) = lmb_snapshot {
        crate::settings::lmb_config::update_atomic(&lmb_path, |doc| {
            use crate::settings::lmb_config::{LmbValue, set_control_entry};
            doc.set("controls", "kbm_enabled", LmbValue::Bool(enabled));
            doc.set("controls", "keyboard_driving", LmbValue::Bool(kb_driving));
            doc.set("controls", "sensitivity", LmbValue::Float(f64::from(sens)));
            doc.set("controls", "invert_y", LmbValue::Bool(invert_y));
            doc.set("controls", "wheel_invert", LmbValue::Bool(wheel_inv));
            doc.set("controls", "vehicle_auto_center", LmbValue::Str(auto_center.to_owned()));
            set_control_entry(doc, "preset", Some(profile));
            doc.set("controls", "bindings_rev", LmbValue::Int(LMB_CONTROLS_BINDINGS_REV));
            // Clear stale `[controls.bindings]` entries before writing the live set so
            // switching presets or single-key rebinds cannot leave behind old keys that
            // shadow or revert bindings on the next watcher reload (#288, #274).
            doc.clear_section("controls.bindings");
            for (k, v) in &entries {
                if !matches!(
                    k.as_str(),
                    "enabled" | "kbm_enabled" | "keyboard_driving" | "sensitivity" | "mouse_sensitivity"
                        | "invert_y" | "wheel_invert" | "vehicle_auto_center" | "profile" | "preset"
                        | "native_aim" | "menu_mouse" | "shift_sprint_toggle" | "bindings_rev"
                ) {
                    doc.set("controls.bindings", k, LmbValue::Str(v.clone()));
                }
            }
        })
        .map(|()| lmb_path)
        .map_err(|e| e.to_string())
    } else {
        save_atomic(&path, &text)
            .map(|()| path)
            .map_err(|e| e.to_string())
    };
    if res.is_ok() {
        CONFIG_REV.fetch_add(1, Ordering::Release);
    }
    res
}

pub(crate) fn controls_path() -> PathBuf {
    store().lock().unwrap_or_else(|e| e.into_inner()).path.clone()
}

pub(crate) fn set_capturing_rebind(capturing: bool) {
    REBIND_CAPTURING.store(capturing, Ordering::Relaxed);
    REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::Relaxed) {
        0 => None,
        vk => Some(vk),
    }
}

pub(crate) fn live_enabled() -> bool {
    mnk_preferred()
}

pub(crate) fn set_live_enabled(on: bool) -> Result<PathBuf, String> {
    if controls_mode() == ControlsMode::Pad {
        return Err("fixed by LARP_CONTROLS=pad".to_owned());
    }
    mutate_and_save(|s| {
        s.ephemeral_enabled = None;
        s.enabled = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("enabled".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
    })
}

/// Session-only KBM toggle for `LARP_SETTINGS_INBOX` (`@persist = false`): updates live
/// atomics/bindings in memory without mutating persisted fields or touching `lmb.toml`/`controls.ini`.
pub(crate) fn set_live_enabled_ephemeral(on: bool) -> Result<(), String> {
    if controls_mode() == ControlsMode::Pad {
        return Err("fixed by LARP_CONTROLS=pad".to_owned());
    }
    mutate_in_memory(|s| {
        s.ephemeral_enabled = Some(on);
    });
    Ok(())
}

pub(crate) fn set_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = sens.clamp(MIN_SENS, MAX_SENS);
    mutate_and_save(|s| {
        s.sens = clamped;
        let val = format!("{clamped:.2}");
        s.entries.insert("sensitivity".to_owned(), val.clone());
        s.entries.remove("mouse_sensitivity");
        s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
    })
}

pub(crate) fn adjust_sensitivity(factor: f32) -> f32 {
    let cur = look_sensitivity();
    let next = (cur * factor).clamp(MIN_SENS, MAX_SENS);
    let _ = set_sensitivity(next);
    next
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.invert_y = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("invert_y".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
    })
}

pub(crate) fn wheel_invert() -> bool {
    let _ = load_config();
    WHEEL_INVERT.load(Ordering::Relaxed)
}

pub(crate) fn set_wheel_invert(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.wheel_invert = on;
        let val = if on { "1" } else { "0" };
        s.entries.insert("wheel_invert".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
    })
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.vehicle_auto_center = mode;
        let val = mode.ini_value();
        s.entries
            .insert("vehicle_auto_center".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
    })
}

/// Saves whether W/S should drive the vehicle throttle and brake.
pub(crate) fn set_keyboard_driving(on: bool) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.ephemeral_keyboard_driving = None;
        s.keyboard_driving = on;
        let val = if on { "1" } else { "0" };
        s.entries
            .insert("keyboard_driving".to_owned(), val.to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_driving", &[], val);
    })
}

/// Session-only keyboard driving toggle for `LARP_SETTINGS_INBOX` (`@persist = false`).
pub(crate) fn set_keyboard_driving_ephemeral(on: bool) {
    mutate_in_memory(|s| {
        s.ephemeral_keyboard_driving = Some(on);
    });
}

pub(crate) fn format_binding(control_key: &str) -> String {
    let guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let pedals = match control_key {
        "vehicle_throttle" => Some(&guard.bindings.vehicle_throttle),
        "vehicle_brake" => Some(&guard.bindings.vehicle_brake),
        _ => None,
    };
    if let Some(keys) = pedals {
        let names: Vec<_> = keys.iter().copied().filter(|&vk| vk != 0).map(vk_name).collect();
        return if names.is_empty() { "(unbound)".to_owned() } else { names.join(", ") };
    }
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    let lookup = lookup_order(meta)
        .into_iter()
        .find_map(|k| guard.entries.get(k));
    match lookup {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                "(unbound)".to_owned()
            } else {
                let names: Vec<String> = trimmed
                    .split(',')
                    .filter_map(|p| parse_vk(p.trim()).map(vk_name))
                    .collect();
                if names.is_empty() {
                    meta.default_text.to_owned()
                } else {
                    names.join(", ")
                }
            }
        }
        None if meta.key == "walk" => {
            let names: Vec<String> = guard.bindings.walk_vks.iter().map(|&vk| vk_name(vk)).collect();
            if names.is_empty() { "(unbound)".to_owned() } else { names.join(", ") }
        }
        None if meta.default_text == "none" => "(unbound)".to_owned(),
        None => meta.default_text.to_owned(),
    }
}

pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = mutate_and_save(|s| {
        rebind_entries(&mut s.entries, &mut s.raw_text, meta, vk);
        mark_custom(s);
    })?;
    Ok((name, path))
}

fn rebind_entries(
    entries: &mut HashMap<String, String>,
    raw_text: &mut String,
    meta: &ControlMeta,
    vk: u8,
) {
    for (other, rest) in duplicate_binds(entries, meta.key, vk) {
        write_binding(entries, raw_text, other, &rest);
    }
    write_binding(entries, raw_text, meta, &vk_name(vk));
}

fn set_binding_entry(s: &mut LiveStore, meta: &ControlMeta, text: &str) {
    write_binding(&mut s.entries, &mut s.raw_text, meta, text);
}

fn write_binding(
    entries: &mut HashMap<String, String>,
    raw_text: &mut String,
    meta: &ControlMeta,
    text: &str,
) {
    for &alias in meta.aliases {
        entries.remove(alias);
    }
    entries.insert(meta.key.to_owned(), text.to_owned());
    *raw_text = upsert_ini_key(raw_text, meta.key, meta.aliases, text);
}

const fn hidden_bind(key: &'static str, default_text: &'static str) -> ControlMeta {
    ControlMeta {
        key,
        aliases: &[],
        label: "",
        about: "",
        default_text,
    }
}

const HIDDEN_BINDS: &[ControlMeta] = &[
    hidden_bind("melee", "none"),
    hidden_bind("confirm", "Enter"),
    hidden_bind("cancel", "Backspace"),
    hidden_bind("pause", "P"),
    hidden_bind("map", "M"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum BindContext {
    General,
    Driving,
    Flight,
}

fn bind_context(control_key: &str) -> BindContext {
    match control_key {
        "handbrake" | "horn" | "radio_wheel" | "headlights" | "vehicle_throttle" | "vehicle_brake" => BindContext::Driving,
        key if key.starts_with("flight_") => BindContext::Flight,
        _ => BindContext::General,
    }
}

const VEHICLE_ONLY_BINDS: &[&[&str]] = &[
    &["horn", "input_veh_horn"],
    &["radio_wheel"],
    &["headlights", "input_veh_headlight_next"],
    &[
        "input_veh_accelerate",
        "input_veh_car_accelerate",
        "vehicle_throttle",
    ],
    &["input_veh_brake", "input_veh_car_brake", "vehicle_brake"],
];

fn is_dual_use_wheel_control(key: &str) -> bool {
    matches!(
        key,
        "interact"
            | "enter_vehicle"
            | "look_behind"
            | "weapon_wheel"
            | "cover"
            | "reload"
            | "crouch"
            | "view"
            | "dpad_up"
            | "dpad_down"
            | "dpad_left"
            | "dpad_right"
    )
}

const SINGLE_KEY_CONTROLS: &[&str] = &[
    "move_up",
    "move_down",
    "move_left",
    "move_right",
    "shoot_key",
    "aim_key",
    "handbrake",
    "right_stick_mouse",
];

fn parse_rebind_vks(text: &str) -> Vec<u8> {
    let mut vks = Vec::new();
    for vk in text
        .split(',')
        .filter_map(|part| parse_vk(part.trim()))
        .map(normalize_rebind_vk)
    {
        if !vks.contains(&vk) {
            vks.push(vk);
        }
    }
    vks
}

fn lookup_order(meta: &ControlMeta) -> Vec<&'static str> {
    let key = std::iter::once(meta.key);
    if matches!(meta.key, "menu" | "view" | "partial_trigger") {
        key.chain(meta.aliases.iter().copied()).collect()
    } else {
        meta.aliases.iter().copied().chain(key).collect()
    }
}

fn effective_vks(entries: &HashMap<String, String>, meta: &ControlMeta) -> Vec<u8> {
    let inherited = |move_key| {
        let movement = CONTROLS.iter().find(|m| m.key == move_key).expect("movement binding");
        effective_vks(entries, movement)
    };
    let unbound =
        |text: &str| text.eq_ignore_ascii_case("none") || text.eq_ignore_ascii_case("unbound");
    let mut vks = lookup_order(meta)
        .into_iter()
        .filter_map(|name| entries.get(name).map(|raw| raw.trim()))
        .find_map(|text| {
            if unbound(text) {
                Some(Vec::new())
            } else {
                Some(parse_rebind_vks(text)).filter(|vks| !vks.is_empty())
            }
        })
        .unwrap_or_else(|| match meta.key {
            "vehicle_throttle" => inherited("move_up"),
            "vehicle_brake" => inherited("move_down"),
            _ => parse_rebind_vks(meta.default_text),
        });
    if SINGLE_KEY_CONTROLS.contains(&meta.key) {
        vks.truncate(1);
    }
    vks
}

fn writes_vk(entries: &HashMap<String, String>, meta: &ControlMeta, vk: u8) -> bool {
    lookup_order(meta)
        .into_iter()
        .filter_map(|name| entries.get(name))
        .any(|raw| parse_rebind_vks(raw).contains(&vk))
}

fn duplicate_binds(
    entries: &HashMap<String, String>,
    control_key: &str,
    vk: u8,
) -> Vec<(&'static ControlMeta, String)> {
    let context = bind_context(control_key);
    let shares_the_wheel = |key: &str| {
        vk == 0x20
            && ((control_key == "handbrake" && is_dual_use_wheel_control(key))
                || (key == "handbrake" && is_dual_use_wheel_control(control_key)))
    };
    CONTROLS
        .iter()
        .chain(HIDDEN_BINDS)
        .filter(|m| {
            m.key != control_key && (bind_context(m.key) == context || shares_the_wheel(m.key))
        })
        .filter_map(|m| {
            let vks = effective_vks(entries, m);
            if !vks.contains(&vk) && !writes_vk(entries, m, vk) {
                return None;
            }
            let rest: Vec<String> = vks.into_iter().filter(|&k| k != vk).map(vk_name).collect();
            Some((m, if rest.is_empty() { "none".to_owned() } else { rest.join(", ") }))
        })
        .collect()
}

pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        set_binding_entry(s, meta, "none");
        mark_custom(s);
    })
}

/// The key text of a control as the F10 Controls tab has it now, for the
/// settings export: key names joined by `, `, or `none` when unbound.
pub(crate) fn binding_text(control_key: &str) -> Option<String> {
    let shown = format_binding(control_key);
    match shown.as_str() {
        "(unknown)" => None,
        "(unbound)" => Some("none".to_owned()),
        _ => Some(shown),
    }
}

/// A key text from a settings file checked and written the way the file
/// keeps it: each key name known (`none` for unbound), none otherwise.
pub(crate) fn clean_binding(text: &str) -> Option<String> {
    let t = text.trim();
    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("unbound") {
        return Some("none".to_owned());
    }
    let names: Option<Vec<String>> = t.split(',').map(|p| parse_vk(p.trim()).map(vk_name)).collect();
    names.filter(|n| !n.is_empty()).map(|n| n.join(", "))
}

/// What a settings import changes in `controls.ini` (the F10 Controls tab's
/// own values, each checked by the caller); every part is optional.
#[derive(Default)]
pub(crate) struct ControlsImport {
    pub(crate) profile: Option<Profile>,
    pub(crate) enabled: Option<bool>,
    pub(crate) sensitivity: Option<f32>,
    pub(crate) invert_y: Option<bool>,
    pub(crate) wheel_invert: Option<bool>,
    pub(crate) vehicle_auto_center: Option<AutoCenterMode>,
    pub(crate) keyboard_driving: Option<bool>,
    /// Control key (`CONTROLS`) and its key text (`clean_binding`'s).
    pub(crate) binds: Vec<(&'static str, String)>,
}

impl ControlsImport {
    /// How many values it sets.
    pub(crate) fn count(&self) -> usize {
        [
            self.profile.is_some(),
            self.enabled.is_some(),
            self.sensitivity.is_some(),
            self.invert_y.is_some(),
            self.wheel_invert.is_some(),
            self.vehicle_auto_center.is_some(),
            self.keyboard_driving.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count()
            + self.binds.len()
    }
}

/// Applies the import live and saves `controls.ini` once. A profile other
/// than Custom replaces every binding first; the listed bindings come after
/// and make the profile Custom.
pub(crate) fn import_controls(c: &ControlsImport) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        if let Some(p) = c.profile {
            apply_profile_to(&mut s.raw_text, &mut s.entries, p);
            s.profile = p;
        }
        if let Some(on) = c.enabled
            && controls_mode() != ControlsMode::Pad
        {
            s.enabled = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("enabled".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "enabled", &[], val);
        }
        if let Some(sens) = c.sensitivity {
            let clamped = sens.clamp(MIN_SENS, MAX_SENS);
            s.sens = clamped;
            let val = format!("{clamped:.2}");
            s.entries.insert("sensitivity".to_owned(), val.clone());
            s.entries.remove("mouse_sensitivity");
            s.raw_text = upsert_ini_key(&s.raw_text, "sensitivity", &["mouse_sensitivity"], &val);
        }
        if let Some(on) = c.invert_y {
            s.invert_y = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("invert_y".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "invert_y", &[], val);
        }
        if let Some(on) = c.wheel_invert {
            s.wheel_invert = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("wheel_invert".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "wheel_invert", &[], val);
        }
        if let Some(mode) = c.vehicle_auto_center {
            s.vehicle_auto_center = mode;
            let val = mode.ini_value();
            s.entries.insert("vehicle_auto_center".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "vehicle_auto_center", &[], val);
        }
        if let Some(on) = c.keyboard_driving {
            s.keyboard_driving = on;
            let val = if on { "1" } else { "0" };
            s.entries.insert("keyboard_driving".to_owned(), val.to_owned());
            s.raw_text = upsert_ini_key(&s.raw_text, "keyboard_driving", &[], val);
        }
        for (key, value) in &c.binds {
            let Some(meta) = CONTROLS.iter().find(|m| m.key == *key) else { continue };
            for &alias in meta.aliases {
                s.entries.remove(alias);
            }
            s.entries.insert(meta.key.to_owned(), value.clone());
            s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, value);
        }
        if !c.binds.is_empty() {
            mark_custom(s);
        }
    })
}

/// A set of key & mouse bindings the F10 Controls tab can switch between.
///
/// `Modern` is the built-in layout (a file without binding keys); `Classic` is the
/// classic PC action-game layout (`CLASSIC_PRESET`); `Custom` is whatever the file
/// says, and is what any single rebind, clear or hand-edit turns the profile into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Modern,
    Vodka,
    Classic,
    Custom,
}

impl Profile {
    pub(crate) const ALL: [Profile; 4] = [Profile::Modern, Profile::Vodka, Profile::Classic, Profile::Custom];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Profile::Modern => "modern",
            Profile::Vodka => "vodka",
            Profile::Classic => "classic",
            Profile::Custom => "custom",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Profile::Modern => "Modern PC (default)",
            Profile::Vodka => "Vodka PC (F=Car, E=Action, Alt=Half-Trigger)",
            Profile::Classic => "Classic PC",
            Profile::Custom => "Custom",
        }
    }

    pub(crate) fn parse(text: &str) -> Option<Profile> {
        match text.trim().to_ascii_lowercase().as_str() {
            "modern" | "default" => Some(Profile::Modern),
            "vodka" => Some(Profile::Vodka),
            "classic" => Some(Profile::Classic),
            "custom" => Some(Profile::Custom),
            _ => None,
        }
    }

    /// The `controls.ini` entries the profile sets (every binding key it does
    /// not list is unbound from the file, i.e. at the built-in default).
    fn preset(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Profile::Vodka => VODKA_PRESET,
            Profile::Classic => CLASSIC_PRESET,
            Profile::Modern | Profile::Custom => &[],
        }
    }
}

/// Vodka PC controls layout: `Y = F` (enter/exit vehicle without melee-kicking cars),
/// `X = E` (interact/action), `B = Ctrl, Backspace` (crouch/back/phone exit),
/// Shift walk/run/sprint toggle, and `Alt` Half-Trigger (~50% RT/LT for gym/drill minigames).
const VODKA_PRESET: &[(&str, &str)] = &[
    ("move_up", "W"),
    ("move_down", "S"),
    ("move_left", "A"),
    ("move_right", "D"),
    ("walk", "G"),
    ("sprint", "SPACE"),
    // X = E (Interact / Action)
    ("jump", "E"),
    // LS = Shift (Walk/Run/Sprint toggle)
    ("crouch", "SHIFT"),
    // B = Ctrl, Backspace (Crouch / Cancel / Exit Phone)
    ("reload", "CTRL, BACKSPACE"),
    // Y = F (Enter / Exit Vehicle)
    ("enter_vehicle", "F"),
    ("interact", "none"),
    ("weapon_wheel", "TAB"),
    ("cover", "Q"),
    ("look_behind", "C"),
    ("focus", "CAPSLOCK"),
    ("confirm", "ENTER"),
    ("cancel", "BACKSPACE"),
    ("view", "V, M"),
    ("menu", "ESC"),
    ("pause", "P"),
    ("map", "none"),
    ("dpad_up", "UP, T"),
    ("dpad_down", "DOWN"),
    ("dpad_left", "LEFT"),
    ("dpad_right", "RIGHT"),
    ("aim_key", "Z"),
    ("shoot_key", "X"),
    ("handbrake", "SPACE"),
    // Half-Trigger on Alt (~50% analog RT/LT pressure for gym & drill minigames)
    ("partial_trigger", "ALT"),
    ("right_stick_mouse", "none"),
    ("horn", "G"),
    ("radio_wheel", "Q"),
    ("headlights", "H"),
    ("left_stick_drag", "MOUSE4"),
    ("right_stick_drag", "MOUSE5"),
    ("flight_throttle_up", "NUMADD"),
    ("flight_throttle_down", "NUMSUBTRACT"),
    ("flight_yaw_left", "Q, NUM7"),
    ("flight_yaw_right", "E, NUM9"),
    ("flight_pitch_down", "W, NUM8"),
    ("flight_pitch_up", "S, NUM5"),
    ("flight_roll_left", "A, NUM4"),
    ("flight_roll_right", "D, NUM6"),
    ("flight_fire", "SPACE, NUM0"),
    ("flight_gear", "G"),
];

/// The Classic PC layout, mapped onto the title's Default pad scheme.
///
/// `controls.ini` names follow the pad buttons (`sprint` is Xbox A, ...).
/// Under the title's Default pad scheme those buttons perform different actions
/// (A jumps, L3 sprints, B crouches, X is melee, Y interacts). This table binds
/// traditional PC keys to the ini names that emit the matching pad button.
const CLASSIC_PRESET: &[(&str, &str)] = &[
    ("move_up", "W"),
    ("move_down", "S"),
    ("move_left", "A"),
    ("move_right", "D"),
    ("walk", "G"),
    // Space -> A (jump / climb; handbrake in a vehicle): the ini's `sprint`.
    ("sprint", "SPACE"),
    // The ini's `jump` is X, which is melee in this game: Mouse3 / B.
    ("jump", "MOUSE3, B"),
    // Shift -> L3 (run). Not `sprint` (that is A).
    ("crouch", "SHIFT"),
    // Ctrl -> B (crouch / rest; headlights in a vehicle, superseded by headlights=H).
    ("reload", "CTRL"),
    // F / E -> Y (interact on foot, enter / exit vehicle).
    ("enter_vehicle", "F, E"),
    ("interact", "none"),
    ("weapon_wheel", "TAB"),
    ("cover", "Q"),
    ("look_behind", "C"),
    ("focus", "CAPSLOCK"),
    ("confirm", "ENTER"),
    ("cancel", "BACKSPACE"),
    ("view", "V, M"),
    ("menu", "ESC"),
    ("pause", "P"),
    ("map", "none"),
    ("dpad_up", "UP, T"),
    ("dpad_down", "DOWN"),
    ("dpad_left", "LEFT"),
    ("dpad_right", "RIGHT"),
    ("aim_key", "Z"),
    ("shoot_key", "X"),
    ("handbrake", "SPACE"),
    ("right_stick_mouse", "ALT"),
    ("horn", "G"),
    // Q in a vehicle -> D-pad Left (radio on foot; indicator / vehicle menu at the wheel).
    ("radio_wheel", "Q"),
    ("headlights", "H"),
    // Added after the profile shipped (see `PRESET_ADDITIONS`): puzzle drag
    // on the mouse's side buttons, and classic PC flight keys (pilot seat only).
    ("left_stick_drag", "MOUSE4"),
    ("right_stick_drag", "MOUSE5"),
    // The game's aircraft keys as upstream PR #482 defines them (WASD pitch / roll,
    // Q / E yaw, Space fire; LMB / RMB stay the throttle triggers), plus the
    // numpad as classic PC games have it (NumLock on). No key is bound twice.
    ("flight_throttle_up", "NUMADD"),
    ("flight_throttle_down", "NUMSUBTRACT"),
    ("flight_yaw_left", "Q, NUM7"),
    ("flight_yaw_right", "E, NUM9"),
    ("flight_pitch_down", "W, NUM8"),
    ("flight_pitch_up", "S, NUM5"),
    ("flight_roll_left", "A, NUM4"),
    ("flight_roll_right", "D, NUM6"),
    ("flight_fire", "SPACE, NUM0"),
    ("flight_gear", "G"),
];

/// Preset keys added after `profile = classic` files were already written. A
/// file that names the profile but not these keys is still that profile:
/// the missing keys take the preset's value (filled in at load, so the
/// Classic PC profile picks up new bindings without turning Custom).
const PRESET_ADDITIONS: &[&str] = &[
    "left_stick_drag",
    "right_stick_drag",
    "flight_throttle_up",
    "flight_throttle_down",
    "flight_yaw_left",
    "flight_yaw_right",
    "flight_pitch_down",
    "flight_pitch_up",
    "flight_roll_left",
    "flight_roll_right",
    "flight_fire",
    "flight_gear",
];

/// `entries` with every [`PRESET_ADDITIONS`] key it lacks set to `p`'s value.
fn with_preset_additions(entries: &HashMap<String, String>, p: Profile) -> HashMap<String, String> {
    let mut filled = entries.clone();
    for &(k, v) in p.preset() {
        if PRESET_ADDITIONS.contains(&k) && !filled.contains_key(k) {
            filled.insert(k.to_owned(), v.to_owned());
        }
    }
    filled
}

/// Every `controls.ini` key (and alias) that binds a key or mouse button.
fn binding_key_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    for m in CONTROLS {
        names.push(m.key);
        names.extend(m.aliases.iter().copied());
    }
    names.extend(HIDDEN_BINDS.iter().map(|m| m.key));
    names
}

/// `text` without the lines that set any of `names` (comments and the rest stay).
fn remove_ini_keys(text: &str, names: &[&str]) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let kept: Vec<&str> = text
        .trim_start_matches('\u{FEFF}')
        .lines()
        .filter(|raw_line| {
            let code = raw_line.split([';', '#']).next().unwrap_or("").trim();
            if code.is_empty() || code.starts_with('[') {
                return true;
            }
            match code.split_once('=') {
                Some((lhs, _)) => !names.iter().any(|n| lhs.trim().eq_ignore_ascii_case(n)),
                None => true,
            }
        })
        .collect();
    let mut joined = kept.join(eol);
    if !joined.is_empty() {
        joined.push_str(eol);
    }
    joined
}

/// The profile a file's entries stand for. `profile = ...` is believed only
/// while the bindings still match it; a file without the key (every file
/// from before profiles) is the Modern PC default when it binds nothing,
/// Classic PC when it holds exactly that layout, and Custom otherwise.
fn normalize_bindings_for_profile_match(mut b: Bindings) -> Bindings {
    for (vk, _) in &mut b.buttons {
        *vk = normalize_rebind_vk(*vk);
    }
    for vk in &mut b.partial_trigger_vks {
        *vk = normalize_rebind_vk(*vk);
    }
    for vk in &mut b.focus_vks {
        *vk = normalize_rebind_vk(*vk);
    }
    for vk in &mut b.walk_vks {
        *vk = normalize_rebind_vk(*vk);
    }
    b.left_trigger_vk = normalize_rebind_vk(b.left_trigger_vk);
    b.right_trigger_vk = normalize_rebind_vk(b.right_trigger_vk);
    b.handbrake_vk = normalize_rebind_vk(b.handbrake_vk);
    b.right_stick_mouse_vk = normalize_rebind_vk(b.right_stick_mouse_vk);
    b
}

fn infer_profile(entries: &HashMap<String, String>) -> Profile {
    let matches = |p: Profile| {
        let preset: HashMap<String, String> = p
            .preset()
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        normalize_bindings_for_profile_match(build_bindings(&preset))
            == normalize_bindings_for_profile_match(build_bindings(&with_preset_additions(entries, p)))
    };
    match entries.get("profile").and_then(|v| Profile::parse(v)) {
        Some(Profile::Custom) => Profile::Custom,
        Some(p) => {
            if matches(p) {
                p
            } else {
                Profile::Custom
            }
        }
        None => [Profile::Modern, Profile::Vodka, Profile::Classic]
            .into_iter()
            .find(|&p| matches(p))
            .unwrap_or(Profile::Custom),
    }
}

fn set_profile_entry(s: &mut LiveStore, p: Profile) {
    s.profile = p;
    s.entries.insert("profile".to_owned(), p.as_str().to_owned());
    s.raw_text = upsert_ini_key(&s.raw_text, "profile", &[], p.as_str());
}

/// Any edit of a single binding makes the profile Custom.
fn mark_custom(s: &mut LiveStore) {
    apply_profile_to(&mut s.raw_text, &mut s.entries, Profile::Custom);
    s.profile = Profile::Custom;
}

/// Makes `p` the active profile in the file's text and entries: a preset
/// replaces every binding (options such as sensitivity stay), Custom only
/// names the bindings as they are.
fn apply_profile_to(raw_text: &mut String, entries: &mut HashMap<String, String>, p: Profile) {
    if p != Profile::Custom {
        let names = binding_key_names();
        *raw_text = remove_ini_keys(raw_text, &names);
        entries.retain(|k, _| !names.contains(&k.as_str()));
        for &(k, v) in p.preset() {
            entries.insert(k.to_owned(), v.to_owned());
            *raw_text = upsert_ini_key(raw_text, k, &[], v);
        }
    } else if parse_ini_text(raw_text)
        .get("profile")
        .and_then(|v| Profile::parse(v))
        .is_some_and(|p| p != Profile::Custom)
    {
        entries.insert("inherit_bindings".to_owned(), "0".to_owned());
        *raw_text = upsert_ini_key(raw_text, "inherit_bindings", &[], "0");
    }
    entries.insert("profile".to_owned(), p.as_str().to_owned());
    *raw_text = upsert_ini_key(raw_text, "profile", &[], p.as_str());
}

/// The active profile (reflecting any active session-only override).
pub(crate) fn profile() -> Profile {
    store().lock().unwrap_or_else(|e| e.into_inner()).effective_profile()
}

/// Switches to profile `p` and saves `controls.ini`.
pub(crate) fn set_profile(p: Profile) -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.ephemeral_profile = None;
        apply_profile_to(&mut s.raw_text, &mut s.entries, p);
        s.profile = p;
    })
}

/// Session-only profile switch for `LARP_SETTINGS_INBOX` (`@persist = false`).
pub(crate) fn set_profile_ephemeral(p: Profile) {
    mutate_in_memory(|s| {
        s.ephemeral_profile = Some(p);
    });
}

#[cfg(test)]
pub(crate) fn clear_ephemeral_overrides_for_test() {
    mutate_in_memory(|s| {
        s.ephemeral_enabled = None;
        s.ephemeral_keyboard_driving = None;
        s.ephemeral_profile = None;
    });
}

fn default_controls_ini_text(keyboard_driving: bool) -> String {
    let mut lines = vec![
        "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)".to_owned(),
        "enabled = 1".to_owned(),
        "sensitivity = 1.00".to_owned(),
        "invert_y = 0".to_owned(),
        "wheel_invert = 0".to_owned(),
        "vehicle_auto_center = 1".to_owned(),
        format!(
            "keyboard_driving = {}",
            if keyboard_driving { "1" } else { "0" }
        ),
    ];
    for m in CONTROLS.iter().filter(|m| m.default_text != "none") {
        lines.push(format!("{} = {}", m.key, m.default_text));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        s.raw_text = default_controls_ini_text(s.keyboard_driving);
        s.entries = parse_ini_text(&s.raw_text);
        s.sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
        set_profile_entry(s, Profile::Modern);
    })
}

pub(crate) fn reset_standard_fps() -> Result<PathBuf, String> {
    mutate_and_save(|s| {
        let mut text = default_controls_ini_text(s.keyboard_driving);
        text = upsert_ini_key(&text, "crouch", &["ls"], "Shift");
        text = upsert_ini_key(&text, "sprint", &["a"], "Ctrl");
        s.raw_text = text;
        s.entries = parse_ini_text(&s.raw_text);
        s.sens = 1.0;
        s.invert_y = false;
        s.wheel_invert = false;
        s.vehicle_auto_center = AutoCenterMode::On;
        s.enabled = controls_mode() != ControlsMode::Pad;
        set_profile_entry(s, Profile::Custom);
    })
}

/// The keys mouse & keyboard binds to each gamepad control (`controls.ini`,
/// or the defaults), first choice first: what the key-cap prompts show
/// (`larp_game::prompts::use_bound_keys`). The right stick's directions are
/// the mouse and are left out, so their prompts keep the stick's picture.
pub fn bound_keys() -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

fn bound_keys_of(cfg: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    // Virtual keys of the mouse buttons, as `prompts::key_label` names them.
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    // In the order `load_config` binds them, which puts a control's named
    // action (sprint, enter_vehicle, interact, ...) before its extra keys.
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let one = |vk: u8| if vk != 0 { vec![vk] } else { Vec::new() };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (C::LeftShoulder, then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1)),
        (C::RightShoulder, then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2)),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        // The mouse buttons are the triggers first (`mnk_pad`): aim and shoot.
        (C::LeftTrigger, then(vec![VK_RBUTTON], &[cfg.left_trigger_vk])),
        (C::RightTrigger, then(vec![VK_LBUTTON], &[cfg.right_trigger_vk])),
        (C::LeftStickUp, one(cfg.move_up)),
        (C::LeftStickDown, one(cfg.move_down)),
        (C::LeftStickLeft, one(cfg.move_left)),
        (C::LeftStickRight, one(cfg.move_right)),
    ]
}

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

pub(super) fn discard_motion() {
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    WHEEL_ACCUM.store(0, Ordering::Relaxed);
    PARTIAL_KEYS_HELD.store(0, Ordering::Relaxed);
    // F10 / other blocked input stops calling `mnk_pad`, which is what
    // otherwise clears this. Leave it set and the F10 Controls row (and
    // `[` / `]` adjustment) would read the ADS-scaled sensitivity.
    ARMED_AIMING.store(false, Ordering::Relaxed);
    crate::mousehook::clear_motion();
    if let Ok(mut d) = DRAG.lock() {
        *d = DragSticks::default();
    }
    let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
    f.vx = 0.0;
    f.vy = 0.0;
    f.last = None;
    f.last_motion = None;
}

/// Clears latched mouse buttons, drag sticks, raw motion, and right-stick
/// override WITHOUT releasing mouse capture. Used on mixed-input pad hand-offs
/// while M&K remains enabled so returning to mouse look works immediately
/// without needing an eaten left click (#66).
pub(super) fn clear_latched_state() {
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
    RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
    discard_motion();
}

/// Immediately clears all latched mouse buttons, drag sticks, raw motion,
/// right-stick override, and OS cursor clip/capture when M&K is actually
/// disabled (#86).
pub(super) fn clear_latched_input() {
    MAP_RELEASED.store(false, Ordering::Relaxed);
    crate::mapmouse::on_focus_lost();
    #[cfg(windows)]
    {
        if CAPTURED.swap(false, Ordering::Relaxed) {
            NEED_CURSOR_SYNC.store(true, Ordering::Relaxed);
            // SAFETY: unclipping the cursor is process-wide and safe from any thread.
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::ClipCursor(std::ptr::null());
            }
        }
    }
    #[cfg(not(windows))]
    CAPTURED.store(false, Ordering::Relaxed);
    clear_latched_state();
}

/// Whether key `vk` should switch mixed-input ownership back to KB+M (#66).
///
/// Movement keys (WASD / configured `move_*`) switch even while continuously
/// held; other bound game keys (or any key under TrueKeys) only switch on a
/// fresh press edge so a continuously held non-movement key (e.g. push-to-talk)
/// never flaps the input source back to KB+M whenever the pad momentarily idles.
pub(super) fn triggers_kbm_switch(vk: u8, newly_pressed: bool, truekeys: bool) -> bool {
    let cfg = load_config();
    if vk == cfg.move_up || vk == cfg.move_down || vk == cfg.move_left || vk == cfg.move_right {
        return true;
    }
    if !newly_pressed {
        return false;
    }
    if truekeys {
        return true;
    }
    cfg.presses_pad(vk, SeatContext::default())
        || (cfg.handbrake_vk != 0 && vk == cfg.handbrake_vk)
        || cfg.vehicle_pedal_keys().any(|bound| vk_matches(bound, vk))
        || cfg.horn_vks.contains(&vk)
        || cfg.radio_vks.contains(&vk)
        || cfg.headlights_vks.contains(&vk)
        || cfg.walk_vks.contains(&vk)
}

#[cfg(test)]
pub(super) fn set_captured_for_test(captured: bool) {
    CAPTURED.store(captured, Ordering::Relaxed);
    #[cfg(windows)]
    NEED_CURSOR_SYNC.store(false, Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn feed_mouse_for_test(left_button: bool, dx: i32) {
    MOUSE_BUTTONS.store(if left_button { MB_LEFT } else { 0 }, Ordering::Relaxed);
    RAW_DX.store(dx, Ordering::Relaxed);
}

#[cfg(all(test, windows))]
pub(super) fn take_need_cursor_sync_for_test() -> bool {
    NEED_CURSOR_SYNC.swap(false, Ordering::Relaxed)
}

/// The saved look sensitivity (`controls.ini` `sensitivity`, `LARP_MOUSE_SENS`;
/// 1.0 by default). Used by F10 Controls and the `[` / `]` adjustment; this is
/// never multiplied by `ads_sensitivity`.
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Runtime camera look: `look_sensitivity()` times `ads_sensitivity` while
/// aiming a weapon. Used by `mnk_pad` and the direct mouse camera.
pub fn camera_look_sensitivity() -> f32 {
    effective_look_sensitivity(
        look_sensitivity(),
        ads_multiplier(),
        ARMED_AIMING.load(Ordering::Relaxed),
    )
}

/// `base`, times `ads_mult` while aiming a weapon (`ads_sensitivity`).
fn effective_look_sensitivity(base: f32, ads_mult: f32, armed_aiming: bool) -> f32 {
    if armed_aiming { (base * ads_mult).max(0.01) } else { base.max(0.01) }
}

fn ads_multiplier() -> f32 {
    match ADS_SENS_BITS.load(Ordering::Relaxed) {
        0 => 1.0,
        bits => f32::from_bits(bits).clamp(0.1, 2.0),
    }
}

/// Whether the weapon-aware extras (`lmb_melee`, `ads_sensitivity`) want the
/// equipped weapon read (`crate::vehicle::install`).
pub fn weapon_read_wanted() -> bool {
    let _ = load_config();
    LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0
}

/// On foot and unarmed, LMB also presses X (melee) when `lmb_melee` is on.
/// Unknown weapon state: nothing, so hip fire never reloads.
fn apply_lmb_melee(on_foot: bool, wheel_open: bool, mb: u32, enabled: bool, unarmed: Option<bool>, buttons: &mut u32) {
    if enabled && on_foot && !wheel_open && mb & MB_LEFT != 0 && unarmed == Some(true) {
        *buttons |= X;
    }
}

/// The left stick shortened to `scale` (its direction kept) while walking.
fn walk_stick(x: f32, y: f32, scale: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len <= 0.001 {
        return (x, y);
    }
    (x / len * scale, y / len * scale)
}

/// Vehicle camera auto-center mode (`vehicle_auto_center`, `LARP_VEHICLE_AUTO_CENTER`).
pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

/// Whether the title's vehicle camera auto-center is enabled (`on` or `auto`).
pub fn vehicle_auto_center() -> bool {
    vehicle_auto_center_mode() != AutoCenterMode::Off
}

/// Whether keyboard driving is asked for (`keyboard_driving`,
/// `LARP_KEYBOARD_DRIVING`; off by default). `crate::vehicle::keyboard_driving`
/// says whether it is on.
pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Whether any pilot-seat flight key is bound (`flight_*` / `flight_gear`):
/// `crate::vehicle` then reads where the player sits.
pub fn flight_keys_wanted() -> bool {
    mnk_enabled() && load_config().flight.any()
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}

/// Thread ID of the title's Win32 window procedure (`0` if not yet seen).
pub fn wndproc_tid() -> u32 {
    WNDPROC_TID.load(Ordering::Relaxed)
}

/// Whether the dedicated high-priority Raw Input thread is enabled (`LARP_RAWINPUT_THREAD`,
/// default ON; set `0`/`off`/`false` to fall back to title-window `WM_INPUT`).
fn rawinput_thread_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RAWINPUT_THREAD")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Processes a single `WM_INPUT` message (`lparam` = `HRAWINPUT`) and accumulates
/// relative mouse deltas into `RAW_DX`/`RAW_DY` and `mousehook::add_motion`.
#[cfg(windows)]
fn process_raw_input_lparam(lparam: isize) {
    if super::script::physical_input_locked() {
        return;
    }
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    if !CAPTURED.load(Ordering::Acquire) {
        return;
    }
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            raw.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got != u32::MAX {
        let raw = unsafe { raw.assume_init() };
        if raw.header.dwType == RIM_TYPEMOUSE as u32 {
            let m = unsafe { raw.data.mouse };
            if (m.usFlags & 1) == 0 && (m.lLastX != 0 || m.lLastY != 0) {
                if !mnk_enabled() {
                    return;
                }
                if m.lLastX.saturating_abs().saturating_add(m.lLastY.saturating_abs()) >= 4 {
                    super::note_kbm_activity();
                }
                RAW_DX.fetch_add(m.lLastX, Ordering::Relaxed);
                RAW_DY.fetch_add(m.lLastY, Ordering::Relaxed);
                crate::vehicle::note_mouse_motion();
                if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
                    crate::mousehook::add_motion(m.lLastX, m.lLastY);
                }
            }
        }
    }
}

#[cfg(windows)]
unsafe extern "system" fn raw_input_sink_wndproc(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if message == wm::WM_INPUT {
        process_raw_input_lparam(lparam);
    }
    unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Spawns a dedicated `THREAD_PRIORITY_HIGHEST` message-only window (`HWND_MESSAGE`)
/// registered with `RIDEV_INPUTSINK` so 1000–8000 Hz USB mouse packets are drained
/// within `<0.2 ms` of hardware arrival instead of stalling behind the title's 40 FPS
/// `PeekMessageA` loop (eliminates `0 -> 2x` phase-beating camera jumps).
#[cfg(windows)]
fn start_raw_input_thread() -> bool {
    use std::sync::mpsc;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RIDEV_INPUTSINK, RegisterRawInputDevices};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let (tx, rx) = mpsc::sync_channel::<Result<(), &'static str>>(1);
    let spawned = std::thread::Builder::new()
        .name("larp-rawinput".into())
        .spawn(move || unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            let hinst = GetModuleHandleW(std::ptr::null());
            let class_name: Vec<u16> = "LarpRawMouseSink\0".encode_utf16().collect();
            let wc = wm::WNDCLASSW {
                lpfnWndProc: Some(raw_input_sink_wndproc),
                hInstance: hinst,
                lpszClassName: class_name.as_ptr(),
                ..std::mem::zeroed()
            };
            let atom = wm::RegisterClassW(&wc);
            if atom == 0 {
                let _ = tx.send(Err("RegisterClassW failed"));
                return;
            }
            let msg_hwnd = wm::CreateWindowExW(
                0,
                class_name.as_ptr(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                wm::HWND_MESSAGE,
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if msg_hwnd.is_null() {
                let _ = tx.send(Err("CreateWindowExW(HWND_MESSAGE) failed"));
                return;
            }
            let rid = RAWINPUTDEVICE {
                usUsagePage: 0x01,
                usUsage: 0x02,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: msg_hwnd,
            };
            if RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) == 0 {
                let _ = wm::DestroyWindow(msg_hwnd);
                let _ = tx.send(Err("RegisterRawInputDevices(RIDEV_INPUTSINK) failed"));
                return;
            }
            RAWINPUT_THREAD_ACTIVE.store(true, Ordering::Release);
            let _ = tx.send(Ok(()));

            let mut msg: wm::MSG = std::mem::zeroed();
            while wm::GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                wm::DispatchMessageW(&msg);
            }
        });

    if spawned.is_err() {
        return false;
    }
    match rx.recv_timeout(std::time::Duration::from_secs(2)) {
        Ok(Ok(())) => {
            tracing::info!("mouse: dedicated high-priority Raw Input thread started (LARP_RAWINPUT_THREAD=1)");
            true
        }
        Ok(Err(why)) => {
            tracing::warn!(why, "mouse: dedicated Raw Input thread failed; falling back to title HWND");
            false
        }
        Err(_) => {
            tracing::warn!("mouse: dedicated Raw Input thread timed out; falling back to title HWND");
            false
        }
    }
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if WNDPROC_TID.load(Ordering::Relaxed) == 0 {
        WNDPROC_TID.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
    }
    if !mnk_enabled() || REGISTERED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = load_config();
    if rawinput_thread_enabled() && start_raw_input_thread() {
        return;
    }
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!("mouse: RegisterRawInputDevices failed");
    } else {
        tracing::info!("mouse: Raw Input registered on title HWND for KB+M camera control");
    }
}

/// Pins the OS cursor to a 1×1 clip at the client centre while captured.
/// Full-client `ClipCursor` lets the pointer ride the edges and stalls relative
/// Raw Input deltas; centre-lock matches FPS relative-mouse behaviour.
#[cfg(windows)]
fn clip_cursor_to_client_center(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, SetCursorPos};
    unsafe {
        let mut rc = RECT::default();
        if GetClientRect(hwnd, &mut rc) == 0 {
            return;
        }
        let mut center = POINT {
            x: (rc.left + rc.right) / 2,
            y: (rc.top + rc.bottom) / 2,
        };
        ClientToScreen(hwnd, &mut center);
        let _ = SetCursorPos(center.x, center.y);
        let clip = RECT {
            left: center.x,
            top: center.y,
            right: center.x + 1,
            bottom: center.y + 1,
        };
        ClipCursor(&clip);
    }
}

#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging::ClipCursor;
    if capture {
        USER_RELEASED.store(false, Ordering::Relaxed);
    }
    let prev = CAPTURED.swap(capture, Ordering::Relaxed);
    if prev == capture {
        return;
    }
    unsafe {
        if capture {
            clip_cursor_to_client_center(hwnd);
            sync_cursor_at_pointer(hwnd, arrow_may_hide_now());
            tracing::debug!("mouse: captured for camera look (centre-locked)");
        } else {
            ClipCursor(std::ptr::null());
            clear_latched_state();
            tracing::debug!("mouse: released");
        }
    }
}

/// The window thread restores only the ShowCursor decrements it owns. Mouse
/// capture controls clipping independently, so opening the map can unclip the
/// mouse without briefly showing the Windows arrow over the title's pointer.
#[cfg(windows)]
#[derive(Default)]
struct CursorVisibility {
    decrements: u32,
}

#[cfg(windows)]
impl CursorVisibility {
    fn update(&mut self, hidden: bool, mut show_cursor: impl FnMut(bool) -> i32) {
        if hidden {
            if self.decrements == 0 {
                loop {
                    self.decrements += 1;
                    if show_cursor(false) < 0 {
                        break;
                    }
                }
            }
        } else {
            for _ in 0..std::mem::take(&mut self.decrements) {
                show_cursor(true);
            }
        }
    }
}

#[cfg(windows)]
fn sync_cursor(hidden: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    thread_local! {
        static CURSOR: std::cell::RefCell<CursorVisibility> =
            const { std::cell::RefCell::new(CursorVisibility { decrements: 0 }) };
    }
    CURSOR.with(|cursor| {
        cursor.borrow_mut().update(hidden, |show| unsafe { wm::ShowCursor(i32::from(show)) });
    });
    if hidden {
        unsafe { wm::SetCursor(std::ptr::null_mut()) };
    }
}

#[cfg(windows)]
fn sync_cursor_at_pointer(hwnd: windows_sys::Win32::Foundation::HWND, hide: bool) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::{PtInRect, ScreenToClient};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let over_client = unsafe {
        let mut pos = POINT::default();
        let mut client = RECT::default();
        wm::GetForegroundWindow() == hwnd
            && wm::GetCursorPos(&mut pos) != 0
            && wm::WindowFromPoint(pos) == hwnd
            && ScreenToClient(hwnd, &mut pos) != 0
            && wm::GetClientRect(hwnd, &mut client) != 0
            && PtInRect(&client, pos) != 0
    };
    sync_cursor(over_client && hide);
    if over_client && !hide {
        // F6 or the settings overlay can request the arrow with the mouse still.
        unsafe { wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW)) };
    }
}

#[cfg(windows)]
pub(super) struct Pointer {
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) client: (f32, f32),
    pub(super) left: bool,
}

#[cfg(windows)]
pub(super) fn game_window_focused() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let hwnd = CURSOR_HWND.load(Ordering::Relaxed) as windows_sys::Win32::Foundation::HWND;
    !hwnd.is_null() && unsafe { wm::GetForegroundWindow() == hwnd }
}

#[cfg(windows)]
pub(super) fn overlay_pointer() -> Option<Pointer> {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let hwnd = CURSOR_HWND.load(Ordering::Relaxed) as windows_sys::Win32::Foundation::HWND;
    let mut pos = POINT::default();
    let mut rect = RECT::default();
    let read = unsafe { wm::GetCursorPos(&mut pos) != 0 && ScreenToClient(hwnd, &mut pos) != 0 && wm::GetClientRect(hwnd, &mut rect) != 0 };
    let (width, height) = (rect.right - rect.left, rect.bottom - rect.top);
    if !read || width <= 0 || height <= 0 {
        return None;
    }
    let left = unsafe { GetAsyncKeyState(i32::from(VK_LBUTTON)) } as u16 & 0x8000 != 0;
    Some(Pointer { x: pos.x as f32, y: pos.y as f32, client: (width as f32, height as f32), left })
}

/// Takes a wheel turn for the Quick Sheet while it is open (`open`), whatever the mouse controls: never
/// the game's or the title window's then.
#[cfg(windows)]
fn sheet_wheel(open: bool, wparam: usize) -> bool {
    if open {
        OVERLAY_WHEEL.fetch_add(i32::from(((wparam >> 16) as u16) as i16), Ordering::Relaxed);
    }
    open
}

/// Whole wheel notches turned over the open Quick Sheet since the last call, away from the player
/// positive; a part notch left when the sheet closes (`open` false) is dropped.
#[cfg(windows)]
pub(super) fn overlay_wheel_notches(open: bool) -> i8 {
    if !open {
        OVERLAY_WHEEL.store(0, Ordering::Relaxed);
        return 0;
    }
    let mut notches = 0;
    let _ = OVERLAY_WHEEL.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |acc| {
        notches = acc / 120;
        Some(acc - notches * 120)
    });
    notches.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8
}

#[cfg(windows)]
pub(super) fn refresh_overlay_cursor() {
    use windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW;
    static WAS_OPEN: AtomicBool = AtomicBool::new(false);
    let open = crate::settings::is_open();
    if WAS_OPEN.swap(open, Ordering::Relaxed) != open
        && let Some(&message) = CURSOR_REFRESH_MESSAGE.get()
        && message != 0
    {
        let hwnd = CURSOR_HWND.load(Ordering::Relaxed) as windows_sys::Win32::Foundation::HWND;
        if !hwnd.is_null() {
            unsafe { PostMessageW(hwnd, message, 0, 0) };
        }
    }
}

/// What the open world map does with a window message: whether the mouse is
/// let go for it (and taken back once the map closes), and whether the
/// message goes to the map (`crate::mapmouse`) instead of the play handling.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapRoute {
    let_go: bool,
    to_map: bool,
}

/// [`MapRoute`] of `message` while the map is open. With
/// `LARP_MAP_MOUSE=wheel` (`wheel_only`) the mouse is never let go and the
/// map gets the wheel alone: moves, raw input and the buttons stay on the
/// captured path, as in play.
#[cfg(windows)]
fn map_route(wheel_only: bool, message: u32) -> MapRoute {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if wheel_only {
        return MapRoute {
            let_go: false,
            to_map: message == wm::WM_MOUSEWHEEL,
        };
    }
    let to_map = matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    );
    MapRoute { let_go: true, to_map }
}

#[cfg(windows)]
pub(super) fn is_physical_input_window_message(message: u32) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    matches!(
        message,
        wm::WM_INPUT
            | wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_LBUTTONUP
            | wm::WM_LBUTTONDBLCLK
            | wm::WM_RBUTTONDOWN
            | wm::WM_RBUTTONUP
            | wm::WM_RBUTTONDBLCLK
            | wm::WM_MBUTTONDOWN
            | wm::WM_MBUTTONUP
            | wm::WM_MBUTTONDBLCLK
            | wm::WM_XBUTTONDOWN
            | wm::WM_XBUTTONUP
            | wm::WM_XBUTTONDBLCLK
            | wm::WM_MOUSEWHEEL
            | wm::WM_MOUSEHWHEEL
            | wm::WM_KEYDOWN
            | wm::WM_KEYUP
            | wm::WM_CHAR
            | wm::WM_DEADCHAR
            | wm::WM_SYSKEYDOWN
            | wm::WM_SYSKEYUP
            | wm::WM_SYSCHAR
            | wm::WM_SYSDEADCHAR
    )
}

#[cfg(windows)]
fn is_client_cursor_message(message: u32, lparam: isize) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    message == wm::WM_SETCURSOR && (lparam as u16) == wm::HTCLIENT as u16
}

#[cfg(windows)]
fn should_hide_client_cursor(message: u32, lparam: isize, foreground: bool, hide: bool) -> bool {
    hide && foreground && is_client_cursor_message(message, lparam)
}

#[cfg(windows)]
fn hides_client_cursor(
    message: u32,
    lparam: isize,
    foreground: bool,
    hide: bool,
    on_map: bool,
    wheel_only: bool,
    pointer_on_map: impl FnOnce() -> bool,
) -> bool {
    should_hide_client_cursor(message, lparam, foreground, hide) && (!on_map || wheel_only || pointer_on_map())
}

#[cfg(windows)]
fn arrow_may_hide(settings_open: bool, user_released: bool) -> bool {
    !settings_open && !user_released
}

#[cfg(windows)]
fn arrow_may_hide_now() -> bool {
    arrow_may_hide(
        crate::settings::is_open(),
        USER_RELEASED.load(Ordering::Relaxed),
    )
}

#[cfg(windows)]
fn map_close_capture(
    message: u32,
    lparam: isize,
    foreground: bool,
    settings_open: bool,
    user_released: bool,
) -> Option<bool> {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    (foreground
        && !settings_open
        && (is_client_cursor_message(message, lparam)
            || matches!(message, wm::WM_MOUSEMOVE | wm::WM_INPUT)))
    .then_some(!user_released)
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct F6Press {
    capture: bool,
    user_released: bool,
    map_released: bool,
}

#[cfg(windows)]
fn f6_toggle(captured: bool, on_map: bool, user_released: bool) -> F6Press {
    F6Press {
        capture: !captured && !on_map,
        user_released: captured || (on_map && !user_released),
        map_released: !captured && on_map,
    }
}

#[cfg(windows)]
pub fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    window_message(
        hwnd,
        message,
        wparam,
        lparam,
        larp_gpu::overlay::ingame::is_open,
        mnk_enabled,
        crate::settings::legacy_open,
    )
}

#[cfg(windows)]
fn default_window_proc(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    // SAFETY: valid WNDPROC parameters forwarded strictly to DefWindowProcW.
    unsafe {
        windows_sys::Win32::UI::WindowsAndMessaging::DefWindowProcW(hwnd, message, wparam, lparam)
    }
}

#[cfg(windows)]
fn settle_foreground_raw_input(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
    def_proc: &mut impl FnMut(windows_sys::Win32::Foundation::HWND, u32, usize, isize) -> isize,
) {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if message == wm::WM_INPUT && (wparam & 0xFF) == 0 {
        // Win32 requires calling DefWindowProcW for foreground RIM_INPUT even when
        // the raw payload is discarded, while still never forwarding to title WNDPROC.
        let _ = def_proc(hwnd, message, wparam, lparam);
    }
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassicKeyAction {
    Pass,
    Consume,
    DefaultAndConsume,
}

#[cfg(any(windows, test))]
struct ClassicKeyFilter {
    held: [AtomicU64; 4],
    suppress_char: AtomicBool,
}

#[cfg(any(windows, test))]
impl ClassicKeyFilter {
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_KEYUP: u32 = 0x0101;
    const WM_CHAR: u32 = 0x0102;
    const WM_DEADCHAR: u32 = 0x0103;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_SYSKEYUP: u32 = 0x0105;
    const WM_SYSCHAR: u32 = 0x0106;
    const WM_SYSDEADCHAR: u32 = 0x0107;
    const VK_F4: usize = 0x73;
    const ALT_BIT: isize = 1 << 29;
    const REPEAT_BIT: isize = 1 << 30;

    const fn new() -> Self {
        Self {
            held: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            suppress_char: AtomicBool::new(false),
        }
    }

    fn slot(wparam: usize) -> Option<(usize, u64)> {
        let vk = u8::try_from(wparam).ok()?;
        Some(((vk >> 6) as usize, 1u64 << (vk & 63)))
    }

    fn set_held(&self, wparam: usize) {
        if let Some((word, mask)) = Self::slot(wparam) {
            self.held[word].fetch_or(mask, Ordering::Relaxed);
        }
    }

    fn is_held(&self, wparam: usize) -> bool {
        Self::slot(wparam)
            .is_some_and(|(word, mask)| (self.held[word].load(Ordering::Relaxed) & mask) != 0)
    }

    fn take_held(&self, wparam: usize) -> bool {
        Self::slot(wparam).is_some_and(|(word, mask)| {
            (self.held[word].fetch_and(!mask, Ordering::Relaxed) & mask) != 0
        })
    }

    fn any_held(&self) -> bool {
        self.held.iter().any(|word| word.load(Ordering::Relaxed) != 0)
    }

    fn clear(&self) {
        for word in &self.held {
            word.store(0, Ordering::Relaxed);
        }
        self.suppress_char.store(false, Ordering::Relaxed);
    }

    fn on_message(&self, message: u32, wparam: usize, lparam: isize, open: bool) -> ClassicKeyAction {
        let is_repeat = (lparam & Self::REPEAT_BIT) != 0;
        let has_alt = (lparam & Self::ALT_BIT) != 0;

        if open {
            return match message {
                Self::WM_KEYDOWN | Self::WM_SYSKEYDOWN => {
                    self.set_held(wparam);
                    self.suppress_char.store(true, Ordering::Relaxed);
                    if message == Self::WM_SYSKEYDOWN
                        && wparam == Self::VK_F4
                        && has_alt
                        && !is_repeat
                    {
                        ClassicKeyAction::DefaultAndConsume
                    } else {
                        ClassicKeyAction::Consume
                    }
                }
                Self::WM_KEYUP | Self::WM_SYSKEYUP => {
                    if self.take_held(wparam) && !self.any_held() {
                        self.suppress_char.store(false, Ordering::Relaxed);
                    }
                    ClassicKeyAction::Consume
                }
                Self::WM_CHAR | Self::WM_DEADCHAR | Self::WM_SYSCHAR | Self::WM_SYSDEADCHAR => {
                    ClassicKeyAction::Consume
                }
                _ => ClassicKeyAction::Pass,
            };
        }

        match message {
            Self::WM_KEYDOWN | Self::WM_SYSKEYDOWN => {
                if is_repeat && self.is_held(wparam) {
                    self.suppress_char.store(true, Ordering::Relaxed);
                    ClassicKeyAction::Consume
                } else {
                    self.take_held(wparam);
                    self.suppress_char.store(false, Ordering::Relaxed);
                    ClassicKeyAction::Pass
                }
            }
            Self::WM_CHAR | Self::WM_DEADCHAR | Self::WM_SYSCHAR | Self::WM_SYSDEADCHAR => {
                if self.suppress_char.load(Ordering::Relaxed) {
                    ClassicKeyAction::Consume
                } else {
                    ClassicKeyAction::Pass
                }
            }
            Self::WM_KEYUP | Self::WM_SYSKEYUP => {
                if self.take_held(wparam) {
                    self.suppress_char.store(false, Ordering::Relaxed);
                    ClassicKeyAction::Consume
                } else {
                    ClassicKeyAction::Pass
                }
            }
            _ => ClassicKeyAction::Pass,
        }
    }
}

#[cfg(windows)]
static CLASSIC_HELD: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
static CLASSIC_KEYS: ClassicKeyFilter = ClassicKeyFilter::new();

#[cfg(windows)]
fn clear_classic_held() {
    CLASSIC_HELD.store(0, Ordering::Relaxed);
    CLASSIC_KEYS.clear();
}

#[cfg(windows)]
fn mouse_button(message: u32, wparam: usize) -> Option<(u32, bool)> {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let side = || match (wparam >> 16) as u16 {
        1 => MB_X1,
        2 => MB_X2,
        _ => 0,
    };
    let (bit, down) = match message {
        wm::WM_LBUTTONDOWN | wm::WM_LBUTTONDBLCLK => (MB_LEFT, true),
        wm::WM_LBUTTONUP => (MB_LEFT, false),
        wm::WM_RBUTTONDOWN | wm::WM_RBUTTONDBLCLK => (MB_RIGHT, true),
        wm::WM_RBUTTONUP => (MB_RIGHT, false),
        wm::WM_MBUTTONDOWN | wm::WM_MBUTTONDBLCLK => (MB_MIDDLE, true),
        wm::WM_MBUTTONUP => (MB_MIDDLE, false),
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONDBLCLK => (side(), true),
        wm::WM_XBUTTONUP => (side(), false),
        _ => return None,
    };
    (bit != 0).then_some((bit, down))
}

#[cfg(windows)]
fn rebind_vk(bit: u32) -> Option<u8> {
    match bit {
        MB_MIDDLE => Some(0x04),
        MB_X1 => Some(0x05),
        MB_X2 => Some(0x06),
        _ => None,
    }
}

#[cfg(windows)]
fn classic_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
    open: bool,
    def_proc: &mut impl FnMut(windows_sys::Win32::Foundation::HWND, u32, usize, isize) -> isize,
) -> Option<bool> {
    let button = mouse_button(message, wparam);
    if !open {
        if let Some((bit, down)) = button {
            let held = CLASSIC_HELD.fetch_and(!bit, Ordering::Relaxed) & bit != 0;
            return (held && !down).then_some(true);
        }
        return match CLASSIC_KEYS.on_message(message, wparam, lparam, false) {
            ClassicKeyAction::Pass => None,
            ClassicKeyAction::Consume => Some(true),
            ClassicKeyAction::DefaultAndConsume => {
                let _ = def_proc(hwnd, message, wparam, lparam);
                Some(true)
            }
        };
    }
    if !is_physical_input_window_message(message) {
        return None;
    }
    CLASSIC_HELD.fetch_or(MOUSE_BUTTONS.swap(0, Ordering::Relaxed), Ordering::Relaxed);
    if CAPTURED.load(Ordering::Relaxed) {
        set_capture(hwnd, false);
    }
    discard_motion();
    match button {
        Some((bit, true)) => {
            CLASSIC_HELD.fetch_or(bit, Ordering::Relaxed);
            if REBIND_CAPTURING.load(Ordering::Relaxed)
                && let Some(vk) = rebind_vk(bit)
            {
                REBIND_MOUSE_VK.store(vk, Ordering::Relaxed);
            }
        }
        Some((bit, false)) => {
            CLASSIC_HELD.fetch_and(!bit, Ordering::Relaxed);
        }
        None => {
            if matches!(
                CLASSIC_KEYS.on_message(message, wparam, lparam, true),
                ClassicKeyAction::DefaultAndConsume
            ) {
                let _ = def_proc(hwnd, message, wparam, lparam);
            }
        }
    }
    Some(true)
}

/// [`handle_window_message`] with whether the Quick Sheet is open and whether the mouse drives the game.
#[cfg(windows)]
fn window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
    sheet_open: fn() -> bool,
    mouse_on: fn() -> bool,
    classic_open: fn() -> bool,
) -> bool {
    window_message_with_def_proc(
        hwnd,
        message,
        wparam,
        lparam,
        sheet_open,
        mouse_on,
        classic_open,
        default_window_proc,
    )
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn window_message_with_def_proc(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
    sheet_open: fn() -> bool,
    mouse_on: fn() -> bool,
    classic_open: fn() -> bool,
    mut def_proc: impl FnMut(windows_sys::Win32::Foundation::HWND, u32, usize, isize) -> isize,
) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let refresh = *CURSOR_REFRESH_MESSAGE.get_or_init(|| unsafe {
        wm::RegisterWindowMessageW(windows_sys::w!("Larp.GameInput.RefreshCursor"))
    });
    if message == wm::WM_NCDESTROY {
        let _ = CURSOR_HWND.compare_exchange(hwnd as usize, 0, Ordering::Relaxed, Ordering::Relaxed);
    } else if message == wm::WM_SETFOCUS || CURSOR_HWND.load(Ordering::Relaxed) == 0 {
        CURSOR_HWND.store(hwnd as usize, Ordering::Relaxed);
    }
    if super::script::physical_input_locked() {
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
        }
        if matches!(message, wm::WM_SETCURSOR | wm::WM_KILLFOCUS) {
            sync_cursor(false);
        }
        discard_motion();
        settle_foreground_raw_input(hwnd, message, wparam, lparam, &mut def_proc);
        return is_physical_input_window_message(message);
    }

    if refresh != 0 && message == refresh {
        let settings_open = crate::settings::is_open();
        if settings_open {
            set_capture(hwnd, false);
        }
        sync_cursor_at_pointer(hwnd, arrow_may_hide(settings_open, USER_RELEASED.load(Ordering::Relaxed)));
        return true;
    }
    if NEED_CURSOR_SYNC.swap(false, Ordering::Relaxed) {
        sync_cursor_at_pointer(hwnd, arrow_may_hide_now());
    }

    let mouse = mouse_on();
    // Fast path for high-rate captured `WM_INPUT` packets: skip `mapmouse::is_map_active()`
    // when the 8 ms poll recently confirmed the map is closed.
    let hint_fresh = {
        let last = LAST_MAP_POLL_US.load(Ordering::Acquire);
        last != 0 && super::now().saturating_sub(last) <= MAP_HINT_MAX_AGE_US
    };
    let on_map = mouse
        && if message == wm::WM_INPUT
            && CAPTURED.load(Ordering::Relaxed)
            && !MAP_RELEASED.load(Ordering::Relaxed)
            && hint_fresh
            && !MAP_OPEN_HINT.load(Ordering::Relaxed)
        {
            false
        } else {
            crate::mapmouse::is_map_active()
        };
    let hide_cursor_message = message == wm::WM_SETCURSOR
        && hides_client_cursor(
            message,
            lparam,
            unsafe { wm::GetForegroundWindow() == hwnd },
            arrow_may_hide_now(),
            on_map,
            crate::mapmouse::wheel_only(),
            || crate::mapmouse::pointer_on_map(hwnd),
        );
    if message == wm::WM_SETCURSOR {
        sync_cursor(hide_cursor_message);
    } else if matches!(message, wm::WM_KILLFOCUS | wm::WM_NCDESTROY)
        || (message == wm::WM_ACTIVATE && (wparam & 0xFFFF) == 0)
    {
        sync_cursor(false);
        clear_classic_held();
    }
    if let Some(taken) = classic_message(hwnd, message, wparam, lparam, classic_open(), &mut def_proc) {
        settle_foreground_raw_input(hwnd, message, wparam, lparam, &mut def_proc);
        return taken;
    }
    if message == wm::WM_MOUSEWHEEL && sheet_wheel(sheet_open(), wparam) {
        return true;
    }
    if matches!(message, wm::WM_LBUTTONDOWN | wm::WM_LBUTTONUP | wm::WM_LBUTTONDBLCLK)
        && sheet_open()
    {
        return true;
    }
    if !mouse {
        if CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
        }
        return hide_cursor_message;
    }
    if !REGISTERED.load(Ordering::Relaxed) {
        register_raw_mouse(hwnd);
    }

    if on_map {
        let route = map_route(crate::mapmouse::wheel_only(), message);
        if route.let_go && CAPTURED.load(Ordering::Relaxed) {
            set_capture(hwnd, false);
            MAP_RELEASED.store(true, Ordering::Relaxed);
            sync_cursor_at_pointer(hwnd, arrow_may_hide_now());
        }
        if route.to_map {
            crate::mapmouse::on_message(hwnd, message, wparam, lparam);
            return false;
        }
    } else if MAP_RELEASED.load(Ordering::Relaxed)
        && let Some(recapture) = map_close_capture(
            message,
            lparam,
            unsafe { wm::GetForegroundWindow() == hwnd },
            crate::settings::is_open(),
            USER_RELEASED.load(Ordering::Relaxed),
        )
    {
        MAP_RELEASED.store(false, Ordering::Relaxed);
        if recapture {
            set_capture(hwnd, true);
            if is_client_cursor_message(message, lparam) {
                return true;
            }
        }
    }

    match message {
        wm::WM_SIZE | wm::WM_MOVE => {
            if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_KILLFOCUS => {
            MAP_RELEASED.store(false, Ordering::Relaxed);
            crate::mapmouse::on_focus_lost();
            set_capture(hwnd, false);
            false
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                MAP_RELEASED.store(false, Ordering::Relaxed);
                crate::mapmouse::on_focus_lost();
                set_capture(hwnd, false);
            } else if CAPTURED.load(Ordering::Relaxed) {
                clip_cursor_to_client_center(hwnd);
            }
            false
        }
        wm::WM_LBUTTONDOWN => {
            if crate::settings::is_open() || REBIND_CAPTURING.load(Ordering::Relaxed) {
                return false;
            }
            super::note_kbm_activity();
            if !CAPTURED.load(Ordering::Relaxed) && super::maps_keys() {
                set_capture(hwnd, true);
                return true;
            }
            MOUSE_BUTTONS.fetch_or(MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_LBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_LEFT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONDOWN => {
            if !crate::settings::is_open() {
                super::note_kbm_activity();
            }
            MOUSE_BUTTONS.fetch_or(MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_RBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_RIGHT, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONDOWN => {
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                REBIND_MOUSE_VK.store(0x04, Ordering::Relaxed);
                return true;
            }
            if !crate::settings::is_open() {
                super::note_kbm_activity();
            }
            MOUSE_BUTTONS.fetch_or(MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_MBUTTONUP => {
            MOUSE_BUTTONS.fetch_and(!MB_MIDDLE, Ordering::Relaxed);
            false
        }
        wm::WM_XBUTTONDOWN => {
            let hi = (wparam >> 16) as u16;
            if REBIND_CAPTURING.load(Ordering::Relaxed) {
                if hi == 1 {
                    REBIND_MOUSE_VK.store(0x05, Ordering::Relaxed);
                    return true;
                } else if hi == 2 {
                    REBIND_MOUSE_VK.store(0x06, Ordering::Relaxed);
                    return true;
                }
            }
            if !crate::settings::is_open() && (hi == 1 || hi == 2) {
                super::note_kbm_activity();
            }
            if hi == 1 {
                MOUSE_BUTTONS.fetch_or(MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_or(MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_XBUTTONUP => {
            let hi = (wparam >> 16) as u16;
            if hi == 1 {
                MOUSE_BUTTONS.fetch_and(!MB_X1, Ordering::Relaxed);
            } else if hi == 2 {
                MOUSE_BUTTONS.fetch_and(!MB_X2, Ordering::Relaxed);
            }
            false
        }
        wm::WM_MOUSEWHEEL => {
            if CAPTURED.load(Ordering::Relaxed)
                || (unsafe { wm::GetForegroundWindow() == hwnd } && partial_trigger_key_down())
            {
                super::note_kbm_activity();
                let delta = ((wparam >> 16) as u16) as i16;
                let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
                    -i32::from(delta)
                } else {
                    i32::from(delta)
                };
                WHEEL_ACCUM.fetch_add(signed, Ordering::Relaxed);
            }
            false
        }
        wm::WM_KEYDOWN => {
            // F10 releases mouse capture cleanly; F5 toggles force on-foot mode,
            // F6 toggles cursor capture, F8 cycles vehicle camera auto-center when hooked,
            // and '[' / ']' adjust look sensitivity live.
            let is_repeat = (lparam & (1 << 30)) != 0;
            if wparam == 0x79 /* VK_F10 */ {
                set_capture(hwnd, false);
                sync_cursor_at_pointer(hwnd, false);
            } else if !is_repeat
                && !crate::settings::is_open()
                && !REBIND_CAPTURING.load(Ordering::Relaxed)
            {
                if wparam == 0x74 /* VK_F5 */ {
                    let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, Ordering::SeqCst);
                    tracing::info!(active = next, "mouse: force on-foot mode toggled (F5)");
                    return true;
                } else if wparam == 0x75 /* VK_F6 */ {
                    let press = f6_toggle(
                        CAPTURED.load(Ordering::Relaxed),
                        on_map || MAP_RELEASED.load(Ordering::Relaxed),
                        USER_RELEASED.load(Ordering::Relaxed),
                    );
                    set_capture(hwnd, press.capture);
                    USER_RELEASED.store(press.user_released, Ordering::Relaxed);
                    MAP_RELEASED.store(press.map_released, Ordering::Relaxed);
                    sync_cursor_at_pointer(hwnd, arrow_may_hide_now());
                    return true;
                } else if wparam == 0x77 /* VK_F8 */
                    && crate::vehicle::auto_center_hook_active()
                {
                    let next = crate::vehicle::cycle_auto_center();
                    let _ = set_vehicle_auto_center_mode(next);
                    return true;
                } else if CAPTURED.load(Ordering::Relaxed) {
                    if wparam == 0xDB /* '[' */ {
                        let next = adjust_sensitivity(1.0 / 1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity decreased");
                        return true;
                    } else if wparam == 0xDD /* ']' */ {
                        let next = adjust_sensitivity(1.15);
                        tracing::info!(sensitivity = next, "mouse sensitivity increased");
                        return true;
                    }
                }
            }
            false
        }
        wm::WM_INPUT => {
            if !RAWINPUT_THREAD_ACTIVE.load(Ordering::Acquire) {
                process_raw_input_lparam(lparam);
            }
            false
        }
        wm::WM_SETCURSOR => hide_cursor_message,
        _ => false,
    }
}

struct LookFilter {
    vx: f32,
    vy: f32,
    last: Option<Instant>,
    last_motion: Option<Instant>,
}

static LOOK_FILTER: Mutex<LookFilter> = Mutex::new(LookFilter {
    vx: 0.0,
    vy: 0.0,
    last: None,
    last_motion: None,
});

/// Converts raw mouse counts into a responsive right-stick vector using a tuned
/// velocity-filtered radial deadzone-clear curve (`0.24 + 0.76 * len.min(1.0)`).
/// Clearing the game's ~0.24 right-stick deadzone radially preserves exact aim
/// direction while keeping slow and fast mouse sweeps responsive (Issues #11, #30).
fn smooth_mouse_stick(dx: f32, dy: f32, sens: f32, invert_y: bool) -> (f32, f32) {
    let now = Instant::now();
    let (vx, vy) = {
        let mut f = LOOK_FILTER.lock().unwrap_or_else(|e| e.into_inner());
        let dt = f
            .last
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.004)
            .clamp(0.001, 0.05);
        if dx != 0.0 || dy != 0.0 {
            f.last_motion = Some(now);
        }
        if f.last_motion
            .is_none_or(|t| now.duration_since(t).as_millis() >= 40)
        {
            f.vx = 0.0;
            f.vy = 0.0;
            return (0.0, 0.0);
        }
        // Exponential smoothing (~20 ms tau)
        let weight = 1.0 - (-dt / 0.020).exp();
        // Scale so `sensitivity = 1.0` maps ~800 counts/sec to full stick deflection
        // (responsive PC-like feel; scales linearly with `sensitivity` in controls.ini).
        let scale = sens * 0.00125 / dt;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let target_x = dx * scale;
        let target_y = dy * y_sign * scale;
        f.vx += weight * (target_x - f.vx);
        f.vy += weight * (target_y - f.vy);
        (f.vx, f.vy)
    };

    let length = vx.hypot(vy);
    if length <= 0.001 {
        return (0.0, 0.0);
    }
    // Radial deadzone clear (0.24 floor, linear to 1.0) preserving exact angle.
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    ((vx * gain).clamp(-1.0, 1.0), (vy * gain).clamp(-1.0, 1.0))
}

fn bound_vk_held(keys: &[KeyState], mb: u32, vk: u8) -> bool {
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        _ => key_held(keys, vk),
    }
}

fn any_bound_vk_held(keys: &[KeyState], mb: u32, vks: &[u8]) -> bool {
    vks.iter().any(|&vk| bound_vk_held(keys, mb, vk))
}

/// Whether `vk` names a mouse button (Mouse1..Mouse5), not a keyboard key.
fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06)
}

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (useful in scripted vehicle seats where the game expects normal prompts).
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

fn eval_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
) -> u32 {
    eval_buttons_in_context(cfg, keys, mb, driving, cinematic, false, direct_active)
}

fn eval_buttons_in_context(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    driving: bool,
    cinematic: bool,
    ui_or_wheel: bool,
    direct_active: bool,
) -> u32 {
    // Horn / radio / headlights keys act only at the wheel; their on-foot action stays on foot.
    let driving_gameplay = driving && !ui_or_wheel;
    // At the wheel Shift / Ctrl lean, and the configurable handbrake key (default
    // Space) acts as Xbox A handbrake instead of its on-foot binding — yielding
    // back to its on-foot binding in Cinematic Camera (Auto Drive) and whenever a
    // radial wheel or UI overlay is open (in-vehicle healing, refueling, menus, #114).
    let lean_key = |vk: u8| matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3);
    let handbrake_active = driving_gameplay && !cinematic && cfg.handbrake_vk != 0;
    let vehicle_pedal = |vk| driving_gameplay && cfg.vehicle_pedal_keys().any(|bound| vk_matches(bound, vk));
    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, bit)| {
            !(driving_gameplay && lean_key(vk) && bit != B)
                && !(handbrake_active && vk == cfg.handbrake_vk)
                && !vehicle_pedal(vk)
                // Horn / radio keys do that, not their on-foot action, at the wheel.
                && !(driving_gameplay
                    && (cfg.horn_vks.contains(&vk)
                        || cfg.radio_vks.contains(&vk)
                        || cfg.headlights_vks.contains(&vk)))
                && bound_vk_held(keys, mb, vk)
        })
        .fold(0u32, |all, &(_, bit)| all | bit);
    if driving_gameplay {
        if any_bound_vk_held(keys, mb, &cfg.horn_vks) {
            buttons |= LEFT_STICK;
        }
        // D-pad Left is radio on foot and the indicator / vehicle menu at the wheel.
        if any_bound_vk_held(keys, mb, &cfg.radio_vks) {
            buttons |= LEFT;
        }
        if any_bound_vk_held(keys, mb, &cfg.headlights_vks) {
            buttons |= B;
        }
    }
    if handbrake_active && bound_vk_held(keys, mb, cfg.handbrake_vk) {
        buttons |= A;
    }

    if cfg.focus_vks.iter().copied().any(|vk| bound_vk_held(keys, mb, vk)) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (handbrake_active && cfg.handbrake_vk == vk)
            || (direct_active && cfg.right_stick_mouse_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || vehicle_pedal(vk)
            || (driving_gameplay
                && (cfg.horn_vks.contains(&vk)
                    || cfg.radio_vks.contains(&vk)
                    || cfg.headlights_vks.contains(&vk)))
    };
    if mb & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    buttons
}

struct HandbrakePress {
    held: AtomicBool,
    prompted: AtomicU32,
}

static HANDBRAKE_PRESS: HandbrakePress = HandbrakePress::new();

impl HandbrakePress {
    const fn new() -> Self {
        Self { held: AtomicBool::new(false), prompted: AtomicU32::new(0) }
    }

    fn prompted_when_pressed(&self, held: bool, prompted: u32) -> u32 {
        let was_held = self.held.swap(held, Ordering::Relaxed);
        if !held {
            return 0;
        }
        if !was_held {
            self.prompted.store(prompted, Ordering::Relaxed);
            if prompted != 0 {
                tracing::info!(prompted, "vehicle controls: handbrake key pressed with a prompt on screen");
            }
        }
        self.prompted.load(Ordering::Relaxed)
    }
}

fn answer_prompt(cfg: &Bindings, keys: &[KeyState], mb: u32, prompted: u32, buttons: u32) -> u32 {
    let on_foot = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| vk == cfg.handbrake_vk)
        .fold(0, |all, &(_, bit)| all | bit);
    let answer = on_foot & prompted;
    if answer == 0 {
        return buttons;
    }
    let a_from_another_key =
        cfg.buttons.iter().any(|&(vk, bit)| bit == A && vk != cfg.handbrake_vk && bound_vk_held(keys, mb, vk));
    let handbrake_answers_too = prompted & A != 0 && !a_from_another_key;
    let kept = if handbrake_answers_too { buttons & !A } else { buttons };
    kept | answer
}

fn seat_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    seat: SeatContext,
    prompted: u32,
    press: &HandbrakePress,
    direct_active: bool,
) -> u32 {
    let SeatContext { driving, cinematic, ui_or_wheel, .. } = seat;
    let buttons = eval_buttons_in_context(cfg, keys, mb, driving, cinematic, ui_or_wheel, direct_active);
    let braking = driving
        && !cinematic
        && !ui_or_wheel
        && cfg.handbrake_vk != 0
        && bound_vk_held(keys, mb, cfg.handbrake_vk);
    let prompted = press.prompted_when_pressed(braking, prompted);
    answer_prompt(cfg, keys, mb, prompted, buttons)
}

fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };
    let pedal = |vks: &[u8]| f32::from(u8::from(any_bound_vk_held(keys, mb, vks)));
    let gas = pedal(&cfg.vehicle_throttle);
    let brake = pedal(&cfg.vehicle_brake);
    // Vehicle pedals are gas / brake, Shift / Ctrl lean, and the handbrake key
    // sends A (in `eval_buttons`). In normal driving, LMB fires RB without RMB
    // strobing the LB wheel; in Cinematic Camera, RMB / LMB stay LT / RT so
    // `SPEED 1 / 2 / 3 [RMB] [LMB]` prompts work directly alongside W / S.
    if cinematic {
        *left_trigger = (*left_trigger).max(brake);
        *right_trigger = (*right_trigger).max(gas);
    } else {
        *left_trigger = on(cfg.left_trigger_vk).max(brake);
        *right_trigger = on(cfg.right_trigger_vk).max(gas);
        if !radial_wheel_active && (mb & MB_LEFT) != 0 && !cfg.vehicle_pedal_keys().any(|vk| vk == 0x01) {
            *buttons |= RIGHT_SHOULDER;
        }
    }
    if !radial_wheel_active {
        *left_y = on(0x10) - on(0x11);
    }
}

/// The game's stick dead zone, cleared radially for the puzzle drag (as the
/// mouse-look curve does) so a small drag already registers its direction.
const DRAG_DEAD_ZONE: f32 = 0.24;
/// Drags shorter than this (stick units) stay centered.
const DRAG_REST: f32 = 0.02;
const DEFAULT_DRAG_RANGE: f32 = 400.0;

/// `stick_drag_range` / `LARP_STICK_DRAG_RANGE`: mouse counts from the center
/// to a full stick (400 by default: about half an inch at 800 DPI).
static DRAG_RANGE_BITS: AtomicU32 = AtomicU32::new(0);
/// `flight_mouse` / `LARP_FLIGHT_MOUSE` (off by default): in the pilot's seat
/// (with flight keys bound) the mouse flies (pitch / roll on the left stick)
/// instead of turning the camera, like the classic PC "mouse control for flying".
static FLIGHT_MOUSE: AtomicBool = AtomicBool::new(false);

/// Where the puzzle drag has put each stick (raw, before the dead-zone clear).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragSticks {
    left: Option<(f32, f32)>,
    right: Option<(f32, f32)>,
}

static DRAG: Mutex<DragSticks> = Mutex::new(DragSticks { left: None, right: None });

/// The stick's place after `dx`, `dy` mouse counts: `range` counts make a
/// full stick, mouse up is stick up (unless `invert_y`), and it stays inside
/// the unit circle, so circling the mouse turns the stick round its rim.
fn drag_step(pos: (f32, f32), dx: f32, dy: f32, range: f32, invert_y: bool) -> (f32, f32) {
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    normalize_unit_circle(pos.0 + dx / range, pos.1 + dy * y_sign / range)
}

/// The stick a drag place gives the game: centered while short, else its
/// direction kept and its length lifted past the dead zone.
fn drag_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len < DRAG_REST {
        return (0.0, 0.0);
    }
    let out = DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * len.min(1.0);
    (pos.0 / len * out, pos.1 / len * out)
}

/// Advances one stick's drag: held, it starts at the center and follows the
/// mouse; released, it is gone (the stick recenters).
fn advance_drag(slot: &mut Option<(f32, f32)>, held: bool, dx: f32, dy: f32, range: f32, invert_y: bool) -> Option<(f32, f32)> {
    if !held {
        *slot = None;
        return None;
    }
    let pos = drag_step(slot.unwrap_or((0.0, 0.0)), dx, dy, range, invert_y);
    *slot = Some(pos);
    Some(drag_output(pos))
}

fn partial_trigger_level_from(custom: &HashMap<String, String>) -> f32 {
    custom
        .get("partial_trigger_level")
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_PARTIAL_TRIGGER)
        .clamp(0.0, 1.0)
}

fn stepped_partial_level(level: f32, wheel: i32) -> f32 {
    ((level + wheel as f32 / 1200.0) * 100.0).round().clamp(0.0, 100.0) / 100.0
}

fn wheel_input(wheel: i32, partial_held: bool, level: f32) -> (u32, f32) {
    match (partial_held, wheel.signum()) {
        (_, 0) => (0, level),
        (true, _) => (0, stepped_partial_level(level, wheel)),
        (false, 1) => (LEFT, level),
        (false, _) => (RIGHT, level),
    }
}

fn press_partially(partial_held: bool, level: f32, trigger: f32) -> f32 {
    if partial_held { trigger.min(level) } else { trigger }
}

fn pressure_steps(current: u32, previous: u32) -> i32 {
    let pressed = current & !previous;
    i32::from(pressed & UP != 0) - i32::from(pressed & DOWN != 0)
}

fn keyboard_pressure(
    buttons: &mut u32,
    held_steps: &AtomicU32,
    partial_held: bool,
    wheel: i32,
    level: f32,
) -> f32 {
    let steps = if partial_held { *buttons & (UP | DOWN) } else { 0 };
    *buttons &= !steps;
    let previous = held_steps.swap(steps, Ordering::Relaxed);
    let wheel = wheel.saturating_add(pressure_steps(steps, previous) * 120);
    let (wheel_buttons, level) = wheel_input(wheel, partial_held, level);
    *buttons |= wheel_buttons;
    level
}

#[cfg(windows)]
fn partial_trigger_key_down() -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    load_config()
        .partial_trigger_vks
        .iter()
        .any(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) < 0 })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PadPressureMode {
    Auto,
    Forced,
    Off,
}

impl PadPressureMode {
    fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true" | "yes") => Self::Forced,
            Some("0" | "off" | "false" | "no") => Self::Off,
            _ => Self::Auto,
        }
    }
}

pub(super) fn pad_partial_trigger_mode() -> PadPressureMode {
    static MODE: OnceLock<PadPressureMode> = OnceLock::new();
    *MODE.get_or_init(|| PadPressureMode::parse(std::env::var("LARP_PAD_PARTIAL_TRIGGER").ok().as_deref()))
}

/// Steady pressure for digital triggers. Hold both stick clicks and the
/// trigger, then tap D-pad up/down to adjust. Only a full trigger engages
/// the modifier. Set LARP_PAD_PARTIAL_TRIGGER=0 to disable the chord.
#[derive(Default)]
pub(super) struct PadPressure {
    step_held: u32,
    level: Option<f32>,
    observed_analog_trigger: bool,
    latched: bool,
}

impl PadPressure {
    pub(super) fn apply(&mut self, mut pad: PadState, mode: PadPressureMode, blocked: bool) -> PadState {
        const MODIFIER: u32 = LEFT_STICK | RIGHT_STICK;
        if mode == PadPressureMode::Off {
            return pad;
        }
        let analog = |trigger| trigger > 0.02 && trigger < 0.98;
        self.observed_analog_trigger |= analog(pad.left_trigger) || analog(pad.right_trigger);
        let clicks = pad.buttons & MODIFIER;
        if clicks == 0 {
            self.latched = false;
        } else if !self.latched
            && !blocked
            && clicks == MODIFIER
            && match mode {
                PadPressureMode::Forced => pad.left_trigger >= 1.0 || pad.right_trigger >= 1.0,
                // In Auto mode never hijack LT (ADS): hair-trigger pads or fast LT pulls can
                // hit 1.0 without an intermediate sample, which previously swallowed L3+R3
                // Focus mode while aiming (#232).
                PadPressureMode::Auto => {
                    !self.observed_analog_trigger
                        && pad.right_trigger >= 1.0
                        && pad.left_trigger < 1.0
                }
                PadPressureMode::Off => false,
            }
        {
            self.latched = true;
        }
        if !self.latched || blocked {
            self.step_held = 0;
            return pad;
        }
        let steps = pad.buttons & (UP | DOWN);
        let delta = pressure_steps(steps, std::mem::replace(&mut self.step_held, steps));
        let level = self.level.get_or_insert_with(|| {
            f32::from_bits(PARTIAL_TRIGGER_BITS.load(Ordering::Relaxed))
        });
        *level = stepped_partial_level(*level, delta * 120);
        pad.buttons &= !(MODIFIER | UP | DOWN);
        pad.left_trigger = press_partially(true, *level, pad.left_trigger);
        pad.right_trigger = press_partially(true, *level, pad.right_trigger);
        pad
    }
}

fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}

/// `eval_buttons` in the pilot's seat: keys bound to flying do that only.
fn eval_flight_buttons(cfg: &Bindings, keys: &[KeyState], mb: u32, direct_active: bool) -> u32 {
    let mut free = Bindings {
        buttons: cfg.buttons.iter().copied().filter(|&(vk, _)| !cfg.flight.claims(vk)).collect(),
        focus_vks: cfg.focus_vks.iter().copied().filter(|&vk| !cfg.flight.claims(vk)).collect(),
        ..cfg.clone()
    };
    // A mouse button bound to flying does not also press its stand-in pad button.
    let mut mb_free = mb;
    for (vk, bit) in [(0x04, MB_MIDDLE), (0x05, MB_X1), (0x06, MB_X2)] {
        if cfg.flight.claims(vk) {
            mb_free &= !bit;
        }
    }
    free.walk_vks.clear();
    eval_buttons(&free, keys, mb_free, false, false, direct_active)
}

/// The pilot's-seat keys on the pad the game's aircraft read (RT / LT throttle
/// or climb / descend, X / B yaw, the left stick pitch and roll, RB fire, L3
/// the landing gear). Move keys that are not flight
/// keys still move the left stick; LMB / RMB stay RT / LT.
#[allow(clippy::too_many_arguments)]
fn apply_flight_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_x: &mut f32,
    left_y: &mut f32,
) {
    let f = &cfg.flight;
    let held = |vks: &[u8]| -> f32 { if any_bound_vk_held(keys, mb, vks) { 1.0 } else { 0.0 } };
    let free = |vks: &[u8]| -> f32 {
        if vks.iter().any(|&vk| !f.claims(vk) && bound_vk_held(keys, mb, vk)) { 1.0 } else { 0.0 }
    };
    *left_x = (held(&f.roll_right) - held(&f.roll_left) + free(&[cfg.move_right]) - free(&[cfg.move_left])).clamp(-1.0, 1.0);
    *left_y = (held(&f.pitch_down) - held(&f.pitch_up) + free(&[cfg.move_up]) - free(&[cfg.move_down])).clamp(-1.0, 1.0);
    *right_trigger = right_trigger.max(held(&f.throttle_up));
    *left_trigger = left_trigger.max(held(&f.throttle_down));
    // the game's aircraft scheme (as documented in upstream PRs #482 and #794):
    // yaw left / right are X / B, fire is RB, the landing gear is L3.
    if held(&f.yaw_left) > 0.0 {
        *buttons |= X;
    }
    if held(&f.yaw_right) > 0.0 {
        *buttons |= B;
    }
    if held(&f.fire) > 0.0 {
        *buttons |= RIGHT_SHOULDER;
    }
    if held(&f.gear) > 0.0 {
        *buttons |= LEFT_STICK;
    }
}

/// Of a key axis and a mouse axis, the one pushed further.
fn stronger(key: f32, mouse: f32) -> f32 {
    if mouse.abs() > key.abs() { mouse } else { key }
}

/// Builds a `PadState` from PC Mouse & Keyboard when `LARP_CONTROLS=mnk` or mouse is captured.
pub(super) fn mnk_pad(keys: &[KeyState], seat: SeatContext) -> PadState {
    if !mnk_enabled() {
        return PadState::default();
    }
    let cfg = load_config();
    let on = |vk: u8| -> f32 {
        if key_held(keys, vk) {
            1.0
        } else {
            0.0
        }
    };

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_open, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::now(), Ordering::Release);
    let wheel_open = crate::mousehook::refresh_radial_wheel_cache();

    let mb = if captured {
        MOUSE_BUTTONS.load(Ordering::Relaxed)
    } else {
        0
    };

    let SeatContext { driving, cinematic, ui_or_wheel, flying } = seat;
    let ui_or_wheel = ui_or_wheel || wheel_open || map_open;
    let flight_mouse = flying && captured && !map_open && FLIGHT_MOUSE.load(Ordering::Relaxed);

    // Right-Stick mouse hold (default Alt) for carjacking / lockpicking / fishing
    // under `LARP_MOUSE_CAMERA=direct`: temporarily pauses direct camera look and
    // steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D) // don't collide with Alt+Enter
        && !key_held(keys, 0x09); // don't collide with Alt+Tab
    // Puzzle drag (`left_stick_drag` / `right_stick_drag`): while held the
    // mouse places that stick, and it stays where the mouse leaves it.
    let drag_ok = captured && !map_open;
    let left_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.left_drag_vks);
    let right_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.right_drag_vks);
    // The mouse is on a stick now, not the direct camera.
    let mouse_on_pad = rs_mouse_held || left_drag_held || right_drag_held || flight_mouse;
    let was_on_pad = RIGHT_STICK_MOUSE_ACTIVE.swap(mouse_on_pad, Ordering::Relaxed);
    if mouse_on_pad && !was_on_pad {
        crate::mousehook::clear_motion();
    }

    let mut buttons = if flying {
        eval_flight_buttons(&cfg, keys, mb, direct_active)
    } else {
        seat_buttons(
            &cfg,
            keys,
            mb,
            SeatContext { ui_or_wheel, ..seat },
            super::prompted::prompted_buttons(),
            &HANDBRAKE_PRESS,
            direct_active,
        )
    };

    let partial_held = any_bound_vk_held(keys, mb, &cfg.partial_trigger_vks);
    let partial_level = f32::from_bits(PARTIAL_TRIGGER_BITS.load(Ordering::Relaxed));
    let level = keyboard_pressure(
        &mut buttons,
        &PARTIAL_KEYS_HELD,
        partial_held,
        WHEEL_ACCUM.swap(0, Ordering::Relaxed),
        partial_level,
    );
    if level != partial_level {
        PARTIAL_TRIGGER_BITS.store(level.to_bits(), Ordering::Relaxed);
        tracing::info!(level, "controls: partial trigger level");
    }

    // Triggers: a mouse-button bind (e.g. `rt = Mouse4`) is read from the
    // mouse buttons; the hard LMB/RMB claims only stand while that trigger
    // is not itself bound to a mouse button, so rebinding a trigger frees
    // the mouse button it used to own.
    let bound_trigger = |vk: u8, hard_bit: u32| -> f32 {
        if bound_vk_held(keys, mb, vk) {
            1.0
        } else if !is_mouse_vk(vk) && mb & hard_bit != 0 {
            1.0
        } else {
            0.0
        }
    };
    let mut left_trigger = bound_trigger(cfg.left_trigger_vk, MB_RIGHT);
    let mut right_trigger = bound_trigger(cfg.right_trigger_vk, MB_LEFT);
    let mut left_y = on(cfg.move_up) - on(cfg.move_down);
    let mut left_x = on(cfg.move_right) - on(cfg.move_left);
    if !driving && !flying {
        let moving = left_x != 0.0 || left_y != 0.0;
        if step_shift_sprint_toggle(
            SHIFT_SPRINT_TOGGLE_ENABLED.load(Ordering::Relaxed),
            key_held(keys, 0x10),
            moving,
            &SHIFT_SPRINT_PREV_HELD,
            &SHIFT_SPRINT_ACTIVE,
        ) {
            buttons |= LEFT_STICK;
        }
    }
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            ui_or_wheel,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
    } else if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    }
    left_trigger = press_partially(partial_held, level, left_trigger);
    right_trigger = press_partially(partial_held, level, right_trigger);

    // The world map's clicks (`crate::mapmouse`): short presses of A, B, X,
    // LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Weapon-aware extras (off unless asked): unarmed LMB melee, and the
    // aiming sensitivity. The weapon is read only when one of them is on.
    let weapon_extras = LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0;
    let on_foot = weapon_extras && crate::vehicle::seat() == crate::vehicle::Seat::None;
    let unarmed = if weapon_extras && on_foot { crate::vehicle::is_unarmed() } else { None };
    apply_lmb_melee(on_foot, wheel_open, mb, LMB_MELEE.load(Ordering::Relaxed), unarmed, &mut buttons);
    ARMED_AIMING.store(
        on_foot && !wheel_open && unarmed == Some(false) && left_trigger > 0.5,
        Ordering::Relaxed,
    );

    let dx = RAW_DX.swap(0, Ordering::Relaxed) as f32;
    let dy = RAW_DY.swap(0, Ordering::Relaxed) as f32;
    let sens = camera_look_sensitivity();
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    let (left_drag, right_drag) = {
        let mut d = DRAG.lock().unwrap_or_else(|e| e.into_inner());
        let range = drag_range();
        (
            advance_drag(&mut d.left, left_drag_held, dx, dy, range, invert_y),
            advance_drag(&mut d.right, right_drag_held, dx, dy, range, invert_y),
        )
    };
    // With the direct camera (LARP_MOUSE_CAMERA=direct) live, the mouse turns the camera
    // itself (`mousehook`), not the stick; in menus, the map, the weapon wheel, and while
    // holding `right_stick_mouse` (Alt) for minigames it stays here.
    let (mut rx, mut ry) = if let Some(r) = right_drag {
        r
    } else if left_drag.is_some() {
        (0.0, 0.0)
    } else if flight_mouse {
        let (mx, my) = smooth_mouse_stick(dx, dy, sens, invert_y);
        left_x = stronger(left_x, mx);
        left_y = stronger(left_y, my);
        (0.0, 0.0)
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        (0.0, 0.0)
    } else if crate::mapmouse::wheel_only() && MAP_OPEN_HINT.load(Ordering::Relaxed) {
        // On the map with `LARP_MAP_MOUSE=wheel` the mouse moves nothing.
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    // Keyboard arrow-style fallback for right stick (I/J/K/L) normalized to unit circle
    // so diagonal minigame sweeps stay circular instead of sqrt(2) corners.
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = normalize_unit_circle(on(b'L') - on(b'J'), on(b'I') - on(b'K'));
    }

    if !driving && !flying && cfg.walk_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) {
        let scale = match WALK_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_WALK_SCALE,
            bits => f32::from_bits(bits),
        };
        (left_x, left_y) = walk_stick(left_x, left_y, scale);
    }
    if let Some(l) = left_drag {
        (left_x, left_y) = l;
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x: rx,
        right_y: ry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_the_virtual_pad_presses_are_not_forwarded_to_the_title_keyboard() {
        let cfg = build_bindings(&HashMap::new());
        let mut keys = vec![ks(0x20), ks(0xA0), ks(b'W'), ks(b'H'), ks(b'E'), ks(0x0D), ks(b'X')];
        cfg.strip_pad_keys(&mut keys, SeatContext::default());
        assert_eq!(keys.iter().map(|k| k.virtual_key).collect::<Vec<_>>(), vec![b'W', b'H']);
    }

    fn kept(cfg: &Bindings, held: &[u8], seat: SeatContext) -> Vec<u8> {
        let mut keys: Vec<KeyState> = held.iter().map(|&vk| ks(vk)).collect();
        cfg.strip_pad_keys(&mut keys, seat);
        keys.iter().map(|k| k.virtual_key).collect()
    }

    #[test]
    fn gas_brake_and_lean_keys_stay_off_the_title_keyboard_only_at_the_wheel() {
        let custom = HashMap::from([("sprint".to_owned(), "J".to_owned()), ("crouch".to_owned(), "K".to_owned())]);
        let cfg = build_bindings(&custom);
        let held = [b'W', b'S', 0xA0, 0xA3, b'D'];
        let on_foot = SeatContext::default();
        assert_eq!(kept(&cfg, &held, on_foot), held.to_vec(), "movement and Shift / Ctrl pass on foot");

        let driving = SeatContext { driving: true, ..on_foot };
        assert_eq!(kept(&cfg, &held, driving), vec![b'D'], "W / S are gas and brake, Shift / Ctrl lean");
        let cinematic = SeatContext { cinematic: true, ..driving };
        assert_eq!(kept(&cfg, &held, cinematic), vec![b'D']);
        assert_eq!(kept(&cfg, &held, SeatContext { flying: true, ..on_foot }), held.to_vec());

        let arrows = build_bindings(&HashMap::from([
            ("move_up".to_owned(), "Up".to_owned()),
            ("move_down".to_owned(), "Down".to_owned()),
        ]));
        assert_eq!(kept(&arrows, &[b'W', b'S', 0x26, 0x28], driving), vec![b'W', b'S']);
    }

    #[test]
    fn driving_keys_reach_the_title_keyboard_unless_keyboard_driving_has_the_wheel() {
        let custom = HashMap::from([
            ("jump".to_owned(), "J".to_owned()),
            ("horn".to_owned(), "H".to_owned()),
            ("radio_wheel".to_owned(), "G".to_owned()),
            ("headlights".to_owned(), "U".to_owned()),
        ]);
        let cfg = build_bindings(&custom);
        let held = [0x20, b'J', b'H', b'G', b'U'];
        let on_foot = SeatContext::default();
        assert_eq!(kept(&cfg, &held, on_foot), vec![0x20, b'H', b'G', b'U'], "only J presses the pad on foot");

        let driving = SeatContext { driving: true, ..on_foot };
        assert!(kept(&cfg, &held, driving).is_empty(), "Space is the handbrake, H / G / U the car keys");

        let cinematic = SeatContext { cinematic: true, ..driving };
        assert_eq!(kept(&cfg, &held, cinematic), vec![0x20], "Cinematic Camera gives Space back to its on-foot key");

        let flying = SeatContext { flying: true, ..on_foot };
        assert_eq!(kept(&cfg, &held, flying), vec![0x20, b'H', b'G', b'U']);
    }

    #[test]
    fn flight_keys_are_swallowed_only_in_the_pilots_seat() {
        let custom = HashMap::from([
            ("flight_throttle_up".to_owned(), "T".to_owned()),
            ("flight_yaw_left".to_owned(), "Y".to_owned()),
            ("flight_gear".to_owned(), "O".to_owned()),
        ]);
        let cfg = build_bindings(&custom);
        let held = [b'T', b'Y', b'O', b'W'];
        let on_foot = SeatContext::default();
        assert_eq!(kept(&cfg, &held, on_foot), held.to_vec());
        assert_eq!(kept(&cfg, &held, SeatContext { driving: true, ..on_foot }), vec![b'T', b'Y', b'O']);
        assert_eq!(kept(&cfg, &held, SeatContext { flying: true, ..on_foot }), vec![b'W']);
    }

    #[test]
    fn partial_trigger_holds_a_pressed_trigger_at_its_level() {
        assert_eq!(build_bindings(&HashMap::new()).partial_trigger_vks, vec![b'N']);
        let unbound = HashMap::from([("partial_trigger".to_owned(), "none".to_owned())]);
        assert!(build_bindings(&unbound).partial_trigger_vks.is_empty());

        assert_eq!(press_partially(true, DEFAULT_PARTIAL_TRIGGER, 1.0), 0.5);
        assert_eq!(press_partially(true, DEFAULT_PARTIAL_TRIGGER, 0.0), 0.0);
        assert_eq!(press_partially(false, DEFAULT_PARTIAL_TRIGGER, 1.0), 1.0);

        let level = |text: &str| partial_trigger_level_from(&HashMap::from([("partial_trigger_level".to_owned(), text.to_owned())]));
        assert_eq!(partial_trigger_level_from(&HashMap::new()), 0.5);
        assert_eq!(level(" 0.3 "), 0.3);
        assert_eq!(level("7"), 1.0);
        assert_eq!(level("-1"), 0.0);
        assert_eq!(level("NaN"), 0.5);
    }

    #[test]
    fn pad_pressure_environment_selects_auto_forced_or_off() {
        assert_eq!(PadPressureMode::parse(None), PadPressureMode::Auto);
        assert_eq!(PadPressureMode::parse(Some("auto")), PadPressureMode::Auto);
        assert_eq!(PadPressureMode::parse(Some("1")), PadPressureMode::Forced);
        for off in [" 0 ", "off", "FALSE", "no"] {
            assert_eq!(PadPressureMode::parse(Some(off)), PadPressureMode::Off);
        }
    }

    #[test]
    fn digital_pad_can_hold_and_step_partial_pressure_without_firing_dpad_actions() {
        let mut pressure = PadPressure { level: Some(0.5), ..PadPressure::default() };
        let mut apply = |pad| pressure.apply(pad, PadPressureMode::Auto, false);
        let clicks = PadState { buttons: LEFT_STICK | RIGHT_STICK | A, ..PadState::default() };
        assert_eq!(apply(clicks), clicks);
        let full = PadState { right_trigger: 1.0, ..PadState::default() };
        assert_eq!(apply(full), full);

        let held = PadState { buttons: clicks.buttons, ..full };
        let expected = PadState { buttons: A, right_trigger: 0.5, ..full };
        assert_eq!(apply(held), expected);
        let higher = PadState { buttons: held.buttons | UP, ..held };
        let expected = PadState { right_trigger: 0.6, ..expected };
        assert_eq!(apply(higher), expected);
        assert_eq!(apply(higher), expected);
        assert_eq!(apply(held), expected);
        let lower = PadState { buttons: held.buttons | DOWN, ..held };
        assert_eq!(apply(lower).right_trigger, 0.5);
        assert_eq!(apply(full), full);
    }

    #[test]
    fn an_observed_analog_trigger_disables_auto_pressure_only_on_that_pad() {
        let mode = PadPressureMode::Auto;
        let mut analog = PadPressure::default();
        let mut digital = PadPressure { level: Some(0.5), ..PadPressure::default() };
        let partial = PadState { left_trigger: 0.5, ..PadState::default() };
        assert_eq!(analog.apply(partial, mode, false), partial);

        let full = PadState {
            buttons: LEFT_STICK | RIGHT_STICK | UP,
            right_trigger: 1.0,
            ..PadState::default()
        };
        assert_eq!(analog.apply(full, mode, false), full);
        let down = PadState { buttons: LEFT_STICK | RIGHT_STICK | DOWN, ..full };
        assert_eq!(analog.apply(down, mode, false), down);
        assert_eq!(digital.apply(full, mode, false), PadState { right_trigger: 0.6, ..PadState::default() });
    }

    #[test]
    fn forced_pad_pressure_still_engages_after_an_analog_trigger_sample() {
        let mut pressure = PadPressure { level: Some(0.5), ..PadPressure::default() };
        let mode = PadPressureMode::parse(Some("1"));
        let buttons = LEFT_STICK | RIGHT_STICK | DOWN;
        let partial = PadState { buttons, left_trigger: 0.5, ..PadState::default() };
        assert_eq!(pressure.apply(partial, mode, false), partial);
        let full = PadState { left_trigger: 1.0, ..partial };
        assert_eq!(pressure.apply(full, mode, false), PadState { left_trigger: 0.4, ..PadState::default() });
    }

    #[test]
    fn pad_pressure_latch_survives_trigger_jitter_until_both_clicks_release() {
        let mut pressure = PadPressure { level: Some(0.5), ..PadPressure::default() };
        let mode = PadPressureMode::Auto;
        let held = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            right_trigger: 1.0,
            ..PadState::default()
        };
        let clamped = PadState { right_trigger: 0.5, ..PadState::default() };
        assert_eq!(pressure.apply(held, mode, false), clamped);
        for trigger in [0.99, 1.0, 0.99, 0.5, 0.0, 1.0] {
            let jitter = PadState { right_trigger: trigger, ..held };
            assert_eq!(
                pressure.apply(jitter, mode, false),
                PadState { right_trigger: trigger.min(0.5), ..clamped },
            );
        }
        let blocked = PadState { buttons: LEFT_STICK | UP, right_trigger: 0.0, ..held };
        assert_eq!(pressure.apply(blocked, mode, true), blocked);
        for buttons in [LEFT_STICK, RIGHT_STICK, held.buttons] {
            let still_held = PadState { buttons, ..held };
            assert_eq!(pressure.apply(still_held, mode, false), clamped);
        }
        let released = PadState { buttons: 0, ..held };
        assert_eq!(pressure.apply(released, mode, false), released);
        assert_eq!(pressure.apply(held, mode, false), held);
    }

    #[test]
    fn keyboard_drill_pressure_steps_also_work_without_a_mouse() {
        let held_steps = AtomicU32::new(0);
        let tick = |buttons, partial, wheel, level| {
            let mut buttons = buttons;
            let level = keyboard_pressure(&mut buttons, &held_steps, partial, wheel, level);
            (buttons, level)
        };
        assert_eq!(tick(UP, false, 120, 0.5), (UP | LEFT, 0.5));
        assert_eq!(tick(UP | A, true, 0, 0.5), (A, 0.6));
        assert_eq!(tick(UP | A, true, 0, 0.6), (A, 0.6));
        assert_eq!(tick(0, true, 0, 0.6), (0, 0.6));
        assert_eq!(tick(DOWN, true, 0, 0.6), (0, 0.5));
        assert_eq!(tick(0, true, 120, 0.5), (0, 0.6));
    }

    #[test]
    fn a_partial_trigger_reaches_the_title_at_its_level_through_the_tap_keeper() {
        let _ = load_config();
        PARTIAL_TRIGGER_BITS.store(0.6_f32.to_bits(), Ordering::Relaxed);
        let mut taps = super::super::taps::Taps::default();

        let partial = mnk_pad(&[ks(b'Z'), ks(b'N')], SeatContext::default());
        assert_eq!(partial.left_trigger, 0.6);
        assert_eq!(taps.poll(partial, true, 8_000).left_trigger, 0.6);
        assert_eq!(taps.poll(partial, true, 16_000).left_trigger, 0.6);

        let full = mnk_pad(&[ks(b'Z')], SeatContext::default());
        assert_eq!(full.left_trigger, 1.0);
        assert_eq!(taps.poll(full, true, 24_000).left_trigger, 1.0);
        assert_eq!(taps.poll(mnk_pad(&[ks(b'Z'), ks(b'N')], SeatContext::default()), true, 32_000).left_trigger, 0.6);
    }

    #[test]
    fn wheel_steps_the_partial_level_within_0_and_1_while_held_and_the_d_pad_otherwise() {
        assert_eq!(wheel_input(120, false, 0.5), (LEFT, 0.5));
        assert_eq!(wheel_input(-120, false, 0.5), (RIGHT, 0.5));
        assert_eq!(wheel_input(0, true, 0.5), (0, 0.5));
        assert_eq!(wheel_input(120, true, 0.5), (0, 0.6));
        assert_eq!(wheel_input(-120, true, 0.5), (0, 0.4));
        assert_eq!(wheel_input(60, true, 0.5), (0, 0.55));

        let mut level = 0.5;
        let mut seen = Vec::new();
        for wheel in [120; 8].into_iter().chain([-120; 14]).chain([240; 3]) {
            level = wheel_input(wheel, true, level).1;
            assert!((0.0..=1.0).contains(&level), "{level}");
            seen.push(level);
        }
        assert_eq!(seen[3], 0.9);
        assert_eq!(seen[4], 1.0);
        assert_eq!(seen[7], 1.0);
        assert_eq!(seen[21], 0.0);
        assert_eq!(seen[24], 0.6);
    }

    fn pad_bits(cfg: &Bindings, vk: u8) -> Vec<u32> {
        cfg.buttons.iter().filter(|&&(bound, _)| bound == vk).map(|&(_, bit)| bit).collect()
    }

    fn control(key: &str) -> &'static ControlMeta {
        CONTROLS.iter().find(|m| m.key == key).unwrap()
    }

    #[test]
    fn a_saved_rebind_reloads_without_a_legacy_alias_or_hidden_bind_pressing_the_old_button() {
        let mut raw = "[controls]\njump = J\nx = E\n".to_owned();
        let mut entries = parse_ini_text(&raw);
        assert_eq!(pad_bits(&build_bindings(&entries), b'E'), vec![X, RIGHT], "the duplicate the old code left");

        rebind_entries(&mut entries, &mut raw, control("interact"), b'E');
        let reloaded = parse_ini_text(&raw);
        assert_eq!(reloaded, entries);
        assert!(!reloaded.contains_key("x"));
        assert_eq!(reloaded.get("jump").map(String::as_str), Some("none"), "J was shadowed by x and stays off");
        let cfg = build_bindings(&reloaded);
        assert_eq!(pad_bits(&cfg, b'E'), vec![RIGHT]);
        assert!(pad_bits(&cfg, b'J').is_empty());

        rebind_entries(&mut entries, &mut raw, control("jump"), 0x0D);
        let reloaded = parse_ini_text(&raw);
        assert_eq!(reloaded, entries);
        assert_eq!(reloaded.get("confirm").map(String::as_str), Some("none"));
        let cfg = build_bindings(&reloaded);
        assert_eq!(pad_bits(&cfg, 0x0D), vec![X]);
        assert!(pad_bits(&cfg, b'J').is_empty());
    }

    #[test]
    fn rebinding_never_revives_a_control_switched_off_over_an_old_alias() {
        let mut raw = "[controls]\nmenu = none\nstart = E, J\n".to_owned();
        let mut entries = parse_ini_text(&raw);
        let before = build_bindings(&entries);
        assert_eq!(pad_bits(&before, b'E'), vec![RIGHT]);
        assert!(pad_bits(&before, b'J').is_empty());

        rebind_entries(&mut entries, &mut raw, control("interact"), b'E');
        let reloaded = parse_ini_text(&raw);
        assert_eq!(reloaded, entries);
        assert_eq!(reloaded.get("menu").map(String::as_str), Some("none"));
        assert!(!reloaded.contains_key("start"));
        let cfg = build_bindings(&reloaded);
        assert_eq!(pad_bits(&cfg, b'E'), vec![RIGHT]);
        assert!(pad_bits(&cfg, b'J').is_empty());
        assert!(pad_bits(&cfg, 0x1B).is_empty());
    }

    #[test]
    fn rebind_clearing_reads_each_control_the_way_the_bindings_load_it() {
        let honoured = |entries: &HashMap<String, String>| -> Vec<u8> {
            let cfg = build_bindings(entries);
            let mut vks: Vec<u8> = cfg
                .buttons
                .iter()
                .map(|&(vk, _)| vk)
                .chain([
                    cfg.left_trigger_vk,
                    cfg.right_trigger_vk,
                    cfg.move_up,
                    cfg.move_down,
                    cfg.move_left,
                    cfg.move_right,
                    cfg.handbrake_vk,
                    cfg.right_stick_mouse_vk,
                ])
                .chain(cfg.focus_vks.iter().copied())
                .chain(cfg.vehicle_pedal_keys())
                .chain(cfg.walk_vks.iter().copied())
                .chain(cfg.horn_vks.iter().copied())
                .chain(cfg.radio_vks.iter().copied())
                .chain(cfg.headlights_vks.iter().copied())
                .chain(cfg.left_drag_vks.iter().copied())
                .chain(cfg.right_drag_vks.iter().copied())
                .chain(cfg.partial_trigger_vks.iter().copied())
                .chain(cfg.flight.all())
                .filter(|vk| matches!(vk, 0x76 | 0x77))
                .collect();
            vks.sort_unstable();
            vks.dedup();
            vks
        };
        let effective = |entries: &HashMap<String, String>, meta: &ControlMeta| -> Vec<u8> {
            let mut vks = effective_vks(entries, meta);
            vks.sort_unstable();
            vks
        };
        for meta in CONTROLS.iter().chain(HIDDEN_BINDS) {
            let both = HashMap::from([(meta.key.to_owned(), "F7, F8".to_owned())]);
            assert_eq!(effective(&both, meta), honoured(&both), "{}", meta.key);
            for &alias in meta.aliases {
                for (key_text, alias_text) in [("F7", "F8"), ("none", "F8"), ("F7", "none")] {
                    let entries = HashMap::from([
                        (meta.key.to_owned(), key_text.to_owned()),
                        (alias.to_owned(), alias_text.to_owned()),
                    ]);
                    assert_eq!(effective(&entries, meta), honoured(&entries), "{} / {alias}", meta.key);
                }
            }
        }
    }

    #[test]
    fn rebinding_a_key_clears_it_from_other_controls_in_the_same_context() {
        let defaults = HashMap::new();
        let cleared = |entries: &HashMap<String, String>, key: &str, vk: u8| {
            duplicate_binds(entries, key, vk)
                .into_iter()
                .map(|(m, rest)| (m.key, rest))
                .collect::<Vec<_>>()
        };
        assert_eq!(cleared(&defaults, "jump", b'E'), vec![("interact", "none".to_owned())]);
        assert_eq!(cleared(&defaults, "jump", 0x10), vec![("sprint", "none".to_owned())]);
        assert_eq!(cleared(&defaults, "jump", 0x20), Vec::new(), "already its own key");
        assert_eq!(cleared(&defaults, "handbrake", 0x20), Vec::new(), "jump is an on-foot key");
        assert_eq!(cleared(&defaults, "horn", b'Q'), Vec::new(), "cover is an on-foot key");

        let several = HashMap::from([("x".to_owned(), "Space, G".to_owned())]);
        assert_eq!(cleared(&several, "interact", b'G'), vec![("jump", "Space".to_owned())]);

        let unbound = HashMap::from([("interact".to_owned(), "none".to_owned())]);
        assert_eq!(cleared(&unbound, "jump", b'E'), Vec::new());

        assert_eq!(cleared(&defaults, "jump", 0x0D), vec![("confirm", "none".to_owned())]);
        assert_eq!(cleared(&defaults, "reload", 0x08), vec![("cancel", "none".to_owned())]);
        assert_eq!(cleared(&defaults, "interact", b'P'), vec![("pause", "none".to_owned())]);
        assert_eq!(cleared(&defaults, "handbrake", 0x0D), Vec::new(), "confirm is an on-foot key");

        let both_names = HashMap::from([("jump".to_owned(), "J".to_owned()), ("x".to_owned(), "E".to_owned())]);
        assert_eq!(cleared(&both_names, "interact", b'E'), vec![("jump", "none".to_owned())]);
        let shadowed = HashMap::from([("jump".to_owned(), "E".to_owned()), ("x".to_owned(), "J".to_owned())]);
        assert_eq!(cleared(&shadowed, "interact", b'E'), vec![("jump", "J".to_owned())]);
        let disabled = HashMap::from([("menu".to_owned(), "none".to_owned()), ("start".to_owned(), "E, J".to_owned())]);
        assert_eq!(cleared(&disabled, "interact", b'E'), vec![("menu", "none".to_owned())]);
        let second_key = HashMap::from([("move_up".to_owned(), "W, Up".to_owned())]);
        assert_eq!(cleared(&second_key, "dpad_up", 0x26), vec![("move_up", "W".to_owned())]);

        let driving = HashMap::from([("horn".to_owned(), "H".to_owned())]);
        assert_eq!(cleared(&driving, "headlights", b'H'), vec![("horn", "none".to_owned())]);
        assert_eq!(cleared(&driving, "flight_gear", b'H'), Vec::new());
    }

    #[test]
    #[cfg(windows)]
    fn gamepad_cursor_hides_only_over_foreground_client_area() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        assert!(should_hide_client_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, true, true));
        assert!(!should_hide_client_cursor(wm::WM_SETCURSOR, wm::HTCAPTION as isize, true, true));
        assert!(!should_hide_client_cursor(wm::WM_SETCURSOR, wm::HTLEFT as isize, true, true));
        assert!(!should_hide_client_cursor(wm::WM_SETCURSOR, wm::HTCLIENT as isize, false, true));
        assert!(!should_hide_client_cursor(wm::WM_MOUSEMOVE, wm::HTCLIENT as isize, true, true));
    }

    #[test]
    #[cfg(windows)]
    fn map_cursor_keeps_its_hide_count_until_the_client_releases_it() {
        use std::cell::Cell;

        for initial in [-2, 0, 2] {
            let mut visibility = CursorVisibility::default();
            let count = Cell::new(initial);
            let show = |visible| {
                let next = count.get() + if visible { 1 } else { -1 };
                count.set(next);
                next
            };
            visibility.update(arrow_may_hide(false, false), show);
            let hidden = count.get();
            assert!(hidden < 0);
            // Play, map open, mixed-input handoff, map close.
            for _ in 0..4 {
                visibility.update(arrow_may_hide(false, false), show);
                assert_eq!(count.get(), hidden);
            }
            for (settings, released) in [(true, false), (false, true)] {
                visibility.update(arrow_may_hide(settings, released), show);
                visibility.update(false, show); // Already out of the client.
                assert_eq!(count.get(), initial);
                visibility.update(true, show);
            }
            visibility.update(false, show); // Focus lost or nonclient hit.
            assert_eq!(count.get(), initial);
        }
    }

    #[test]
    fn map_hides_the_windows_arrow_and_recaptures_on_a_client_cursor_message() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let client = wm::HTCLIENT as isize;
        let caption = wm::HTCAPTION as isize;
        assert!(should_hide_client_cursor(wm::WM_SETCURSOR, client, true, true));
        assert!(!should_hide_client_cursor(wm::WM_SETCURSOR, client, true, false));
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, client, true, false, false), Some(true));
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, caption, true, false, false), None);
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, client, false, false, false), None);
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, client, true, true, false), None);
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, client, true, false, true), Some(false));
    }

    #[test]
    fn the_map_hides_the_arrow_only_over_itself_while_focused_and_not_released() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let client = wm::HTCLIENT as isize;
        let on_the_map = |foreground, hide, wheel_only, over_map| {
            hides_client_cursor(wm::WM_SETCURSOR, client, foreground, hide, true, wheel_only, || over_map)
        };
        assert!(on_the_map(true, arrow_may_hide(false, false), false, true));
        assert!(!on_the_map(true, arrow_may_hide(false, false), false, false));
        assert!(on_the_map(true, arrow_may_hide(false, false), true, false));
        assert!(!on_the_map(true, arrow_may_hide(false, true), false, true));
        assert!(!on_the_map(true, arrow_may_hide(true, false), false, true));
        assert!(!on_the_map(false, arrow_may_hide(false, false), false, true));
        assert!(!hides_client_cursor(wm::WM_SETCURSOR, wm::HTCAPTION as isize, true, true, true, false, || true));

        let in_play = |foreground, hide| {
            hides_client_cursor(wm::WM_SETCURSOR, client, foreground, hide, false, false, || {
                unreachable!("the pointer is only placed while the map is open")
            })
        };
        assert!(in_play(true, true));
        assert!(!in_play(true, false));
        assert!(!in_play(false, true));
    }

    #[test]
    fn f6_on_the_map_keeps_the_mouse_free_after_the_map_closes() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let client = wm::HTCLIENT as isize;
        let press = |captured, on_map, user_released| {
            let p = f6_toggle(captured, on_map, user_released);
            (p.capture, p.user_released, p.map_released)
        };
        assert_eq!(press(true, false, false), (false, true, false));
        assert_eq!(press(true, true, false), (false, true, false));
        assert_eq!(press(false, false, true), (true, false, false));
        assert_eq!(press(false, false, false), (true, false, false));

        let (capture, user_released, map_released) = press(false, true, false);
        assert_eq!((capture, user_released, map_released), (false, true, true), "the map already let go, F6 keeps the mouse free");
        assert_eq!(map_close_capture(wm::WM_MOUSEMOVE, client, true, false, user_released), Some(false));
        assert_eq!(map_close_capture(wm::WM_SETCURSOR, client, true, false, user_released), Some(false));

        let (capture, user_released, map_released) = press(false, true, user_released);
        assert_eq!((capture, user_released, map_released), (false, false, true), "a second F6 on the map hands the mouse back at close");
        assert_eq!(map_close_capture(wm::WM_MOUSEMOVE, client, true, false, user_released), Some(true));

        let released_before_the_map = press(true, false, false);
        let on_the_map = press(false, true, released_before_the_map.1);
        assert_eq!(on_the_map, (false, false, true), "F6 on the map after an F6 release still recaptures at close");
    }

    fn ks(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..Default::default()
        }
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini_text(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    /// A controls.ini in UTF-16 (PowerShell 5's `>` and `Out-File`, Notepad's
    /// "Unicode") or in a code page (an accented comment saved as ANSI) is
    /// read, not skipped as if there were none.
    #[test]
    fn a_controls_ini_that_is_not_utf8_is_read() {
        let dir = std::env::temp_dir().join(format!("larp-controls-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let text = "jump = E\r\nsensitivity = 2\r\n";
        let mut le = vec![0xFF, 0xFE];
        le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        let mut be = vec![0xFE, 0xFF];
        be.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
        let ansi = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();
        for (name, bytes) in [("le.ini", le), ("be.ini", be), ("ansi.ini", ansi)] {
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("the file written");
            let map = parse_ini_text(&read_controls(&path).unwrap_or_default());
            let value = |key: &str| map.get(key).cloned();
            assert_eq!(value("jump").as_deref(), Some("E"), "{name}");
            assert_eq!(value("sensitivity").as_deref(), Some("2"), "{name}");
        }
        assert_eq!(read_controls(&dir.join("missing.ini")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_controls_text_preserves_keyboard_driving_on_and_off() {
        for (enabled, expected) in [(false, "0"), (true, "1")] {
            let parsed = parse_ini_text(&default_controls_ini_text(enabled));
            assert_eq!(
                parsed.get("keyboard_driving").map(String::as_str),
                Some(expected)
            );
        }
    }

    #[test]
    fn walk_key_is_unbound_by_default_and_read_from_controls_ini() {
        let none = build_bindings(&parse_ini_text("sprint = SHIFT\n"));
        if std::env::var("LARP_WALK_KEY").is_err() {
            assert!(none.walk_vks.is_empty());
        }
        let cfg = build_bindings(&parse_ini_text("walk = G, Mouse4\n"));
        assert_eq!(cfg.walk_vks, vec![b'G', 0x05]);
        let off = build_bindings(&parse_ini_text("walk = none\n"));
        assert!(off.walk_vks.is_empty());
    }

    fn preset_map(p: Profile) -> HashMap<String, String> {
        p.preset().iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect()
    }

    #[test]
    fn profile_of_a_file_without_the_key_keeps_existing_files_working() {
        // No file / no binding keys: the built-in Modern PC default.
        assert_eq!(infer_profile(&parse_ini_text("sensitivity = 2.0\n")), Profile::Modern);
        // Bindings from before profiles: Custom, nothing is rewritten.
        assert_eq!(infer_profile(&parse_ini_text("sprint = Ctrl\n")), Profile::Custom);
        // A file that holds exactly the Classic PC layout is recognised as it.
        assert_eq!(infer_profile(&preset_map(Profile::Classic)), Profile::Classic);
    }

    #[test]
    fn profile_key_is_believed_only_while_bindings_match() {
        let mut classic = preset_map(Profile::Classic);
        classic.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&classic), Profile::Classic);
        classic.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&classic), Profile::Custom, "one edited binding");
        let mut modern = HashMap::new();
        modern.insert("profile".to_owned(), "modern".to_owned());
        assert_eq!(infer_profile(&modern), Profile::Modern);
        modern.insert("sprint".to_owned(), "Ctrl".to_owned());
        assert_eq!(infer_profile(&modern), Profile::Custom);
        // Custom stays Custom even if the bindings equal a preset.
        let mut custom = preset_map(Profile::Classic);
        custom.insert("profile".to_owned(), "custom".to_owned());
        assert_eq!(infer_profile(&custom), Profile::Custom);
    }

    #[test]
    fn switching_profile_replaces_bindings_and_keeps_options() {
        let mut text = "# my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed, entries, "text and entries agree");
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("SPACE"));
        assert_eq!(parsed.get("crouch").map(String::as_str), Some("SHIFT"));
        assert!(!parsed.contains_key("a") && !parsed.contains_key("lb"));
        assert_eq!(parsed.get("profile").map(String::as_str), Some("classic"));
        assert!(text.contains("# my file"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);

        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("profile").map(String::as_str), Some("modern"));
        assert!(!parsed.contains_key("jump") && !parsed.contains_key("horn"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(infer_profile(&parsed), Profile::Modern);
        // Modern PC is exactly the default bindings.
        assert_eq!(build_bindings(&parsed), build_bindings(&HashMap::new()));

        // Custom keeps the bindings, only names them.
        let mut text = "jump = J\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Custom);
        assert_eq!(parse_ini_text(&text).get("jump").map(String::as_str), Some("J"));
        assert_eq!(infer_profile(&parse_ini_text(&text)), Profile::Custom);
    }

    #[test]
    fn classic_preset_only_uses_known_binding_keys_and_valid_keys() {
        let names = binding_key_names();
        for &(k, v) in CLASSIC_PRESET {
            assert!(names.contains(&k), "{k} is not a binding key");
            if !v.eq_ignore_ascii_case("none") {
                for part in v.split(',') {
                    assert!(parse_vk(part.trim()).is_some(), "{k} = {v}: bad key {part}");
                }
            }
        }
        assert_ne!(build_bindings(&preset_map(Profile::Classic)), build_bindings(&HashMap::new()));
    }

    #[test]
    fn horn_and_radio_keys_act_only_in_a_vehicle() {
        let mut b = default_bindings();
        b.horn_vks = vec![b'G'];
        b.radio_vks = vec![b'Q'];
        // On foot: Q is cover (RB), G does nothing.
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, false, false, false), 0);
        // Driving: G is the horn (LS), Q is D-pad Left (radio / vehicle menu), not cover (RB).
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
        b.headlights_vks = vec![b'H'];
        // On foot H does nothing; driving, H is headlights (B).
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
    }

    #[test]
    fn classic_preset_keys_emit_the_games_default_pad_actions() {
        let b = build_bindings(&preset_map(Profile::Classic));
        let press = |vk: u8| eval_buttons(&b, &[ks(vk)], 0, false, false, false);
        // Shift runs (L3), it does not jump (A).
        assert_eq!(press(0x10), LEFT_STICK);
        // Space jumps (A), it does not melee (X).
        assert_eq!(press(0x20), A);
        // Ctrl crouches (B).
        assert_eq!(press(0x11), B);
        // F / E interact or enter (Y), not D-pad Right.
        assert_eq!(press(b'F'), Y);
        assert_eq!(press(b'E'), Y);
        // R is unbound (no reload button); Q is cover (RB); C looks behind (R3).
        assert_eq!(press(b'R'), 0);
        assert_eq!(press(b'Q'), RIGHT_SHOULDER);
        assert_eq!(press(b'C'), RIGHT_STICK);
        // Tab is the loadout / holster (LB); CapsLock is focus (LS+RS).
        assert_eq!(press(0x09), LEFT_SHOULDER);
        assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK);
        // Keyboard B and Mouse3 are melee (X).
        assert_eq!(press(b'B'), X);
        assert_eq!(eval_buttons(&b, &[], MB_MIDDLE, false, false, false), X);
        // In a vehicle: Space handbrake is A (same button), G horn, Q D-pad Left, H headlights.
        assert_eq!(eval_buttons(&b, &[ks(0x20)], 0, true, false, false), A);
        assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, true, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
        assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), B);
        // On foot G walks (no pad button) and H is only headlights in a vehicle.
        assert_eq!(press(b'G'), 0);
        assert_eq!(press(b'H'), 0);
    }

    #[test]
    fn walk_stick_keeps_direction_and_shortens() {
        let (x, y) = walk_stick(1.0, 1.0, 0.4);
        assert!((x.hypot(y) - 0.4).abs() < 1e-5);
        assert!((x - y).abs() < 1e-6);
        let (x, y) = walk_stick(0.0, -1.0, 0.4);
        assert!(x.abs() < 1e-6 && (y + 0.4).abs() < 1e-6);
        assert_eq!(walk_stick(0.0, 0.0, 0.4), (0.0, 0.0));
    }

    #[test]
    fn ads_sensitivity_scales_only_while_aiming_armed() {
        assert!((effective_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
        assert!((effective_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);
    }

    #[cfg(windows)]
    #[test]
    fn on_the_map_the_wheel_mode_keeps_the_mouse_and_gives_the_map_the_wheel_alone() {
        use windows_sys::Win32::UI::WindowsAndMessaging as wm;
        let buttons = [
            wm::WM_LBUTTONDOWN,
            wm::WM_LBUTTONUP,
            wm::WM_RBUTTONDOWN,
            wm::WM_RBUTTONUP,
            wm::WM_MBUTTONDOWN,
            wm::WM_MBUTTONUP,
            wm::WM_XBUTTONDOWN,
            wm::WM_XBUTTONUP,
        ];
        // `LARP_MAP_MOUSE=wheel`: the wheel goes to the map and only there
        // (the play handling, which makes D-pad presses of it, never sees it).
        assert_eq!(map_route(true, wm::WM_MOUSEWHEEL), MapRoute { let_go: false, to_map: true });
        // Moves, raw input, the buttons and the focus stay on the captured
        // path, as in play. The mouse is never let go, so nothing is taken
        // back when the map closes.
        for m in [wm::WM_MOUSEMOVE, wm::WM_INPUT, wm::WM_KILLFOCUS, wm::WM_SETFOCUS, wm::WM_ACTIVATE]
            .into_iter()
            .chain(buttons)
        {
            assert_eq!(map_route(true, m), MapRoute { let_go: false, to_map: false }, "message {m:#x}");
        }
        // The full map mouse, as before: let go, and the map takes the moves,
        // the buttons (not an X button's up) and the wheel.
        for m in [wm::WM_MOUSEMOVE, wm::WM_MOUSEWHEEL].into_iter().chain(buttons) {
            let to_map = m != wm::WM_XBUTTONUP;
            assert_eq!(map_route(false, m), MapRoute { let_go: true, to_map }, "message {m:#x}");
        }
        assert_eq!(map_route(false, wm::WM_INPUT), MapRoute { let_go: true, to_map: false });
    }

    #[test]
    fn discard_motion_clears_armed_aiming_so_look_sensitivity_stays_at_the_base() {
        ARMED_AIMING.store(true, Ordering::Relaxed);
        discard_motion();
        assert!(!ARMED_AIMING.load(Ordering::Relaxed));
    }


    #[test]
    fn lmb_melee_only_on_foot_unarmed_and_when_on() {
        let run = |on_foot, wheel, mb, enabled, unarmed| {
            let mut b = 0;
            apply_lmb_melee(on_foot, wheel, mb, enabled, unarmed, &mut b);
            b & X != 0
        };
        assert!(run(true, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, false, MB_LEFT, false, Some(true)));
        assert!(!run(true, false, MB_LEFT, true, Some(false)));
        assert!(!run(true, false, MB_LEFT, true, None));
        assert!(!run(false, false, MB_LEFT, true, Some(true)));
        assert!(!run(true, true, MB_LEFT, true, Some(true)));
        assert!(!run(true, false, MB_RIGHT, true, Some(true)));
    }

    #[test]
    fn reset_text_leaves_walk_to_the_environment() {
        assert!(!parse_ini_text(&default_controls_ini_text(false)).contains_key("walk"));
    }

    #[test]
    fn modifier_vks_match_left_and_right_host_keys() {
        // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
        let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
        assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
        assert!(key_held(&keys, 0xA0), "explicit LSHIFT must match VK_LSHIFT");
        assert!(!key_held(&keys, 0xA1), "explicit RSHIFT must not match VK_LSHIFT");
        assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
        assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
    }

    fn default_bindings() -> Bindings {
        Bindings {
            buttons: vec![
                (0x1B, MENU),
                (b'V', VIEW),
                (0x10, A),
                (0x0D, A),
                (0x20, X),
                (b'R', B),
                (0x08, B),
                (b'F', Y),
                (b'E', RIGHT),
                (0x27, RIGHT),
                (0x09, LEFT_SHOULDER),
                (b'Q', RIGHT_SHOULDER),
                (0x11, LEFT_STICK),
                (b'C', RIGHT_STICK),
            ],
            focus_vks: vec![0x14],
            left_trigger_vk: b'Z',
            right_trigger_vk: b'X',
            move_up: b'W',
            move_down: b'S',
            move_left: b'A',
            move_right: b'D',
            vehicle_throttle: vec![b'W'],
            vehicle_brake: vec![b'S'],
            handbrake_vk: 0x20,
            right_stick_mouse_vk: 0x12,
            walk_vks: Vec::new(),
            horn_vks: Vec::new(),
            radio_vks: Vec::new(),
            headlights_vks: Vec::new(),
            left_drag_vks: Vec::new(),
            right_drag_vks: Vec::new(),
            partial_trigger_vks: vec![b'N'],
            flight: FlightBinds::default(),
        }
    }

    fn keys_of(
        bound: &[(larp_core::pad::PadControl, Vec<u8>)],
        control: larp_core::pad::PadControl,
    ) -> Vec<u8> {
        bound
            .iter()
            .find(|(c, _)| *c == control)
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
    }

    #[test]
    fn prompts_get_the_keys_that_drive_each_control() {
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&default_bindings());
        // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
        // while mouse & keyboard reads these.
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::X), vec![0x20]);
        assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
        assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27]);
        assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
        assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
        assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
        assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
        assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
        // The mouse is the right stick: no keys, so its prompts stay a stick.
        assert!(keys_of(&bound, C::RightStickUp).is_empty());
    }

    #[test]
    fn a_key_bound_twice_to_one_control_is_listed_once() {
        use larp_core::pad::PadControl as C;
        let mut cfg = default_bindings();
        cfg.buttons.push((b'F', Y));
        cfg.right_trigger_vk = 0x01;
        let bound = bound_keys_of(&cfg);
        assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
        assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
    }

    #[test]
    fn parse_vk_supports_extended_keys() {
        assert_eq!(parse_vk("SHIFT"), Some(0x10));
        assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
        assert_eq!(parse_vk("RCTRL"), Some(0xA3));
        assert_eq!(parse_vk("F5"), Some(0x74));
        assert_eq!(parse_vk("NUM0"), Some(0x60));
        assert_eq!(parse_vk("0x45"), Some(0x45));
    }

    #[test]
    fn vk_name_round_trips_with_parse_vk() {
        for vk in [
            b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26,
            0x27, 0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0xBD,
            0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        ] {
            let name = vk_name(vk);
            assert_eq!(parse_vk(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
        }
    }

    #[test]
    fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
        let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
        let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
        assert!(updated.contains("# User comment"));
        assert!(updated.contains("[Controls]"));
        assert!(updated.contains("sprint = Ctrl"));
        assert!(!updated.contains("a = Shift"));
        assert!(updated.contains("sensitivity = 1.5"));
        let parsed = parse_ini_text(&updated);
        assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
        assert!(!parsed.contains_key("a"));
    }

    #[test]
    fn unbound_value_clears_control_binding() {
        let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
        let b = build_bindings(&map);
        assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
        assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
        assert_eq!(b.right_trigger_vk, 0);
    }

    #[test]
    fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
        // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
        let def = build_bindings(&HashMap::new());
        assert_eq!(eval_buttons(&def, &[ks(0x14)], 0, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&def, &[], MB_X1, false, false, false), LEFT_SHOULDER);

        // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
        let map = parse_ini_text("focus = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), LEFT_STICK | RIGHT_STICK);
        assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, false), RIGHT_SHOULDER);
        assert_eq!(parse_vk("Mouse4"), Some(0x05));
        assert_eq!(parse_vk("Mouse5"), Some(0x06));
        assert_eq!(vk_name(0x05), "Mouse4");
        assert_eq!(vk_name(0x06), "Mouse5");
    }

    #[test]
    fn melee_alias_and_mouse_button_trigger_binds() {
        assert_eq!(parse_vk("Mouse1"), Some(0x01));
        assert_eq!(parse_vk("LMB"), Some(0x01));
        assert_eq!(parse_vk("Mouse2"), Some(0x02));
        assert_eq!(vk_name(0x01), "Mouse1");
        assert_eq!(vk_name(0x02), "Mouse2");
        // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
        let map = parse_ini_text("melee = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), X);
        // `rt = Mouse4`: Mouse4 is claimed by the trigger, no LB fallback.
        let map = parse_ini_text("rt = Mouse4\n");
        let b = build_bindings(&map);
        assert_eq!(b.right_trigger_vk, 0x05);
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
    }

    #[test]
    fn melee_adds_a_key_for_x_beside_jump() {
        let mouse4 = |b: &Bindings| eval_buttons(b, &[], MB_X1, false, false, false);
        let space = |b: &Bindings| eval_buttons(b, &[ks(0x20)], 0, false, false, false);
        // controls.example.ini has `jump = SPACE` and suggests `melee = Mouse4`.
        let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X, "Mouse4 presses X, not LB");
        assert_eq!(space(&b), X, "Space still jumps");
        // Melee alone keeps jump's default key.
        let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
        assert_eq!(space(&b), X, "Space still jumps");
        // Each is cleared on its own.
        let b = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
        assert_eq!(mouse4(&b), X);
        assert_eq!(space(&b), 0);
        let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = none\n"));
        assert_eq!(space(&b), X);
    }

    #[test]
    fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
        let cfg = default_bindings();
        let buttons = eval_buttons(&cfg, &[ks(0x20)], 0, true, false, false);
        assert_ne!(buttons & A, 0, "Space should press A handbrake while driving");
        assert_eq!(buttons & X, 0, "Space must not also trigger on-foot X binding");
    }

    #[test]
    fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb() {
        let cfg = default_bindings();
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_RIGHT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(buttons & LEFT_SHOULDER, 0, "RMB must not press LB while driving");
        assert_eq!(lt, 0.0, "RMB must not apply brake trigger in keyboard driving");

        apply_driving_overrides(&cfg, &[], MB_LEFT, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_ne!(buttons & RIGHT_SHOULDER, 0, "LMB should press RB while driving");

        let mut wheel_buttons = 0u32;
        apply_driving_overrides(&cfg, &[], MB_LEFT, true, false, &mut wheel_buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!(
            wheel_buttons & RIGHT_SHOULDER,
            0,
            "LMB must not press RB while the radial wheel is open"
        );

        // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
        let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
        apply_driving_overrides(&cfg, &[], MB_LEFT | MB_RIGHT, false, true, &mut cin_buttons, &mut cin_lt, &mut cin_rt, &mut cin_ly);
        assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
    }

    #[test]
    fn driving_preserves_gas_brake_and_motorcycle_lean() {
        let cfg = default_bindings();
        let keys = [ks(b'W'), ks(0xA0)];
        let mut buttons = eval_buttons(&cfg, &keys, 0, true, false, false);
        let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
        apply_driving_overrides(&cfg, &keys, 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
        assert_eq!((lt, rt, ly), (0.0, 1.0, 1.0));
        assert_eq!(buttons & A, 0, "Shift lean should suppress on-foot A binding");
    }

    #[test]
    fn vehicle_pedals_use_merged_f10_bindings_in_the_driver_seat() {
        let base = parse_bindings_ini_entries(
            "MoveUp = UP\nMoveDown = DOWN\nINPUT_VEH_ACCELERATE = Mouse1\nINPUT_VEH_BRAKE = Mouse2\n",
        );
        let controls = parse_ini_text("keyboard_driving = 1\nvehicle_throttle = W\nvehicle_brake = S\n");
        let cfg = build_bindings(&merge_bindings_and_controls(&base, &controls));
        assert_eq!(cfg.vehicle_throttle, [b'W']);
        assert_eq!(cfg.vehicle_brake, [b'S']);
        assert_eq!((cfg.move_up, cfg.move_down), (0x26, 0x28));
        for (key, expected) in [(b'W', (0.0, 1.0)), (b'S', (1.0, 0.0))] {
            let keys = [ks(key), ks(0x20)];
            let mut buttons = eval_buttons(&cfg, &keys, 0, true, false, false);
            let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
            apply_driving_overrides(&cfg, &keys, 0, false, false, &mut buttons, &mut lt, &mut rt, &mut ly);
            assert_eq!((lt, rt), expected);
            assert_eq!(buttons, A);
            assert!(cfg.presses_pad(key, SeatContext { driving: true, ..SeatContext::default() }));
            assert!(!cfg.presses_pad(key, SeatContext::default()));
        }
        let inherited = build_bindings(&parse_ini_text("MoveUp = UP\nMoveDown = DOWN\n"));
        assert_eq!(inherited.vehicle_throttle, [0x26]);
        assert_eq!(inherited.vehicle_brake, [0x28]);
    }

    #[test]
    fn car_specific_ini_pedals_work_without_generic_rows_and_yield_to_f10() {
        let ini = "MoveUp = Up\nMoveDown = Down\nINPUT_VEH_CAR_ACCELERATE = none, W\nINPUT_VEH_CAR_BRAKE = none, S\n";
        let base = parse_bindings_ini_entries(ini);
        let cfg = build_bindings(&base);
        assert_eq!(cfg.vehicle_throttle, [b'W']);
        assert_eq!(cfg.vehicle_brake, [b'S']);
        let generic = parse_bindings_ini_entries(&format!("{ini}INPUT_VEH_BRAKE = none, K\n"));
        assert_eq!(build_bindings(&generic).vehicle_brake, [b'K']);
        let controls = parse_ini_text("vehicle_throttle = I\nvehicle_brake = none\n");
        let cfg = build_bindings(&merge_bindings_and_controls(&generic, &controls));
        assert_eq!(cfg.vehicle_throttle, [b'I']);
        assert!(cfg.vehicle_brake.is_empty());
    }

    #[test]
    fn vehicle_keys_reach_the_title_with_in_car_ui_open() {
        let mut cfg = default_bindings();
        cfg.horn_vks = vec![b'H'];
        cfg.radio_vks = vec![b'K'];
        cfg.headlights_vks = vec![b'L'];
        let driving = SeatContext { driving: true, ..SeatContext::default() };
        let in_car_ui = SeatContext { ui_or_wheel: true, ..driving };
        let keys = [b'H', b'K', b'L'];
        let mut ui_keys = keys.map(ks).to_vec();
        cfg.strip_pad_keys(&mut ui_keys, in_car_ui);
        assert_eq!(ui_keys.iter().map(|key| key.virtual_key).collect::<Vec<_>>(), keys);

        let mut gameplay_keys = keys.map(ks).to_vec();
        cfg.strip_pad_keys(&mut gameplay_keys, driving);
        assert!(gameplay_keys.is_empty());
    }

    #[test]
    fn vehicle_pedals_preserve_passenger_and_in_car_ui_buttons() {
        let mut cfg = default_bindings();
        cfg.vehicle_throttle = vec![0x01];
        cfg.vehicle_brake = vec![b'G'];
        cfg.buttons.extend([(0x01, RIGHT_SHOULDER), (b'G', X)]);
        let keys = [ks(b'G')];
        let bindings = |driving, ui_or_wheel| {
            eval_buttons_in_context(&cfg, &keys, MB_LEFT, driving, false, ui_or_wheel, false)
        };
        assert_eq!(bindings(false, false), RIGHT_SHOULDER | X); // Passenger
        assert_eq!(bindings(true, true), RIGHT_SHOULDER | X); // In-car UI
        assert_eq!(bindings(true, false), 0); // Active driver pedals
    }

    #[test]
    fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
        let mut cfg = default_bindings();
        cfg.buttons.push((b'G', X));
        let space = [ks(0x20)];
        // On foot: Space remains X.
        assert_eq!(eval_buttons(&cfg, &space, 0, false, false, false), X);
        // Normal driving: Space becomes A (Handbrake) and suppresses X.
        assert_eq!(eval_buttons(&cfg, &space, 0, true, false, false), A);
        // Normal driving with secondary X key held simultaneously: keeps both A and X.
        let space_and_g = [ks(0x20), ks(b'G')];
        assert_eq!(eval_buttons(&cfg, &space_and_g, 0, true, false, false), A | X);
        // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
        assert_eq!(eval_buttons(&cfg, &space, 0, true, true, false), X);
        // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
        let mut mb_cfg = default_bindings();
        mb_cfg.handbrake_vk = 0x05;
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, false, false, false), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, true, false, false), A);
    }

    #[test]
    fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
        assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
        assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
        assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
        assert_eq!(AutoCenterMode::parse("invalid"), None);

        assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));
        let (dx, dy) = normalize_unit_circle(1.0, 1.0);
        assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
    }
    #[test]
    fn modern_default_binds_no_flight_or_drag_keys() {
        let b = build_bindings(&HashMap::new());
        assert!(!b.flight.any());
        assert!(b.left_drag_vks.is_empty() && b.right_drag_vks.is_empty());
        // The Modern PC profile is still a file that binds nothing.
        assert_eq!(infer_profile(&HashMap::new()), Profile::Modern);
        let mut modern = HashMap::new();
        modern.insert("profile".to_owned(), "modern".to_owned());
        assert_eq!(with_preset_additions(&modern, Profile::Modern), modern);
    }

    #[test]
    fn classic_preset_flies_with_upstream_keys_and_the_numpad() {
        let b = build_bindings(&preset_map(Profile::Classic));
        let f = &b.flight;
        // Throttle: Num+ / Num- (LMB / RMB are the throttle triggers themselves).
        assert_eq!(f.throttle_up, vec![0x6B]);
        assert_eq!(f.throttle_down, vec![0x6D]);
        // #482's keys first, the numpad as the alternate.
        assert_eq!(f.yaw_left, vec![b'Q', 0x67]);
        assert_eq!(f.yaw_right, vec![b'E', 0x69]);
        assert_eq!(f.pitch_down, vec![b'W', 0x68], "W / Num8: nose down");
        assert_eq!(f.pitch_up, vec![b'S', 0x65], "S / Num5: nose up");
        assert_eq!(f.roll_left, vec![b'A', 0x64]);
        assert_eq!(f.roll_right, vec![b'D', 0x66]);
        assert_eq!(f.fire, vec![0x20, 0x60]);
        assert_eq!(f.gear, vec![b'G']);
        // No key does two flight actions.
        let all: Vec<u8> = f.all().collect();
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(all.len(), unique.len(), "a key is bound to two flight actions: {all:?}");
        assert_eq!(b.left_drag_vks, vec![0x05]);
        assert_eq!(b.right_drag_vks, vec![0x06]);
        for k in PRESET_ADDITIONS {
            assert!(CLASSIC_PRESET.iter().any(|&(n, _)| n == *k), "{k} is not in the preset");
            assert!(CONTROLS.iter().any(|m| m.key == *k && m.default_text == "none"), "{k}: unbound by default");
        }
    }

    #[test]
    fn a_classic_file_from_before_the_flight_keys_stays_classic_and_takes_them() {
        // The user's file: profile = classic with the layout as it shipped.
        let mut old = preset_map(Profile::Classic);
        for k in PRESET_ADDITIONS {
            old.remove(*k);
        }
        old.insert("profile".to_owned(), "classic".to_owned());
        assert_eq!(infer_profile(&old), Profile::Classic);
        let filled = with_preset_additions(&old, Profile::Classic);
        assert_eq!(filled.get("flight_pitch_down").map(String::as_str), Some("W, NUM8"));
        assert_eq!(filled.get("left_stick_drag").map(String::as_str), Some("MOUSE4"));
        // Without the profile line, the old exact layout is Classic PC too.
        old.remove("profile");
        assert_eq!(infer_profile(&old), Profile::Classic);
        // An edited old binding is still Custom; additions are not forced on Custom.
        old.insert("jump".to_owned(), "J".to_owned());
        assert_eq!(infer_profile(&old), Profile::Custom);
        assert!(!build_bindings(&with_preset_additions(&old, Profile::Custom)).flight.any());
        // A flight key the user cleared is respected (not refilled): Custom.
        let mut cleared = preset_map(Profile::Classic);
        cleared.insert("profile".to_owned(), "classic".to_owned());
        cleared.insert("flight_pitch_down".to_owned(), "none".to_owned());
        assert_eq!(infer_profile(&cleared), Profile::Custom);
    }

    #[test]
    fn switching_to_modern_removes_flight_and_drag_keys() {
        let mut text = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
        let mut entries = parse_ini_text(&text);
        apply_profile_to(&mut text, &mut entries, Profile::Modern);
        let parsed = parse_ini_text(&text);
        assert!(!parsed.contains_key("flight_pitch_down"));
        assert!(!parsed.contains_key("left_stick_drag"));
        assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.0"));
        apply_profile_to(&mut text, &mut entries, Profile::Classic);
        let parsed = parse_ini_text(&text);
        assert_eq!(parsed.get("flight_roll_right").map(String::as_str), Some("D, NUM6"));
        assert_eq!(infer_profile(&parsed), Profile::Classic);
    }

    fn fly(b: &Bindings, keys: &[KeyState], mb: u32) -> (u32, f32, f32, f32, f32) {
        let mut buttons = eval_flight_buttons(b, keys, mb, true);
        let (mut lt, mut rt) = (0.0, 0.0);
        let mut lx = 0.0;
        let mut ly = 0.0;
        apply_flight_overrides(b, keys, mb, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        (buttons, lt, rt, lx, ly)
    }

    #[test]
    fn pilot_seat_keys_map_to_pad_flight_controls() {
        let b = build_bindings(&preset_map(Profile::Classic));
        // Each action by its upstream key and by its numpad key: the same pad input.
        // W / Num8 nose down (stick forward), S / Num5 nose up (stick back): no throttle.
        for vk in [b'W', 0x68] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, 1.0));
        }
        for vk in [b'S', 0x65] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, -1.0));
        }
        // A / Num4 roll left, D / Num6 roll right (left stick), not yaw.
        for vk in [b'A', 0x64] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, -1.0, 0.0));
        }
        for vk in [b'D', 0x66] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 1.0, 0.0));
        }
        // Q / Num7 yaw left (X), E / Num9 yaw right (B): not cover (RB), not LB / RB.
        for vk in [b'Q', 0x67] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (X, 0.0, 0.0, 0.0, 0.0));
        }
        for vk in [b'E', 0x69] {
            assert_eq!(fly(&b, &[ks(vk)], 0), (B, 0.0, 0.0, 0.0, 0.0));
        }
        // Num+ throttle up (RT), Num- throttle down (LT).
        assert_eq!(fly(&b, &[ks(0x6B)], 0), (0, 0.0, 1.0, 0.0, 0.0));
        assert_eq!(fly(&b, &[ks(0x6D)], 0), (0, 1.0, 0.0, 0.0, 0.0));
        // Space / Num0 fire (RB), it does not jump / handbrake (A).
        for vk in [0x20, 0x60] {
            assert_eq!(fly(&b, &[ks(vk)], 0).0, RIGHT_SHOULDER);
        }
        // G landing gear (L3), not walk.
        assert_eq!(fly(&b, &[ks(b'G')], 0).0, LEFT_STICK);
        // LMB / RMB keep RT / LT (the triggers mnk_pad sets are not cleared).
        let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (0, 1.0, 1.0, 0.0, 0.0);
        apply_flight_overrides(&b, &[], MB_LEFT | MB_RIGHT, &mut buttons, &mut lt, &mut rt, &mut lx, &mut ly);
        assert_eq!((lt, rt), (1.0, 1.0));
        // Diagonals: nose up + roll right together.
        let (_, _, _, lx, ly) = fly(&b, &[ks(0x65), ks(0x66)], 0);
        assert_eq!((lx, ly), (1.0, -1.0));
        // The key and its numpad twin together do not double the stick.
        assert_eq!(fly(&b, &[ks(b'W'), ks(0x68)], 0).4, 1.0);
    }

    #[test]
    fn flight_keys_win_over_their_on_foot_button_and_free_move_keys_still_steer() {
        // Custom: Num8 also bound to D-pad Up, W left as a move key only.
        let b = build_bindings(&parse_ini_text(
            "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
        ));
        let (buttons, _, rt, _, ly) = fly(&b, &[ks(0x68)], 0);
        assert_eq!(buttons & UP, 0, "Num8 flies, it does not press D-pad Up");
        assert_eq!(ly, 1.0);
        assert_eq!(rt, 0.0);
        // Q is yaw (X), not cover (RB); W still pushes the left stick.
        assert_eq!(fly(&b, &[ks(b'Q')], 0).0, X);
        assert_eq!(fly(&b, &[ks(b'W')], 0).4, 1.0);
        // Off the pilot seat nothing changes: Num8 is D-pad Up, Q is cover.
        assert_eq!(eval_buttons(&b, &[ks(0x68)], 0, false, false, false), UP);
        assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, false, false, false), RIGHT_SHOULDER);
    }

    #[test]
    fn flight_keys_accept_the_compact_spelling_of_upstream_pr_794() {
        let b = build_bindings(&parse_ini_text("FlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n"));
        assert_eq!(b.flight.pitch_down, vec![0x68]);
        assert_eq!(b.flight.yaw_left, vec![b'Q']);
        assert_eq!(parse_vk("NumAdd"), Some(0x6B));
        assert_eq!(vk_name(0x6D), "NumSubtract");
        assert_eq!(b.flight.fire, vec![0x05, 0x20]);
        assert_eq!(b.flight.gear, vec![b'G']);
        // Flying with a fire key: Space does not also jump, and Mouse4 is not LB.
        assert_eq!(fly(&b, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
        assert_eq!(fly(&b, &[], MB_X1).0, RIGHT_SHOULDER);
    }

    #[test]
    fn puzzle_drag_holds_its_place_and_turns_round_the_rim() {
        let range = 400.0;
        // 200 counts right: half a stick, held while the mouse rests.
        let p = drag_step((0.0, 0.0), 200.0, 0.0, range, false);
        assert!((p.0 - 0.5).abs() < 1e-6 && p.1 == 0.0);
        assert_eq!(drag_step(p, 0.0, 0.0, range, false), p);
        // Mouse up (negative counts) is stick up; invert_y flips it.
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, false).1 > 0.99);
        assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, true).1 < -0.99);
        // Pushed past the rim it stays on the unit circle and turns with the mouse.
        let rim = drag_step((0.0, 0.0), 4000.0, 0.0, range, false);
        assert!((rim.0 - 1.0).abs() < 1e-6);
        let turned = drag_step(rim, 0.0, -400.0, range, false);
        assert!((turned.0.hypot(turned.1) - 1.0).abs() < 1e-5);
        assert!(turned.1 > 0.5, "moving up at the right rim turns it upward");
        // Output: tiny drags rest, others clear the dead zone keeping the angle.
        assert_eq!(drag_output((0.01, 0.0)), (0.0, 0.0));
        let o = drag_output((0.1, 0.1));
        assert!((o.0 - o.1).abs() < 1e-6 && o.0.hypot(o.1) > DRAG_DEAD_ZONE);
        let full = drag_output((1.0, 0.0));
        assert!((full.0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn puzzle_drag_recenters_on_release_and_starts_from_the_center() {
        let mut slot = None;
        assert!(advance_drag(&mut slot, true, 400.0, 0.0, 400.0, false).is_some());
        let held = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false).unwrap();
        assert!((held.0 - 1.0).abs() < 1e-5 && held.1 == 0.0, "held where the mouse left it");
        assert_eq!(advance_drag(&mut slot, false, 50.0, 0.0, 400.0, false), None);
        assert_eq!(slot, None);
        let again = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false);
        assert_eq!(again, Some((0.0, 0.0)), "a new hold starts centered");
    }

    #[test]
    fn side_buttons_bound_to_a_drag_do_not_press_lb_rb_or_show_in_prompts() {
        let b = build_bindings(&preset_map(Profile::Classic));
        assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, true), 0);
        assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, true), 0);
        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&b);
        assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
        assert!(!keys_of(&bound, C::RightShoulder).contains(&0x06));
        // Modern PC default: the side buttons are still LB / RB.
        let d = default_bindings();
        assert_eq!(eval_buttons(&d, &[], MB_X1, false, false, true), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&d, &[], MB_X2, false, false, true), RIGHT_SHOULDER);
    }


    #[test]
    fn bindings_ini_parses_merges_with_controls_ini_and_suppresses_double_fires() {
        // Shipped Frontier launcher bindings.ini syntax (#95).
        let bindings_txt = "\
# Frontier launcher bindings.ini
Sensitivity = 1.250
InvertY = on
MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
RT = Mouse1
LT = Mouse2
A = Space, Enter
B = Ctrl, Backspace
X = F
Y = E
LS = Shift
RS = C, Mouse3
View = M
Menu = Esc, P
INPUT_VEH_HANDBRAKE = Space
INPUT_VEH_HEADLIGHT_NEXT = H
INPUT_DIVE = none, Ctrl
Axis INPUT_VEH_FLY_PITCH_UD = Num5, Num8
Alias INPUT_SELECT_WEAPON_UNARMED = INPUT_0xE0C80020
";
        let b_entries = parse_bindings_ini_entries(bindings_txt);
        assert_eq!(b_entries.get("invert_y").map(String::as_str), Some("on"));
        assert_eq!(b_entries.get("handbrake").map(String::as_str), Some("Space"));
        assert_eq!(b_entries.get("headlights").map(String::as_str), Some("H"));
        assert_eq!(b_entries.get("x").map(String::as_str), Some("F"));
        assert_eq!(b_entries.get("y").map(String::as_str), Some("E"));

        // Merging with empty controls.ini honors bindings.ini and suppresses
        // legacy interact=E / map=M double-fires.
        let merged = merge_bindings_and_controls(&b_entries, &HashMap::new());
        let cfg = build_bindings(&merged);
        assert_eq!(eval_buttons(&cfg, &[ks(0x20)], 0, false, false, false), A);
        assert_eq!(eval_buttons(&cfg, &[ks(b'F')], 0, false, false, false), X);
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'E')], 0, false, false, false),
            Y,
            "E must only press Y, not Y|RIGHT from legacy interact=E default"
        );
        assert_eq!(
            eval_buttons(&cfg, &[ks(b'M')], 0, false, false, false),
            VIEW,
            "M must only press VIEW, not VIEW|MENU from legacy map=M default"
        );
        assert_eq!(cfg.handbrake_vk, 0x20);
        assert_eq!(cfg.headlights_vks, vec![b'H']);

        // F10 / controls.ini rebinds override bindings.ini aliases cleanly!
        let controls_txt = "jump = G\nsprint = Shift\n";
        let c_entries = parse_ini_text(controls_txt);
        let overridden = merge_bindings_and_controls(&b_entries, &c_entries);
        assert!(!overridden.contains_key("x"), "controls.ini jump must clear bindings.ini alias x");
        assert!(!overridden.contains_key("a"), "controls.ini sprint must clear bindings.ini alias a");
        let cfg2 = build_bindings(&overridden);
        assert_eq!(eval_buttons(&cfg2, &[ks(b'G')], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg2, &[ks(0x10)], 0, false, false, false), A | LEFT_STICK);
    }

    #[test]
    fn saved_f10_disable_is_honored_in_auto_and_forced_mnk_modes() {
        let off = parse_ini_text("enabled = 0\n");
        let on = parse_ini_text(&upsert_ini_key("enabled = 0\n", "enabled", &[], "1"));
        for mode in [ControlsMode::Auto, ControlsMode::Mnk] {
            assert!(!controls_enabled(mode, &off));
            assert!(controls_enabled(mode, &on));
            assert!(controls_enabled(mode, &HashMap::new()));
        }
        assert!(!controls_enabled(ControlsMode::Pad, &on));
    }

    #[test]
    fn binding_watch_debounces_external_edits_and_ignores_in_process_f10_saves() {
        let t0 = Instant::now();
        let initial = (Some("X = F\n".to_owned()), None);
        let mut watch = BindingWatch::new(initial.clone(), 1);
        assert!(watch.poll(initial.clone(), 1, t0).is_none());

        // External edit to bindings.ini waits for two identical reads 300 ms apart.
        let edited = (Some("X = G\n".to_owned()), None);
        assert!(watch.poll(edited.clone(), 1, t0 + std::time::Duration::from_millis(50)).is_none());
        assert!(watch.poll(edited.clone(), 1, t0 + std::time::Duration::from_millis(200)).is_none());
        assert_eq!(
            watch.poll(edited.clone(), 1, t0 + std::time::Duration::from_millis(400)),
            Some(edited.clone())
        );
        // Settled edit does not re-trigger.
        assert!(watch.poll(edited.clone(), 1, t0 + std::time::Duration::from_millis(900)).is_none());

        // An in-process F10 edit bumps CONFIG_REV and re-baselines cleanly.
        let f10_saved = (Some("X = G\n".to_owned()), Some("jump = K\n".to_owned()));
        assert!(watch.poll(f10_saved.clone(), 2, t0 + std::time::Duration::from_millis(950)).is_none());
        assert!(watch.poll(f10_saved, 2, t0 + std::time::Duration::from_millis(1400)).is_none());
    }

    #[test]
    fn spacebar_yields_in_vehicle_ui_and_custom_context_binds_work_in_vehicles() {
        // Default layout: while driving with weapon/item radial wheel or UI open
        // (e.g. healing/refueling prompts), Spacebar yields back to X instead of A handbrake (#114).
        let cfg = default_bindings();
        let space = [ks(0x20)];
        assert_eq!(eval_buttons_in_context(&cfg, &space, 0, true, false, false, false), A);
        assert_eq!(
            eval_buttons_in_context(&cfg, &space, 0, true, false, true, false),
            X,
            "Spacebar must press X when vehicle UI/wheel is open"
        );

        // User explicitly binds Spacebar to a vehicle context action (interact = Space)
        // without explicitly binding handbrake: implicit handbrake yields so Spacebar
        // triggers D-pad Right while driving (#114).
        let custom = parse_ini_text("interact = Space\njump = G\n");
        let custom_cfg = build_bindings(&custom);
        assert_eq!(custom_cfg.handbrake_vk, 0);
        assert_eq!(
            eval_buttons_in_context(&custom_cfg, &space, 0, true, false, false, false),
            RIGHT,
            "explicit Spacebar context bind must not be hijacked by implicit handbrake"
        );

        // Rebinding interact to Space in F10 clears implicit handbrake cleanly.
        let mut entries = HashMap::new();
        let mut raw = String::new();
        let interact_meta = CONTROLS.iter().find(|m| m.key == "interact").unwrap();
        rebind_entries(&mut entries, &mut raw, interact_meta, 0x20);
        assert_eq!(entries.get("interact").map(String::as_str), Some("Space"));
        assert_eq!(entries.get("handbrake").map(String::as_str), Some("none"));
        let rebound_cfg = build_bindings(&entries);
        assert_eq!(rebound_cfg.handbrake_vk, 0);
        assert_eq!(
            eval_buttons_in_context(&rebound_cfg, &space, 0, true, false, false, false),
            RIGHT
        );

        // `jump = SPACE` (as shipped in controls.example.ini) and extended `X = Space`
        // are on-foot-only bindings and MUST keep Spacebar working as vehicle handbrake (#114).
        for ini in ["jump = SPACE
", "X = Space
", "jump = SPACE
melee = Mouse4
"] {
            let cfg = build_bindings(&parse_ini_text(ini));
            assert_eq!(cfg.handbrake_vk, 0x20, "{ini:?} must keep default Spacebar handbrake");
            assert_eq!(
                eval_buttons_in_context(&cfg, &space, 0, false, false, false, false),
                X,
                "{ini:?} must still jump on foot"
            );
            assert_eq!(
                eval_buttons_in_context(&cfg, &space, 0, true, false, false, false),
                A,
                "{ini:?} must still handbrake in vehicles"
            );
        }

        // Rebinding `jump` to Space in F10 must NOT write `handbrake = none`.
        let mut jump_entries = HashMap::new();
        let mut jump_raw = String::new();
        let jump_meta = CONTROLS.iter().find(|m| m.key == "jump").unwrap();
        rebind_entries(&mut jump_entries, &mut jump_raw, jump_meta, 0x20);
        assert_eq!(jump_entries.get("jump").map(String::as_str), Some("Space"));
        assert!(!jump_entries.contains_key("handbrake"), "rebinding jump to Space must not clear handbrake");
        let jump_cfg = build_bindings(&jump_entries);
        assert_eq!(jump_cfg.handbrake_vk, 0x20);
        assert_eq!(eval_buttons_in_context(&jump_cfg, &space, 0, true, false, false, false), A);

        // Explicit driving action bound to Space (`horn = Space`) yields implicit handbrake cleanly.
        let horn_cfg = build_bindings(&parse_ini_text("horn = Space
"));
        assert_eq!(horn_cfg.handbrake_vk, 0);
        assert_eq!(
            eval_buttons_in_context(&horn_cfg, &space, 0, true, false, false, false),
            LEFT_STICK
        );
    }

    const DRIVING: SeatContext =
        SeatContext { driving: true, cinematic: false, ui_or_wheel: false, flying: false };

    fn tap(cfg: &Bindings, vks: &[u8], seat: SeatContext, prompted: u32) -> u32 {
        let keys: Vec<_> = vks.iter().map(|&vk| ks(vk)).collect();
        seat_buttons(cfg, &keys, 0, seat, prompted, &HandbrakePress::new(), false)
    }

    #[test]
    fn space_answers_a_context_prompt_at_the_wheel_as_it_does_on_foot() {
        let cfg = default_bindings();
        let on_foot = SeatContext::default();
        assert_eq!(tap(&cfg, &[0x20], on_foot, 0), X);
        assert_eq!(tap(&cfg, &[0x20], on_foot, X), X);
        assert_eq!(tap(&cfg, &[0x20], DRIVING, X), A | X);
    }

    #[test]
    fn space_stays_the_handbrake_while_no_prompt_asks_for_its_on_foot_button() {
        let cfg = default_bindings();
        for prompted in [0, A, B, Y, LEFT_SHOULDER, RIGHT, A | B | Y | RIGHT] {
            assert_eq!(tap(&cfg, &[0x20], DRIVING, prompted), A, "{prompted:#x}");
        }
        assert_eq!(tap(&cfg, &[], DRIVING, X), 0);
        assert_eq!(tap(&cfg, &[b'F'], DRIVING, X), Y);
    }

    #[test]
    fn space_picks_only_its_own_entry_of_a_partner_menu_at_the_wheel() {
        let cfg = default_bindings();
        assert_eq!(tap(&cfg, &[0x20], DRIVING, A | B | X | Y), X);
        assert_eq!(tap(&cfg, &[0x20], DRIVING, B | X), A | X);
        assert_eq!(tap(&cfg, &[0x20, 0x0D], DRIVING, A | B | X | Y), A | X);
    }

    #[test]
    fn space_in_the_wheel_or_cinematic_camera_does_not_wait_for_a_prompt() {
        let cfg = default_bindings();
        for prompted in [0, X, A | X] {
            assert_eq!(tap(&cfg, &[0x20], SeatContext { ui_or_wheel: true, ..DRIVING }, prompted), X);
            assert_eq!(tap(&cfg, &[0x20], SeatContext { cinematic: true, ..DRIVING }, prompted), X);
        }
    }

    #[test]
    fn a_handbrake_press_keeps_what_it_started_as() {
        let cfg = default_bindings();
        let press = HandbrakePress::new();
        let poll = |held: bool, prompted: u32| {
            let keys = if held { vec![ks(0x20)] } else { Vec::new() };
            seat_buttons(&cfg, &keys, 0, DRIVING, prompted, &press, false)
        };
        assert_eq!(poll(true, 0), A);
        assert_eq!(poll(true, X), A);
        assert_eq!(poll(false, X), 0);
        assert_eq!(poll(true, X), A | X);
        assert_eq!(poll(true, 0), A | X);
        assert_eq!(poll(false, 0), 0);
        assert_eq!(poll(true, 0), A);
    }

    #[test]
    fn layouts_with_space_on_a_or_another_handbrake_key_keep_their_buttons() {
        let shipped = build_bindings(&loaded(SHIPPED_BINDINGS_INI, ""));
        for prompted in [0, A, X, A | X] {
            assert_eq!(tap(&shipped, &[0x20], DRIVING, prompted), A, "{prompted:#x}");
        }
        let elsewhere = build_bindings(&parse_ini_text("handbrake = G\n"));
        assert_eq!(tap(&elsewhere, &[b'G'], DRIVING, A | X), A);
        assert_eq!(tap(&elsewhere, &[0x20], DRIVING, 0), X);
        let unbound = build_bindings(&parse_ini_text("handbrake = none\n"));
        assert_eq!(tap(&unbound, &[], DRIVING, X), 0);
    }

    fn space_at_the_wheel(cfg: &Bindings) -> u32 {
        eval_buttons_in_context(cfg, &[ks(0x20)], 0, true, false, false, false)
    }

    fn loaded(bindings_ini: &str, controls_ini: &str) -> HashMap<String, String> {
        merge_bindings_and_controls(
            &parse_bindings_ini_entries(bindings_ini),
            &parse_ini_text(controls_ini),
        )
    }

    const SHIPPED_BINDINGS_INI: &str =
        include_str!("../../../../../packaging/frontier-launcher/bindings.ini");

    fn at_the_wheel(cfg: &Bindings, vk: u8) -> u32 {
        eval_buttons_in_context(cfg, &[ks(vk)], 0, true, false, false, false)
    }

    fn on_foot(cfg: &Bindings, vk: u8) -> u32 {
        eval_buttons_in_context(cfg, &[ks(vk)], 0, false, false, false, false)
    }

    #[test]
    fn shipped_bindings_leave_wasd_on_the_left_stick_in_the_pilot_seat() {
        let shipped = build_bindings(&loaded(SHIPPED_BINDINGS_INI, ""));
        assert!(!shipped.flight.any());
        let (_, left_trigger, right_trigger, _, pitch) = fly(&shipped, &[ks(b'W')], 0);
        assert_eq!((left_trigger, right_trigger, pitch), (0.0, 0.0, 1.0));
        assert_eq!(fly(&shipped, &[ks(b'S')], 0).4, -1.0);
        assert_eq!(fly(&shipped, &[ks(b'D')], 0).3, 1.0);
        assert_eq!(fly(&shipped, &[ks(b'A')], 0).3, -1.0);
        assert!(!shipped.radio_vks.contains(&0xBC) && !shipped.radio_vks.contains(&0xBE));

        let undercarriage = parse_bindings_ini_entries("INPUT_VEH_FLY_UNDERCARRIAGE = G\n");
        assert!(!build_bindings(&undercarriage).flight.any());
    }

    #[test]
    fn an_explicit_handbrake_yields_space_to_a_vehicle_action_bound_to_it() {
        let shipped = build_bindings(&loaded(SHIPPED_BINDINGS_INI, ""));
        assert_eq!(shipped.handbrake_vk, 0x20);
        assert_eq!(space_at_the_wheel(&shipped), A);

        let space_for_dpad_right = SHIPPED_BINDINGS_INI
            .replace("\nA = Space, Enter", "\nA = Enter")
            .replace("\nDpadRight = Right", "\nDpadRight = Space");
        let rebound = build_bindings(&loaded(&space_for_dpad_right, ""));
        assert_eq!(rebound.handbrake_vk, 0);
        assert_eq!(space_at_the_wheel(&rebound), RIGHT);
        let enter = eval_buttons_in_context(&rebound, &[ks(0x0D)], 0, true, false, false, false);
        assert_eq!(enter, A);

        let interact_over_handbrake = build_bindings(&loaded(
            "",
            "handbrake = SPACE\ninteract = SPACE\njump = G\n",
        ));
        assert_eq!(space_at_the_wheel(&interact_over_handbrake), RIGHT);

        let horn_over_handbrake = build_bindings(&loaded("", "handbrake = G\nhorn = G\n"));
        assert_eq!(horn_over_handbrake.handbrake_vk, 0);
        let horn_on_either_shift =
            build_bindings(&loaded("", "handbrake = LShift\nhorn = Shift\n"));
        assert_eq!(horn_on_either_shift.handbrake_vk, 0);

        let shadowed = build_bindings(&loaded("", "rs = C\nlook_behind = Space\n"));
        assert_eq!(shadowed.handbrake_vk, 0x20);
        assert_eq!(space_at_the_wheel(&shadowed), A);

        for on_foot in ["sprint = SPACE\n", "jump = SPACE\n", "a = SPACE\n"] {
            let cfg = build_bindings(&loaded("", &format!("handbrake = SPACE\n{on_foot}")));
            assert_eq!(cfg.handbrake_vk, 0x20, "{on_foot:?}");
            assert_eq!(space_at_the_wheel(&cfg), A, "{on_foot:?}");
        }
    }

    #[test]
    fn a_handbrake_off_space_keeps_its_key_over_dual_use_binds() {
        for (key, vk, foot_bit) in [
            ("C", b'C', RIGHT_STICK),
            ("E", b'E', Y),
            ("Q", b'Q', RIGHT_SHOULDER),
        ] {
            let cfg = build_bindings(&loaded(
                SHIPPED_BINDINGS_INI,
                &format!("handbrake = {key}\n"),
            ));
            assert_eq!(cfg.handbrake_vk, vk, "{key}");
            assert_eq!(at_the_wheel(&cfg, vk), A, "{key}");
            assert_eq!(on_foot(&cfg, vk), foot_bit, "{key}");
        }
        let interact_on_g = build_bindings(&loaded("", "handbrake = G\ninteract = G\n"));
        assert_eq!(interact_on_g.handbrake_vk, b'G');
    }

    #[test]
    fn rebinding_the_handbrake_off_space_in_f10_keeps_on_foot_binds() {
        for (vk, alias, kept) in [
            (b'E', "y", "E"),
            (0x11, "b", "Ctrl, Backspace"),
            (b'Q', "rb", "Q"),
            (0x09, "lb", "Tab"),
        ] {
            let mut entries = loaded(SHIPPED_BINDINGS_INI, "");
            let mut raw = String::new();
            rebind_entries(&mut entries, &mut raw, control("handbrake"), vk);
            assert_eq!(
                entries.get(alias).map(String::as_str),
                Some(kept),
                "{alias}"
            );
            assert_eq!(build_bindings(&entries).handbrake_vk, vk, "{alias}");
        }
    }

    #[test]
    fn rebinding_space_in_f10_moves_it_between_the_handbrake_and_vehicle_actions() {
        let mut entries = loaded(SHIPPED_BINDINGS_INI, "");
        let mut raw = String::new();
        rebind_entries(&mut entries, &mut raw, control("interact"), 0x20);
        assert_eq!(entries.get("handbrake").map(String::as_str), Some("none"));
        assert_eq!(entries.get("sprint").map(String::as_str), Some("Enter"));
        assert_eq!(space_at_the_wheel(&build_bindings(&entries)), RIGHT);

        rebind_entries(&mut entries, &mut raw, control("handbrake"), 0x20);
        assert_eq!(entries.get("interact").map(String::as_str), Some("none"));
        assert_eq!(entries.get("handbrake").map(String::as_str), Some("Space"));
        assert_eq!(space_at_the_wheel(&build_bindings(&entries)), A);

        let mut classic = loaded("", "handbrake = SPACE\nsprint = SPACE\n");
        rebind_entries(&mut classic, &mut raw, control("handbrake"), 0x20);
        assert_eq!(classic.get("sprint").map(String::as_str), Some("SPACE"));
    }

    #[test]
    fn truekeys_can_be_detected_after_gameinput_starts_polling() {
        let probe = TrueKeysProbe::default();
        let no_image_check = || panic!("must reuse the main image check");
        let no_scan = |_| panic!("must skip directory scan");
        let no_module_check = || panic!("must skip module probe");
        assert!(!probe.active(0, || None, no_scan, no_module_check));
        assert!(!probe.active(999_999, no_image_check, no_scan, no_module_check));
        assert!(!probe.active(1_000_000, || Some(1), |_| None, || false));
        let scan = |base| {
            assert_eq!(base, 1);
            Some(false)
        };
        assert!(!probe.active(2_000_000, no_image_check, scan, || false));
        assert!(probe.active(3_000_000, no_image_check, no_scan, || true));
        assert!(probe.active(3_000_001, no_image_check, no_scan, no_module_check));
    }

    #[test]
    fn truekeys_permanently_caches_absence_after_the_module_retry_window() {
        let probe = TrueKeysProbe::default();
        let start = 10_000_000;
        let no_image_check = || panic!("must reuse the main image check");
        let no_scan = |_| panic!("must not repeat directory scan");
        let no_module_check = || panic!("must not probe after the deadline");
        assert!(!probe.active(start, || Some(1), |_| Some(false), || false));
        for retry in 1..30 {
            assert!(!probe.active(
                start + retry * TrueKeysProbe::RETRY_US,
                no_image_check,
                no_scan,
                || false,
            ));
        }

        let deadline = start + TrueKeysProbe::WINDOW_US;
        for now in [deadline, deadline + 1, deadline * 10] {
            assert!(!probe.active(now, no_image_check, no_scan, no_module_check));
            assert_eq!(probe.result.get(), Some(&false));
        }
    }

    #[test]
    fn disabling_live_mnk_saves_and_clears_latched_input_immediately() {
        const CHILD: &str = "LARP_TEST_DISABLE_LIVE_MNK";
        if std::env::var_os(CHILD).is_none() {
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
            let dir = std::env::temp_dir().join(format!(
                "larp-test-mnk-{}-{}", std::process::id(), nonce.as_nanos()
            ));
            std::fs::create_dir(&dir).unwrap();
            let path = dir.join("controls.ini");
            std::fs::write(&path, "enabled = 1\n").unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, "1")
                .env("LARP_CONTROLS", "mnk")
                .env("LARP_CONTROLS_INI", &path)
                .env_remove("LARP_BENCH_LOCK_PHYSICAL_INPUT")
                .output();
            std::fs::remove_dir_all(&dir).unwrap();
            let output = output.unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        let path = PathBuf::from(std::env::var_os("LARP_CONTROLS_INI").unwrap());
        assert_eq!(controls_path(), path);
        assert!(live_enabled());
        MOUSE_BUTTONS.store(MB_LEFT, Ordering::Relaxed);
        RAW_DX.store(8, Ordering::Relaxed);
        WHEEL_ACCUM.store(120, Ordering::Relaxed);
        RIGHT_STICK_MOUSE_ACTIVE.store(true, Ordering::Relaxed);
        CAPTURED.store(true, Ordering::Relaxed);
        MAP_RELEASED.store(true, Ordering::Relaxed);

        assert_eq!(set_live_enabled(false).unwrap(), path);
        assert!(live_disabled_by_user());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "enabled = 0\n");
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 0);
        assert_eq!(RAW_DX.load(Ordering::Relaxed), 0);
        assert_eq!(WHEEL_ACCUM.load(Ordering::Relaxed), 0);
        assert!(!RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed));
        assert!(!CAPTURED.load(Ordering::Relaxed));
        assert!(!MAP_RELEASED.load(Ordering::Relaxed));
    }

    #[test]
    fn truekeys_env_and_marker_detection_identifies_mod_without_false_positives() {
        assert_eq!(parse_truekeys_env(None), None);
        assert_eq!(parse_truekeys_env(Some("auto")), None);
        assert_eq!(parse_truekeys_env(Some("1")), Some(true));
        assert_eq!(parse_truekeys_env(Some("on")), Some(true));
        assert_eq!(parse_truekeys_env(Some("0")), Some(false));
        assert_eq!(parse_truekeys_env(Some("off")), Some(false));

        let base = std::env::temp_dir().join(format!(
            "larp-truekeys-117-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let game_dir = base.join("game");
        let mod_dir = base.join("mods");
        std::fs::create_dir_all(&game_dir).unwrap();
        std::fs::create_dir_all(&mod_dir).unwrap();

        // Stock Larp install with bindings.ini mentioning "native-truekeys" in comments
        // must NOT trigger a TrueKeys false positive.
        std::fs::write(mod_dir.join("bindings.ini"), "# Night6767's native-truekeys\nX = F\n").unwrap();
        std::fs::write(game_dir.join("amd_fidelityfx_loader_xbox.dll"), b"stock").unwrap();
        assert!(!detect_truekeys_in(&[game_dir.clone()], &[mod_dir.clone()]));

        // Each TrueKeys game-folder marker triggers detection cleanly.
        for marker in [
            "truekeys.ini",
            "input_icons_truekeys.gfx",
            "amd_fidelityfx_loader_xbox_original.dll",
        ] {
            let p = game_dir.join(marker);
            std::fs::write(&p, b"marker").unwrap();
            assert!(
                detect_truekeys_in(&[game_dir.clone()], &[mod_dir.clone()]),
                "expected game marker {marker} to trigger TrueKeys detection"
            );
            let _ = std::fs::remove_file(&p);
        }

        // Mod-directory TrueKeys DLL / ASI triggers detection cleanly.
        for marker in ["TrueKeys.dll", "truekeys.asi", "native-truekeys.dll"] {
            let p = mod_dir.join(marker);
            std::fs::write(&p, b"marker").unwrap();
            assert!(
                detect_truekeys_in(&[game_dir.clone()], &[mod_dir.clone()]),
                "expected mod marker {marker} to trigger TrueKeys detection"
            );
            let _ = std::fs::remove_file(&p);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    fn native_kbm_test_dirs(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("larp-native-kbm-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (game, mods) = (base.join("game"), base.join("mods"));
        std::fs::create_dir_all(&game).unwrap();
        std::fs::create_dir_all(&mods).unwrap();
        (base, game, mods)
    }

    #[test]
    fn native_kbm_libraries_are_recognised_in_any_case() {
        let (base, game, mods) = native_kbm_test_dirs("libraries");
        let auto = NativeKbmPolicy::default();
        for (file, expected) in [
            ("TrueKeys.dll", NativeKbmMod::TrueKeys),
            ("TRUEKEYS.ASI", NativeKbmMod::TrueKeys),
            ("Native-TrueKeys.dll", NativeKbmMod::TrueKeys),
            ("native_truekeys.dll", NativeKbmMod::TrueKeys),
            ("TKC-Controls.dll", NativeKbmMod::TrueKeys),
            ("NATIVE_Input.DLL", NativeKbmMod::JfPcNativeControls),
        ] {
            let path = mods.join(file);
            let found = find_native_kbm(auto, &game, [path.as_path()]);
            assert_eq!(found.map(|(kbm, _)| kbm), Some(expected), "{file}");
        }
        for file in ["native_input.asi", "spawn_spot.dll", "my_truekeys.dll", "truekeys.ini"] {
            let path = mods.join(file);
            assert_eq!(find_native_kbm(auto, &game, [path.as_path()]), None, "{file}");
        }
        assert_eq!(find_native_kbm(auto, &game, []), None);
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn truekeys_in_the_game_folder_counts_only_while_its_loader_is_installed() {
        let (base, game, _) = native_kbm_test_dirs("game-folder");
        let auto = NativeKbmPolicy::default();
        std::fs::write(game.join("truekeys.ini"), b"left behind").unwrap();
        assert_eq!(find_native_kbm(auto, &game, []), None);
        std::fs::write(game.join("amd_fidelityfx_loader_xbox_original.dll"), b"displaced").unwrap();
        assert_eq!(
            find_native_kbm(auto, &game, []),
            Some((NativeKbmMod::TrueKeys, TRUEKEYS_DISPLACED_LOADER))
        );
        std::fs::remove_file(game.join("truekeys.ini")).unwrap();
        assert_eq!(find_native_kbm(auto, &game, []), None);
        std::fs::write(game.join("input_icons_truekeys.gfx"), b"icons").unwrap();
        assert!(find_native_kbm(auto, &game, []).is_some());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn jf_phone_only_keeps_the_built_in_keyboard_and_mouse() {
        let (base, game, mods) = native_kbm_test_dirs("phone-only");
        let auto = NativeKbmPolicy::default();
        let dll = mods.join("native_input.dll");
        let truekeys = mods.join("truekeys.dll");
        let options = mods.join("native-input").join("native-input.ini");
        std::fs::create_dir_all(options.parent().unwrap()).unwrap();
        for (text, phone_only) in [
            ("MenuKey = F2\r\nPhoneOnly = 0\r\n", false),
            ("# PhoneOnly = 1\n", false),
            ("MenuKey = F2\r\nphoneonly=1 # mine\r\n", true),
            ("PhoneOnly = On", true),
        ] {
            std::fs::write(&options, text).unwrap();
            assert_eq!(find_native_kbm(auto, &game, [dll.as_path()]).is_none(), phone_only, "{text:?}");
            assert_eq!(
                find_native_kbm(auto, &game, [dll.as_path(), truekeys.as_path()]).map(|(kbm, _)| kbm),
                Some(if phone_only { NativeKbmMod::TrueKeys } else { NativeKbmMod::JfPcNativeControls }),
                "{text:?}"
            );
        }
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn native_kbm_overrides_force_or_refuse_detection() {
        let (base, game, mods) = native_kbm_test_dirs("policy");
        let (truekeys, jf) = (mods.join("truekeys.dll"), mods.join("native_input.dll"));
        let find = |passthrough, truekeys_flag, library: Option<&PathBuf>| {
            let policy = NativeKbmPolicy { passthrough, truekeys: truekeys_flag };
            find_native_kbm(policy, &game, library.map(PathBuf::as_path)).map(|(kbm, _)| kbm)
        };
        assert_eq!(find(Some(true), None, None), Some(NativeKbmMod::AskedFor));
        assert_eq!(find(None, Some(true), None), Some(NativeKbmMod::TrueKeys));
        assert_eq!(find(Some(false), Some(true), Some(&truekeys)), None);
        assert_eq!(find(Some(false), None, Some(&jf)), None);
        assert_eq!(find(None, Some(false), Some(&truekeys)), None);
        assert_eq!(find(None, Some(false), Some(&jf)), Some(NativeKbmMod::JfPcNativeControls));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn only_the_first_native_kbm_mod_is_claimed_and_announced() {
        let claim = AtomicU8::new(0);
        assert!(claim_native_kbm(&claim, NativeKbmMod::JfPcNativeControls, "native_input.dll"));
        assert!(!claim_native_kbm(&claim, NativeKbmMod::TrueKeys, "truekeys.dll"));
        assert_eq!(claim.load(Ordering::Relaxed), NativeKbmMod::JfPcNativeControls as u8);
    }

    #[test]
    fn claiming_a_native_kbm_mod_turns_mnk_off_but_keeps_the_saved_preference() {
        const CHILD: &str = "LARP_TEST_NATIVE_KBM_CLAIM";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, "1")
                .env("LARP_CONTROLS", "mnk")
                .env("LARP_CONTROLS_INI", std::env::temp_dir().join("larp-native-kbm-absent.ini"))
                .env_remove("LARP_BENCH_LOCK_PHYSICAL_INPUT")
                .env_remove("LARP_NATIVE_KBM_PASSTHROUGH")
                .env_remove("LARP_TRUEKEYS")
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
        let nowhere = Path::new("larp-native-kbm-no-game");
        detect_native_kbm_mod(nowhere, []);
        assert!(mnk_enabled() && live_enabled());
        detect_native_kbm_mod(nowhere, [Path::new("native_input.dll")]);
        assert!(native_kbm_active());
        assert!(!mnk_enabled());
        assert!(live_enabled() && !live_disabled_by_user());
        assert!(!crate::mousehook::wants_direct_camera(false, true, ControlsMode::Mnk, None));
    }

    #[test]
    fn controls_ini_aliases_keep_their_binding_precedence_when_merged() {
        let base = parse_bindings_ini_entries("INPUT_VEH_ACCELERATE = W\n");
        let controls = parse_ini_text(
            "vehicle_throttle = I\nINPUT_VEH_CAR_ACCELERATE = U\nINPUT_VEH_ACCELERATE = K\n",
        );
        let merged = merge_bindings_and_controls(&base, &controls);
        assert_eq!(build_bindings(&merged).vehicle_throttle, [b'K']);
    }

    #[test]
    fn first_f10_edit_of_builtin_layout_does_not_restore_ini_bindings_on_reload() {
        let base = parse_bindings_ini_entries("Sensitivity = 1.5\nX = F\nY = E\nMoveUp = Up\n");
        for profile in [Profile::Modern, Profile::Classic] {
            let mut text = format!("profile = {}\n", profile.as_str());
            let mut live = with_preset_additions(
                &merge_bindings_and_controls(&base, &parse_ini_text(&text)), profile,
            );
            if profile == Profile::Classic {
                apply_profile_to(&mut text, &mut live, Profile::Classic);
            }
            apply_profile_to(&mut text, &mut live, Profile::Custom);
            live.insert("jump".to_owned(), "G".to_owned());
            text = upsert_ini_key(&text, "jump", &["x"], "G");
            let reloaded = merge_bindings_and_controls(&base, &parse_ini_text(&text));
            assert_eq!(build_bindings(&reloaded), build_bindings(&live));
            assert_eq!(reloaded.get("sensitivity").map(String::as_str), Some("1.5"));
        }

        let mut text = "jump = G\n".to_owned();
        let mut live = merge_bindings_and_controls(&base, &parse_ini_text(&text));
        apply_profile_to(&mut text, &mut live, Profile::Custom);
        let reloaded = merge_bindings_and_controls(&base, &parse_ini_text(&text));
        assert_eq!(build_bindings(&reloaded).move_up, 0x26);
    }

    #[test]
    fn vodka_preset_binds_enter_vehicle_to_f_interact_to_e_and_half_trigger_to_alt() {
        let mut entries = parse_ini_text("preset = vodka\n");
        let seeded = merge_bindings_and_controls(&HashMap::new(), &entries);
        let cfg = build_bindings(&seeded);
        assert_eq!(eval_buttons(&cfg, &[ks(b'F')], 0, false, false, false), Y);
        assert_eq!(eval_buttons(&cfg, &[ks(b'E')], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &[ks(0x11)], 0, false, false, false), B);
        assert_eq!(eval_buttons(&cfg, &[ks(0x08)], 0, false, false, false), B);
        assert!(cfg.partial_trigger_vks.contains(&0x12), "vodka HalfTrigger defaults to Alt");
        assert_eq!(infer_profile(&seeded), Profile::Vodka);

        // Half-trigger held scales analog trigger pressure to ~50% (0.5).
        let base_rt = 1.0f32;
        let partial_down = cfg.partial_trigger_vks.iter().any(|&vk| vk_matches(vk, 0x12));
        assert!(partial_down);
        let half_rt = if partial_down { base_rt * 0.5 } else { base_rt };
        assert!((half_rt - 0.5).abs() < 1e-6);

        // Explicit HalfTrigger key alias works independently of preset.
        entries.clear();
        entries.insert("halftrigger".to_owned(), "Alt".to_owned());
        let alias_cfg = build_bindings(&entries);
        assert_eq!(alias_cfg.partial_trigger_vks, vec![0x12]);
    }

    #[test]
    fn car_phone_ctrl_presses_b_even_while_driving_gameplay() {
        let merged = merge_bindings_and_controls(&HashMap::new(), &parse_ini_text("preset = vodka\n"));
        let cfg = build_bindings(&merged);
        // Ctrl (0x11) must assert B both while actively driving (driving=true, ui_or_wheel=false)
        // and when the in-car phone/UI is open (driving=true, ui_or_wheel=true).
        let driving_buttons = eval_buttons_in_context(&cfg, &[ks(0x11)], 0, true, false, false, false);
        assert_eq!(driving_buttons & B, B, "Ctrl should reach B in driving gameplay to exit car phone");
        let phone_buttons = eval_buttons_in_context(&cfg, &[ks(0x11)], 0, true, false, true, false);
        assert_eq!(phone_buttons & B, B, "Ctrl should reach B when phone UI is open while driving");
    }

    #[test]
    fn shift_sprint_toggle_latches_and_clears_when_stopping() {
        let prev_held = AtomicBool::new(false);
        let active = AtomicBool::new(false);
        // Press Shift while moving -> latches sprint on.
        assert!(step_shift_sprint_toggle(true, true, true, &prev_held, &active));
        // Release Shift while still moving -> stays latched on.
        assert!(step_shift_sprint_toggle(true, false, true, &prev_held, &active));
        // Press Shift again while moving -> toggles sprint off.
        assert!(!step_shift_sprint_toggle(true, true, true, &prev_held, &active));
        // Release and latch back on, then stop moving -> clears latch.
        let _ = step_shift_sprint_toggle(true, false, true, &prev_held, &active);
        assert!(step_shift_sprint_toggle(true, true, true, &prev_held, &active));
        assert!(!step_shift_sprint_toggle(true, false, false, &prev_held, &active));
    }

    #[test]
    fn f10_modern_profile_in_controls_ini_is_not_clobbered_by_shipped_bindings_ini() {
        let bindings_entries = parse_bindings_ini_entries("Sensitivity = 1.5\nA = Space\nX = F\nY = E\n");
        let controls_entries = parse_ini_text("profile = modern\n");
        let merged = merge_bindings_and_controls(&bindings_entries, &controls_entries);
        // Built-in Modern PC profile wins over bindings.ini's keys (Space -> X, F -> Y, E -> RIGHT),
        // while still keeping non-binding options (sensitivity) from bindings.ini.
        assert_eq!(merged.get("sensitivity").map(String::as_str), Some("1.5"));
        let cfg = build_bindings(&merged);
        assert_eq!(eval_buttons(&cfg, &[ks(0x20)], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &[ks(b'F')], 0, false, false, false), Y);
        assert_eq!(eval_buttons(&cfg, &[ks(b'E')], 0, false, false, false), RIGHT);
        assert_eq!(infer_profile(&merged), Profile::Modern);
    }

    #[cfg(windows)]
    #[test]
    fn the_classic_menu_keeps_physical_window_input_from_the_title_until_held_buttons_are_released() {
        use windows_sys::Win32::UI::WindowsAndMessaging::*;
        const CHILD: &str = "LARP_TEST_CLASSIC_WINDOW_INPUT";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env_remove("LARP_BENCH_LOCK_PHYSICAL_INPUT")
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
        REGISTERED.store(true, Ordering::Relaxed);
        set_captured_for_test(false);
        let hwnd = std::ptr::null_mut();
        let side = |n: usize| n << 16;
        let turn = |delta: i16| (delta as u16 as usize) << 16;
        let first = 1isize;
        let repeat = 1isize | (1 << 30);
        let quick_closed: fn() -> bool = || false;
        let open: fn() -> bool = || true;
        let closed: fn() -> bool = || false;
        for mouse in [(|| false) as fn() -> bool, || true] {
            let on = mouse();
            let in_menu = |m, w, l| window_message(hwnd, m, w, l, quick_closed, mouse, open);
            let after = |m, w, l| window_message(hwnd, m, w, l, quick_closed, mouse, closed);
            let _ = overlay_wheel_notches(false);
            MOUSE_BUTTONS.store(MB_RIGHT, Ordering::Relaxed);
            WHEEL_ACCUM.store(0, Ordering::Relaxed);

            for (m, w, l) in [
                (WM_LBUTTONDOWN, 1, 0),
                (WM_LBUTTONUP, 0, 0),
                (WM_LBUTTONDBLCLK, 1, 0),
                (WM_LBUTTONUP, 0, 0),
                (WM_MOUSEWHEEL, turn(120), 0),
                (WM_MOUSEWHEEL, turn(-240), 0),
                (WM_MOUSEMOVE, 0, 0),
                (WM_KEYDOWN, 0x41, first),
                (WM_KEYDOWN, 0x41, repeat),
                (WM_CHAR, 0x61, repeat),
                (WM_KEYUP, 0x41, first),
                (WM_SYSKEYDOWN, 0x79, first),
                (WM_SYSKEYUP, 0x79, first),
                (WM_MBUTTONDOWN, 0x10, 0),
                (WM_MBUTTONUP, 0, 0),
            ] {
                assert!(in_menu(m, w, l), "mouse on {on}: message {m:#x} reached the title while the classic menu was open");
            }
            assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 0, "mouse on {on}: a gameplay button stayed latched");
            assert_eq!(WHEEL_ACCUM.load(Ordering::Relaxed), 0, "mouse on {on}: the classic wheel turned the game wheel");
            assert_eq!(overlay_wheel_notches(true), 0, "mouse on {on}: the classic wheel fed the quick sheet");
            for m in [WM_KILLFOCUS, WM_SETFOCUS] {
                assert!(!in_menu(m, 0, 0), "mouse on {on}: focus message {m:#x} was swallowed");
            }

            set_capturing_rebind(true);
            assert!(in_menu(WM_XBUTTONDOWN, side(2), 0));
            assert_eq!(take_rebind_mouse_vk(), Some(0x06), "mouse on {on}: side button 2 rebinds");
            assert!(in_menu(WM_XBUTTONUP, side(2), 0));
            assert!(in_menu(WM_MBUTTONDOWN, 0x10, 0));
            assert_eq!(take_rebind_mouse_vk(), Some(0x04), "mouse on {on}: the middle button rebinds");
            assert!(in_menu(WM_MBUTTONUP, 0, 0));
            set_capturing_rebind(false);

            assert!(in_menu(WM_XBUTTONDOWN, side(1), 0));
            assert!(in_menu(WM_RBUTTONDOWN, 2, 0));
            assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 0);
            assert!(after(WM_XBUTTONUP, side(1), 0), "mouse on {on}: a side button held through the close leaked its release");
            assert!(after(WM_RBUTTONUP, 0, 0), "mouse on {on}: a right button held through the close leaked its release");
            assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 0);

            // Held keyboard keys (arrow, letter, syskey) across Classic close:
            // repeats, related chars, and keyups stay out of the title WndProc.
            let arrow = 0x28usize; // VK_DOWN
            let letter_a = 0x41usize;
            let letter_b = 0x42usize;
            let f10 = 0x79usize;
            assert!(in_menu(WM_KEYDOWN, arrow, first));
            assert!(in_menu(WM_KEYDOWN, letter_a, first));
            assert!(in_menu(WM_SYSKEYDOWN, f10, first));
            for (m, w, l) in [
                (WM_KEYDOWN, arrow, repeat),
                (WM_KEYDOWN, letter_a, repeat),
                (WM_CHAR, 0x61, repeat),
                (WM_DEADCHAR, 0x5E, repeat),
                (WM_SYSKEYDOWN, f10, repeat),
                (WM_SYSCHAR, 0x61, repeat),
                (WM_SYSDEADCHAR, 0x5E, repeat),
            ] {
                assert!(after(m, w, l), "mouse on {on}: held-key message {m:#x} leaked after Classic closed");
            }
            // A fresh unrelated key press while the captured key is still held passes through.
            for (m, w, l) in [
                (WM_KEYDOWN, letter_b, first),
                (WM_CHAR, 0x62, first),
                (WM_KEYUP, letter_b, first),
            ] {
                assert!(!after(m, w, l), "mouse on {on}: fresh unrelated key {m:#x} was swallowed");
            }
            // Another repeat + char + final releases of the captured keys are still consumed.
            for (m, w, l) in [
                (WM_KEYDOWN, letter_a, repeat),
                (WM_CHAR, 0x61, repeat),
                (WM_KEYUP, arrow, first),
                (WM_KEYUP, letter_a, first),
                (WM_SYSKEYUP, f10, first),
            ] {
                assert!(after(m, w, l), "mouse on {on}: captured key release/repeat {m:#x} leaked");
            }

            // Focus loss clears held Classic keyboard state so subsequent input delivers normally.
            assert!(in_menu(WM_KEYDOWN, letter_a, first));
            assert!(!in_menu(WM_KILLFOCUS, 0, 0));
            assert!(!after(WM_KEYUP, letter_a, first), "mouse on {on}: WM_KILLFOCUS should clear held Classic keys");
            assert!(in_menu(WM_KEYDOWN, arrow, first));
            assert!(!in_menu(WM_ACTIVATE, 0, 0));
            assert!(!after(WM_KEYUP, arrow, first), "mouse on {on}: WA_INACTIVE should clear held Classic keys");

            // Fresh press after missed keyup recovers cleanly without sticking.
            assert!(in_menu(WM_KEYDOWN, letter_a, first));
            assert!(!after(WM_KEYDOWN, letter_a, first), "mouse on {on}: fresh press should clear stale held key");
            assert!(!after(WM_CHAR, 0x61, first));
            assert!(!after(WM_KEYUP, letter_a, first));

            for (m, w, l) in [
                (WM_RBUTTONDOWN, 2, 0),
                (WM_RBUTTONUP, 0, 0),
                (WM_XBUTTONDOWN, side(1), 0),
                (WM_XBUTTONUP, side(1), 0),
                (WM_KEYDOWN, letter_a, first),
                (WM_CHAR, 0x61, first),
                (WM_KEYUP, letter_a, first),
                (WM_MOUSEWHEEL, turn(120), 0),
            ] {
                assert!(!after(m, w, l), "mouse on {on}: message {m:#x} was not delivered after the release");
            }

            // Alt+F4 in Classic routes only the initial non-repeat WM_SYSKEYDOWN to DefWindowProcW,
            // keeps repeats and VK_F4 keyup out of the title WndProc, and still captures F10/other syskeys.
            let alt = 1isize << 29;
            let f4 = 0x73usize;
            let space = 0x20usize;
            let mut def_calls = Vec::new();
            let call_menu = |calls: &mut Vec<(u32, usize, isize)>, m, w, l| {
                window_message_with_def_proc(
                    hwnd,
                    m,
                    w,
                    l,
                    quick_closed,
                    mouse,
                    open,
                    |_, dm, dw, dl| {
                        calls.push((dm, dw, dl));
                        0
                    },
                )
            };
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, f4, first | alt), "mouse on {on}: initial Alt+F4 must not hit title WndProc");
            assert_eq!(def_calls, vec![(WM_SYSKEYDOWN, f4, first | alt)], "mouse on {on}: initial Alt+F4 must call DefWindowProcW once");
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, f4, repeat | alt), "mouse on {on}: repeat Alt+F4 must stay consumed");
            assert_eq!(def_calls.len(), 1, "mouse on {on}: repeat Alt+F4 must not re-call DefWindowProcW");
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, f4, first), "mouse on {on}: non-Alt F4 syskeydown must stay captured");
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, f10, first), "mouse on {on}: F10 must stay captured");
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, f10, first | alt), "mouse on {on}: Alt+F10 must stay captured");
            assert!(call_menu(&mut def_calls, WM_SYSKEYDOWN, space, first | alt), "mouse on {on}: Alt+Space must stay captured");
            assert_eq!(def_calls.len(), 1, "mouse on {on}: non-Alt+F4 syskeys must not call DefWindowProcW");
            assert!(call_menu(&mut def_calls, WM_SYSKEYUP, f10, first));
            assert!(call_menu(&mut def_calls, WM_SYSKEYUP, space, first | alt));
            // Even if Classic closes before VK_F4 is released, repeat and keyup stay out of the title WndProc.
            let call_after = |calls: &mut Vec<(u32, usize, isize)>, m, w, l| {
                window_message_with_def_proc(
                    hwnd,
                    m,
                    w,
                    l,
                    quick_closed,
                    mouse,
                    closed,
                    |_, dm, dw, dl| {
                        calls.push((dm, dw, dl));
                        0
                    },
                )
            };
            assert!(call_after(&mut def_calls, WM_SYSKEYDOWN, f4, repeat | alt), "mouse on {on}: post-close Alt+F4 repeat leaked");
            assert!(call_after(&mut def_calls, WM_SYSKEYUP, f4, first | alt), "mouse on {on}: VK_F4 keyup leaked");
            assert_eq!(def_calls.len(), 1);

            clear_classic_held();
            MOUSE_BUTTONS.store(0, Ordering::Relaxed);
        }
    }

    #[test]
    fn classic_key_filter_tracks_held_keys_across_close_focus_loss_and_alt_f4() {
        let filter = ClassicKeyFilter::new();
        let first = 1isize;
        let repeat = 1isize | ClassicKeyFilter::REPEAT_BIT;
        let alt = ClassicKeyFilter::ALT_BIT;
        let arrow = 0x28usize; // VK_DOWN
        let key_a = 0x41usize;
        let key_b = 0x42usize;
        let f4 = ClassicKeyFilter::VK_F4;
        let f10 = 0x79usize;
        let space = 0x20usize;

        // Hold arrow, letter, and F10 while Classic is open.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, arrow, first, true), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, first, true), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f10, first, true), ClassicKeyAction::Consume);

        // Close Classic while keys are still held: repeats + chars + keyups are suppressed.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, arrow, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x61, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_DEADCHAR, 0x5E, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f10, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_SYSCHAR, 0x61, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_SYSDEADCHAR, 0x5E, repeat, false), ClassicKeyAction::Consume);

        // Interleaved fresh unrelated key passes through cleanly with its char and repeats.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_b, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x62, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_b, repeat, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x62, repeat, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, key_b, first, false), ClassicKeyAction::Pass);

        // Captured key repeat + char + release are still consumed, including cross-SYS keyup.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x61, repeat, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, arrow, first, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, key_a, first, false), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, f10, first, false), ClassicKeyAction::Consume);

        // Fresh press after release passes through.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x61, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, key_a, first, false), ClassicKeyAction::Pass);

        // Missed keyup recovers on next fresh non-repeat press.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, first, true), ClassicKeyAction::Consume);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x61, first, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, key_a, first, false), ClassicKeyAction::Pass);

        // Focus loss clears all tracked keys and char suppression.
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, first, true), ClassicKeyAction::Consume);
        filter.clear();
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYDOWN, key_a, repeat, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_CHAR, 0x61, repeat, false), ClassicKeyAction::Pass);
        assert_eq!(filter.on_message(ClassicKeyFilter::WM_KEYUP, key_a, first, false), ClassicKeyAction::Pass);

        // Alt+F4 in Classic routes only the initial Alt+F4 WM_SYSKEYDOWN to DefWindowProcW.
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f4, first | alt, true),
            ClassicKeyAction::DefaultAndConsume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f4, repeat | alt, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f4, first, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_KEYDOWN, f4, first | alt, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f10, first, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f10, first | alt, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, space, first | alt, true),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYUP, f4, first | alt, false),
            ClassicKeyAction::Consume,
        );
        assert_eq!(
            filter.on_message(ClassicKeyFilter::WM_SYSKEYDOWN, f4, first | alt, false),
            ClassicKeyAction::Pass,
        );
    }

    #[cfg(windows)]
    #[test]
    fn the_open_quick_sheet_takes_the_wheel_even_when_the_mouse_is_off_and_drops_a_part_notch_on_close() {
        use windows_sys::Win32::UI::WindowsAndMessaging::WM_MOUSEWHEEL;
        let turn = |delta: i16| (delta as u16 as usize) << 16;
        let hwnd = std::ptr::null_mut();
        let _ = overlay_wheel_notches(false);
        assert!(window_message(hwnd, WM_MOUSEWHEEL, turn(120), 0, || true, || false, || false), "pad only");
        assert!(window_message(hwnd, WM_MOUSEWHEEL, turn(-240), 0, || true, || true, || false), "mouse on");
        assert_eq!(overlay_wheel_notches(true), -1);
        assert!(!window_message(hwnd, WM_MOUSEWHEEL, turn(120), 0, || false, || false, || false), "closed, mouse off");
        assert_eq!(overlay_wheel_notches(true), 0, "a closed sheet takes nothing");
        assert!(window_message(hwnd, WM_MOUSEWHEEL, turn(60), 0, || true, || false, || false));
        assert_eq!(overlay_wheel_notches(true), 0);
        assert_eq!(overlay_wheel_notches(false), 0);
        assert!(window_message(hwnd, WM_MOUSEWHEEL, turn(60), 0, || true, || false, || false));
        assert_eq!(overlay_wheel_notches(true), 0, "the half notch from before the close is gone");
        assert!(window_message(hwnd, WM_MOUSEWHEEL, turn(60), 0, || true, || false, || false));
        assert_eq!(overlay_wheel_notches(true), 1);
    }

    #[test]
    fn bindings_ini_maps_title_input_actions_without_clobbering_pad_buttons() {
        // Reproduces Frontier shipped bindings.ini (# Scheme = default) where X = F,
        // B = Ctrl, Backspace, View = M, and INPUT_RELOAD = R / INPUT_NEXT_CAMERA = V.
        let frontier_bindings = "\
# Scheme = default
MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
RT = Mouse1
LT = Mouse2
RB = Q
LB = Tab
A = Space, Enter
B = Ctrl, Backspace
X = F
Y = E
LS = Shift
RS = C, Mouse3
View = M
Menu = Esc, P
DpadUp = Up
DpadDown = Down
DpadLeft = Left
DpadRight = Right
INPUT_RELOAD = R
INPUT_NEXT_CAMERA = V
INPUT_SWITCH_CAMERA = V
INPUT_DETONATE = G
INPUT_SELECT_NEXT_WEAPON = WheelDown @ INPUT_JUMP
INPUT_VEH_ACCELERATE = none, W
INPUT_VEH_BRAKE = none, S
INPUT_VEH_HANDBRAKE = Space
INPUT_VEH_HEADLIGHT_NEXT = H
INPUT_VEH_HORN = K
INPUT_VEH_RADIO_WHEEL = L
INPUT_FRONTEND_ACCEPT = Mouse1
INPUT_FRONTEND_CANCEL = Mouse2
";
        let entries = parse_bindings_ini_entries(frontier_bindings);
        let merged = merge_bindings_and_controls(&entries, &HashMap::new());
        let cfg = build_bindings(&merged);

        // R must now press Xbox X (reload in Default scheme) AND F must still press X.
        assert_eq!(eval_buttons(&cfg, &[ks(b'R')], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &[ks(b'F')], 0, false, false, false), X);
        // B must remain Ctrl / Backspace without being clobbered.
        assert_eq!(eval_buttons(&cfg, &[ks(0xA2)], 0, false, false, false), B);
        assert_eq!(eval_buttons(&cfg, &[ks(0x08)], 0, false, false, false), B);
        // Both M (View) and V (INPUT_NEXT_CAMERA) press VIEW.
        assert_eq!(eval_buttons(&cfg, &[ks(b'M')], 0, false, false, false), VIEW);
        assert_eq!(eval_buttons(&cfg, &[ks(b'V')], 0, false, false, false), VIEW);
        // G (INPUT_DETONATE) appends to DpadRight without clobbering Right arrow.
        assert_eq!(eval_buttons(&cfg, &[ks(b'G')], 0, false, false, false), RIGHT);
        assert_eq!(eval_buttons(&cfg, &[ks(0x27)], 0, false, false, false), RIGHT);
        // Vehicle binds preserved.
        assert_eq!(cfg.handbrake_vk, 0x20);
        assert_eq!(cfg.headlights_vks, vec![b'H']);
        assert_eq!(cfg.horn_vks, vec![b'K']);
        assert_eq!(cfg.radio_vks, vec![b'L']);
        // Mouse1/Mouse2 context-only frontend actions must NOT leak onto A/B buttons.
        assert_eq!(eval_buttons(&cfg, &[ks(0x01)], 0, false, false, false), 0);
        assert_eq!(eval_buttons(&cfg, &[ks(0x02)], 0, false, false, false), 0);
    }

    #[test]
    fn bindings_ini_standalone_title_input_actions_work_without_pad_rows() {
        let standalone = "\
INPUT_RELOAD = U
INPUT_SPRINT = J
INPUT_JUMP = K
INPUT_ENTER = O
INPUT_COVER = P
INPUT_AIM = N
INPUT_ATTACK = M
INPUT_MELEE_ATTACK_LIGHT = H
INPUT_SELECT_WEAPON = I
INPUT_DUCK = L
INPUT_LOOK_BEHIND = B
INPUT_INTERACT = T
INPUT_PHONE = Y
INPUT_FRONTEND_PAUSE = F5
INPUT_NEXT_CAMERA = F6
INPUT_VEH_ACCELERATE = W
INPUT_VEH_BRAKE = S
INPUT_VEH_EXIT = G
INPUT_VEH_RADIO_WHEEL = Q
INPUT_VEH_CIN_CAM = F7
";
        let entries = parse_bindings_ini_entries(standalone);
        let merged = merge_bindings_and_controls(&entries, &HashMap::new());
        let cfg = build_bindings(&merged);

        assert_eq!(eval_buttons(&cfg, &[ks(b'U')], 0, false, false, false), B);
        assert_eq!(eval_buttons(&cfg, &[ks(b'J')], 0, false, false, false), A);
        assert_eq!(eval_buttons(&cfg, &[ks(b'K')], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &[ks(b'H')], 0, false, false, false), X);
        assert_eq!(eval_buttons(&cfg, &[ks(b'O')], 0, false, false, false), Y);
        assert_eq!(eval_buttons(&cfg, &[ks(b'G')], 0, false, false, false), Y);
        assert_eq!(eval_buttons(&cfg, &[ks(b'P')], 0, false, false, false), RIGHT_SHOULDER);
        assert_eq!(eval_buttons(&cfg, &[ks(b'I')], 0, false, false, false), LEFT_SHOULDER);
        assert_eq!(eval_buttons(&cfg, &[ks(b'L')], 0, false, false, false), LEFT_STICK);
        assert_eq!(eval_buttons(&cfg, &[ks(b'B')], 0, false, false, false), RIGHT_STICK);
        assert_eq!(eval_buttons(&cfg, &[ks(b'T')], 0, false, false, false), RIGHT);
        assert_eq!(eval_buttons(&cfg, &[ks(b'Y')], 0, false, false, false), UP);
        assert_eq!(eval_buttons(&cfg, &[ks(0x74)], 0, false, false, false), MENU);
        assert_eq!(eval_buttons(&cfg, &[ks(0x75)], 0, false, false, false), VIEW);
        assert_eq!(eval_buttons(&cfg, &[ks(0x76)], 0, false, false, false), VIEW);
        assert_eq!(cfg.left_trigger_vk, b'N');
        assert_eq!(cfg.right_trigger_vk, b'M');
        assert_eq!(cfg.vehicle_throttle, vec![b'W']);
        assert_eq!(cfg.vehicle_brake, vec![b'S']);
        assert_eq!(cfg.radio_vks, vec![b'Q']);
    }

    #[test]
    fn keyboard_driving_persists_across_save_reload_and_profile_switches() {
        let dir = std::env::temp_dir().join(format!("larp-kd-persist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("controls.ini");

        // Save keyboard_driving = 1 through upsert_ini_key + save_atomic and verify reload.
        let mut raw = String::new();
        raw = upsert_ini_key(&raw, "keyboard_driving", &[], "1");
        save_atomic(&path, &raw).unwrap();
        let on_disk = read_controls(&path).unwrap();
        let c_entries = parse_ini_text(&on_disk);
        let b_entries = parse_bindings_ini_entries("# Scheme = default
MoveUp = W
INPUT_RELOAD = R
");
        let merged = merge_bindings_and_controls(&b_entries, &c_entries);
        let (mut sens, mut inv, mut winv, mut ac, mut kd) =
            (1.0, false, false, AutoCenterMode::On, false);
        apply_scalar_options_from(&merged, &mut sens, &mut inv, &mut winv, &mut ac, &mut kd);
        assert!(kd, "keyboard_driving = 1 must persist through controls.ini merge");

        // Switching controls profile must not strip keyboard_driving = 1.
        let mut live = merged.clone();
        apply_profile_to(&mut raw, &mut live, Profile::Classic);
        save_atomic(&path, &raw).unwrap();
        let after_profile = parse_ini_text(&read_controls(&path).unwrap());
        assert_eq!(after_profile.get("keyboard_driving").map(String::as_str), Some("1"));

        // Truthy variants (`on`, `true`, `yes`, `1`) all parse true; `0`/`off` parse false.
        for truthy in ["1", "on", "ON", "true", "yes"] {
            assert!(parse_on_off(truthy), "{truthy}");
        }
        for falsy in ["0", "off", "false", "no", ""] {
            assert!(!parse_on_off(falsy), "{falsy}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_from_disk_texts_parses_lmb_toml_without_leaking_non_control_sections() {
        assert!(is_toml_controls_path(Path::new("C:\\game\\lmb.toml")));
        assert!(is_toml_controls_path(Path::new("LMB.TOML")));
        assert!(!is_toml_controls_path(Path::new("controls.ini")));

        let lmb_toml = r#"[meta]
profile = "high-end"
console = "series-x"

[display]
resolution = "2560x1440"
frame_rate = 0

[graphics]
upscaler = "dlss-rr"

[graphics.game]
deepsurface_quality = "high"
shadow_quality = "ultra"

[controls]
kbm_enabled = true
keyboard_driving = true
sensitivity = 1.75
invert_y = true
wheel_invert = false
vehicle_auto_center = "off"
preset = "custom"

[controls.bindings]
jump = "G"
INPUT_RELOAD = "R"
"#;

        let mut live = LiveStore {
            path: PathBuf::from("lmb.toml"),
            bindings_path: None,
            raw_text: "stale".to_owned(),
            entries: HashMap::new(),
            bindings: Arc::new(build_bindings(&HashMap::new())),
            sens: 1.0,
            invert_y: false,
            wheel_invert: false,
            vehicle_auto_center: AutoCenterMode::On,
            keyboard_driving: false,
            enabled: false,
            profile: Profile::Modern,
            ephemeral_enabled: None,
            ephemeral_keyboard_driving: None,
            ephemeral_profile: None,
        };

        reload_from_disk_texts(&mut live, Some("MoveUp = Z\n"), Some(lmb_toml));

        assert!(live.raw_text.is_empty(), "lmb.toml reload must not stash raw TOML in raw_text");
        assert!(live.enabled);
        assert!(live.keyboard_driving);
        assert!(live.invert_y);
        assert!((live.sens - 1.75).abs() < 1e-4);
        assert_eq!(live.vehicle_auto_center, AutoCenterMode::Off);
        assert_eq!(live.entries.get("jump").map(String::as_str), Some("G"));
        // Non-control sections must never leak into LiveStore.entries (which mutate_and_save writes to [controls.bindings]).
        for forbidden in ["profile_meta", "console", "resolution", "frame_rate", "upscaler", "deepsurface_quality", "shadow_quality"] {
            assert!(
                !live.entries.contains_key(forbidden),
                "non-control TOML key `{forbidden}` leaked into LiveStore.entries: {:?}",
                live.entries
            );
        }
        // No value should carry raw TOML double-quotes from INI parsing.
        for (k, v) in &live.entries {
            assert!(
                !v.contains('"'),
                "TOML quotes leaked into binding entry `{k}` = `{v}`"
            );
        }
    }

    #[test]
    fn lmb_toml_controls_bindings_survive_builtin_presets_and_vodka_aliases() {
        // 1. Pre-v0.7.1 `lmb.toml` (no `bindings_rev = 2`) where the user reset back to a built-in
        //    preset (`default` / `vodka` / `classic`) must discard stale leftover `[controls.bindings]`
        //    rather than resurrecting abandoned custom layouts on upgrade.
        let legacy_reset_modern = r#"[controls]
preset = "default"

[controls.bindings]
jump = "G"
reload = "T"
"#;
        let mut live = LiveStore {
            path: PathBuf::from("lmb.toml"),
            bindings_path: None,
            raw_text: String::new(),
            entries: HashMap::new(),
            bindings: Arc::new(build_bindings(&HashMap::new())),
            sens: 1.0,
            invert_y: false,
            wheel_invert: false,
            vehicle_auto_center: AutoCenterMode::On,
            keyboard_driving: false,
            enabled: true,
            profile: Profile::Modern,
            ephemeral_enabled: None,
            ephemeral_keyboard_driving: None,
            ephemeral_profile: None,
        };
        reload_from_disk_texts(&mut live, None, Some(legacy_reset_modern));
        assert_eq!(live.profile, Profile::Modern, "legacy preset=default must not resurrect Custom");
        assert!(live.bindings.buttons.contains(&(0x20, X)), "Modern default jump=Space kept");
        assert!(!live.bindings.buttons.contains(&(b'G', X)), "stale jump=G must be discarded");
        assert!(!live.bindings.buttons.contains(&(b'T', B)), "stale reload=T must be discarded");

        // Legacy `preset = "custom"` (without `bindings_rev`) still preserves custom bindings
        // and canonical keys beat stale Xbox aliases.
        let legacy_custom = r#"[controls]
preset = "custom"

[controls.bindings]
jump = "E"
reload = "T"
X = "G"
"#;
        let doc = crate::settings::lmb_config::LmbDocument::parse(legacy_custom);
        let (b, c) = parse_lmb_controls_doc(&doc);
        let merged = merge_bindings_and_controls(&b, &c);
        let cfg = build_bindings(&merged);
        assert!(cfg.buttons.contains(&(b'E', X)), "canonical jump=E must win over stale X=G: {:?}", cfg.buttons);
        assert!(!cfg.buttons.contains(&(b'G', X)), "stale alias X=G must not survive canonical jump=E");
        assert!(cfg.buttons.contains(&(b'T', B)), "reload=T must survive preset=custom: {:?}", cfg.buttons);

        // 2. v0.7.1 `bindings_rev = 2` with `preset = "default"` preserves explicit `[controls.bindings]`
        //    overrides (#288, #274) with canonical keys beating stale aliases.
        let rev2_default_custom = r#"[controls]
preset = "default"
bindings_rev = 2

[controls.bindings]
jump = "E"
reload = "T"
X = "G"
"#;
        let doc = crate::settings::lmb_config::LmbDocument::parse(rev2_default_custom);
        let (b, c) = parse_lmb_controls_doc(&doc);
        let merged = merge_bindings_and_controls(&b, &c);
        let cfg = build_bindings(&merged);
        assert!(cfg.buttons.contains(&(b'E', X)), "rev2 canonical jump=E wins: {:?}", cfg.buttons);
        assert!(!cfg.buttons.contains(&(b'G', X)), "rev2 stale alias X=G dropped");
        assert!(cfg.buttons.contains(&(b'T', B)), "rev2 reload=T preserved: {:?}", cfg.buttons);

        // 3. Vodka preset with `bindings_rev = 2` (`Y=F`, `X=E`, `HalfTrigger=LeftAlt`,
        //    `WalkRunSprint=LeftShift`) honors every alias and infers `Profile::Vodka`.
        let vodka_toml = r#"[controls]
kbm_enabled = true
preset = "vodka"
bindings_rev = 2

[controls.bindings]
Y = "F"
X = "E"
HalfTrigger = "LeftAlt"
WalkRunSprint = "LeftShift"
"#;
        reload_from_disk_texts(&mut live, None, Some(vodka_toml));
        assert_eq!(live.profile, Profile::Vodka, "Vodka preset must infer Profile::Vodka");
        assert!(live.bindings.buttons.contains(&(b'F', Y)), "Y=F");
        assert!(live.bindings.buttons.contains(&(b'E', X)), "X=E");
        assert!(live.bindings.buttons.contains(&(0xA0, LEFT_STICK)), "WalkRunSprint=LeftShift -> LS");
        assert!(live.bindings.partial_trigger_vks.contains(&0xA4), "HalfTrigger=LeftAlt");
        assert!(live.bindings.buttons.contains(&(0x20, A)), "Vodka preset seeds sprint=SPACE");
        assert!(live.bindings.buttons.contains(&(0x11, B)), "Vodka preset seeds reload=CTRL");

        // Legacy Vodka stub WITHOUT `bindings_rev` (plus a stale custom key) discards stale keys
        // and still seeds the full built-in Vodka preset cleanly.
        let legacy_vodka = r#"[controls]
kbm_enabled = true
preset = "vodka"

[controls.bindings]
Y = "F"
X = "E"
HalfTrigger = "LeftAlt"
WalkRunSprint = "LeftShift"
reload = "T"
"#;
        reload_from_disk_texts(&mut live, None, Some(legacy_vodka));
        assert_eq!(live.profile, Profile::Vodka, "legacy Vodka preset stays Vodka");
        assert!(live.bindings.buttons.contains(&(b'F', Y)), "seeded Vodka Y=F");
        assert!(live.bindings.buttons.contains(&(b'E', X)), "seeded Vodka X=E");
        assert!(live.bindings.buttons.contains(&(0x10, LEFT_STICK)), "seeded Vodka SHIFT -> LS");
        assert!(live.bindings.partial_trigger_vks.contains(&0x12), "seeded Vodka ALT HalfTrigger");
        assert!(!live.bindings.buttons.contains(&(b'T', B)), "stale reload=T must not survive legacy Vodka");

        // 4. `clear_section("controls.bindings")` removes stale keys cleanly so preset resets don't revert.
        let mut saved = crate::settings::lmb_config::LmbDocument::parse(vodka_toml);
        assert!(saved.clear_section("controls.bindings"));
        saved.set("controls", "preset", crate::settings::lmb_config::LmbValue::Str("default".to_owned()));
        saved.set("controls", "bindings_rev", crate::settings::lmb_config::LmbValue::Int(LMB_CONTROLS_BINDINGS_REV));
        reload_from_disk_texts(&mut live, None, Some(&saved.serialize()));
        assert_eq!(live.profile, Profile::Modern);
        assert!(live.bindings.buttons.contains(&(0x20, X)), "Modern default jump=Space restored");
    }

    #[test]
    fn auto_pad_pressure_does_not_swallow_ads_focus_mode() {
        let mut pressure = PadPressure::default();
        let ads_focus = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            left_trigger: 1.0,
            ..PadState::default()
        };
        assert_eq!(
            pressure.apply(ads_focus, PadPressureMode::Auto, false),
            ads_focus,
            "Auto pad pressure must never swallow L3+R3 Focus mode while aiming with LT (#232)"
        );
        // Holding both LT and RT while clicking L3+R3 also must not hijack ADS.
        let ads_fire_focus = PadState {
            buttons: LEFT_STICK | RIGHT_STICK,
            left_trigger: 1.0,
            right_trigger: 1.0,
            ..PadState::default()
        };
        assert_eq!(
            pressure.apply(ads_fire_focus, PadPressureMode::Auto, false),
            ads_fire_focus
        );
    }
}
