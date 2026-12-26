use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ProfileMode {
    Off = 0,
    Lite = 1,
    Full = 2,
}

impl ProfileMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Lite,
            2 => Self::Full,
            _ => Self::Off,
        }
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("lite") => Self::Lite,
            Some("full") => Self::Full,
            _ => Self::Off,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Lite => "lite",
            Self::Full => "full",
        }
    }
}

pub fn profile_vars(mode: ProfileMode) -> Option<[(&'static str, &'static str); 5]> {
    match mode {
        ProfileMode::Off => None,
        ProfileMode::Lite => Some([
            ("LARP_PT_LITE", "1"),
            ("LARP_PT_ENABLE_GI", "1"),
            ("LARP_PT_ENABLE_GUIDE_FILL", "1"),
            ("LARP_PT_ENABLE_SUN", "0"),
            ("LARP_PT_GI_BOUNCE_STRENGTH", "0"),
        ]),
        ProfileMode::Full => Some([
            ("LARP_PT_LITE", "1"),
            ("LARP_PT_ENABLE_GI", "1"),
            ("LARP_PT_ENABLE_GUIDE_FILL", "1"),
            ("LARP_PT_ENABLE_SUN", "1"),
            ("LARP_PT_GI_BOUNCE_STRENGTH", "0.75"),
        ]),
    }
}

static PROFILE_VARS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Marks an environment variable the startup filled in from the saved profile, so a live
/// profile change replaces its value instead of keeping it as an explicit choice.
pub fn note_profile_var(name: &str) {
    PROFILE_VARS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.to_owned());
}

fn explicit_env(name: &str) -> Option<String> {
    let from_profile = PROFILE_VARS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(name);
    (!from_profile).then(|| std::env::var(name).ok()).flatten()
}

pub(super) fn boot_profile_mode() -> ProfileMode {
    if !enabled() {
        return ProfileMode::Off;
    }
    let sun = std::env::var("LARP_PT_ENABLE_SUN").ok();
    let bounce = std::env::var("LARP_PT_GI_BOUNCE_STRENGTH").ok();
    let has_sun = sun.as_deref().is_some_and(|v| switch(v) == Some(true));
    let has_bounce = bounce
        .as_deref()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .is_some_and(|v| v.is_finite() && v > 0.0);
    if has_sun || has_bounce {
        ProfileMode::Full
    } else {
        ProfileMode::Lite
    }
}

pub(super) const POLL_FRAMES: u64 = 30;
const FILE_NAME: &str = "pt_lite.ini";
const KEYS: [(&str, &str); 23] = [
    ("LARP_PT_MODE", "mode"),
    ("LARP_PT_ENABLE_SUN", "enable_sun"),
    ("LARP_PT_SUN_SPP", "sun_spp"),
    ("LARP_PT_SUN_RADIUS", "sun_radius_deg"),
    ("LARP_PT_SUN_RADIUS_DEG", "sun_radius_deg"),
    ("LARP_PT_SUN_OVERRIDE", "sun_override"),
    ("LARP_PT_ENABLE_GI", "enable_gi"),
    ("LARP_PT_GI_SPP", "gi_spp"),
    ("LARP_PT_GI_RADIUS", "gi_radius"),
    ("LARP_PT_GI_STRENGTH", "gi_strength"),
    ("LARP_PT_GI_OVERRIDE", "gi_override"),
    ("LARP_PT_CONTACT_MASK", "contact_mask"),
    ("LARP_PT_GI_BOUNCE_STRENGTH", "gi_bounce_strength"),
    ("LARP_PT_GI_BOUNCE_ALBEDO", "gi_bounce_albedo"),
    ("LARP_PT_GI_BOUNCE_RADIUS", "gi_bounce_radius"),
    ("LARP_PT_BOUNCE_SUN", "bounce_sun"),
    ("LARP_PT_ENABLE_GUIDE_FILL", "enable_guide_fill"),
    ("LARP_PT_GUIDE_ROUGHNESS", "guide_roughness"),
    ("LARP_PT_SPLIT_X", "split_x"),
    ("LARP_PT_RTAO_RADIUS", "rtao_radius"),
    ("LARP_PT_RTAO_STRENGTH", "rtao_strength"),
    ("LARP_PT_AO_RECEIVER_BEGIN", "ao_receiver_begin"),
    ("LARP_PT_AO_RECEIVER_END", "ao_receiver_end"),
];

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opted_in(std::env::var_os("LARP_PT_LITE").as_deref());
        if on {
            current_for_mode(0, ProfileMode::Lite as u8);
        }
        on
    })
}

pub(super) fn boot_rtao(value: Option<&str>) -> bool {
    value.is_some_and(|value| switch(value.trim()) == Some(true))
}

pub(super) fn opted_in(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Owner {
    PathTracing(u8),
    Rtao,
    GiOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Final,
    Split,
    Sweep,
}

impl Mode {
    fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "final" => Self::Final,
            "split" => Self::Split,
            "sweep" => Self::Sweep,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Override {
    None = 0,
    Zero = 1,
    One = 2,
}

impl Override {
    fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "zero" => Self::Zero,
            "one" => Self::One,
            _ => return None,
        })
    }
}

fn switch(text: &str) -> Option<bool> {
    match text.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

const CONTACT_MASK: u32 = 0xDA;

fn ray_mask(text: &str) -> Option<u32> {
    let text = text.to_ascii_lowercase();
    let mask = match text.strip_prefix("0x") {
        Some(digits) => u32::from_str_radix(digits, 16),
        None => text.parse(),
    };
    mask.ok().filter(|mask| (1..=0xff).contains(mask))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Params {
    pub(super) mode: Mode,
    pub(super) enable_sun: bool,
    pub(super) sun_spp: u32,
    pub(super) sun_radius_deg: f32,
    pub(super) sun_override: Override,
    pub(super) enable_gi: bool,
    pub(super) gi_spp: u32,
    pub(super) gi_radius: f32,
    pub(super) gi_strength: f32,
    pub(super) gi_override: Override,
    pub(super) contact_mask: u32,
    pub(super) gi_bounce_strength: f32,
    pub(super) gi_bounce_albedo: f32,
    pub(super) gi_bounce_radius: f32,
    pub(super) bounce_sun: bool,
    pub(super) enable_guide_fill: bool,
    pub(super) guide_roughness: f32,
    pub(super) split_x: f32,
    pub(super) rtao_radius: f32,
    pub(super) rtao_strength: f32,
    pub(super) ao_receiver_begin: f32,
    pub(super) ao_receiver_end: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mode: Mode::Final,
            enable_sun: false,
            sun_spp: 2,
            sun_radius_deg: 0.27,
            sun_override: Override::None,
            enable_gi: true,
            gi_spp: 2,
            gi_radius: 1.75,
            gi_strength: 0.42,
            gi_override: Override::None,
            contact_mask: CONTACT_MASK,
            gi_bounce_strength: 0.0,
            gi_bounce_albedo: 0.3,
            gi_bounce_radius: 8.0,
            bounce_sun: true,
            enable_guide_fill: true,
            guide_roughness: 0.25,
            split_x: 0.5,
            rtao_radius: 1.5,
            rtao_strength: 0.70,
            ao_receiver_begin: 60.0,
            ao_receiver_end: 90.0,
        }
    }
}

impl Params {
    pub(super) fn of_profile(mode: ProfileMode) -> Self {
        let on = mode != ProfileMode::Off;
        let full = mode == ProfileMode::Full;
        Self {
            enable_gi: on,
            enable_guide_fill: on,
            enable_sun: full,
            gi_bounce_strength: if full { 0.75 } else { 0.0 },
            ..Self::default()
        }
    }

    pub(super) fn indirect_only(self) -> Self {
        Self {
            enable_gi: true,
            enable_sun: false,
            enable_guide_fill: false,
            gi_bounce_strength: 0.0,
            ..self
        }
    }

    pub(super) fn bounces(&self) -> bool {
        self.enable_gi && self.gi_bounce_strength > 0.0
    }

    pub(super) fn rtao_half_params(self) -> Self {
        Self {
            gi_radius: self.rtao_radius,
            gi_strength: self.rtao_strength,
            ..self
        }
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let bad = || format!("{key} = {value}");
        let number = |least: f32, most: f32| {
            value
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(least, most))
                .ok_or_else(bad)
        };
        let count = |most: u32| {
            value
                .parse::<u32>()
                .map(|v| v.clamp(1, most))
                .map_err(|_| bad())
        };
        let on = || switch(value).ok_or_else(bad);
        match key {
            "mode" => self.mode = Mode::parse(value).ok_or_else(bad)?,
            "enable_sun" => self.enable_sun = on()?,
            "sun_spp" => self.sun_spp = count(16)?,
            "sun_radius_deg" => self.sun_radius_deg = number(0.05, 3.0)?,
            "sun_override" => self.sun_override = Override::parse(value).ok_or_else(bad)?,
            "enable_gi" => self.enable_gi = on()?,
            "gi_spp" => self.gi_spp = count(8)?,
            "gi_radius" => self.gi_radius = number(0.25, 12.0)?,
            "gi_strength" => self.gi_strength = number(0.0, 1.0)?,
            "gi_override" => self.gi_override = Override::parse(value).ok_or_else(bad)?,
            "contact_mask" => self.contact_mask = ray_mask(value).ok_or_else(bad)?,
            "gi_bounce_strength" => self.gi_bounce_strength = number(0.0, 4.0)?,
            "gi_bounce_albedo" => self.gi_bounce_albedo = number(0.0, 1.0)?,
            "gi_bounce_radius" => self.gi_bounce_radius = number(0.5, 32.0)?,
            "bounce_sun" => self.bounce_sun = on()?,
            "enable_guide_fill" => self.enable_guide_fill = on()?,
            "guide_roughness" => self.guide_roughness = number(0.0, 1.0)?,
            "split_x" => self.split_x = number(0.0, 1.0)?,
            "rtao_radius" => self.rtao_radius = number(0.25, 12.0)?,
            "rtao_strength" => self.rtao_strength = number(0.0, 1.0)?,
            "ao_receiver_begin" => self.ao_receiver_begin = number(0.0, 4096.0)?,
            "ao_receiver_end" => self.ao_receiver_end = number(1.0, 4096.0)?,
            _ => return Err(format!("unknown key {key}")),
        }
        Ok(())
    }

    pub(super) fn with_file(mut self, text: &str) -> Result<Self, String> {
        for line in text.trim_start_matches('\u{feff}').lines() {
            let line = line.split(['#', ';']).next().unwrap_or_default().trim();
            if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
                continue;
            }
            let (key, value) = line
                .split_once('=')
                .ok_or_else(|| format!("no value in {line}"))?;
            let value = value.trim().trim_matches(['"', '\'']).trim();
            self.set(&key.trim().to_ascii_lowercase(), value)?;
        }
        Ok(self)
    }

    pub(super) fn with_env(mut self, read: impl Fn(&str) -> Option<String>) -> Self {
        for (name, key) in KEYS {
            if let Some(value) = read(name)
                && let Err(why) = self.set(key, value.trim())
            {
                tracing::warn!(name, why, "PT Lite: environment value ignored");
            }
        }
        self
    }

    pub(super) fn divider(&self, seconds: f32, width: u32) -> f32 {
        let at = match self.mode {
            Mode::Final => 0.0,
            Mode::Split => self.split_x,
            Mode::Sweep => 0.5 + 0.45 * (seconds * 0.6).sin(),
        };
        at * width as f32
    }
}

#[derive(Clone, Copy, Debug)]
struct Profiles {
    lite: Params,
    full: Params,
}

impl Profiles {
    fn get(&self, mode: ProfileMode) -> Params {
        match mode {
            ProfileMode::Off => Params::of_profile(ProfileMode::Off),
            ProfileMode::Lite => self.lite,
            ProfileMode::Full => self.full,
        }
    }
}

pub(super) struct Watched {
    path: Option<PathBuf>,
    base: Profiles,
    now: Profiles,
    stamp: Option<SystemTime>,
    next_poll: u64,
}

impl Watched {
    pub(super) fn boot(
        path: Option<PathBuf>,
        env: impl Fn(&str) -> Option<String>,
        frame: u64,
    ) -> Self {
        let base = Profiles {
            lite: Params::of_profile(ProfileMode::Lite).with_env(&env),
            full: Params::of_profile(ProfileMode::Full).with_env(&env),
        };
        let mut watched = Self {
            path,
            base,
            now: base,
            stamp: None,
            next_poll: 0,
        };
        watched.poll(frame, ProfileMode::Lite);
        watched
    }

    pub(super) fn poll(&mut self, frame: u64, mode: ProfileMode) -> Params {
        let clock_changed = self.next_poll.saturating_sub(frame) > POLL_FRAMES;
        if frame >= self.next_poll || clock_changed {
            self.next_poll = frame + POLL_FRAMES;
            self.reload();
        }
        self.now.get(mode)
    }

    fn reload(&mut self) {
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let Some(stamp) = modified(path).filter(|stamp| Some(*stamp) != self.stamp) else {
            return;
        };
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        self.stamp = Some(stamp);
        let read = |base: Params| base.with_file(&text);
        match read(self.base.lite).and_then(|lite| Ok(Profiles { lite, full: read(self.base.full)? })) {
            Ok(now) => {
                self.now = now;
                tracing::info!(lite = ?now.lite, full = ?now.full, "PT Lite: settings loaded");
            }
            Err(why) => tracing::warn!(
                why,
                "PT Lite: settings file rejected, the last good settings stay"
            ),
        }
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

fn beside_runtime() -> Option<PathBuf> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let inside = beside_runtime as fn() -> Option<PathBuf>;
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            inside as usize as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = vec![0u16; 32768];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = PathBuf::from(String::from_utf16(path.get(..len).filter(|p| !p.is_empty())?).ok()?);
    Some(path.parent()?.join(FILE_NAME))
}

pub(super) fn current_for_mode(frame: u64, mode: u8) -> Params {
    static WATCHED: Mutex<Option<Watched>> = Mutex::new(None);
    WATCHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| {
            let path = std::env::var_os("LARP_PT_CONFIG")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from);
            Watched::boot(
                path.or_else(beside_runtime),
                explicit_env,
                frame,
            )
        })
        .poll(frame, ProfileMode::from_u8(mode))
}

pub(super) fn current(frame: u64, owner: Owner) -> Params {
    match owner {
        Owner::PathTracing(mode) => current_for_mode(frame, mode),
        Owner::Rtao => current_for_mode(frame, ProfileMode::Lite as u8).indirect_only(),
        Owner::GiOnly => Params {
            enable_sun: false,
            enable_guide_fill: false,
            ..Params::of_profile(ProfileMode::Full)
        },
    }
}
