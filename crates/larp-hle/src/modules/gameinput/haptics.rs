//! DualSense haptics (`LARP_DS_HAPTICS`, default on when a PlayStation
//! controller is detected; `0` disables): the PS5 build's haptic sounds,
//! played on the controller's actuators. Windows HID haptics output (GPL-3.0-or-later).
//!
//! Sounds meant for the pad's actuators carry effect route 7, which both
//! builds' mixers send to the `PadHaptics` mix group. A mix group is one of
//! the title's software submixes: per channel, a buffer of 256 floats each
//! mixer frame (pointers at group+0x670, channel count at group+0x7d0). The
//! PS5 build hands that stereo submix to its pad's haptics port; the Xbox
//! build makes the same group but gives it no output (no sends, nothing at
//! group+0x7b0), so it reaches no speaker.
//!
//! A hook in front of the mixer's per-group output step (`0x144e59960`, run
//! on the title's mixer thread once per frame for each live group) copies
//! that group's two channels into a ring; a thread of ours plays the ring on
//! channels 3 and 4 (the actuators) of the controller's 4-channel USB audio
//! endpoint, "Speakers (DualSense Wireless Controller)", through WASAPI in
//! shared mode. Channels 1 and 2 (the pad's speaker) stay silent. When the
//! group has nothing to play the title skips it, and the endpoint plays
//! silence.
//!
//! Gain: the title's audio settings give haptics +14 dB on PC with a PS5
//! controller (`Haptics_PC_With_PS5_Controller_Gain`, our case: Windows
//! audio to the controller) and +20 dB on the PS5 (`Haptics_PS5_Gain`); the
//! Xbox build applies neither. With the PS5 feel (`super::feel`) the title
//! mixes at the PS5's gain and ours defaults to 0 dB; without it, +8 dB.
//! `LARP_HAPTICS_GAIN_DB` overrides it. `LARP_HAPTICS_LOG=1` logs the
//! group's state once and the levels and frame counts every few seconds.
//!
//! A DualSense plays its actuators and speaker only in haptics mode: while a
//! stream is open, its output reports leave the rumble-emulation bits clear
//! (`super::playstation`) and the motors the title asks for play here as a
//! low hum. Over Bluetooth, which has no audio endpoint, the actuators get
//! 3 kHz samples in HID report 0x32. Both links are low-passed below the
//! pad's fold-back (`super::band`) with the PS5 feel on.
//!
//! `dualsense-ps5.dll` in a mods folder does all of this itself: with it,
//! nothing here is placed.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::Condvar;
use std::sync::Mutex;

/// The mixer's per-group output step (title offset) and its first 17 bytes
/// (`push rsi; push rdi; push rbx; sub rsp, 0xa0; mov rsi, [rcx+0x7b0]`, all
/// position independent).
const OUTPUT_STEP: usize = 0x4e5_9960;
const OUTPUT_PROLOGUE: [u8; 17] = [
    0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xb1, 0xb0, 0x07, 0x00,
    0x00,
];
/// The mix group manager (a pointer, title offset) and the `PadHaptics`
/// group's index (u16, a field of the audio engine object at 0x14aa31d00).
const MANAGER: usize = 0xa92_4088;
const PAD_HAPTICS_ID: usize = 0xaa3_6944;
/// In the manager: group count (u32) and the groups (pointer).
const GROUP_COUNT: usize = 0x14;
const GROUPS: usize = 0x18;
const GROUP_SIZE: usize = 0x820;
/// In a group: channel buffer pointers, channel count, output object,
/// output (send) count.
const GROUP_BUFFERS: usize = 0x670;
const GROUP_CHANNELS: usize = 0x7d0;
const GROUP_OUTPUT: usize = 0x7b0;
const GROUP_SENDS: usize = 0x7cc;
const GROUP_CAPACITY: usize = 0x10;
const REGISTERED: usize = 0x1240;
const REGISTERED_COUNT: usize = 0x12d0;
const REGISTERED_MAX: i32 = ((REGISTERED_COUNT - REGISTERED) / 8) as i32;

const PAD_HAPTICS_TAIL: usize = 0x5cb_302b;
const PAD_HAPTICS_TAIL_BYTES: [u8; 5] = [0xe9, 0x70, 0x8a, 0xc4, 0xff];
const REGISTER_GROUP: usize = 0x58f_baa0;
const REGISTER_GROUP_PROLOGUE: [u8; 7] = [0x48, 0x63, 0x81, 0xd0, 0x12, 0x00, 0x00];
const CREATE_GROUP: usize = 0x180_e380;
const CREATE_GROUP_PROLOGUE: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38,
];
pub const ROUTE_TABLE: usize = 0x674_f470;
const ROUTE_FIRST: usize = 2;
const ROUTE_SPEAKER: usize = 6;
const ROUTE_HAPTICS: usize = 7;
pub const ROUTE_NONE_TARGET: usize = 0x4de_7317;
const ROUTE_HAPTICS_TARGET: usize = 0x4de_7344;
const ROUTE_REWRITE: usize = 0x4de_69cf;
const ROUTE_REWRITE_BYTES: [u8; 10] = [0xbf, 0x02, 0x00, 0x00, 0x00, 0xe9, 0xdf, 0xfd, 0xff, 0xff];
const ROUTE_REWRITE_NEXT: usize = 0x4de_67b8;
const ROUTE6_BRANCH: usize = 0x4de_6bc0;
const ROUTE6_BRANCH_BYTES: [u8; 6] = [0x0f, 0x84, 0xf6, 0x03, 0x00, 0x00];
const ROUTE6_CASE: usize = 0x4de_6fbc;
pub const SEND: usize = 0x4de_7800;
const SEND_PROLOGUE: [u8; 9] = [0x48, 0x83, 0xec, 0x48, 0x83, 0xf9, 0xff, 0x74, 0x43];
const NO_GROUP: u32 = u32::MAX;
const PAD_CHANNELS: u32 = 2;

const RADIO_GROUP_STORE: usize = 0xb9_a3bd;
const RADIO_GROUP_STORE_BYTES: [u8; 9] = [0x66, 0x41, 0x89, 0x84, 0x24, 0x82, 0x03, 0x00, 0x00];
const RADIO_GROUP_STORE_NEXT: usize = RADIO_GROUP_STORE + RADIO_GROUP_STORE_BYTES.len();
const RADIO_ROUTE_STORE: [u8; 9] = [0x41, 0xc6, 0x84, 0x24, 0x94, 0x03, 0x00, 0x00, 0x06];
const RADIO_UPDATE: usize = 0xb9_9f80;
const RADIO_UPDATE_PROLOGUE: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x08,
    0x04, 0x00, 0x00,
];
const RADIO_SOUND_B: usize = 0x18;
const SOUND_OF_HANDLE: usize = 0x4da_31b0;
const SOUND_OF_HANDLE_PROLOGUE: [u8; 5] = [0x44, 0x0f, 0xb6, 0x41, 0x06];
const SOUND_STOP: usize = 0x95_19a0;
const SOUND_STOP_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const SOUND_STOP_HASH: u32 = 0x7585_d45d;
const RADIO_SEEN_MAX: usize = 64;

/// Samples per channel in a mixer frame.
const FRAME: usize = 256;
/// The mixer's and the controller's rate.
const RATE: u32 = 48_000;
/// Ring capacity in stereo frames (~85 ms); older audio is dropped beyond it.
const RING: usize = 4096;
/// Most frames kept waiting for the player (~43 ms).
const BACKLOG: usize = 2048;
const DEFAULT_GAIN_DB: f32 = 8.0;
/// Safe clamp range for `LARP_HAPTICS_GAIN_DB` (dB).
const GAIN_DB_RANGE: std::ops::RangeInclusive<f32> = -24.0..=24.0;

pub static IMAGE: AtomicUsize = AtomicUsize::new(0);
pub static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
pub static HOOKED: AtomicBool = AtomicBool::new(false);
static PLAYER_STARTED: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
static LOG: AtomicBool = AtomicBool::new(false);
static DESCRIBED: AtomicBool = AtomicBool::new(false);
/// Linear gain, as f32 bits.
pub static GAIN: AtomicU32 = AtomicU32::new(0);
pub static SPEAKER_GAIN: AtomicU32 = AtomicU32::new(0x3f80_0000);
pub static SPEAKER: AtomicBool = AtomicBool::new(true);
static PLAYING: AtomicBool = AtomicBool::new(false);
static PAD_GROUP: AtomicUsize = AtomicUsize::new(0);
pub static PAD_ROUTE: AtomicU32 = AtomicU32::new(NO_GROUP);
static PAD_MANAGER: AtomicUsize = AtomicUsize::new(0);
static PAD_DESCRIBED: AtomicBool = AtomicBool::new(false);
static ROUTED: AtomicU32 = AtomicU32::new(0);
pub static ROUTE_SLOT: AtomicUsize = AtomicUsize::new(0);
pub static RADIO: AtomicBool = AtomicBool::new(true);
pub static RADIO_SLOT: AtomicUsize = AtomicUsize::new(0);
static RADIO_GEN: AtomicU32 = AtomicU32::new(0);
static RADIO_WAS_ON: AtomicBool = AtomicBool::new(false);
static RADIO_SEEN: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
pub static RADIO_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
pub static RADIO_BASE: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HapticsSetting {
    Off,
    Auto,
    ForceOn,
}

pub fn parse_haptics_setting(raw: Option<&str>) -> HapticsSetting {
    let Some(val) = raw.map(str::trim) else {
        return HapticsSetting::Auto;
    };
    if val.is_empty() {
        return HapticsSetting::Auto;
    }
    if val == "0"
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("no")
    {
        return HapticsSetting::Off;
    }
    if val == "1"
        || val.eq_ignore_ascii_case("on")
        || val.eq_ignore_ascii_case("true")
        || val.eq_ignore_ascii_case("yes")
    {
        return HapticsSetting::ForceOn;
    }
    HapticsSetting::Auto
}

/// Stereo frames from the mixer to the player.
struct Ring {
    data: Box<[[f32; 2]]>,
    start: usize,
    len: usize,
    /// For the log: mixer frames seen, frames dropped, peak before gain.
    frames: u64,
    dropped: u64,
    peak: f32,
}

impl Ring {
    fn new(capacity: usize) -> Self {
        Self {
            data: vec![[0.0; 2]; capacity].into_boxed_slice(),
            start: 0,
            len: 0,
            frames: 0,
            dropped: 0,
            peak: 0.0,
        }
    }

    fn push(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.data.len();
        for (&l, &r) in left.iter().zip(right) {
            if self.len == cap {
                self.start = (self.start + 1) % cap;
                self.len -= 1;
                self.dropped += 1;
            }
            self.data[(self.start + self.len) % cap] = [l, r];
            self.len += 1;
            self.peak = self.peak.max(l.abs()).max(r.abs());
        }
        self.frames += 1;
    }

    /// Takes up to `out.len()` frames; returns how many.
    fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.data.len();
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = self.data[(self.start + i) % cap];
        }
        self.start = (self.start + n) % cap;
        self.len -= n;
        n
    }

    /// Drops the oldest frames beyond `max`, so latency stays bounded when
    /// the mixer runs a little faster than the controller.
    fn trim(&mut self, max: usize) {
        if self.len > max {
            let extra = self.len - max;
            self.start = (self.start + extra) % self.data.len();
            self.len = max;
            self.dropped += extra as u64;
        }
    }

    fn clear(&mut self) {
        self.start = 0;
        self.len = 0;
    }
}

static RING_STATE: Mutex<Option<Ring>> = Mutex::new(None);

fn lock() -> std::sync::MutexGuard<'static, Option<Ring>> {
    RING_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

static SPEAKER_RING: Mutex<Option<Ring>> = Mutex::new(None);

fn lock_speaker() -> std::sync::MutexGuard<'static, Option<Ring>> {
    SPEAKER_RING.lock().unwrap_or_else(|e| e.into_inner())
}

fn clear_rings() {
    if let Some(ring) = lock().as_mut() {
        ring.clear();
    }
    if let Some(ring) = lock_speaker().as_mut() {
        ring.clear();
    }
}

fn interleave(
    haptics: &[[f32; 2]],
    speaker: &[[f32; 2]],
    gain: f32,
    speaker_gain: f32,
    channels: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    if channels < 4 {
        return;
    }
    for (i, o) in out.chunks_exact_mut(channels).enumerate() {
        if let Some(frame) = speaker.get(i) {
            o[0] = (frame[0] * speaker_gain).clamp(-1.0, 1.0);
            o[1] = (frame[1] * speaker_gain).clamp(-1.0, 1.0);
        }
        if let Some(frame) = haptics.get(i) {
            o[2] = (frame[0] * gain).clamp(-1.0, 1.0);
            o[3] = (frame[1] * gain).clamp(-1.0, 1.0);
        }
    }
}

fn decibels_to_gain(raw: Option<&str>, default_db: f32) -> f32 {
    let db = raw
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|db| db.is_finite())
        .map(|db| db.clamp(*GAIN_DB_RANGE.start(), *GAIN_DB_RANGE.end()))
        .unwrap_or(default_db);
    10f32.powf(db / 20.0)
}

#[cfg(test)]
fn gain_from_text(raw: Option<&str>) -> f32 {
    decibels_to_gain(raw, DEFAULT_GAIN_DB)
}

fn speaker_gain_from_text(raw: Option<&str>) -> f32 {
    decibels_to_gain(raw, 0.0)
}

pub fn set_gain_db(raw: Option<&str>, ps5_gain: bool) {
    let gain = decibels_to_gain(raw, default_gain_db(ps5_gain));
    GAIN.store(gain.to_bits(), Ordering::Release);
}

pub fn set_speaker_gain_db(raw: Option<&str>) {
    let gain = speaker_gain_from_text(raw);
    SPEAKER_GAIN.store(gain.to_bits(), Ordering::Release);
}

pub fn set_speaker_enabled(on: bool) {
    SPEAKER.store(on, Ordering::Release);
    if !on {
        clear_pending();
    }
}

pub fn set_police_radio(on: bool) {
    RADIO.store(on, Ordering::Release);
    RADIO_GEN.fetch_add(1, Ordering::AcqRel);
}

#[cfg(windows)]
pub fn gain_from_env(ps5_gain: bool) -> f32 {
    decibels_to_gain(
        std::env::var("LARP_HAPTICS_GAIN_DB").ok().as_deref(),
        default_gain_db(ps5_gain),
    )
}

#[cfg(windows)]
pub fn speaker_gain_from_env() -> f32 {
    speaker_gain_from_text(std::env::var("LARP_DS_SPEAKER_GAIN_DB").ok().as_deref())
}

/// Drops queued `PadHaptics` audio when the title's Vibration & Haptics Strength
/// slider is moved to 0 (#17).
pub(super) fn clear_pending() {
    if let Some(ring) = lock().as_mut() {
        ring.clear();
    }
}

/// The `PadHaptics` group, once the title has made it.
///
/// # Safety
/// The title's image is mapped at `base`.
unsafe fn pad_haptics_group(base: usize) -> Option<usize> {
    // SAFETY: globals of the mapped image; the manager and its groups are the
    // title's, alive while its mixer runs.
    unsafe {
        let manager = std::ptr::read_volatile((base + MANAGER) as *const usize);
        if manager == 0 {
            return None;
        }
        let id = std::ptr::read_volatile((base + PAD_HAPTICS_ID) as *const u16);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        (id != 0xffff && u32::from(id) < count && groups != 0)
            .then(|| groups + usize::from(id) * GROUP_SIZE)
    }
}

/// In front of the mixer's per-group output step.
pub unsafe extern "system" fn output_step(group: usize) -> usize {
    if ACTIVE.load(Ordering::Relaxed) {
        let base = IMAGE.load(Ordering::Relaxed);
        unsafe {
            if pad_haptics_group(base) == Some(group) {
                let feedback = super::Feedback::current();
                if ENABLED.load(Ordering::Acquire) && feedback.enabled() {
                    take(group, feedback);
                }
            } else if SPEAKER.load(Ordering::Relaxed)
                && group != 0
                && PAD_GROUP.load(Ordering::Acquire) == group
            {
                take_speaker(group);
            }
        }
    }
    let original = TRAMPOLINE.load(Ordering::Relaxed);
    // SAFETY: our trampoline executes the displaced prologue and jumps back.
    unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> usize>(original)(group) }
}

/// Copies the group's frame into the ring.
///
/// # Safety
/// `group` is the title's `PadHaptics` group, during its output step.
unsafe fn take(group: usize, feedback: super::Feedback) {
    // SAFETY: fields of the title's group; its buffers hold FRAME floats each.
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32) as usize;
        let buffers = (group + GROUP_BUFFERS) as *const *const f32;
        if LOG.load(Ordering::Relaxed) && !DESCRIBED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                group = format_args!("{group:#x}"),
                channels,
                output = format_args!(
                    "{:#x}",
                    std::ptr::read_volatile((group + GROUP_OUTPUT) as *const usize)
                ),
                sends = std::ptr::read_volatile((group + GROUP_SENDS) as *const u32),
                "haptics: first PadHaptics frame"
            );
        }
        if channels == 0 {
            return;
        }
        let left = *buffers;
        let right = if channels >= 2 { *buffers.add(1) } else { left };
        if left.is_null() || right.is_null() {
            return;
        }
        let left = std::slice::from_raw_parts(left, FRAME);
        let right = std::slice::from_raw_parts(right, FRAME);
        let mut guard = lock();
        if feedback.allows()
            && let Some(ring) = guard.as_mut()
        {
            ring.push(left, right);
        }
    }
}

unsafe fn take_speaker(group: usize) {
    unsafe {
        if LOG.load(Ordering::Relaxed) && !PAD_DESCRIBED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                group = format_args!("{group:#x}"),
                channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32),
                "haptics: first Pad (speaker) frame"
            );
        }
        if let Some(ring) = lock_speaker().as_mut() {
            take_mono(group, ring);
        }
    }
}

unsafe fn take_mono(group: usize, ring: &mut Ring) {
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32);
        if channels == 0 {
            return;
        }
        let first = std::ptr::read_volatile((group + GROUP_BUFFERS) as *const *const f32);
        if first.is_null() {
            return;
        }
        let mono = std::slice::from_raw_parts(first, FRAME);
        ring.push(mono, mono);
    }
}

type CreateGroup = unsafe extern "system" fn(usize, *const u8, u32, u8, u8, i32) -> usize;
type RegisterGroup = unsafe extern "system" fn(usize, usize) -> usize;

pub unsafe extern "system" fn after_pad_haptics(manager: usize, group: usize) -> usize {
    let base = IMAGE.load(Ordering::Relaxed);
    unsafe {
        let register = std::mem::transmute::<usize, RegisterGroup>(base + REGISTER_GROUP);
        let result = register(manager, group);
        make_pad_group(
            manager,
            std::mem::transmute::<usize, CreateGroup>(base + CREATE_GROUP),
            register,
        );
        result
    }
}

unsafe fn make_pad_group(manager: usize, create: CreateGroup, register: RegisterGroup) {
    if manager == 0 || PAD_MANAGER.swap(manager, Ordering::AcqRel) == manager {
        return;
    }
    unsafe {
        let capacity = std::ptr::read_volatile((manager + GROUP_CAPACITY) as *const u32);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let registered = std::ptr::read_volatile((manager + REGISTERED_COUNT) as *const i32);
        if count >= capacity || !(0..REGISTERED_MAX).contains(&registered) {
            tracing::warn!(
                count,
                capacity,
                registered,
                "haptics: no room for the Pad group; the pad speaker's sounds stay on the TV"
            );
            return;
        }
        let group = create(manager, c"Pad".as_ptr().cast(), PAD_CHANNELS, 1, 0, -1);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        if group == 0
            || groups == 0
            || group < groups
            || !(group - groups).is_multiple_of(GROUP_SIZE)
        {
            tracing::warn!("haptics: the title did not make the Pad group");
            return;
        }
        register(manager, group);
        let Ok(id) = u32::try_from((group - groups) / GROUP_SIZE) else {
            return;
        };
        PAD_ROUTE.store(id, Ordering::Release);
        PAD_GROUP.store(group, Ordering::Release);
        refresh_route_six();
        tracing::info!(
            id,
            channels = PAD_CHANNELS,
            group = format_args!("{group:#x}"),
            "haptics: made the Pad group (route 6, the pad speaker's sounds)"
        );
    }
}

fn should_hook_pad_speaker(speaker_enabled: bool) -> bool {
    speaker_enabled
}

pub fn speaker_live() -> bool {
    ACTIVE.load(Ordering::Relaxed)
        && PLAYING.load(Ordering::Relaxed)
        && SPEAKER.load(Ordering::Relaxed)
        && PAD_GROUP.load(Ordering::Acquire) != 0
        && PAD_ROUTE.load(Ordering::Acquire) != NO_GROUP
}

pub fn route_six() -> u32 {
    if speaker_live() { 6 } else { 2 }
}

pub fn radio_on() -> bool {
    RADIO.load(Ordering::Relaxed) && speaker_live()
}

fn refresh_route_six() {
    let slot = ROUTE_SLOT.load(Ordering::Acquire);
    if slot != 0 {
        unsafe { (*(slot as *const AtomicU32)).store(route_six(), Ordering::Relaxed) };
    }
    let slot = RADIO_SLOT.load(Ordering::Acquire);
    if slot != 0 {
        unsafe { (*(slot as *const AtomicU32)).store(u32::from(radio_on()), Ordering::Relaxed) };
    }
    let on = radio_on();
    if RADIO_WAS_ON.swap(on, Ordering::Relaxed) != on {
        RADIO_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

fn set_playing(playing: bool) {
    PLAYING.store(playing, Ordering::Release);
    refresh_route_six();
}

pub extern "system" fn speaker_route(_engine: usize, _route: u32, _flag: u32) -> i32 {
    if speaker_live() {
        ROUTED.fetch_add(1, Ordering::Relaxed);
        PAD_ROUTE.load(Ordering::Acquire) as i32
    } else {
        0
    }
}

fn radio_needs_restart(seen: &mut Vec<(usize, u32)>, emitter: usize, generation: u32) -> bool {
    if generation == 0 {
        return false;
    }
    if let Some(entry) = seen.iter_mut().find(|(e, _)| *e == emitter) {
        if entry.1 == generation {
            return false;
        }
        entry.1 = generation;
        return true;
    }
    if seen.len() >= RADIO_SEEN_MAX {
        seen.remove(0);
    }
    seen.push((emitter, generation));
    true
}

pub extern "system" fn radio_update(emitter: usize, a: usize, b: usize, c: usize) -> usize {
    let generation = RADIO_GEN.load(Ordering::Relaxed);
    let restart = emitter != 0
        && radio_needs_restart(
            &mut RADIO_SEEN.lock().unwrap_or_else(|e| e.into_inner()),
            emitter,
            generation,
        );
    let base = RADIO_BASE.load(Ordering::Acquire);
    if restart && base != 0 {
        unsafe {
            let sound_of: extern "system" fn(usize) -> usize =
                std::mem::transmute(base + SOUND_OF_HANDLE);
            let stop: extern "system" fn(usize, u8, u32) = std::mem::transmute(base + SOUND_STOP);
            let sound = sound_of(emitter + RADIO_SOUND_B);
            if sound != 0 {
                stop(sound, 1, SOUND_STOP_HASH);
                tracing::info!(
                    emitter = format_args!("{emitter:#x}"),
                    "haptics: police radio restarted on its new route"
                );
            }
        }
    }
    let original: extern "system" fn(usize, usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(RADIO_ORIGINAL.load(Ordering::Acquire)) };
    original(emitter, a, b, c)
}

fn radio_stub(at: usize, flag: usize, back: usize) -> Option<[u8; 44]> {
    let disp = i32::try_from(flag as i64 - (at + 19) as i64).ok()?;
    let mut c = [0u8; 44];
    c[0..9].copy_from_slice(&RADIO_GROUP_STORE_BYTES);
    c[9..11].copy_from_slice(&[0xf7, 0x05]);
    c[11..15].copy_from_slice(&disp.to_le_bytes());
    c[15..19].copy_from_slice(&1u32.to_le_bytes());
    c[19..21].copy_from_slice(&[0x74, 30 - 21]);
    c[21..30].copy_from_slice(&RADIO_ROUTE_STORE);
    c[30..32].copy_from_slice(&[0xff, 0x25]);
    c[36..44].copy_from_slice(&(back as u64).to_le_bytes());
    Some(c)
}

const SELECTOR_SIX_LEN: usize = 94;

fn selector_six(route: usize, send: usize, case: usize) -> [u8; SELECTOR_SIX_LEN] {
    let mut c = [0u8; SELECTOR_SIX_LEN];
    c[0..7].copy_from_slice(&[0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51]);
    c[7..11].copy_from_slice(&[0x48, 0x83, 0xec, 0x48]);
    c[11..17].copy_from_slice(&[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x20]);
    c[17..23].copy_from_slice(&[0xc5, 0xf8, 0x11, 0x4c, 0x24, 0x30]);
    c[23..25].copy_from_slice(&[0x48, 0xb8]);
    c[25..33].copy_from_slice(&(route as u64).to_le_bytes());
    c[33..35].copy_from_slice(&[0x8b, 0x08]);
    c[35..39].copy_from_slice(&[0xc5, 0xca, 0x58, 0xce]);
    c[39..42].copy_from_slice(&[0x49, 0x89, 0xf8]);
    c[42..45].copy_from_slice(&[0x45, 0x31, 0xc9]);
    c[45..47].copy_from_slice(&[0x48, 0xb8]);
    c[47..55].copy_from_slice(&(send as u64).to_le_bytes());
    c[55..57].copy_from_slice(&[0xff, 0xd0]);
    c[57..63].copy_from_slice(&[0xc5, 0xf8, 0x10, 0x44, 0x24, 0x20]);
    c[63..69].copy_from_slice(&[0xc5, 0xf8, 0x10, 0x4c, 0x24, 0x30]);
    c[69..73].copy_from_slice(&[0x48, 0x83, 0xc4, 0x48]);
    c[73..80].copy_from_slice(&[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]);
    c[80..86].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c[86..94].copy_from_slice(&(case as u64).to_le_bytes());
    c
}

fn branch_to(at: usize, target: usize) -> Option<[u8; 6]> {
    let rel = i32::try_from(target as i64 - (at + ROUTE6_BRANCH_BYTES.len()) as i64).ok()?;
    let mut je = [0x0f, 0x84, 0, 0, 0, 0];
    je[2..].copy_from_slice(&rel.to_le_bytes());
    Some(je)
}

/// Starts the WASAPI player thread and enables ring capture once (at startup
/// when a PlayStation pad is present or `LARP_DS_HAPTICS=1`, or later when a
/// PlayStation pad connects after launch).
#[cfg(windows)]
fn start_player() {
    if STOPPING.load(Ordering::Acquire) || PLAYER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    *lock() = Some(Ring::new(RING));
    *lock_speaker() = Some(Ring::new(RING));
    ACTIVE.store(true, Ordering::Release);
    if let Err(e) = std::thread::Builder::new()
        .name("larp-haptics".into())
        .spawn(player::run)
    {
        ACTIVE.store(false, Ordering::Release);
        PLAYER_STARTED.store(false, Ordering::Release);
        tracing::warn!(error = %e, "haptics: the player thread did not start");
        return;
    }
    tracing::info!(
        gain_db = format_args!(
            "{:.1}",
            20.0 * f32::from_bits(GAIN.load(Ordering::Relaxed)).log10()
        ),
        speaker = SPEAKER.load(Ordering::Relaxed),
        police_radio = RADIO.load(Ordering::Relaxed),
        log = LOG.load(Ordering::Relaxed),
        "haptics: PadHaptics goes to the DualSense's actuators, the Pad group (route 6) to its speaker (LARP_DS_HAPTICS, LARP_DS_SPEAKER, LARP_DS_POLICE_RADIO, LARP_HAPTICS_GAIN_DB, LARP_DS_SPEAKER_GAIN_DB, LARP_HAPTICS_LOG)"
    );
}

#[cfg(windows)]
static WAKE_SEQ: Mutex<u64> = Mutex::new(0);
#[cfg(windows)]
static WAKE: Condvar = Condvar::new();

#[cfg(windows)]
fn wake_seq() -> u64 {
    *WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(windows)]
fn wake_player() {
    let mut seq = WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *seq = seq.wrapping_add(1);
    WAKE.notify_all();
}

#[cfg(windows)]
fn wait_for_retry(since_seq: u64, timeout: std::time::Duration) {
    let guard = WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = WAKE.wait_timeout_while(guard, timeout, |seq| {
        *seq == since_seq && !STOPPING.load(Ordering::Acquire)
    });
}

static ENABLED: AtomicBool = AtomicBool::new(true);
static BLUETOOTH_STREAMING: AtomicBool = AtomicBool::new(false);
static MOTORS: AtomicU32 = AtomicU32::new(0);
static BAND: AtomicBool = AtomicBool::new(false);
static DEFERRED: AtomicBool = AtomicBool::new(false);

/// File names the standalone DualSense PS5 mod goes by in a mods folder; it
/// plays the haptics, the pad speaker and the PS5 feel itself.
pub const DUALSENSE_MOD: [&str; 2] = ["dualsense-ps5.dll", "dualsense_ps5.dll"];

/// Whether haptics stream to a DualSense on this link now: its output
/// reports must then leave the rumble-emulation bits clear.
pub(super) fn streaming(bluetooth: bool) -> bool {
    if bluetooth {
        BLUETOOTH_STREAMING.load(Ordering::Acquire)
    } else {
        PLAYING.load(Ordering::Acquire)
    }
}

/// The motor speeds (heavy, light) the title asks of a streaming DualSense,
/// played as a hum.
pub(super) fn set_motors((heavy, light): (u16, u16)) {
    MOTORS.store(u32::from(heavy >> 8) << 8 | u32::from(light >> 8), Ordering::Relaxed);
}

fn motors() -> (f32, f32) {
    let m = MOTORS.load(Ordering::Relaxed);
    (f32::from((m >> 8) as u8) / 255.0, f32::from(m as u8) / 255.0)
}

/// Leaves haptics, the pad speaker and the PS5 feel to [`DUALSENSE_MOD`].
pub(super) fn defer_to_mod() {
    DEFERRED.store(true, Ordering::Release);
}

#[cfg(windows)]
fn dualsense_mod_loaded() -> bool {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    DUALSENSE_MOD.iter().any(|name| {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null()
    })
}

#[cfg(windows)]
fn yields_to_mod() -> bool {
    DEFERRED.load(Ordering::Acquire) || dualsense_mod_loaded()
}

#[derive(Default)]
struct Hum {
    t: u32,
}

impl Hum {
    const HEAVY_HZ: f32 = 60.0;
    const LIGHT_HZ: f32 = 160.0;
    const LEVEL: f32 = 0.5;

    fn add(&mut self, frames: &mut [[f32; 2]], (heavy, light): (f32, f32), scale: f32) -> bool {
        if heavy == 0.0 && light == 0.0 {
            self.t = 0;
            return false;
        }
        let step = std::f32::consts::TAU / RATE as f32;
        for frame in frames {
            let t = self.t as f32 * step;
            frame[0] += heavy * Self::LEVEL * scale * (Self::HEAVY_HZ * t).sin();
            frame[1] += light * Self::LEVEL * scale * (Self::LIGHT_HZ * t).sin();
            self.t = (self.t + 1) % (RATE / 20);
        }
        true
    }
}

const BT_STEP: usize = 16;
const BT_BLOCK: usize = BT_STEP * super::playstation::HAPTICS_SAMPLES / 2;

fn bluetooth_samples(
    band: &mut super::band::Band,
    frames: &[[f32; 2]; BT_BLOCK],
    gain: f32,
) -> [i8; super::playstation::HAPTICS_SAMPLES] {
    let mut out = [0i8; super::playstation::HAPTICS_SAMPLES];
    for (chunk, pair) in frames.chunks_exact(BT_STEP).zip(out.chunks_exact_mut(2)) {
        let mut last = [0.0; 2];
        for frame in chunk {
            last = band.push([frame[0] * gain, frame[1] * gain]);
        }
        for (sample, value) in pair.iter_mut().zip(last) {
            *sample = (value * 127.0).round() as i8;
        }
    }
    out
}

fn default_gain_db(ps5_gain: bool) -> f32 {
    if ps5_gain { 0.0 } else { DEFAULT_GAIN_DB }
}

#[cfg(windows)]
pub(crate) fn set_haptics(on: bool) {
    ENABLED.store(on, Ordering::Release);
    if on && HOOKED.load(Ordering::Acquire) && super::playstation::present() {
        start_player();
    } else if !on {
        clear_pending();
    }
    wake_player();
}

/// Called by [`super::playstation`] when a PlayStation pad connects after
/// launch so USB PadHaptics starts automatically even if the pad was asleep or
/// unplugged at startup, and wakes an already-running player thread immediately
/// on USB replug instead of waiting out the 3-second retry sleep.
#[cfg(windows)]
pub(super) fn on_playstation_connected() {
    if ENABLED.load(Ordering::Acquire) && HOOKED.load(Ordering::Acquire) && !STOPPING.load(Ordering::Acquire) {
        start_player();
        wake_player();
    }
}

/// Stops ring capture and signals the WASAPI player thread to stop on exit.
/// Safe and idempotent when called repeatedly or when haptics was never started.
#[cfg(windows)]
pub(super) fn stop() {
    STOPPING.store(true, Ordering::Release);
    ACTIVE.store(false, Ordering::Release);
    set_playing(false);
    clear_rings();
    wake_player();
}

#[cfg(all(windows, test))]
pub(super) fn player_started_for_test() -> bool {
    PLAYER_STARTED.load(Ordering::Acquire)
}

#[cfg(all(windows, test))]
pub(super) fn reset_for_test() {
    STOPPING.store(false, Ordering::Release);
    ACTIVE.store(false, Ordering::Release);
}

#[cfg(windows)]
fn ps5_feel_enabled(
    mode: super::playstation::Mode,
    setting: Option<&str>,
    sony_present: impl FnOnce() -> bool,
) -> bool {
    mode != super::playstation::Mode::Off && super::feel::wanted(setting, sony_present)
}

/// Puts the hook in front of the mixer's output step and starts the player
/// when enabled (on by default when a PlayStation controller is detected or
/// connects later; `LARP_DS_HAPTICS=0` disables it).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
#[cfg(windows)]
pub(super) unsafe fn apply_asked(base: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    let setting = parse_haptics_setting(std::env::var("LARP_DS_HAPTICS").ok().as_deref());
    ENABLED.store(setting != HapticsSetting::Off, Ordering::Release);
    if yields_to_mod() {
        tracing::info!(
            "haptics: dualsense-ps5.dll is in the mods; its haptics, pad speaker and PS5 feel are used instead of ours"
        );
        return;
    }
    let mut sony_at_boot = None;
    let mut sony_present = || *sony_at_boot.get_or_insert_with(super::playstation::present);
    let pad_mode = super::playstation::mode();
    let ps5_feel = ps5_feel_enabled(pad_mode, std::env::var("LARP_DS_PS5_FEEL").ok().as_deref(), &mut sony_present);
    let feel = if ps5_feel {
        // SAFETY: the title is mapped and has yet to start.
        unsafe { super::feel::install(base, size) }
    } else {
        super::feel::Placed::default()
    };
    tracing::info!(
        ps5_gain = feel.gain,
        engine_haptics = feel.engine,
        shake_levels = feel.shake,
        "haptics: DualSense PS5 feel"
    );
    if setting != HapticsSetting::ForceOn && pad_mode == super::playstation::Mode::Off {
        return;
    }
    LOG.store(super::playstation::env_flag("LARP_HAPTICS_LOG"), Ordering::Relaxed);
    if OUTPUT_STEP + OUTPUT_PROLOGUE.len() > size {
        return;
    }
    let at = base + OUTPUT_STEP;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, OUTPUT_PROLOGUE.len()) };
    if found != OUTPUT_PROLOGUE {
        tracing::warn!(
            "haptics: not hooked, the mixer's output step is not the expected code (another build?)"
        );
        return;
    }
    let jump = |to: usize| -> [u8; 14] {
        let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        j[6..].copy_from_slice(&(to as u64).to_le_bytes());
        j
    };
    // SAFETY: a fresh page of our own for the trampoline.
    let trampoline = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            64,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    }
    .cast::<u8>();
    if trampoline.is_null() {
        return;
    }
    // SAFETY: our page: the displaced prologue, then a jump back after it.
    unsafe {
        std::ptr::copy_nonoverlapping(OUTPUT_PROLOGUE.as_ptr(), trampoline, OUTPUT_PROLOGUE.len());
        let back = jump(at + OUTPUT_PROLOGUE.len());
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            trampoline.add(OUTPUT_PROLOGUE.len()),
            back.len(),
        );
    }
    BAND.store(ps5_feel, Ordering::Relaxed);
    GAIN.store(
        gain_from_env(feel.gain).to_bits(),
        Ordering::Relaxed,
    );
    let speaker = parse_haptics_setting(std::env::var("LARP_DS_SPEAKER").ok().as_deref());
    SPEAKER.store(speaker != HapticsSetting::Off, Ordering::Relaxed);
    SPEAKER_GAIN.store(speaker_gain_from_env().to_bits(), Ordering::Relaxed);
    let radio = parse_haptics_setting(std::env::var("LARP_DS_POLICE_RADIO").ok().as_deref());
    RADIO.store(radio != HapticsSetting::Off, Ordering::Relaxed);
    TRAMPOLINE.store(trampoline as usize, Ordering::Relaxed);
    IMAGE.store(base, Ordering::Relaxed);
    let mut patch = [0x90u8; OUTPUT_PROLOGUE.len()];
    patch[..14].copy_from_slice(&jump(
        output_step as unsafe extern "system" fn(usize) -> usize as usize,
    ));
    let mut old = 0;
    // SAFETY: the title's function head (checked above), made writable for the write and put back.
    unsafe {
        if VirtualProtect(
            at as *const _,
            patch.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            tracing::warn!("haptics: not hooked, the mixer's code would not become writable");
            return;
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
        VirtualProtect(at as *const _, patch.len(), old, &mut old);
    }
    if should_hook_pad_speaker(speaker != HapticsSetting::Off) {
        if !unsafe { hook_pad_speaker(base, size) } {
            tracing::warn!(
                "haptics: the pad speaker is not hooked (another build?); its sounds stay on the TV"
            );
        }
    } else {
        tracing::info!(
            "haptics: pad speaker disabled (LARP_DS_SPEAKER=0); controller-speaker and police-radio audio stay on main output"
        );
    }
    HOOKED.store(true, Ordering::Release);
    if setting == HapticsSetting::ForceOn || (setting != HapticsSetting::Off && sony_present()) {
        start_player();
    } else {
        tracing::info!(
            "haptics: mixer hook ready in standby (will start automatically when a PlayStation pad connects; LARP_DS_HAPTICS=0 disables)"
        );
    }
}

#[cfg(windows)]
pub(super) unsafe fn alloc_near(base: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    const GRANULE: usize = 0x1_0000;
    const REACH: usize = 0x6000_0000;
    let mut at = (base & !(GRANULE - 1)).saturating_sub(GRANULE);
    let lowest = base.saturating_sub(REACH).max(GRANULE);
    while at >= lowest {
        let page = unsafe {
            VirtualAlloc(
                at as *const _,
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if !page.is_null() {
            return page.cast();
        }
        at -= GRANULE;
    }
    std::ptr::null_mut()
}

#[cfg(windows)]
pub(super) unsafe fn write_image(at: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    let mut old = 0;
    unsafe {
        if VirtualProtect(
            at as *const _,
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, bytes.len(), old, &mut old);
    }
    true
}

#[cfg(windows)]
pub(super) fn absolute_jump(to: usize) -> [u8; 14] {
    let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    j[6..].copy_from_slice(&(to as u64).to_le_bytes());
    j
}

#[cfg(windows)]
unsafe fn hook_pad_speaker(base: usize, size: usize) -> bool {
    let entry = |route: usize| ROUTE_TABLE + (route - ROUTE_FIRST) * 4;
    let in_image = |at: usize, len: usize| at + len <= size;
    if !in_image(PAD_HAPTICS_TAIL, PAD_HAPTICS_TAIL_BYTES.len())
        || !in_image(ROUTE_REWRITE, ROUTE_REWRITE_BYTES.len())
        || !in_image(ROUTE6_BRANCH, ROUTE6_BRANCH_BYTES.len())
        || !in_image(SEND, SEND_PROLOGUE.len())
        || !in_image(RADIO_GROUP_STORE, RADIO_GROUP_STORE_BYTES.len())
        || !in_image(RADIO_UPDATE, RADIO_UPDATE_PROLOGUE.len())
        || !in_image(SOUND_OF_HANDLE, SOUND_OF_HANDLE_PROLOGUE.len())
        || !in_image(SOUND_STOP, SOUND_STOP_PROLOGUE.len())
        || !in_image(REGISTER_GROUP, REGISTER_GROUP_PROLOGUE.len())
        || !in_image(CREATE_GROUP, CREATE_GROUP_PROLOGUE.len())
        || !in_image(entry(ROUTE_HAPTICS), 4)
    {
        return false;
    }
    let bytes =
        |at: usize, len: usize| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    let table =
        |route: usize| unsafe { std::ptr::read_unaligned((base + entry(route)) as *const i32) };
    let points_at = |route: usize, target: usize| {
        (ROUTE_TABLE as i64 + i64::from(table(route))) == target as i64
    };
    if bytes(PAD_HAPTICS_TAIL, PAD_HAPTICS_TAIL_BYTES.len()) != PAD_HAPTICS_TAIL_BYTES
        || bytes(ROUTE_REWRITE, ROUTE_REWRITE_BYTES.len()) != ROUTE_REWRITE_BYTES
        || bytes(ROUTE6_BRANCH, ROUTE6_BRANCH_BYTES.len()) != ROUTE6_BRANCH_BYTES
        || bytes(SEND, SEND_PROLOGUE.len()) != SEND_PROLOGUE
        || bytes(RADIO_GROUP_STORE, RADIO_GROUP_STORE_BYTES.len()) != RADIO_GROUP_STORE_BYTES
        || bytes(RADIO_UPDATE, RADIO_UPDATE_PROLOGUE.len()) != RADIO_UPDATE_PROLOGUE
        || bytes(SOUND_OF_HANDLE, SOUND_OF_HANDLE_PROLOGUE.len()) != SOUND_OF_HANDLE_PROLOGUE
        || bytes(SOUND_STOP, SOUND_STOP_PROLOGUE.len()) != SOUND_STOP_PROLOGUE
        || bytes(REGISTER_GROUP, REGISTER_GROUP_PROLOGUE.len()) != REGISTER_GROUP_PROLOGUE
        || bytes(CREATE_GROUP, CREATE_GROUP_PROLOGUE.len()) != CREATE_GROUP_PROLOGUE
        || !points_at(ROUTE_SPEAKER, ROUTE_NONE_TARGET)
        || !points_at(ROUTE_HAPTICS, ROUTE_HAPTICS_TARGET)
    {
        return false;
    }
    let page = unsafe { alloc_near(base) };
    if page.is_null() {
        return false;
    }
    let page = page as usize;
    let tail_stub = page;
    let route_stub = page + 16;
    let rewrite_stub = page + 32;
    let slot = page + 64;
    let radio_flag = page + 72;
    let radio_at = page + 96;
    let update_trampoline = page + 160;
    let update_stub = page + 208;
    let selector_stub = page + 240;
    let rel = |from: usize, to: usize| i32::try_from(to as i64 - from as i64).ok();
    let (Some(tail_rel), Some(route_rel), Some(rewrite_rel), Some(slot_rel)) = (
        rel(base + PAD_HAPTICS_TAIL + PAD_HAPTICS_TAIL_BYTES.len(), tail_stub),
        rel(base + ROUTE_TABLE, route_stub),
        rel(base + ROUTE_REWRITE + 5, rewrite_stub),
        rel(rewrite_stub + 6, slot),
    ) else {
        return false;
    };
    let Some(update_rel) = rel(base + RADIO_UPDATE + 5, update_stub) else {
        return false;
    };
    let (Some(radio), Some(radio_rel)) = (
        radio_stub(radio_at, radio_flag, base + RADIO_GROUP_STORE_NEXT),
        rel(base + RADIO_GROUP_STORE + 5, radio_at),
    ) else {
        return false;
    };
    let Some(selector_branch) = branch_to(base + ROUTE6_BRANCH, selector_stub) else {
        return false;
    };
    let selector = selector_six(
        std::ptr::from_ref(&PAD_ROUTE) as usize,
        base + SEND,
        base + ROUTE6_CASE,
    );
    unsafe {
        let after =
            absolute_jump(after_pad_haptics as unsafe extern "system" fn(usize, usize) -> usize as usize);
        std::ptr::copy_nonoverlapping(after.as_ptr(), tail_stub as *mut u8, after.len());
        let route =
            absolute_jump(speaker_route as extern "system" fn(usize, u32, u32) -> i32 as usize);
        std::ptr::copy_nonoverlapping(route.as_ptr(), route_stub as *mut u8, route.len());
        let mut load = [0x8b, 0x3d, 0, 0, 0, 0];
        load[2..].copy_from_slice(&slot_rel.to_le_bytes());
        std::ptr::copy_nonoverlapping(load.as_ptr(), rewrite_stub as *mut u8, load.len());
        let on = absolute_jump(base + ROUTE_REWRITE_NEXT);
        std::ptr::copy_nonoverlapping(on.as_ptr(), (rewrite_stub + 6) as *mut u8, on.len());
        (*(slot as *const AtomicU32)).store(2, Ordering::Relaxed);
        std::ptr::copy_nonoverlapping(radio.as_ptr(), radio_at as *mut u8, radio.len());
        (*(radio_flag as *const AtomicU32)).store(0, Ordering::Relaxed);
        let prologue = RADIO_UPDATE_PROLOGUE;
        std::ptr::copy_nonoverlapping(
            prologue.as_ptr(),
            update_trampoline as *mut u8,
            prologue.len(),
        );
        let back = absolute_jump(base + RADIO_UPDATE + prologue.len());
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (update_trampoline + prologue.len()) as *mut u8,
            back.len(),
        );
        let ours = absolute_jump(
            radio_update as extern "system" fn(usize, usize, usize, usize) -> usize as usize,
        );
        std::ptr::copy_nonoverlapping(ours.as_ptr(), update_stub as *mut u8, ours.len());
        std::ptr::copy_nonoverlapping(selector.as_ptr(), selector_stub as *mut u8, selector.len());
    }
    ROUTE_SLOT.store(slot, Ordering::Release);
    RADIO_SLOT.store(radio_flag, Ordering::Release);
    RADIO_ORIGINAL.store(update_trampoline, Ordering::Release);
    RADIO_BASE.store(base, Ordering::Release);
    let mut update_jump = [0xe9, 0, 0, 0, 0];
    update_jump[1..].copy_from_slice(&update_rel.to_le_bytes());
    let mut radio_jump = [0xe9, 0, 0, 0, 0, 0x0f, 0x1f, 0x40, 0x00];
    radio_jump[1..5].copy_from_slice(&radio_rel.to_le_bytes());
    let mut tail = [0xe9, 0, 0, 0, 0];
    tail[1..].copy_from_slice(&tail_rel.to_le_bytes());
    let mut rewrite = [0xe9, 0, 0, 0, 0];
    rewrite[1..].copy_from_slice(&rewrite_rel.to_le_bytes());
    unsafe {
        write_image(base + PAD_HAPTICS_TAIL, &tail)
            && write_image(base + entry(ROUTE_SPEAKER), &route_rel.to_le_bytes())
            && write_image(base + ROUTE6_BRANCH, &selector_branch)
            && write_image(base + ROUTE_REWRITE, &rewrite)
            && write_image(base + RADIO_GROUP_STORE, &radio_jump)
            && write_image(base + RADIO_UPDATE, &update_jump)
    }
}

/// Plays the ring on the controller's audio endpoint.
#[cfg(windows)]
mod player {
    use super::{
        BACKLOG, BAND, BLUETOOTH_STREAMING, BT_BLOCK, GAIN, Hum, LOG, RATE, ROUTED, SPEAKER,
        SPEAKER_GAIN, STOPPING, bluetooth_samples, clear_rings, interleave, lock, lock_speaker,
        motors, set_playing,
    };
    use super::super::band::Band;
    use super::super::playstation::{BluetoothHaptics, haptics_report};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{
        AUDCLNT_SHAREMODE_SHARED, DEVICE_STATE_ACTIVE, IAudioClient, IAudioRenderClient, IMMDevice,
        IMMDeviceEnumerator, MMDeviceEnumerator, eRender,
    };
    use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        STGM_READ,
    };
    use windows::Win32::System::Variant::VT_LPWSTR;
    use windows::core::GUID;

    /// `PKEY_Device_FriendlyName`.
    const FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };
    /// Buffer asked of WASAPI and how full we keep it (100 ns units / frames).
    const BUFFER_HNS: i64 = 400_000;
    const TARGET_FRAMES: u32 = RATE / 1000 * 25;
    /// `WAVE_FORMAT_IEEE_FLOAT` and `WAVE_FORMAT_EXTENSIBLE`.
    const FLOAT_TAG: u16 = 3;
    const EXTENSIBLE_TAG: u16 = 0xfffe;
    /// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
    const FLOAT_SUBTYPE: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

    pub fn run() {
        // SAFETY: COM on this thread of ours.
        if let Err(e) = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok() {
            tracing::warn!(error = %e, "haptics: no COM; not played");
            return;
        }
        let mut announced = false;
        while !STOPPING.load(Ordering::Acquire) {
            let before_probe = super::wake_seq();
            // SAFETY: COM calls with parameters built here.
            match unsafe { find() } {
                Ok(Some((device, name))) => {
                    announced = false;
                    // SAFETY: as above.
                    let played = unsafe { play(&device, &name) };
                    set_playing(false);
                    if let Err(e) = played
                        && !STOPPING.load(Ordering::Acquire)
                    {
                        tracing::warn!(error = %e, "haptics: playback stopped; looking for the controller again");
                    }
                }
                Ok(None) => {
                    if let Some(link) = BluetoothHaptics::open() {
                        announced = false;
                        play_bluetooth(&link);
                    } else if !announced {
                        tracing::warn!(
                            "haptics: no 4-channel DualSense audio endpoint and no Bluetooth DualSense; looking again every few seconds"
                        );
                        announced = true;
                    }
                }
                Err(e) => tracing::warn!(error = %e, "haptics: could not list audio endpoints"),
            }
            clear_rings();
            if STOPPING.load(Ordering::Acquire) {
                break;
            }
            super::wait_for_retry(before_probe, Duration::from_secs(3));
        }
    }

    /// Whether an endpoint name is the controller's.
    pub(super) fn is_dualsense(name: &str) -> bool {
        name.contains("DualSense") || name.contains("Wireless Controller")
    }

    /// Picks the first matching DualSense candidate whose probed channel count
    /// is 4, skipping non-DualSense endpoints and any candidate whose probe
    /// fails (e.g. a stale or asleep Bluetooth "Wireless Controller" endpoint).
    pub(super) fn select_endpoint<D, E, I, F>(candidates: I, mut probe_channels: F) -> Option<(D, String)>
    where
        I: IntoIterator<Item = (D, String)>,
        F: FnMut(&D, &str) -> Result<u16, E>,
        E: std::fmt::Display,
    {
        for (device, name) in candidates {
            if !is_dualsense(&name) {
                continue;
            }
            match probe_channels(&device, &name) {
                Ok(4) => return Some((device, name)),
                Ok(channels) => {
                    tracing::debug!(name, channels, "haptics: skipping non-4-channel controller endpoint");
                }
                Err(error) => {
                    tracing::debug!(name, %error, "haptics: skipping unavailable controller endpoint");
                }
            }
        }
        None
    }

    /// The controller's endpoint: a render endpoint by its name, with 4 channels.
    unsafe fn find() -> windows::core::Result<Option<(IMMDevice, String)>> {
        // SAFETY: COM calls with parameters built here; the property and the
        // mix format are read, then freed.
        unsafe {
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let list = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
            let count = list.GetCount()?;
            let mut candidates = Vec::with_capacity(count as usize);
            for i in 0..count {
                let Ok(device) = list.Item(i) else {
                    continue;
                };
                let Ok(store) = device.OpenPropertyStore(STGM_READ) else {
                    continue;
                };
                let Ok(mut value) = store.GetValue(&FRIENDLY_NAME) else {
                    continue;
                };
                let inner = &value.Anonymous.Anonymous;
                let name = if inner.vt == VT_LPWSTR && !inner.Anonymous.pwszVal.is_null() {
                    inner.Anonymous.pwszVal.to_string().unwrap_or_default()
                } else {
                    String::new()
                };
                let _ = PropVariantClear(&mut value);
                candidates.push((device, name));
            }
            Ok(select_endpoint(candidates, |device, _| {
                let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                let format = client.GetMixFormat()?;
                if format.is_null() {
                    return Ok(0);
                }
                let channels = (*format).nChannels;
                CoTaskMemFree(Some(format as *const _));
                Ok::<u16, windows::core::Error>(channels)
            }))
        }
    }

    unsafe fn play(device: &IMMDevice, name: &str) -> windows::core::Result<()> {
        // SAFETY: COM calls with parameters built here; the render buffer is
        // written only between `GetBuffer` and `ReleaseBuffer`.
        unsafe {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let format = client.GetMixFormat()?;
            if format.is_null() {
                tracing::warn!(name, "haptics: controller returned null mix format; retrying");
                return Ok(());
            }
            let f = *format;
            let float = f.wFormatTag == FLOAT_TAG
                || (f.wFormatTag == EXTENSIBLE_TAG && f.cbSize >= 22 && {
                    // WAVEFORMATEXTENSIBLE: SubFormat after the 18-byte header and 6 more bytes.
                    let sub = (format as *const u8)
                        .add(24)
                        .cast::<GUID>()
                        .read_unaligned();
                    sub == FLOAT_SUBTYPE
                });
            let channels = usize::from(f.nChannels);
            let rate = f.nSamplesPerSec;
            let bits = f.wBitsPerSample;
            let result =
                client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, BUFFER_HNS, 0, format, None);
            CoTaskMemFree(Some(format as *const _));
            result?;
            if !(float && bits == 32 || !float && bits == 16) {
                tracing::warn!(
                    bits,
                    float,
                    "haptics: the controller's mix format is not 32-bit float or 16-bit; not played"
                );
                return Ok(());
            }
            if rate != RATE {
                tracing::warn!(
                    rate,
                    "haptics: the controller's rate is not 48 kHz; haptics will play off pitch"
                );
            }
            let size = client.GetBufferSize()?;
            let render: IAudioRenderClient = client.GetService()?;
            let mut applied = super::super::Feedback::current();
            if applied.enabled() {
                client.Start()?;
                set_playing(true);
            }
            tracing::info!(
                name,
                channels,
                rate,
                bits,
                buffer = size,
                "haptics: playing on the controller's channels 3 and 4, its speaker on 1 and 2"
            );
            let target = TARGET_FRAMES.min(size);
            let mut frames = vec![[0f32; 2]; size as usize];
            let mut speaker_frames = vec![[0f32; 2]; size as usize];
            let mut mixed = vec![0f32; size as usize * channels];
            let mut hum = Hum::default();
            let mut band = Band::new();
            let mut logged = Instant::now();
            let (mut played, mut starved) = (0u64, 0u64);
            while !STOPPING.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(3));
                if STOPPING.load(Ordering::Acquire) {
                    break;
                }
                let now = super::super::Feedback::current();
                if now != applied {
                    if applied.enabled() {
                        set_playing(false);
                        let _ = client.Stop();
                        let _ = client.Reset();
                    }
                    if now.enabled() {
                        client.Start()?;
                        set_playing(true);
                    }
                    applied = now;
                }
                if !applied.enabled() {
                    continue;
                }
                let padding = client.GetCurrentPadding()?;
                if padding >= target {
                    continue;
                }
                let want = (target - padding) as usize;
                let reset = LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5);
                let (got_haptics, stats) = {
                    let mut guard = lock();
                    let Some(ring) = guard.as_mut() else {
                        return Ok(());
                    };
                    ring.trim(BACKLOG);
                    let got = ring.pop_into(&mut frames[..want]);
                    let stats = (ring.frames, ring.dropped, ring.peak);
                    if reset {
                        ring.frames = 0;
                        ring.dropped = 0;
                        ring.peak = 0.0;
                    }
                    (got, stats)
                };
                let speaker_enabled = SPEAKER.load(Ordering::Relaxed);
                let (got_speaker, speaker_peak) = if speaker_enabled {
                    let mut guard = lock_speaker();
                    let Some(ring) = guard.as_mut() else {
                        return Ok(());
                    };
                    ring.trim(BACKLOG);
                    let got = ring.pop_into(&mut speaker_frames[..want]);
                    let peak = ring.peak;
                    if reset {
                        ring.frames = 0;
                        ring.dropped = 0;
                        ring.peak = 0.0;
                    }
                    (got, peak)
                } else {
                    if let Some(ring) = lock_speaker().as_mut() {
                        ring.clear();
                    }
                    (0, 0.0)
                };
                let motors = motors();
                let humming = motors != (0.0, 0.0);
                let got = got_haptics.max(got_speaker).max(if humming { want } else { 0 });
                // Nothing to play: let the endpoint run dry (it plays silence)
                // rather than add latency ahead of the next haptic sound.
                if got > 0 {
                    let data = render.GetBuffer(got as u32)?;
                    let mut gain = f32::from_bits(GAIN.load(Ordering::Relaxed));
                    let speaker_gain = if SPEAKER.load(Ordering::Relaxed) {
                        f32::from_bits(SPEAKER_GAIN.load(Ordering::Relaxed))
                    } else {
                        0.0
                    };
                    frames[got_haptics..got].fill([0.0; 2]);
                    hum.add(&mut frames[..got], motors, 1.0 / gain);
                    if BAND.load(Ordering::Relaxed) {
                        for frame in &mut frames[..got] {
                            *frame = band.push([frame[0] * gain, frame[1] * gain]);
                        }
                        gain = 1.0;
                    }
                    let out = &mut mixed[..got * channels];
                    interleave(
                        &frames[..got],
                        &speaker_frames[..got_speaker],
                        gain,
                        speaker_gain,
                        channels,
                        out,
                    );
                    if float {
                        std::ptr::copy_nonoverlapping(out.as_ptr(), data.cast::<f32>(), out.len());
                    } else {
                        let data = std::slice::from_raw_parts_mut(data.cast::<i16>(), out.len());
                        for (d, &s) in data.iter_mut().zip(out.iter()) {
                            *d = (s * 32767.0) as i16;
                        }
                    }
                    render.ReleaseBuffer(got as u32, 0)?;
                    played += got as u64;
                } else if padding == 0 {
                    starved += 1;
                }
                if LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5) {
                    let secs = logged.elapsed().as_secs_f32();
                    tracing::info!(
                        mixer_frames_per_s = stats.0 as f32 / secs,
                        dropped = stats.1,
                        peak_db = 20.0 * stats.2.max(1e-9).log10(),
                        speaker_peak_db = 20.0 * speaker_peak.max(1e-9).log10(),
                        route6 = ROUTED.swap(0, Ordering::Relaxed),
                        played_per_s = played as f32 / secs,
                        starved,
                        "haptics: levels"
                    );
                    logged = Instant::now();
                    played = 0;
                    starved = 0;
                }
            }
            let _ = client.Stop();
            Ok(())
        }
    }

    fn play_bluetooth(link: &BluetoothHaptics) {
        const PERIOD: Duration = Duration::from_nanos(1_000_000_000 * BT_BLOCK as u64 / RATE as u64);
        const FAILED_MAX: u32 = 20;
        let mut band = Band::new();
        let mut hum = Hum::default();
        let mut frames = [[0f32; 2]; BT_BLOCK];
        let (mut counter, mut failed, mut ticks) = (0u8, 0u32, 0u32);
        let mut flowing = false;
        let mut next = Instant::now();
        tracing::info!("haptics: playing on the Bluetooth DualSense's actuators (report 0x32)");
        while failed < FAILED_MAX && !STOPPING.load(Ordering::Acquire) {
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else if now - next > PERIOD * 4 {
                next = now;
            }
            next += PERIOD;
            ticks = ticks.wrapping_add(1);
            if ticks % 100 == 0 && !link.connected() {
                break;
            }
            let enabled = super::super::Feedback::current().enabled();
            BLUETOOTH_STREAMING.store(enabled, Ordering::Release);
            if !enabled {
                if let Some(ring) = lock().as_mut() {
                    ring.clear();
                }
                continue;
            }
            let got = {
                let mut guard = lock();
                let Some(ring) = guard.as_mut() else {
                    break;
                };
                ring.trim(BACKLOG);
                flowing = ring.len >= if flowing { 1 } else { BT_BLOCK * 3 / 2 };
                if flowing { ring.pop_into(&mut frames) } else { 0 }
            };
            frames[got..].fill([0.0; 2]);
            let gain = f32::from_bits(GAIN.load(Ordering::Relaxed));
            hum.add(&mut frames, motors(), 1.0 / gain);
            let samples = bluetooth_samples(&mut band, &frames, gain);
            failed = if link.send(&haptics_report(counter, &samples, link.length())) {
                0
            } else {
                failed + 1
            };
            counter = counter.wrapping_add(1);
        }
        BLUETOOTH_STREAMING.store(false, Ordering::Release);
        if failed >= FAILED_MAX {
            tracing::warn!("haptics: the Bluetooth DualSense stopped taking haptics reports");
        }
    }
}

/// Hooks the mixer when `LARP_DS_HAPTICS` is on (default on when a PlayStation
/// controller is detected; `0` disables), once, in the main image.
#[cfg(windows)]
pub(super) fn install() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(base) = crate::runtime::main_image() else {
        return;
    };
    // SAFETY: called while the HLE modules are set up, before the title runs.
    unsafe { apply_asked(base, crate::runtime::image_size(base)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_motors_hum_on_the_actuators_only_while_they_run() {
        let mut hum = Hum::default();
        let mut frames = [[0.0f32; 2]; 480];
        assert!(!hum.add(&mut frames, (0.0, 0.0), 1.0));
        assert!(frames.iter().all(|f| *f == [0.0, 0.0]));
        assert!(hum.add(&mut frames, (1.0, 0.0), 0.5));
        let peak = |c: usize| frames.iter().fold(0f32, |m, f| m.max(f[c].abs()));
        assert!((peak(0) - Hum::LEVEL * 0.5).abs() < 0.01);
        assert_eq!(peak(1), 0.0);
        assert_eq!(hum.t, 480 % (RATE / 20));
        assert!(!hum.add(&mut frames, (0.0, 0.0), 1.0));
        assert_eq!(hum.t, 0);
    }

    #[test]
    fn set_motors_keeps_the_high_bytes_heavy_first() {
        set_motors((0xFF00, 0x8000));
        let (heavy, light) = motors();
        assert_eq!(heavy, 1.0);
        assert!((light - 128.0 / 255.0).abs() < 1e-6);
        set_motors((0, 0));
        assert_eq!(motors(), (0.0, 0.0));
    }

    #[test]
    fn each_link_streams_on_its_own_flag() {
        BLUETOOTH_STREAMING.store(true, Ordering::Release);
        assert!(streaming(true));
        BLUETOOTH_STREAMING.store(false, Ordering::Release);
        assert!(!streaming(true));
    }

    #[test]
    fn bluetooth_samples_are_band_limited_signed_bytes_every_sixteenth_frame() {
        let mut band = super::super::band::Band::new();
        let quiet = [[0.0f32; 2]; BT_BLOCK];
        assert_eq!(bluetooth_samples(&mut band, &quiet, 4.0), [0; super::super::playstation::HAPTICS_SAMPLES]);
        let loud = [[1.0f32, -1.0]; BT_BLOCK];
        let mut last = [0i8; super::super::playstation::HAPTICS_SAMPLES];
        for _ in 0..4 {
            last = bluetooth_samples(&mut band, &loud, 1.0);
        }
        assert!(last.chunks_exact(2).all(|pair| pair[0] >= 126 && pair[1] <= -126));
        assert_eq!(BT_BLOCK, 512);
    }

    #[test]
    fn with_the_ps5_gain_in_the_title_ours_defaults_to_unity() {
        assert_eq!(default_gain_db(true), 0.0);
        assert_eq!(default_gain_db(false), DEFAULT_GAIN_DB);
        assert_eq!(decibels_to_gain(None, default_gain_db(true)), 1.0);
        assert!((decibels_to_gain(Some("6"), default_gain_db(true)) - 10f32.powf(0.3)).abs() < 1e-6);
    }

    #[cfg(windows)]
    #[test]
    fn haptics_yield_to_the_mod_once_it_is_planned() {
        assert!(!yields_to_mod());
        defer_to_mod();
        assert!(yields_to_mod());
    }

    #[test]
    fn the_mod_is_known_by_both_of_its_file_names() {
        assert!(DUALSENSE_MOD.contains(&"dualsense-ps5.dll"));
        assert!(DUALSENSE_MOD.contains(&"dualsense_ps5.dll"));
    }

    #[test]
    fn the_saved_haptics_gain_reaches_the_pad_in_decibels() {
        use crate::settings::lmb_config::{LmbDocument, StartupEnv, build_startup_plan};
        let exported = |gain: i64| {
            let doc = LmbDocument::parse(&format!("[controls]\nds_haptics_gain = {gain}\n"));
            build_startup_plan(&doc, false).resolve(|_| false).into_iter().find_map(|change| match change {
                StartupEnv::Menu("LARP_HAPTICS_GAIN_DB", value) => Some(value),
                _ => None,
            })
        };
        assert_eq!(gain_from_text(exported(-6).as_deref()), 10f32.powf(-6.0 / 20.0));
        assert_eq!(gain_from_text(exported(12).as_deref()), 10f32.powf(12.0 / 20.0));
        assert_eq!(exported(0), None);
        assert_eq!(gain_from_text(exported(0).as_deref()), 10f32.powf(DEFAULT_GAIN_DB / 20.0));
    }

    #[test]
    fn ring_keeps_order_and_drops_oldest() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        r.push(&[4.0, 5.0], &[-4.0, -5.0]);
        assert_eq!(r.dropped, 1);
        assert_eq!(r.frames, 2);
        assert_eq!(r.peak, 5.0);
        let mut out = [[0.0; 2]; 8];
        assert_eq!(r.pop_into(&mut out), 4);
        assert_eq!(
            out[..4],
            [[2.0, -2.0], [3.0, -3.0], [4.0, -4.0], [5.0, -5.0]]
        );
        assert_eq!(r.pop_into(&mut out), 0);
        r.push(&[1.0, 2.0, 3.0], &[0.0; 3]);
        r.trim(1);
        assert_eq!(r.pop_into(&mut out), 1);
        assert_eq!(out[0], [3.0, 0.0]);
    }

    #[test]
    fn interleaves_on_channels_3_and_4() {
        let mut out = [9.0f32; 8];
        interleave(&[[0.1, -0.2], [0.5, 0.9]], &[], 2.0, 1.0, 4, &mut out);
        assert_eq!(out, [0.0, 0.0, 0.2, -0.4, 0.0, 0.0, 1.0, 1.0]);
        // Fewer than 4 channels: nothing is played.
        let mut out = [9.0f32; 4];
        interleave(&[[0.1, 0.2], [0.3, 0.4]], &[], 1.0, 1.0, 2, &mut out);
        assert_eq!(out, [0.0; 4]);
    }

    #[cfg(windows)]
    #[test]
    fn endpoint_names() {
        assert!(player::is_dualsense(
            "Speakers (DualSense Wireless Controller)"
        ));
        assert!(player::is_dualsense("Speakers (Wireless Controller)"));
        assert!(!player::is_dualsense("Speakers (Realtek(R) Audio)"));
    }

    #[cfg(windows)]
    #[test]
    fn endpoint_selection_skips_failing_and_stereo_endpoints_to_reach_usb_4ch() {
        let candidates = vec![
            (0u32, "Speakers (Realtek(R) Audio)".to_owned()),
            (1u32, "Speakers (Wireless Controller)".to_owned()),
            (2u32, "Headset (Wireless Controller)".to_owned()),
            (3u32, "Speakers (DualSense Wireless Controller)".to_owned()),
        ];
        let picked = player::select_endpoint(candidates, |&id, _| match id {
            1 => Err("AUDCLNT_E_DEVICE_INVALIDATED"),
            2 => Ok(2),
            3 => Ok(4),
            other => panic!("non-DualSense endpoint {other} should not be probed"),
        });
        assert_eq!(
            picked,
            Some((3u32, "Speakers (DualSense Wireless Controller)".to_owned()))
        );

        // When every matching candidate fails or is non-4-channel, returns None cleanly.
        let none = player::select_endpoint(
            vec![
                (10u32, "Speakers (Wireless Controller)".to_owned()),
                (11u32, "Headset (DualSense Wireless Controller)".to_owned()),
            ],
            |&id, _| if id == 10 { Err("unavailable") } else { Ok(2) },
        );
        assert_eq!(none, None);
    }

    #[cfg(windows)]
    #[test]
    fn wake_player_interrupts_reconnect_wait_promptly() {
        use std::time::{Duration, Instant};

        let seq = wake_seq();
        let waker = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            wake_player();
        });
        let started = Instant::now();
        wait_for_retry(seq, Duration::from_secs(3));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "retry wait should wake promptly on USB reconnect or shutdown"
        );
        waker.join().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn disabling_and_reenabling_haptics_updates_mixer_capture() {
        let old = ENABLED.load(Ordering::Acquire);
        for on in [false, true] {
            set_haptics(on);
            assert_eq!(ENABLED.load(Ordering::Acquire), on);
        }
        set_haptics(old);
    }

    #[cfg(windows)]
    #[test]
    fn dualsense_off_disables_even_explicit_ps5_feel() {
        use super::super::playstation::Mode;

        assert!(!super::ps5_feel_enabled(Mode::Off, Some("1"), || panic!("no pad probe while disabled")));
        assert!(super::ps5_feel_enabled(Mode::Auto, Some("1"), || false));
        assert!(super::ps5_feel_enabled(Mode::Auto, None, || true));
        assert!(!super::ps5_feel_enabled(Mode::Auto, None, || false));
    }

    #[test]
    fn haptics_env_parser_trims_whitespace() {
        assert_eq!(parse_haptics_setting(None), HapticsSetting::Auto);
        assert_eq!(parse_haptics_setting(Some("")), HapticsSetting::Auto);
        assert_eq!(parse_haptics_setting(Some("   ")), HapticsSetting::Auto);
        assert_eq!(parse_haptics_setting(Some("0")), HapticsSetting::Off);
        // Windows cmd `set LARP_DS_HAPTICS=0 && ...` leaves a trailing space.
        assert_eq!(parse_haptics_setting(Some("0 ")), HapticsSetting::Off);
        assert_eq!(parse_haptics_setting(Some(" off ")), HapticsSetting::Off);
        assert_eq!(parse_haptics_setting(Some("FALSE")), HapticsSetting::Off);
        assert_eq!(parse_haptics_setting(Some("1")), HapticsSetting::ForceOn);
        assert_eq!(parse_haptics_setting(Some("1 ")), HapticsSetting::ForceOn);
        assert_eq!(parse_haptics_setting(Some(" true ")), HapticsSetting::ForceOn);
    }

    #[test]
    fn gain_from_text_clamps_to_safe_range_and_falls_back_on_invalid_input() {
        let db = |v: f32| 10f32.powf(v / 20.0);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
        assert!(close(gain_from_text(Some("40")), db(24.0)));
        assert!(close(gain_from_text(Some("-100")), db(-24.0)));
        assert!(close(gain_from_text(Some(" 8 ")), db(8.0)));
        assert!(close(gain_from_text(Some("20")), db(20.0)));
        assert!(close(gain_from_text(Some("0")), 1.0));
        for junk in [None, Some(""), Some("x"), Some("NaN"), Some("inf")] {
            assert!(close(gain_from_text(junk), db(DEFAULT_GAIN_DB)), "{junk:?}");
        }
    }

    #[test]
    fn title_slider_mutes_all_feedback_and_discards_pending_data() {
        use super::super::{Feedback, playstation};

        // Run in an isolated child process so global feedback generation, ring,
        // and trigger state never race parallel tests (#17).
        const CHILD: &str = "LARP_TEST_CONTROLLER_FEEDBACK";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, "1")
                .env("LARP_DS_TRIGGERS", "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let apply = |strength: u32| {
            let mut block = [0u8; larp_game::settings::BLOCK_SIZE];
            block[0x230..0x234].copy_from_slice(&strength.to_le_bytes());
            // SAFETY: private complete settings block, no title initialized.
            unsafe { crate::settings::applying(block.as_mut_ptr()) };
        };
        apply(10);
        let original = Feedback::current();
        let motors = original.motors(10, 20);
        assert_eq!(motors.speeds(), (10, 20));
        let mut ring = Ring::new(8);
        ring.push(&[1.0], &[1.0]);
        *lock() = Some(ring);
        playstation::set_levels(original, 1.0, 1.0);
        let active = playstation::triggers();
        assert_ne!(active, playstation::Triggers::default());

        // Dragging the in-game slider to 0 mutes motors, triggers, and flushes ring.
        apply(0);
        assert_eq!(motors.speeds(), (0, 0));
        assert_eq!(lock().as_ref().unwrap().len, 0);
        assert_eq!(playstation::triggers(), playstation::Triggers::default());
        playstation::set_levels(Feedback::current(), 1.0, 1.0);
        assert_eq!(playstation::triggers(), playstation::Triggers::default());

        // Moving back to 1 unmutes new requests while still rejecting stale pre-mute ones.
        apply(1);
        playstation::set_levels(original, 1.0, 1.0);
        assert_eq!(playstation::triggers(), playstation::Triggers::default());
        assert_eq!(motors.speeds(), (0, 0));
        let resumed = Feedback::current();
        assert_eq!(resumed.motors(10, 20).speeds(), (10, 20));
        playstation::set_levels(resumed, 1.0, 1.0);
        assert_eq!(playstation::triggers(), active);
    }

    #[test]
    fn speaker_plays_on_channels_1_and_2_beside_the_haptics() {
        let mut out = [9.0f32; 12];
        interleave(
            &[[0.1, -0.2]],
            &[[0.25, 0.25], [-0.5, -0.5], [0.8, 0.8]],
            2.0,
            2.0,
            4,
            &mut out,
        );
        assert_eq!(
            out,
            [0.5, 0.5, 0.2, -0.4, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        let mut out = [9.0f32; 4];
        interleave(&[], &[[0.3, 0.3], [0.4, 0.4]], 1.0, 1.0, 2, &mut out);
        assert_eq!(out, [0.0; 4]);
    }

    #[test]
    fn speaker_gain_defaults_to_unity_and_clamps() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
        assert!(close(speaker_gain_from_text(None), 1.0));
        assert!(close(speaker_gain_from_text(Some("junk")), 1.0));
        assert!(close(speaker_gain_from_text(Some(" -6 ")), 10f32.powf(-6.0 / 20.0)));
        assert!(close(speaker_gain_from_text(Some("90")), 10f32.powf(24.0 / 20.0)));
    }

    #[repr(C, align(16))]
    struct FakeGroup([u8; GROUP_SIZE]);

    fn mono_from(channels: usize) -> Vec<[f32; 2]> {
        let buffers: Vec<Vec<f32>> = (0..channels)
            .map(|c| {
                (0..FRAME)
                    .map(|i| {
                        let base = if c == 2 { 0.9 } else { 0.01 * (c as f32 + 1.0) };
                        base - i as f32 * 1e-4
                    })
                    .collect()
            })
            .collect();
        let mut group = Box::new(FakeGroup([0; GROUP_SIZE]));
        for (c, buffer) in buffers.iter().enumerate() {
            let at = GROUP_BUFFERS + c * 8;
            group.0[at..at + 8].copy_from_slice(&(buffer.as_ptr() as u64).to_le_bytes());
        }
        group.0[GROUP_CHANNELS..GROUP_CHANNELS + 4]
            .copy_from_slice(&(channels as u32).to_le_bytes());
        let mut ring = Ring::new(RING);
        unsafe { take_mono(group.0.as_ptr() as usize, &mut ring) };
        let mut out = vec![[0f32; 2]; RING];
        let got = ring.pop_into(&mut out);
        out.truncate(got);
        out
    }

    #[test]
    fn pad_take_sends_channel_zero_to_both_sides_whatever_the_width() {
        for channels in [2, 6, 8] {
            let frames = mono_from(channels);
            assert_eq!(frames.len(), FRAME, "{channels} channels");
            for (i, frame) in frames.iter().enumerate() {
                let first = 0.01 - i as f32 * 1e-4;
                assert_eq!(*frame, [first, first], "{channels} channels, frame {i}");
            }
        }
    }

    #[test]
    fn pad_take_skips_an_empty_group() {
        assert!(mono_from(0).is_empty());
        let mut group = Box::new(FakeGroup([0; GROUP_SIZE]));
        group.0[GROUP_CHANNELS..GROUP_CHANNELS + 4].copy_from_slice(&2u32.to_le_bytes());
        let mut ring = Ring::new(RING);
        unsafe { take_mono(group.0.as_ptr() as usize, &mut ring) };
        assert_eq!(ring.len, 0);
    }

    const ROUTE_AT: usize = 0x7ff6_1234_5670;
    const SEND_AT: usize = 0x1_44de_7800;
    const CASE_AT: usize = 0x1_44de_6fbc;

    #[test]
    fn selector_six_is_the_exact_send_sequence() {
        let c = selector_six(ROUTE_AT, SEND_AT, CASE_AT);
        let expected: Vec<u8> = [
            &[0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51][..],
            &[0x48, 0x83, 0xec, 0x48],
            &[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x20],
            &[0xc5, 0xf8, 0x11, 0x4c, 0x24, 0x30],
            &[0x48, 0xb8],
            &(ROUTE_AT as u64).to_le_bytes(),
            &[0x8b, 0x08],
            &[0xc5, 0xca, 0x58, 0xce],
            &[0x49, 0x89, 0xf8],
            &[0x45, 0x31, 0xc9],
            &[0x48, 0xb8],
            &(SEND_AT as u64).to_le_bytes(),
            &[0xff, 0xd0],
            &[0xc5, 0xf8, 0x10, 0x44, 0x24, 0x20],
            &[0xc5, 0xf8, 0x10, 0x4c, 0x24, 0x30],
            &[0x48, 0x83, 0xc4, 0x48],
            &[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58],
            &[0xff, 0x25, 0, 0, 0, 0],
            &(CASE_AT as u64).to_le_bytes(),
        ]
        .concat();
        assert_eq!(c.len(), SELECTOR_SIX_LEN);
        assert_eq!(c[..], expected[..]);
    }

    #[test]
    fn selector_six_keeps_the_stack_and_registers_whole() {
        let c = selector_six(ROUTE_AT, SEND_AT, CASE_AT);
        let pushes = [&c[0..1], &c[1..2], &c[2..3], &c[3..5], &c[5..7]];
        let pops = [&c[73..75], &c[75..77], &c[77..78], &c[78..79], &c[79..80]];
        let reg = |code: &[u8], op: u8| match code {
            [r] => (false, r - op),
            [0x41, r] => (true, r - op),
            other => panic!("not a push or pop: {other:02x?}"),
        };
        let pushed: Vec<_> = pushes.iter().map(|code| reg(code, 0x50)).collect();
        let mut popped: Vec<_> = pops.iter().map(|code| reg(code, 0x58)).collect();
        popped.reverse();
        assert_eq!(pushed, popped);
        assert_eq!(
            pushed,
            [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)]
        );
        let frame = usize::from(c[10]);
        assert_eq!(c[7..10], [0x48, 0x83, 0xec]);
        assert_eq!(c[69..72], [0x48, 0x83, 0xc4]);
        assert_eq!(usize::from(c[72]), frame);
        assert_eq!((pushed.len() * 8 + frame) % 16, 0);
        for (save, load) in [(11, 57), (17, 63)] {
            assert_eq!(c[save + 2], 0x11);
            assert_eq!(c[load + 2], 0x10);
            assert_eq!(c[save + 3..save + 6], c[load + 3..load + 6]);
            let disp = usize::from(c[save + 5]);
            assert!(disp >= 0x20, "a save inside the callee's shadow space");
            assert!(disp + 16 <= frame, "a save outside the frame");
        }
        assert!(c[22].abs_diff(c[16]) >= 16);
        assert_eq!(i32::from_le_bytes(c[82..86].try_into().unwrap()), 0);
    }

    #[test]
    fn route_six_branch_reaches_only_within_rel32() {
        let at = 0x1_44de_6bc0usize;
        assert_eq!(
            branch_to(at, 0x1_44de_6fbc),
            Some([0x0f, 0x84, 0xf6, 0x03, 0x00, 0x00])
        );
        assert_eq!(&ROUTE6_BRANCH_BYTES, &branch_to(0x4de_6bc0, ROUTE6_CASE).unwrap());
        let below = at - 0x4000_0000;
        let je = branch_to(at, below).unwrap();
        assert_eq!(je[..2], [0x0f, 0x84]);
        let rel = i32::from_le_bytes(je[2..].try_into().unwrap());
        assert_eq!(at as i64 + 6 + i64::from(rel), below as i64);
        assert!(branch_to(at, at + 6 + i32::MAX as usize + 1).is_none());
        assert!(branch_to(at, at + 6 - i32::MAX as usize - 2).is_none());
    }

    #[test]
    fn radio_stub_is_laid_out_as_written() {
        let (at, flag, back) = (0x1_0000_0060usize, 0x1_0000_0048usize, 0x1_40b9_a3c6usize);
        let c = radio_stub(at, flag, back).unwrap();
        assert_eq!(c[..9], RADIO_GROUP_STORE_BYTES);
        let disp = i32::from_le_bytes(c[11..15].try_into().unwrap()) as i64;
        assert_eq!(at as i64 + 19 + disp, flag as i64);
        assert_eq!((c[19], 21 + c[20] as usize), (0x74, 30));
        assert_eq!(c[21..30], RADIO_ROUTE_STORE);
        assert_eq!(c[30..36], [0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(c[36..44].try_into().unwrap()),
            back as u64
        );
        assert_eq!(RADIO_GROUP_STORE_NEXT, RADIO_GROUP_STORE + RADIO_GROUP_STORE_BYTES.len());
        assert!(radio_stub(0x1_0000_0000, 0x4_0000_0000, back).is_none());
    }

    #[test]
    fn each_emitter_restarts_once_per_change() {
        let mut seen = Vec::new();
        assert!(!radio_needs_restart(&mut seen, 0x10, 0));
        assert!(radio_needs_restart(&mut seen, 0x10, 1));
        assert!(!radio_needs_restart(&mut seen, 0x10, 1));
        assert!(radio_needs_restart(&mut seen, 0x20, 1));
        assert!(radio_needs_restart(&mut seen, 0x10, 2));
        assert!(!radio_needs_restart(&mut seen, 0x10, 2));
        for e in 0..100 {
            radio_needs_restart(&mut seen, 0x1000 + e, 2);
        }
        assert_eq!(seen.len(), RADIO_SEEN_MAX);
    }

    #[test]
    fn route_rewrite_and_jump_table_are_the_build_s() {
        assert_eq!(ROUTE_REWRITE_BYTES[0], 0xbf);
        assert_eq!(u32::from_le_bytes(ROUTE_REWRITE_BYTES[1..5].try_into().unwrap()), 2);
        let rel = i32::from_le_bytes(ROUTE_REWRITE_BYTES[6..].try_into().unwrap());
        assert_eq!(ROUTE_REWRITE as i64 + 10 + i64::from(rel), ROUTE_REWRITE_NEXT as i64);
        let rel = i32::from_le_bytes(PAD_HAPTICS_TAIL_BYTES[1..].try_into().unwrap());
        assert_eq!(PAD_HAPTICS_TAIL as i64 + 5 + i64::from(rel), REGISTER_GROUP as i64);
        assert_eq!((ROUTE_SPEAKER, ROUTE_HAPTICS), (6, 7));
    }

    static FAKE_CREATED: AtomicU32 = AtomicU32::new(0);
    static FAKE_REGISTERED: AtomicUsize = AtomicUsize::new(0);
    static FAKE_GROUPS: AtomicUsize = AtomicUsize::new(0);

    const FAKE_PAD_ID: u32 = 23;

    unsafe extern "system" fn fake_create(
        _manager: usize,
        name: *const u8,
        channels: u32,
        _a: u8,
        _b: u8,
        _c: i32,
    ) -> usize {
        let name = unsafe { std::ffi::CStr::from_ptr(name.cast()) };
        assert_eq!(name, c"Pad");
        assert_eq!(channels, 2);
        FAKE_CREATED.fetch_add(1, Ordering::SeqCst);
        FAKE_GROUPS.load(Ordering::SeqCst) + FAKE_PAD_ID as usize * GROUP_SIZE
    }

    unsafe extern "system" fn fake_register(_manager: usize, group: usize) -> usize {
        FAKE_REGISTERED.store(group, Ordering::SeqCst);
        0
    }

    fn fake_manager(count: u32, capacity: u32, groups: usize) -> Vec<u64> {
        let mut manager = vec![0u64; REGISTERED_COUNT / 8 + 1];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(manager.as_mut_ptr().cast::<u8>(), manager.len() * 8)
        };
        bytes[GROUP_CAPACITY..GROUP_CAPACITY + 4].copy_from_slice(&capacity.to_le_bytes());
        bytes[GROUP_COUNT..GROUP_COUNT + 4].copy_from_slice(&count.to_le_bytes());
        bytes[GROUPS..GROUPS + 8].copy_from_slice(&(groups as u64).to_le_bytes());
        manager
    }

    #[test]
    fn pad_route_starts_unset_and_follows_the_pad_group() {
        const CHILD: &str = "LARP_TEST_PAD_ROUTE";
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
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), u32::MAX);
        assert_eq!(PAD_CHANNELS, 2);
        let route_slot = AtomicU32::new(2);
        let radio_slot = AtomicU32::new(0);
        ROUTE_SLOT.store(std::ptr::from_ref(&route_slot) as usize, Ordering::SeqCst);
        RADIO_SLOT.store(std::ptr::from_ref(&radio_slot) as usize, Ordering::SeqCst);
        ACTIVE.store(true, Ordering::SeqCst);
        SPEAKER.store(true, Ordering::SeqCst);
        RADIO.store(true, Ordering::SeqCst);
        set_playing(true);
        assert_eq!(speaker_route(0, 6, 0), 0);
        assert_eq!(route_slot.load(Ordering::SeqCst), 2);
        assert_eq!(radio_slot.load(Ordering::SeqCst), 0);

        let groups = vec![0u8; (FAKE_PAD_ID as usize + 1) * GROUP_SIZE];
        let groups = groups.as_ptr() as usize;
        FAKE_GROUPS.store(groups, Ordering::SeqCst);
        let full = fake_manager(4, 4, groups);
        unsafe { make_pad_group(full.as_ptr() as usize, fake_create, fake_register) };
        assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 0);
        assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), u32::MAX);

        let manager = fake_manager(4, 64, groups);
        unsafe { make_pad_group(manager.as_ptr() as usize, fake_create, fake_register) };
        let group = groups + FAKE_PAD_ID as usize * GROUP_SIZE;
        assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 1);
        assert_eq!(FAKE_REGISTERED.load(Ordering::SeqCst), group);
        assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), FAKE_PAD_ID);
        assert_eq!(PAD_GROUP.load(Ordering::SeqCst), group);
        assert_eq!(speaker_route(0, 6, 0), FAKE_PAD_ID as i32);
        assert_eq!(route_slot.load(Ordering::SeqCst), 6);
        assert_eq!(radio_slot.load(Ordering::SeqCst), 1);

        unsafe { make_pad_group(manager.as_ptr() as usize, fake_create, fake_register) };
        assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 1);

        let generation = RADIO_GEN.load(Ordering::SeqCst);
        set_playing(false);
        assert_eq!(speaker_route(0, 6, 0), 0);
        assert_eq!(route_slot.load(Ordering::SeqCst), 2);
        assert_eq!(radio_slot.load(Ordering::SeqCst), 0);
        assert_ne!(RADIO_GEN.load(Ordering::SeqCst), generation);
        assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), FAKE_PAD_ID);

        set_playing(true);
        SPEAKER.store(false, Ordering::SeqCst);
        assert_eq!(speaker_route(0, 6, 0), 0);
        assert_eq!(route_six(), 2);
        SPEAKER.store(true, Ordering::SeqCst);
        RADIO.store(false, Ordering::SeqCst);
        assert_eq!(route_six(), 6);
        assert!(!radio_on());
        RADIO.store(true, Ordering::SeqCst);
        ACTIVE.store(false, Ordering::SeqCst);
        assert_eq!(speaker_route(0, 6, 0), 0);
        assert_eq!(route_six(), 2);
        ROUTE_SLOT.store(0, Ordering::SeqCst);
        RADIO_SLOT.store(0, Ordering::SeqCst);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    mod selector_six_runs {
        use super::super::selector_six;
        use std::sync::atomic::{AtomicU32, Ordering};

        #[repr(C)]
        #[derive(Default)]
        #[allow(dead_code)]
        struct Probe {
            stub: u64,
            sends: u64,
            gain: f32,
            pad0: u32,
            regs_in: [u64; 5],
            xmm_in: [u64; 2],
            regs_out: [u64; 5],
            xmm_out: [u64; 2],
            rsp_out: u64,
            rdi_out: u64,
            xmm6_out: u32,
            pad1: u32,
            send_group: u32,
            send_gain: f32,
            send_channel: u64,
            send_sends: u64,
            send_rsp: u64,
            send_calls: u64,
            rsp_in: u64,
        }

        const _: () = {
            assert!(std::mem::offset_of!(Probe, regs_in) == 0x18);
            assert!(std::mem::offset_of!(Probe, xmm_in) == 0x40);
            assert!(std::mem::offset_of!(Probe, regs_out) == 0x50);
            assert!(std::mem::offset_of!(Probe, xmm_out) == 0x78);
            assert!(std::mem::offset_of!(Probe, rsp_out) == 0x88);
            assert!(std::mem::offset_of!(Probe, xmm6_out) == 0x98);
            assert!(std::mem::offset_of!(Probe, send_group) == 0xa0);
            assert!(std::mem::offset_of!(Probe, send_calls) == 0xc0);
            assert!(std::mem::offset_of!(Probe, rsp_in) == 0xc8);
        };

        #[unsafe(naked)]
        unsafe extern "C" fn enter(_probe: *mut Probe) {
            core::arch::naked_asm!(
                "push rbx",
                "push rbp",
                "push rdi",
                "push rsi",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "sub rsp, 0x18",
                "vmovups xmmword ptr [rsp], xmm6",
                "mov r12, rcx",
                "mov rdi, qword ptr [r12 + 0x08]",
                "vmovd xmm6, dword ptr [r12 + 0x10]",
                "vmovq xmm0, qword ptr [r12 + 0x40]",
                "vmovq xmm1, qword ptr [r12 + 0x48]",
                "mov rax, qword ptr [r12 + 0x18]",
                "mov rcx, qword ptr [r12 + 0x20]",
                "mov rdx, qword ptr [r12 + 0x28]",
                "mov r8, qword ptr [r12 + 0x30]",
                "mov r9, qword ptr [r12 + 0x38]",
                "mov qword ptr [r12 + 0xc8], rsp",
                "jmp qword ptr [r12]",
            )
        }

        #[unsafe(naked)]
        unsafe extern "C" fn fake_send() {
            core::arch::naked_asm!(
                "mov dword ptr [r12 + 0xa0], ecx",
                "vmovd dword ptr [r12 + 0xa4], xmm1",
                "mov qword ptr [r12 + 0xa8], r9",
                "mov qword ptr [r12 + 0xb0], r8",
                "mov qword ptr [r12 + 0xb8], rsp",
                "inc qword ptr [r12 + 0xc0]",
                "mov qword ptr [rsp + 0x08], -1",
                "mov qword ptr [rsp + 0x10], -1",
                "mov qword ptr [rsp + 0x18], -1",
                "mov qword ptr [rsp + 0x20], -1",
                "mov rax, -1",
                "mov rcx, -1",
                "mov rdx, -1",
                "mov r8, -1",
                "mov r9, -1",
                "vpcmpeqd xmm0, xmm0, xmm0",
                "vpcmpeqd xmm1, xmm1, xmm1",
                "ret",
            )
        }

        #[unsafe(naked)]
        unsafe extern "C" fn fake_case() {
            core::arch::naked_asm!(
                "mov qword ptr [r12 + 0x50], rax",
                "mov qword ptr [r12 + 0x58], rcx",
                "mov qword ptr [r12 + 0x60], rdx",
                "mov qword ptr [r12 + 0x68], r8",
                "mov qword ptr [r12 + 0x70], r9",
                "vmovq qword ptr [r12 + 0x78], xmm0",
                "vmovq qword ptr [r12 + 0x80], xmm1",
                "mov qword ptr [r12 + 0x88], rsp",
                "mov qword ptr [r12 + 0x90], rdi",
                "vmovd dword ptr [r12 + 0x98], xmm6",
                "vmovups xmm6, xmmword ptr [rsp]",
                "add rsp, 0x18",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop rsi",
                "pop rdi",
                "pop rbp",
                "pop rbx",
                "ret",
            )
        }

        fn run(stub: usize, gain: f32) -> Probe {
            let mut probe = Probe {
                stub: stub as u64,
                sends: 0x5e4d_5e4d_0000_0010,
                gain,
                regs_in: [
                    0x1111_0000_0000_00aa,
                    0x2222_0000_0000_00cc,
                    0x3333_0000_0000_00dd,
                    0x4444_0000_0000_0088,
                    0x5555_0000_0000_0099,
                ],
                xmm_in: [0x3f80_0000_4000_0000, 0x4040_0000_4080_0000],
                ..Probe::default()
            };
            unsafe { enter(&mut probe) };
            probe
        }

        #[test]
        fn selector_six_sends_twice_the_gain_on_channel_zero_and_resumes_the_case() {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
                VirtualFree,
            };
            let route = AtomicU32::new(u32::MAX);
            let code = selector_six(
                std::ptr::from_ref(&route) as usize,
                fake_send as unsafe extern "C" fn() as usize,
                fake_case as unsafe extern "C" fn() as usize,
            );
            let page = unsafe {
                VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
            };
            assert!(!page.is_null());
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast::<u8>(), code.len()) };
            for (group, gain) in [(u32::MAX, 0.75f32), (17, 0.3)] {
                route.store(group, Ordering::SeqCst);
                let p = run(page as usize, gain);
                assert_eq!(p.send_calls, 1);
                assert_eq!(p.send_group, group);
                assert_eq!(p.send_gain, gain + gain);
                assert_eq!(p.send_channel, 0);
                assert_eq!(p.send_sends, p.sends);
                assert_eq!(p.regs_out, p.regs_in);
                assert_eq!(p.xmm_out, p.xmm_in);
                assert_eq!(p.rdi_out, p.sends);
                assert_eq!(p.xmm6_out, gain.to_bits());
                assert_eq!(p.rsp_in % 16, 0);
                assert_eq!(p.rsp_out, p.rsp_in);
                assert_eq!((p.send_rsp + 8) % 16, 0);
                assert_eq!(p.send_rsp + 8, p.rsp_in - 5 * 8 - 0x48);
            }
            unsafe { VirtualFree(page, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn speaker_off_skips_pad_speaker_hook_and_mutes_radio_and_supports_plus_12db() {
        assert!(!should_hook_pad_speaker(false));
        assert!(should_hook_pad_speaker(true));
        // +12 dB speaker gain (#141): 10^(12/20) ~= 3.98107
        let gain_12 = speaker_gain_from_text(Some("12"));
        assert!((gain_12 - 10f32.powf(12.0 / 20.0)).abs() < 1e-4, "got {gain_12}");
        let gain_plus12 = speaker_gain_from_text(Some("+12.0"));
        assert!((gain_plus12 - gain_12).abs() < 1e-4);
        // When SPEAKER is off, interleave writes silence to channels 1 & 2 even if buffer has samples.
        let mut out = [99.0f32; 8];
        interleave(&[[0.25, -0.25], [0.5, -0.5]], &[[0.8, 0.8], [-0.8, -0.8]], 1.0, 0.0, 4, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[4], 0.0);
        assert_eq!(out[5], 0.0);
        assert_eq!(out[2], 0.25);
        assert_eq!(out[3], -0.25);
    }
}

#[cfg(windows)]
pub fn prepare_mixer() -> Option<HapticsSetting> {
    if yields_to_mod() { return None; }
    let setting = parse_haptics_setting(std::env::var("LARP_DS_HAPTICS").ok().as_deref());
    ENABLED.store(setting != HapticsSetting::Off, Ordering::Release);
    if setting != HapticsSetting::ForceOn && super::playstation::mode() == super::playstation::Mode::Off {
        return None;
    }
    LOG.store(super::playstation::env_flag("LARP_HAPTICS_LOG"), Ordering::Relaxed);
    Some(setting)
}

#[cfg(windows)]
pub fn mixer_ready(setting: HapticsSetting) {
    HOOKED.store(true, Ordering::Release);
    if setting == HapticsSetting::ForceOn || (setting != HapticsSetting::Off && super::playstation::present()) {
        start_player();
    } else {
        tracing::info!(
            "haptics: mixer hook ready in standby (will start automatically when a PlayStation pad connects; LARP_DS_HAPTICS=0 disables)"
        );
    }
}
