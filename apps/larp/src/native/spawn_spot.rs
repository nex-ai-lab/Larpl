//! Built-in native `state/spawn_spot.json` capture for `Ctrl+F12` Mini-PIX bundles.
//!
//! Zero external `spawn_spot.dll` required:
//! - Reads live `Viewports` 4x4 camera matrix + FOV/near/far (`crate::hooks::latest_camera()`).
//! - Reads `WeatherGlobals` clock/weather/season/transition (verified `1.0.2.1` offsets, works even
//!   when `LARP_WEATHER_FIX=0`).
//! - Uses the baked PLAYER_PED_ID continuation. Capture stays idle until armed.

use std::ffi::{OsStr, c_void};
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::WeatherGlobals;


#[derive(Clone, Copy)]
pub(crate) struct Native {
    pub(crate) rva: usize,
    pub(crate) cells: usize,
}

#[path = "warp.rs"]
pub(crate) mod warp;
pub(crate) use warp::install as install_warp;

pub(crate) const PLAYER_PED_ID: Native = Native { rva: 0x4504480, cells: 0 };
pub(super) const DOES_ENTITY_EXIST: Native = Native { rva: 0x3C07510, cells: 2 };
const GET_VEHICLE_PED_IS_USING: Native = Native { rva: 0x4BF5050, cells: 3 };
pub(super) const GET_ENTITY_COORDS: Native = Native { rva: 0x3C09D00, cells: 3 };
pub(super) const GET_ENTITY_HEADING: Native = Native { rva: 0x3C09ED0, cells: 2 };
pub(super) const GET_GAMEPLAY_CAM_ROT: Native = Native { rva: 0x3CD1FC0, cells: 1 };
const GET_GAMEPLAY_CAM_RELATIVE_PITCH: Native = Native { rva: 0x3CD1F60, cells: 0 };
const GET_GAMEPLAY_CAM_RELATIVE_HEADING: Native = Native { rva: 0x3CD1F00, cells: 0 };
const GET_INTERIOR_FROM_ENTITY: Native = Native { rva: 0x3E85E00, cells: 2 };
pub(super) const GET_INTERIOR_AT_COORDS: Native = Native { rva: 0x3E85D40, cells: 2 };
pub(super) const IS_VALID_INTERIOR: Native = Native { rva: 0x3E8C660, cells: 1 };
const GET_ROOM_KEY_FROM_ENTITY: Native = Native { rva: 0x3E876E0, cells: 2 };
const GET_CLOCK_HOURS: Native = Native { rva: 0x3CD0E10, cells: 0 };
const GET_CLOCK_MINUTES: Native = Native { rva: 0x3CD0E60, cells: 0 };
const GET_CLOCK_SECONDS: Native = Native { rva: 0x3CD0F00, cells: 0 };

static SPOT_CAPTURE_ARMED: AtomicBool = AtomicBool::new(false);
pub(crate) static ORIG_PLAYER_PED_ID: AtomicUsize = AtomicUsize::new(0);
pub(crate) static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static WEATHER_GLOBALS: OnceLock<(WeatherGlobals, usize)> = OnceLock::new();
static LAST_PED_SPOT: Mutex<Option<PedSpot>> = Mutex::new(None);
pub(crate) static DETOUR_INSTALLED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PedSpot {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub heading: f32,
    pub cam_pitch: Option<f32>,
    pub cam_yaw: Option<f32>,
    pub interior_id: i32,
    pub room_key: u32,
    pub in_interior: bool,
    pub in_vehicle: bool,
    pub hour: Option<i32>,
    pub minute: Option<i32>,
    pub second: Option<i32>,
}

#[derive(Clone, Debug, Default)]
pub struct WeatherState {
    pub active_cycle_idx: i32,
    pub active_season_idx: i32,
    pub force_type_idx: i32,
    pub override_type_idx: i32,
    pub script_trans_prev: i32,
    pub script_trans_next: i32,
    pub transition_frac: f32,
    pub freeze_weather: bool,
    pub clock_hms: Option<[i32; 3]>,
}

#[repr(C)]
struct NativeContext {
    args: *mut u64,
    ret: *mut u64,
    argc: i32,
    retc: i32,
}

#[repr(align(16))]
struct Cells([u64; 8]);

type NativeFn = unsafe extern "system" fn(*mut c_void);

pub(crate) unsafe fn call_native(base: usize, native: Native, args: &[u64]) -> Option<[u64; 4]> {
    if base == 0 || native.cells != args.len() || args.len() > 8 {
        return None;
    }
    let addr = if native.rva == PLAYER_PED_ID.rva {
        ORIG_PLAYER_PED_ID.load(Ordering::Acquire)
    } else {
        base.checked_add(native.rva)?
    };
    if addr == 0 {
        return None;
    }
    let mut in_cells = Cells([0; 8]);
    in_cells.0[..args.len()].copy_from_slice(args);
    let mut out_cells = Cells([0; 8]);
    let mut ctx = NativeContext {
        args: in_cells.0.as_mut_ptr(),
        ret: out_cells.0.as_mut_ptr(),
        argc: args.len() as i32,
        retc: 4,
    };
    // SAFETY: verified 1.0.2.1 read-only script native handler called on the script thread inside PLAYER_PED_ID.
    let f: NativeFn = unsafe { std::mem::transmute(addr) };
    unsafe { f((&raw mut ctx).cast()) };
    Some([out_cells.0[0], out_cells.0[1], out_cells.0[2], out_cells.0[3]])
}

pub(crate) fn float_bits(v: f32) -> u64 {
    u64::from(v.to_bits())
}

pub(crate) fn from_vector(cells: [u64; 4]) -> [f32; 3] {
    [cells[0] as u32, (cells[0] >> 32) as u32, cells[1] as u32].map(f32::from_bits)
}

pub(crate) fn vector_cells([x, y, z]: [f32; 3]) -> [u64; 2] {
    [float_bits(x) | (float_bits(y) << 32), float_bits(z)]
}

fn angle_delta(yaw: f32, heading: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (yaw - heading + PI).rem_euclid(TAU) - PI
}

/// Captures read-only player ped coordinates, heading, camera angles, interior/room_key, and clock
/// on the live script thread right after `PLAYER_PED_ID` runs.
#[cold]
#[inline(never)]
pub(super) unsafe fn capture_on_script_thread(base: usize) -> Option<PedSpot> {
    let ped_cells = unsafe { call_native(base, PLAYER_PED_ID, &[]) }?;
    let ped = [ped_cells[0], ped_cells[1]];
    if ped == [0, 0] {
        return None;
    }
    let exists = unsafe { call_native(base, DOES_ENTITY_EXIST, &ped) }?[0] as u32 != 0;
    if !exists {
        return None;
    }
    let veh = unsafe { call_native(base, GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 0]) }
        .is_some_and(|v| [v[0], v[1]] != [0, 0]);
    let [x, y, z] = from_vector(unsafe { call_native(base, GET_ENTITY_COORDS, &[ped[0], ped[1], 0]) }?);
    let heading = f32::from_bits(unsafe { call_native(base, GET_ENTITY_HEADING, &ped) }?[0] as u32);
    if ![x, y, z, heading].into_iter().all(f32::is_finite) {
        return None;
    }
    let cam = unsafe { call_native(base, GET_GAMEPLAY_CAM_ROT, &[2]) }.map(from_vector);
    let fallback_yaw = cam.map(|v| angle_delta(v[2], heading));
    let read_angle = |native: Native, fallback: Option<f32>| -> Option<f32> {
        unsafe { call_native(base, native, &[]) }
            .map(|r| f32::from_bits(r[0] as u32))
            .filter(|v| v.is_finite())
            .or_else(|| fallback.filter(|v| v.is_finite()))
    };
    let cam_yaw = read_angle(GET_GAMEPLAY_CAM_RELATIVE_HEADING, fallback_yaw);
    let cam_pitch = read_angle(GET_GAMEPLAY_CAM_RELATIVE_PITCH, cam.map(|v| v[0]));
    let mut interior_id = unsafe { call_native(base, GET_INTERIOR_FROM_ENTITY, &ped) }
        .map_or(0, |r| r[0] as i32);
    if interior_id == 0
        && let Some(r) = unsafe { call_native(base, GET_INTERIOR_AT_COORDS, &vector_cells([x, y, z])) }
    {
        let cand = r[0] as i32;
        if cand != 0
            && unsafe { call_native(base, IS_VALID_INTERIOR, &[cand as u64]) }
                .is_some_and(|v| v[0] as u32 != 0)
        {
            interior_id = cand;
        }
    }
    let room_key = unsafe { call_native(base, GET_ROOM_KEY_FROM_ENTITY, &ped) }
        .map_or(0, |r| r[0] as u32);
    let hour = unsafe { call_native(base, GET_CLOCK_HOURS, &[]) }.map(|r| r[0] as i32);
    let minute = unsafe { call_native(base, GET_CLOCK_MINUTES, &[]) }.map(|r| r[0] as i32);
    let second = unsafe { call_native(base, GET_CLOCK_SECONDS, &[]) }.map(|r| r[0] as i32);

    Some(PedSpot {
        x,
        y,
        z,
        heading,
        cam_pitch,
        cam_yaw,
        interior_id,
        room_key,
        in_interior: interior_id != 0,
        in_vehicle: veh,
        hour,
        minute,
        second,
    })
}

static QA_PED_LAST_QPC: AtomicU64 = AtomicU64::new(0);
static QA_PED_POLLING: AtomicBool = AtomicBool::new(false);
const QA_PED_POLL_US: u64 = 200_000;

#[cold]
#[inline(never)]
unsafe fn publish_qa_remote_ped(base: usize, now_qpc: u64) {
    if let Some(spot) = unsafe { capture_on_script_thread(base) } {
        larp_gpu::qa_remote::set_ped_state(
            spot.x,
            spot.y,
            spot.z,
            spot.heading,
            spot.in_vehicle,
            spot.interior_id.max(0) as u32,
            spot.room_key,
        );
        if let (Some(h), Some(m), Some(s)) = (spot.hour, spot.minute, spot.second) {
            larp_gpu::qa_remote::set_clock(h.max(0) as u32, m.max(0) as u32, s.max(0) as u32);
        }
    } else if let Some(w) = read_weather_globals() && let Some([h, m, s]) = w.clock_hms {
        larp_gpu::qa_remote::set_clock(h.max(0) as u32, m.max(0) as u32, s.max(0) as u32);
    }
    if let Some(cam) = crate::hooks::latest_camera() {
        larp_gpu::qa_remote::publish_camera_pos(
            cam.matrix[3][0],
            cam.matrix[3][1],
            cam.matrix[3][2],
            cam.fov_degrees,
            now_qpc,
        );
    }
}

static EXTERNAL_PED_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Replace the script-thread handler and return the baked continuation (zero before binding).
/// The mod owns forwarding and must keep its code loaded until in-flight calls finish.
#[unsafe(no_mangle)]
pub extern "win64" fn nvi_register_ped_hook_v1(
    cb: Option<extern "win64" fn(*mut std::ffi::c_void)>,
) -> usize {
    EXTERNAL_PED_HOOK.store(cb.map_or(0, |f| f as usize), Ordering::Release);
    ORIG_PLAYER_PED_ID.load(Ordering::Acquire)
}

pub(crate) fn start_route(base: usize) {
    crate::bench_route::init();
    if !crate::bench_route::active() {
        return;
    }
    if base == 0 || ORIG_PLAYER_PED_ID.load(Ordering::Acquire) == 0 {
        crate::bench_route::mark_error("PLAYER_PED_ID is not bound");
        return;
    }
    TITLE_BASE.store(base, Ordering::Release);
}

unsafe fn is_script_call(ctx: *mut c_void) -> bool {
    !ctx.is_null() && unsafe { (*ctx.cast::<NativeContext>()).argc } >= 0
}

unsafe fn step_route(ctx: *mut c_void) {
    if warp::pending() && unsafe { is_script_call(ctx) } {
        unsafe { warp::step() };
    }
    if crate::bench_route::active() && unsafe { is_script_call(ctx) } {
        crate::bench_route::on_script_tick(TITLE_BASE.load(Ordering::Acquire));
    }
}

pub(crate) unsafe extern "system" fn player_ped_id_detour(ctx: *mut c_void) {
    let ext = EXTERNAL_PED_HOOK.load(Ordering::Acquire);
    if ext != 0 {
        // SAFETY: registration publishes a function pointer of exactly this type.
        let callback: extern "win64" fn(*mut c_void) = unsafe { std::mem::transmute(ext) };
        callback(ctx);
        unsafe { step_route(ctx) };
        return;
    }
    let orig = ORIG_PLAYER_PED_ID.load(Ordering::Relaxed);
    if orig != 0 {
        let f: NativeFn = unsafe { std::mem::transmute(orig) };
        unsafe { f(ctx) };
    }
    // Single relaxed load when idle (~1 ns); only captures when `Ctrl+F12` arms the flag.
    if SPOT_CAPTURE_ARMED.load(Ordering::Relaxed)
        && SPOT_CAPTURE_ARMED.swap(false, Ordering::AcqRel)
    {
        let base = TITLE_BASE.load(Ordering::Acquire);
        if base != 0
            && let Some(spot) = unsafe { capture_on_script_thread(base) }
        {
            *LAST_PED_SPOT.lock().unwrap_or_else(|e| e.into_inner()) = Some(spot);
        }
    }
    unsafe { step_route(ctx) };
    if larp_gpu::qa_remote::enabled() {
        let base = TITLE_BASE.load(Ordering::Acquire);
        // SAFETY: this is a live PLAYER_PED_ID call unless it is a null or negative-argc probe.
        if base == 0 || !unsafe { is_script_call(ctx) } {
            return;
        }
        let now_qpc = larp_core::flight::qpc_now();
        let prev = QA_PED_LAST_QPC.load(Ordering::Relaxed);
        let due = prev == 0
            || larp_core::flight::qpc_to_us(now_qpc.saturating_sub(prev), larp_core::flight::qpc_freq())
                >= QA_PED_POLL_US;
        if due && QA_PED_POLLING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            QA_PED_LAST_QPC.store(now_qpc, Ordering::Relaxed);
            // SAFETY: the original call returned on the script thread and the baked continuation is bound.
            unsafe { publish_qa_remote_ped(base, now_qpc) };
            QA_PED_POLLING.store(false, Ordering::Release);
        }
    }
}

const STANDALONE_MOD: &str = "spawn_spot.dll";

fn spawn_spot_hook_disabled(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
}

fn should_install_ped_detour(
    bench_mode: bool,
    opt_out: bool,
    auto_warp: Option<&OsStr>,
    standalone_mod: bool,
) -> bool {
    !bench_mode && !opt_out && !auto_warp.is_some_and(|value| !value.is_empty()) && !standalone_mod
}

fn standalone_mod_loaded() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        // SAFETY: The macro supplies a NUL-terminated UTF-16 name. We only test for presence.
        !unsafe { GetModuleHandleW(windows_sys::w!("spawn_spot.dll")) }.is_null()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub(crate) fn ped_detour_allowed(deferred_mods: &crate::mods::DeferredMods) -> bool {
    // Bench mode depends only on the keys, including when the values are empty.
    let bench_mode = larp_gpu::overlay::ingame::bench_mode(
        std::env::vars_os()
            .filter_map(|(key, _)| key.into_string().ok().map(|key| (key, String::new()))),
    );
    let opt_out = std::env::var("LARP_NO_SPAWN_SPOT_HOOK")
        .is_ok_and(|value| spawn_spot_hook_disabled(&value));
    let auto_warp = std::env::var_os("LARP_SPAWN_SPOT");
    // Title-patching mods are planned before run() and loaded after the engine's image writes.
    let standalone_mod = standalone_mod_loaded() || deferred_mods.contains_library(STANDALONE_MOD);
    let install = should_install_ped_detour(bench_mode, opt_out, auto_warp.as_deref(), standalone_mod);
    if !install {
        tracing::info!(
            bench_mode,
            LARP_NO_SPAWN_SPOT_HOOK = opt_out,
            LARP_SPAWN_SPOT = auto_warp.is_some_and(|value| !value.is_empty()),
            spawn_spot_dll = standalone_mod,
            "spawn_spot: built-in PLAYER_PED_ID capture disabled"
        );
    }
    install
}

pub(super) fn read_weather_globals() -> Option<WeatherState> {
    let &(g, base) = WEATHER_GLOBALS.get()?;
    if base == 0 {
        return None;
    }
    // SAFETY: verified 1.0.2.1 global offsets in mapped title image (read-only volatile loads).
    unsafe {
        let active_cycle_idx = ((base + g.active_cycle_idx) as *const i32).read_volatile();
        let active_season_idx = ((base + g.active_season_idx) as *const i32).read_volatile();
        let force_type_idx = ((base + g.force_type_idx) as *const i32).read_volatile();
        let override_type_idx = ((base + g.override_type_idx) as *const i32).read_volatile();
        let script_trans_prev = ((base + g.script_trans_prev) as *const i32).read_volatile();
        let script_trans_next = ((base + g.script_trans_next) as *const i32).read_volatile();
        let transition_frac = ((base + g.transition_frac) as *const f32).read_volatile();
        let freeze_weather = ((base + g.freeze_weather) as *const u8).read_volatile() != 0;
        let h = ((base + g.clock) as *const i32).read_volatile();
        let m = ((base + g.clock + 4) as *const i32).read_volatile();
        let s = ((base + g.clock + 8) as *const i32).read_volatile();
        let clock_hms = ((0..24).contains(&h) && (0..60).contains(&m) && (0..60).contains(&s)).then_some([h, m, s]);
        Some(WeatherState {
            active_cycle_idx,
            active_season_idx,
            force_type_idx,
            override_type_idx,
            script_trans_prev,
            script_trans_next,
            transition_frac: if transition_frac.is_finite() { transition_frac } else { 0.0 },
            freeze_weather,
            clock_hms,
        })
    }
}

/// Callback invoked on the `larp-bug-bundle` background thread when `Ctrl+F12` fires.
pub(crate) fn capture_for_bundle() -> Option<(String, Option<String>)> {
    let ped = if DETOUR_INSTALLED.load(Ordering::Acquire) {
        *LAST_PED_SPOT.lock().unwrap_or_else(|e| e.into_inner()) = None;
        SPOT_CAPTURE_ARMED.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_millis(160);
        loop {
            if let Some(spot) = LAST_PED_SPOT.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                break Some(spot);
            }
            if Instant::now() >= deadline {
                SPOT_CAPTURE_ARMED.store(false, Ordering::Release);
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    } else {
        None
    };

    let camera = crate::hooks::latest_camera();
    let weather = read_weather_globals();

    if ped.is_none() && camera.is_none() && weather.is_none() {
        // Unknown build with no native signals: return None so bug_bundle falls back to mods/spawn_spot.json.
        return None;
    }

    let env_line = ped.as_ref().map(format_larp_spawn_spot_env);
    let json = format_spawn_spot_json(ped.as_ref(), camera.as_ref(), weather.as_ref(), env_line.as_deref());
    Some((json, env_line))
}

/// Exact copy-paste `LARP_SPAWN_SPOT=x,y,z,heading,cam_pitch,room_key_hex` line compatible with `spawn-spot-mod`.
pub fn format_larp_spawn_spot_env(ped: &PedSpot) -> String {
    let pitch = ped.cam_pitch.unwrap_or(0.0);
    format!(
        "LARP_SPAWN_SPOT={:.3},{:.3},{:.3},{:.4},{:.4},0x{:08x}",
        ped.x, ped.y, ped.z, ped.heading, pitch, ped.room_key
    )
}

pub fn format_spawn_spot_json(
    ped: Option<&PedSpot>,
    camera: Option<&larp_hle::dlssfg::Camera>,
    weather: Option<&WeatherState>,
    env_line: Option<&str>,
) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"source\": \"native\",");
    if let Some(p) = ped {
        let _ = writeln!(out, "  \"ped\": {{");
        let _ = writeln!(out, "    \"x\": {:.4}, \"y\": {:.4}, \"z\": {:.4},", p.x, p.y, p.z);
        let _ = writeln!(out, "    \"heading\": {:.5},", p.heading);
        let _ = writeln!(
            out,
            "    \"cam_pitch\": {}, \"cam_yaw\": {},",
            opt_f32(p.cam_pitch),
            opt_f32(p.cam_yaw)
        );
        let _ = writeln!(
            out,
            "    \"interior_id\": {}, \"room_key\": {}, \"room_key_hex\": \"0x{:08x}\", \"in_interior\": {}, \"in_vehicle\": {}",
            p.interior_id, p.room_key, p.room_key, p.in_interior, p.in_vehicle
        );
        let _ = writeln!(out, "  }},");
    } else {
        let _ = writeln!(out, "  \"ped\": null,");
    }
    if let Some(c) = camera {
        let _ = writeln!(out, "  \"camera\": {{");
        let _ = write!(out, "    \"matrix\": [");
        for (ri, row) in c.matrix.iter().enumerate() {
            if ri > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "[{:.6}, {:.6}, {:.6}, {:.6}]", row[0], row[1], row[2], row[3]);
        }
        let _ = writeln!(out, "],");
        let _ = writeln!(
            out,
            "    \"near\": {:.6}, \"far\": {:.6}, \"fov_degrees\": {:.4}, \"aspect\": {:.6}",
            c.near, c.far, c.fov_degrees, c.aspect
        );
        let _ = writeln!(out, "  }},");
    } else {
        let _ = writeln!(out, "  \"camera\": null,");
    }
    let clock = ped
        .and_then(|p| Some([p.hour?, p.minute?, p.second?]))
        .or_else(|| weather.and_then(|w| w.clock_hms));
    if let Some([h, m, s]) = clock {
        let _ = writeln!(
            out,
            "  \"clock\": {{\"hour\": {h}, \"minute\": {m}, \"second\": {s}, \"formatted\": \"{h:02}:{m:02}:{s:02}\"}},",
        );
    } else {
        let _ = writeln!(out, "  \"clock\": null,");
    }
    if let Some(w) = weather {
        let _ = writeln!(
            out,
            "  \"weather\": {{\"active_cycle_idx\": {}, \"active_season_idx\": {}, \"force_type_idx\": {}, \"override_type_idx\": {}, \"script_trans_prev\": {}, \"script_trans_next\": {}, \"transition_frac\": {:.4}, \"freeze_weather\": {}}},",
            w.active_cycle_idx,
            w.active_season_idx,
            w.force_type_idx,
            w.override_type_idx,
            w.script_trans_prev,
            w.script_trans_next,
            w.transition_frac,
            w.freeze_weather
        );
    } else {
        let _ = writeln!(out, "  \"weather\": null,");
    }
    if let Some(line) = env_line {
        let _ = writeln!(out, "  \"larp_spawn_spot\": \"{line}\"");
    } else {
        let _ = writeln!(out, "  \"larp_spawn_spot\": null");
    }
    let _ = writeln!(out, "}}");
    out
}

fn opt_f32(v: Option<f32>) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(|| "null".to_owned(), |x| format!("{x:.5}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    static PED_HOOK: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct FakeTitle {
        frame: u64,
        frame_reads: usize,
        coord: [u64; 2],
        rot: [u64; 2],
        visited: Vec<[f32; 3]>,
        clocks: Vec<[u64; 3]>,
        weathers: Vec<u32>,
        warp: Option<FakeWarp>,
    }

    #[derive(Default)]
    pub(super) struct FakeWarp {
        pub loading: bool,
        pub faded_in: bool,
        pub ped: [u64; 2],
        pub ped_exists: bool,
        pub ped_pos: [f32; 3],
        pub destination: [f32; 3],
        pub placements: usize,
        pub interior: u64,
        pub interior_ready: bool,
        pub collision_ready: bool,
        pub cam_rendering: bool,
        pub cam_pos: Option<[f32; 3]>,
        pub cam_rot: Option<[f32; 3]>,
        pub create_cam_order: Option<u64>,
        pub gameplay_cut: Option<[u64; 2]>,
        pub room: u32,
    }

    static TITLE: Mutex<Option<FakeTitle>> = Mutex::new(None);
    const CAMERA: u64 = 7;
    const TITLE_NATIVES: &[usize] = &[
        0x4504480, 0x3CD48C0, 0x3CCFEE0, 0x3CD64A0, 0x3CD6540, 0x3CD67E0, 0x3CD5EE0, 0x3CD00E0, 0x446A220, 0x445C750,
        0x3C08A00, 0x3CD69A0, 0x3E920D0, 0x3CD2F10, 0x3E85700, 0x4468FF0, 0x3CD0250, 0x3CD3AE0, 0x3CD3BA0, 0x3CD0CA0,
        0x3CCE040, 0x3CD4260, 0x3C07510, 0x3C0DE10, 0x3C09D00, 0x3C09ED0, 0x3C136D0, 0x3C13B80,
        0x4469E80, 0x3E85D40, 0x3E8C660, 0x3E8E980, 0x3E8BDF0, 0x3C0CEC0, 0x3E84810,
        0x4BF5050, 0x3CD1FC0, 0x3CD1F60, 0x3CD1F00, 0x3E85E00, 0x3E876E0, 0x3CD0E10, 0x3CD0E60, 0x3CD0F00, 0x3CD0020,
    ];

    unsafe extern "system" fn title_native(ctx: *mut NativeContext, rva: usize) {
        let ctx = unsafe { &*ctx };
        let args = unsafe { std::slice::from_raw_parts(ctx.args, ctx.argc as usize) };
        let mut title = TITLE.lock().unwrap();
        let title = title.as_mut().unwrap();
        let warp_answer = title.warp.as_mut().and_then(|warp| {
            Some(match rva {
                0x3CCE040 => [u64::from(warp.loading), 0],
                0x3CD48C0 => [u64::from(warp.faded_in), 0],
                0x4504480 => warp.ped,
                0x3C07510 => [u64::from(warp.ped_exists && args == warp.ped), 0],
                0x3C09D00 => vector_cells(warp.ped_pos),
                0x3C136D0 => {
                    warp.ped_pos = from_vector([args[2], args[3], 0, 0]);
                    warp.placements += 1;
                    [0, 0]
                }
                0x3E85D40 | 0x3E85E00 => [warp.interior, 0],
                0x3E8BDF0 => [u64::from(warp.interior_ready), 0],
                0x3C0CEC0 => [u64::from(warp.collision_ready && args == vector_cells(warp.destination)), 0],
                0x3CD2F10 => warp.cam_pos.map(vector_cells)?,
                0x3CD3BA0 | 0x3CD4260 => [u64::from(warp.cam_rendering), 0],
                0x3CD0020 => {
                    warp.gameplay_cut = Some([args[0], args[1]]);
                    [0, 0]
                }
                0x3CD0CA0 => warp.cam_rot.map_or_else(|| {
                    let [pitch, roll, yaw] = from_vector([title.rot[0], title.rot[1], 0, 0]);
                    let pitch_cos = pitch.cos();
                    vector_cells([
                        pitch.sin().asin(),
                        (roll.sin() * pitch_cos).atan2(roll.cos() * pitch_cos),
                        (yaw.sin() * pitch_cos).atan2(yaw.cos() * pitch_cos),
                    ])
                }, vector_cells),
                0x3CD1FC0 => warp.cam_rot.map(vector_cells)?,
                0x3E876E0 => [u64::from(warp.room), 0],
                _ => return None,
            })
        });
        let answer = warp_answer.unwrap_or_else(|| match rva {
            0x4504480 => [1, 1],
            0x3CCFEE0 => {
                if let Some(warp) = &mut title.warp {
                    warp.create_cam_order = Some(args[7]);
                }
                (title.coord, title.rot) = ([args[1], args[2]], [args[3], args[4]]);
                [CAMERA, 0]
            }
            0x3CD6540 => {
                assert_eq!(args[0], CAMERA);
                title.coord = [args[1], args[2]];
                title.visited.push(from_vector([args[1], args[2], 0, 0]));
                [0, 0]
            }
            0x3CD67E0 => {
                assert_eq!(args[0], CAMERA);
                title.rot = [args[1], args[2]];
                [0, 0]
            }
            0x3CD69A0 => {
                title.clocks.push([args[0], args[1], args[2]]);
                [0, 0]
            }
            0x3E920D0 => {
                title.weathers.push(args[0] as u32);
                [0, 0]
            }
            0x3CD2F10 => title.coord,
            0x3CD0CA0 => title.rot,
            0x3E85700 => {
                title.frame_reads += 1;
                [title.frame, 0]
            }
            0x4468FF0 => [5, 0],
            _ => [1, 0],
        });
        unsafe { ctx.ret.cast::<[u64; 2]>().write_unaligned(answer) };
    }

    fn fake_title_image() -> usize {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        let access = PAGE_EXECUTE_READWRITE;
        let image_bytes = TITLE_NATIVES.iter().max().unwrap() + 4096;
        let base = unsafe { VirtualAlloc(std::ptr::null(), image_bytes, MEM_RESERVE | MEM_COMMIT, access) } as usize;
        assert_ne!(base, 0);
        for &rva in TITLE_NATIVES {
            let mut code = vec![0xba];
            code.extend((rva as u32).to_le_bytes());
            code.extend([0x48, 0xb8]);
            code.extend((title_native as *const () as u64).to_le_bytes());
            code.extend([0xff, 0xe0]);
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (base + rva) as *mut u8, code.len()) };
        }
        base
    }

    pub(super) fn with_fake_warp(run: impl FnOnce(usize)) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let _hook = PED_HOOK.lock().unwrap_or_else(|error| error.into_inner());
        let base = fake_title_image();
        let prev = ORIG_PLAYER_PED_ID.swap(base + PLAYER_PED_ID.rva, Ordering::AcqRel);
        *TITLE.lock().unwrap() = Some(FakeTitle { warp: Some(FakeWarp::default()), ..FakeTitle::default() });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(base)));
        ORIG_PLAYER_PED_ID.store(prev, Ordering::Release);
        TITLE.lock().unwrap().take();
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        if let Err(error) = result {
            std::panic::resume_unwind(error);
        }
    }

    pub(super) fn fake_warp_frame(update: impl FnOnce(&mut FakeWarp)) {
        let mut title = TITLE.lock().unwrap();
        let title = title.as_mut().unwrap();
        title.frame += 1;
        update(title.warp.as_mut().unwrap());
    }

    fn script_calls_player_ped_id(argc: i32) {
        let mut args = Cells([0; 8]);
        let mut ret = Cells([0; 8]);
        let mut ctx = NativeContext { args: args.0.as_mut_ptr(), ret: ret.0.as_mut_ptr(), argc, retc: 4 };
        unsafe { player_ped_id_detour((&raw mut ctx).cast()) };
    }

    extern "win64" fn forwarding_mod(ctx: *mut c_void) {
        if unsafe { is_script_call(ctx) } {
            let original: extern "win64" fn(*mut c_void) =
                unsafe { std::mem::transmute(ORIG_PLAYER_PED_ID.load(Ordering::Acquire)) };
            original(ctx);
        }
    }

    #[test]
    fn the_weather_route_flies_every_zone_with_and_without_a_ped_mod() {
        use larp_weather::brain::hash::{CLEAR, RAIN, THUNDERSTORM};

        let _hook = PED_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let _route = crate::bench_route::ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let text = format!("fixed_dt 0.25\n{}", include_str!("../bench_route/stability_weather_night_v1.route"));
        let route = crate::bench_route::parse_route(&text).unwrap();
        let path = std::env::temp_dir().join(format!("native-route-{}.route", std::process::id()));
        std::fs::write(&path, text).unwrap();
        unsafe { std::env::set_var("LARP_BENCH_ROUTE", &path) };
        let base = fake_title_image();
        for ped_mod in [None, Some(forwarding_mod as extern "win64" fn(*mut c_void))] {
            *TITLE.lock().unwrap() = Some(FakeTitle::default());
            ORIG_PLAYER_PED_ID.store(base + PLAYER_PED_ID.rva, Ordering::Release);
            nvi_register_ped_hook_v1(ped_mod);
            start_route(base);
            assert!(crate::bench_route::active());
            if ped_mod.is_some() {
                script_calls_player_ped_id(-1);
                assert_eq!(TITLE.lock().unwrap().as_ref().unwrap().frame_reads, 0);
            }
            for frame in 1..2000 {
                TITLE.lock().unwrap().as_mut().unwrap().frame = frame;
                script_calls_player_ped_id(0);
            }
            assert!(!crate::bench_route::active());
            assert_eq!(larp_gpu::qa_remote::route_phase(), larp_gpu::qa_remote::ROUTE_DONE);
            let title = TITLE.lock().unwrap().take().unwrap();
            let (noon, night, dawn, late) = ([12, 0, 0], [21, 30, 0], [5, 0, 0], [22, 30, 0]);
            assert_eq!(title.clocks, [noon, noon, night, noon, dawn, night, noon, night, dawn, late]);
            let (rain, storm, clear) = (RAIN, THUNDERSTORM, CLEAR);
            assert_eq!(title.weathers, [rain, rain, storm, rain, clear, storm, rain, storm, clear, rain]);
            let mut visited = title.visited.iter();
            for key in route.zones.iter().flat_map(|zone| [zone.points[0], zone.points[zone.points.len() - 1]]) {
                let near = |at: &[f32; 3]| at.iter().zip(&key[1..4]).all(|(a, b)| (a - b).abs() < 1e-2);
                assert!(visited.any(near), "{key:?}");
            }
        }
        nvi_register_ped_hook_v1(None);
        ORIG_PLAYER_PED_ID.store(0, Ordering::Release);
        TITLE_BASE.store(0, Ordering::Release);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn ped_hook_register_dispatch_unregister() {
        let _hook = PED_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let _route = crate::bench_route::ROUTE_GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        extern "win64" fn original(ctx: *mut c_void) {
            unsafe { *ctx.cast::<u32>() += 1 };
        }
        extern "win64" fn external(ctx: *mut c_void) {
            unsafe { *ctx.cast::<u32>() += 10 };
        }
        let mut count = 0u32;
        let ctx = std::ptr::addr_of_mut!(count).cast();
        assert_eq!(nvi_register_ped_hook_v1(None), 0);
        let orig = original as *const () as usize;
        ORIG_PLAYER_PED_ID.store(orig, Ordering::Release);
        let trampoline = nvi_register_ped_hook_v1(Some(external));
        assert_eq!(trampoline, orig);
        unsafe { player_ped_id_detour(ctx) };
        assert_eq!(count, 10);
        let forward: extern "win64" fn(*mut c_void) = unsafe { std::mem::transmute(trampoline) };
        forward(ctx);
        assert_eq!(count, 11);
        assert_eq!(nvi_register_ped_hook_v1(None), orig);
        unsafe { player_ped_id_detour(ctx) };
        assert_eq!(count, 12);
        ORIG_PLAYER_PED_ID.store(0, Ordering::Release);
    }

    #[test]
    fn spawn_spot_json_and_env_line_match_schema() {
        let ped = PedSpot {
            x: 123.456,
            y: -456.789,
            z: 18.25,
            heading: 1.5708,
            cam_pitch: Some(-0.125),
            cam_yaw: Some(0.25),
            interior_id: 42,
            room_key: 0xdead_beef,
            in_interior: true,
            in_vehicle: false,
            hour: Some(17),
            minute: Some(45),
            second: Some(12),
        };
        let cam = larp_hle::dlssfg::Camera {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [123.456, -456.789, 19.0, 1.0],
            ],
            near: 0.15,
            far: 10000.0,
            fov_degrees: 55.0,
            aspect: 16.0 / 9.0,
        };
        let weather = WeatherState {
            active_cycle_idx: 2,
            active_season_idx: 1,
            force_type_idx: -1,
            override_type_idx: -1,
            script_trans_prev: 3,
            script_trans_next: 5,
            transition_frac: 0.35,
            freeze_weather: false,
            clock_hms: Some([17, 45, 12]),
        };
        let env_line = format_larp_spawn_spot_env(&ped);
        assert_eq!(env_line, "LARP_SPAWN_SPOT=123.456,-456.789,18.250,1.5708,-0.1250,0xdeadbeef");
        let json = format_spawn_spot_json(Some(&ped), Some(&cam), Some(&weather), Some(&env_line));
        assert!(json.contains("\"source\": \"native\""));
        assert!(json.contains("\"room_key_hex\": \"0xdeadbeef\""));
        assert!(json.contains("\"fov_degrees\": 55.0000"));
        assert!(json.contains("\"formatted\": \"17:45:12\""));
        assert!(json.contains("\"transition_frac\": 0.3500"));
        assert!(json.contains("\"larp_spawn_spot\": \"LARP_SPAWN_SPOT=123.456,-456.789,18.250,1.5708,-0.1250,0xdeadbeef\"\n}\n"));
        for private in ["play_runner", "benchmark_runner", "tooling/", "python", "--build"] {
            assert!(!json.contains(private), "{private} leaked into spawn_spot.json");
        }
        let bare = format_spawn_spot_json(Some(&ped), None, None, None);
        assert!(bare.ends_with("  \"larp_spawn_spot\": null\n}\n"));
        assert!(!bare.contains("play_runner"));
    }

    #[test]
    fn ped_detour_installs_for_interactive_play() {
        assert!(should_install_ped_detour(false, false, None, false));
        assert!(should_install_ped_detour(false, false, Some(OsStr::new("")), false));
    }

    #[test]
    fn ped_detour_yields_for_bench_mode() {
        for key in ["LARP_BENCH_SCENE", "LARP_BENCH_CUSTOM", "LARP_INPUT_SCRIPT"] {
            let bench_mode = larp_gpu::overlay::ingame::bench_mode([(key.to_owned(), String::new())]);
            assert!(!should_install_ped_detour(bench_mode, false, None, false), "{key}");
        }
    }

    #[test]
    fn ped_detour_yields_for_explicit_opt_out() {
        for value in ["1", "true", "on", "yes", " YeS "] {
            assert!(
                !should_install_ped_detour(false, spawn_spot_hook_disabled(value), None, false),
                "{value}"
            );
        }
        for value in ["", "0", "false", "off", "no", "other"] {
            assert!(
                should_install_ped_detour(false, spawn_spot_hook_disabled(value), None, false),
                "{value}"
            );
        }
    }

    #[test]
    fn ped_detour_yields_for_auto_warp() {
        assert!(!should_install_ped_detour(false, false, Some(OsStr::new("1,2,3")), false));
    }

    #[test]
    fn ped_detour_yields_for_standalone_mod() {
        assert!(!should_install_ped_detour(false, false, None, true));
    }

}
