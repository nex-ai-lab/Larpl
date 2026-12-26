//! Darner-style shared-memory QA state block (`LARP_QA_REMOTE`).
//!
//! Opt-in via `LARP_QA_REMOTE`:
//! - Unset, empty, `0`, `false`, or `off`: completely dormant (single `OnceLock` check, zero overhead).
//! - `1`, `true`, or `on`: maps `Local\LarpQaRemoteV1_<pid>`.
//! - Any other string: maps that exact Win32 file-mapping name.
//!
//! Layout is a fixed 4096-byte (`0x1000`) little-endian `#[repr(C)]` page guarded by a Boehm
//! seqlock at offset `0x10`. External Python/C++ readers open the mapping read-only
//! (`FILE_MAP_READ`), spin while `seq == 0 || (seq & 1) != 0`, read with Acquire barriers,
//! and verify `s1 == s2`.
//!
//! Neither `LARP_QA_REMOTE` nor `LARP_BENCH_ROUTE` triggers `overlay::ingame::bench_mode()`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use larp_ingame_ui::GamePauseState;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    PAGE_READWRITE, UnmapViewOfFile,
};

pub const QA_REMOTE_MAGIC: [u8; 4] = *b"LRQA";
pub const QA_REMOTE_VERSION: u32 = 1;
pub const QA_REMOTE_SIZE: u32 = 4096;

/// `screen_state` enum values (`0x40`).
pub const SCREEN_BOOT: u32 = 0;
pub const SCREEN_PREWARM: u32 = 1;
pub const SCREEN_BINK: u32 = 2;
pub const SCREEN_LOADING: u32 = 3;
pub const SCREEN_FRONTEND: u32 = 4;
pub const SCREEN_PLAYING: u32 = 5;
pub const SCREEN_NATIVE_PAUSE: u32 = 6;
pub const SCREEN_CUTSCENE: u32 = 7;

/// `flags` bitmask (`0x44`).
pub const FLAG_WINDOW_FOCUSED: u32 = 1 << 0;
pub const FLAG_WORLD_ENTERED: u32 = 1 << 1;
pub const FLAG_GAMEPLAY_READY: u32 = 1 << 2;
pub const FLAG_MENU_ACCEPT_WINDOW: u32 = 1 << 3;
pub const FLAG_OVERLAY_F10_OPEN: u32 = 1 << 4;
pub const FLAG_PREWARM_ACTIVE: u32 = 1 << 5;
pub const FLAG_BINK_ACTIVE: u32 = 1 << 6;
pub const FLAG_HDR_ACTIVE: u32 = 1 << 7;
pub const FLAG_VRR_ACTIVE: u32 = 1 << 8;
pub const FLAG_RR_ACTIVE: u32 = 1 << 9;
pub const FLAG_IN_VEHICLE: u32 = 1 << 10;

/// `display_mode` enum values (`0x6C`).
pub const DISPLAY_BORDERLESS: u32 = 0;
pub const DISPLAY_FULLSCREEN: u32 = 1;
pub const DISPLAY_WINDOWED: u32 = 2;

/// `upscaler_id` enum values (`0x90`).
pub const UPSCALER_NATIVE: u32 = 0;
pub const UPSCALER_DLSS_SR: u32 = 1;
pub const UPSCALER_DLSS_RR: u32 = 2;
pub const UPSCALER_FSR: u32 = 3;
pub const UPSCALER_XESS: u32 = 4;
pub const UPSCALER_DITTOSR: u32 = 5;

/// `fg_backend` enum values (`0x98`).
pub const FG_BACKEND_OFF: u32 = 0;
pub const FG_BACKEND_STREAMLINE: u32 = 1;
pub const FG_BACKEND_XEFG: u32 = 2;
pub const FG_BACKEND_NATIVE: u32 = 3;

/// `fg_health` enum values (`0x9C`).
pub const FG_HEALTH_OFF: u32 = 0;
pub const FG_HEALTH_ACTIVE: u32 = 1;
pub const FG_HEALTH_PAUSED: u32 = 2;
pub const FG_HEALTH_FALLBACK: u32 = 3;

/// `route_phase` enum values (`0x110`).
pub const ROUTE_IDLE: u32 = 0;
pub const ROUTE_WAIT_WORLD: u32 = 1;
pub const ROUTE_SETTLE: u32 = 2;
pub const ROUTE_FLY: u32 = 3;
pub const ROUTE_DONE: u32 = 4;
pub const ROUTE_ERROR: u32 = 5;

/// `mvf_last_flags` bitmask (`0x144`) published by `crate::mv_flicker`.
pub const MVF_FLAG_ABA_BRIGHT: u32 = 1 << 0;
pub const MVF_FLAG_ABA_DARK: u32 = 1 << 1;
pub const MVF_FLAG_ABA_CHROMA: u32 = 1 << 2;
pub const MVF_FLAG_ABBA_2F: u32 = 1 << 3;
pub const MVF_FLAG_NAN_INF: u32 = 1 << 4;
pub const MVF_FLAG_BLACK_FRAME: u32 = 1 << 5;
pub const MVF_FLAG_FLAT_FRAME: u32 = 1 << 6;
pub const MVF_FLAG_HDR_IN_NAN: u32 = 1 << 7;
pub const MVF_FLAG_HDR_OUT_NAN: u32 = 1 << 8;
pub const MVF_FLAG_MV_MISSING: u32 = 1 << 9;
pub const MVF_FLAG_MV_BROKEN: u32 = 1 << 10;
pub const MVF_FLAG_FIREFLY: u32 = 1 << 11;

const MIN_GAMEPLAY_DRAWS: u64 = 500;
/// Throttle expensive OS/DXGI memory & display queries to ~8 Hz (125 ms).
const SLOW_QUERY_INTERVAL_US: u64 = 125_000;
/// Consider Bink active for 500 ms after the most recent decode call increment.
const BINK_ACTIVE_WINDOW_US: u64 = 500_000;

/// Fixed 4096-byte (`0x1000`) little-endian shared-memory state block.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LarpQaRemoteV1 {
    pub magic: [u8; 4],                // 0x00
    pub version: u32,                  // 0x04
    pub size_bytes: u32,               // 0x08
    pub pid: u32,                      // 0x0C
    pub seq: u64,                      // 0x10
    pub qpc: u64,                      // 0x18
    pub qpc_freq: u64,                 // 0x20
    pub frame: u64,                    // 0x28
    pub present_seq: u64,              // 0x30
    pub unix_ms: u64,                  // 0x38
    pub screen_state: u32,             // 0x40
    pub flags: u32,                    // 0x44
    pub hwnd: u64,                     // 0x48
    pub client_w: u32,                 // 0x50
    pub client_h: u32,                 // 0x54
    pub render_w: u32,                 // 0x58
    pub render_h: u32,                 // 0x5C
    pub prewarm_made: u32,             // 0x60
    pub prewarm_of: u32,               // 0x64
    pub refresh_hz: u32,               // 0x68
    pub display_mode: u32,             // 0x6C
    pub inbox_seq: u64,                // 0x70
    pub reset_done_gen: u64,           // 0x78
    pub frame_draws: u32,              // 0x80
    pub dropped_total: u32,            // 0x84
    pub pso_making: u32,               // 0x88
    pub steady_streak_frames: u32,     // 0x8C
    pub upscaler_id: u32,              // 0x90
    pub upscaler_scale: f32,           // 0x94
    pub fg_backend: u32,               // 0x98
    pub fg_health: u32,                // 0x9C
    pub fg_shown_per_frame: u32,       // 0xA0
    pub rr_fallbacks: u32,             // 0xA4
    pub present_interval_us: u32,      // 0xA8
    pub sl_tag_drops: u32,             // 0xAC
    pub vram_used_mib: f32,            // 0xB0
    pub vram_budget_mib: f32,          // 0xB4
    pub nonlocal_mib: f32,             // 0xB8
    pub ram_private_mib: f32,          // 0xBC
    pub texheap_pool_mib: f32,         // 0xC0
    pub texheap_taken_mib: f32,        // 0xC4
    pub pso_wait_ms_sum: f32,          // 0xC8
    pub reflex_latency_p50_ms: f32,    // 0xCC
    pub _reserved_gpu: [u32; 4],       // 0xD0
    pub ped_x: f32,                    // 0xE0
    pub ped_y: f32,                    // 0xE4
    pub ped_z: f32,                    // 0xE8
    pub ped_heading: f32,              // 0xEC
    pub cam_x: f32,                    // 0xF0
    pub cam_y: f32,                    // 0xF4
    pub cam_z: f32,                    // 0xF8
    pub cam_vel_mps: f32,              // 0xFC
    pub cam_fov_deg: f32,              // 0x100
    pub clock_h: u32,                  // 0x104
    pub clock_m: u32,                  // 0x108
    pub clock_s: u32,                  // 0x10C
    pub route_phase: u32,              // 0x110
    pub route_zone_idx: u32,           // 0x114
    pub route_adherence_permille: u32, // 0x118
    pub route_frame_idx: u32,          // 0x11C
    pub interior_id: u32,              // 0x120
    pub room_key: u32,                 // 0x124
    pub _reserved_world: [u32; 6],     // 0x128
    pub mvf_enabled: u32,              // 0x140
    pub mvf_last_flags: u32,           // 0x144
    pub mvf_frames_analyzed: u64,      // 0x148
    pub mvf_event_frames: u32,         // 0x150
    pub mvf_nan_frames: u32,           // 0x154
    pub mvf_black_frames: u32,         // 0x158
    pub mvf_last_aba_px: u32,          // 0x15C
    pub mvf_last_abba_px: u32,         // 0x160
    pub mvf_last_nan_px: u32,          // 0x164
    pub mvf_max_aba_px: u32,           // 0x168
    pub mvf_max_spike_milli: u32,      // 0x16C
    pub mvf_hdr_in_nan_total: u32,     // 0x170
    pub mvf_hdr_out_nan_total: u32,    // 0x174
    pub mvf_last_tile_mask: u64,       // 0x178
    pub mvf_bbox_x0: u16,              // 0x180
    pub mvf_bbox_y0: u16,              // 0x182
    pub mvf_bbox_x1: u16,              // 0x184
    pub mvf_bbox_y1: u16,              // 0x186
    pub mvf_ring_w: u16,               // 0x188
    pub mvf_ring_h: u16,               // 0x18A
    pub mvf_worst_x: u16,              // 0x18C
    pub mvf_worst_y: u16,              // 0x18E
    pub mvf_last_valid_frac: f32,      // 0x190
    pub mvf_last_mean_mv_px: f32,      // 0x194
    pub mvf_last_mean_luma: f32,       // 0x198
    pub mvf_last_luma_std: f32,        // 0x19C
    pub mvf_last_event_frame: u64,     // 0x1A0
    pub _reserved_mvf: [u32; 6],       // 0x1A8
    pub _pad: [u8; 3648],              // 0x1C0..0x1000
}

impl Default for LarpQaRemoteV1 {
    fn default() -> Self {
        Self {
            magic: QA_REMOTE_MAGIC,
            version: QA_REMOTE_VERSION,
            size_bytes: QA_REMOTE_SIZE,
            pid: 0,
            seq: 0,
            qpc: 0,
            qpc_freq: 0,
            frame: 0,
            present_seq: 0,
            unix_ms: 0,
            screen_state: SCREEN_BOOT,
            flags: 0,
            hwnd: 0,
            client_w: 0,
            client_h: 0,
            render_w: 0,
            render_h: 0,
            prewarm_made: 0,
            prewarm_of: 0,
            refresh_hz: 0,
            display_mode: DISPLAY_WINDOWED,
            inbox_seq: 0,
            reset_done_gen: 0,
            frame_draws: 0,
            dropped_total: 0,
            pso_making: 0,
            steady_streak_frames: 0,
            upscaler_id: UPSCALER_NATIVE,
            upscaler_scale: 1.0,
            fg_backend: FG_BACKEND_OFF,
            fg_health: FG_HEALTH_OFF,
            fg_shown_per_frame: 1,
            rr_fallbacks: 0,
            present_interval_us: 0,
            sl_tag_drops: 0,
            vram_used_mib: 0.0,
            vram_budget_mib: 0.0,
            nonlocal_mib: 0.0,
            ram_private_mib: 0.0,
            texheap_pool_mib: 0.0,
            texheap_taken_mib: 0.0,
            pso_wait_ms_sum: 0.0,
            reflex_latency_p50_ms: 0.0,
            _reserved_gpu: [0; 4],
            ped_x: 0.0,
            ped_y: 0.0,
            ped_z: 0.0,
            ped_heading: 0.0,
            cam_x: 0.0,
            cam_y: 0.0,
            cam_z: 0.0,
            cam_vel_mps: 0.0,
            cam_fov_deg: 0.0,
            clock_h: 0,
            clock_m: 0,
            clock_s: 0,
            route_phase: ROUTE_IDLE,
            route_zone_idx: 0,
            route_adherence_permille: 0,
            route_frame_idx: 0,
            interior_id: 0,
            room_key: 0,
            _reserved_world: [0; 6],
            mvf_enabled: 0,
            mvf_last_flags: 0,
            mvf_frames_analyzed: 0,
            mvf_event_frames: 0,
            mvf_nan_frames: 0,
            mvf_black_frames: 0,
            mvf_last_aba_px: 0,
            mvf_last_abba_px: 0,
            mvf_last_nan_px: 0,
            mvf_max_aba_px: 0,
            mvf_max_spike_milli: 0,
            mvf_hdr_in_nan_total: 0,
            mvf_hdr_out_nan_total: 0,
            mvf_last_tile_mask: 0,
            mvf_bbox_x0: 0,
            mvf_bbox_y0: 0,
            mvf_bbox_x1: 0,
            mvf_bbox_y1: 0,
            mvf_ring_w: 0,
            mvf_ring_h: 0,
            mvf_worst_x: 0,
            mvf_worst_y: 0,
            mvf_last_valid_frac: 0.0,
            mvf_last_mean_mv_px: 0.0,
            mvf_last_mean_luma: 0.0,
            mvf_last_luma_std: 0.0,
            mvf_last_event_frame: 0,
            _reserved_mvf: [0; 6],
            _pad: [0; 3648],
        }
    }
}

// Compile-time ABI contract verification (matches Python `qa_remote_client.py` byte for byte).
const _: () = {
    assert!(size_of::<LarpQaRemoteV1>() == 4096);
    assert!(align_of::<LarpQaRemoteV1>() == 8);
    assert!(offset_of!(LarpQaRemoteV1, magic) == 0x00);
    assert!(offset_of!(LarpQaRemoteV1, version) == 0x04);
    assert!(offset_of!(LarpQaRemoteV1, size_bytes) == 0x08);
    assert!(offset_of!(LarpQaRemoteV1, pid) == 0x0C);
    assert!(offset_of!(LarpQaRemoteV1, seq) == 0x10);
    assert!(offset_of!(LarpQaRemoteV1, qpc) == 0x18);
    assert!(offset_of!(LarpQaRemoteV1, qpc_freq) == 0x20);
    assert!(offset_of!(LarpQaRemoteV1, frame) == 0x28);
    assert!(offset_of!(LarpQaRemoteV1, present_seq) == 0x30);
    assert!(offset_of!(LarpQaRemoteV1, unix_ms) == 0x38);
    assert!(offset_of!(LarpQaRemoteV1, screen_state) == 0x40);
    assert!(offset_of!(LarpQaRemoteV1, flags) == 0x44);
    assert!(offset_of!(LarpQaRemoteV1, hwnd) == 0x48);
    assert!(offset_of!(LarpQaRemoteV1, client_w) == 0x50);
    assert!(offset_of!(LarpQaRemoteV1, client_h) == 0x54);
    assert!(offset_of!(LarpQaRemoteV1, render_w) == 0x58);
    assert!(offset_of!(LarpQaRemoteV1, render_h) == 0x5C);
    assert!(offset_of!(LarpQaRemoteV1, prewarm_made) == 0x60);
    assert!(offset_of!(LarpQaRemoteV1, prewarm_of) == 0x64);
    assert!(offset_of!(LarpQaRemoteV1, refresh_hz) == 0x68);
    assert!(offset_of!(LarpQaRemoteV1, display_mode) == 0x6C);
    assert!(offset_of!(LarpQaRemoteV1, inbox_seq) == 0x70);
    assert!(offset_of!(LarpQaRemoteV1, reset_done_gen) == 0x78);
    assert!(offset_of!(LarpQaRemoteV1, frame_draws) == 0x80);
    assert!(offset_of!(LarpQaRemoteV1, dropped_total) == 0x84);
    assert!(offset_of!(LarpQaRemoteV1, pso_making) == 0x88);
    assert!(offset_of!(LarpQaRemoteV1, steady_streak_frames) == 0x8C);
    assert!(offset_of!(LarpQaRemoteV1, upscaler_id) == 0x90);
    assert!(offset_of!(LarpQaRemoteV1, upscaler_scale) == 0x94);
    assert!(offset_of!(LarpQaRemoteV1, fg_backend) == 0x98);
    assert!(offset_of!(LarpQaRemoteV1, fg_health) == 0x9C);
    assert!(offset_of!(LarpQaRemoteV1, fg_shown_per_frame) == 0xA0);
    assert!(offset_of!(LarpQaRemoteV1, rr_fallbacks) == 0xA4);
    assert!(offset_of!(LarpQaRemoteV1, present_interval_us) == 0xA8);
    assert!(offset_of!(LarpQaRemoteV1, sl_tag_drops) == 0xAC);
    assert!(offset_of!(LarpQaRemoteV1, vram_used_mib) == 0xB0);
    assert!(offset_of!(LarpQaRemoteV1, vram_budget_mib) == 0xB4);
    assert!(offset_of!(LarpQaRemoteV1, nonlocal_mib) == 0xB8);
    assert!(offset_of!(LarpQaRemoteV1, ram_private_mib) == 0xBC);
    assert!(offset_of!(LarpQaRemoteV1, texheap_pool_mib) == 0xC0);
    assert!(offset_of!(LarpQaRemoteV1, texheap_taken_mib) == 0xC4);
    assert!(offset_of!(LarpQaRemoteV1, pso_wait_ms_sum) == 0xC8);
    assert!(offset_of!(LarpQaRemoteV1, reflex_latency_p50_ms) == 0xCC);
    assert!(offset_of!(LarpQaRemoteV1, _reserved_gpu) == 0xD0);
    assert!(offset_of!(LarpQaRemoteV1, ped_x) == 0xE0);
    assert!(offset_of!(LarpQaRemoteV1, ped_y) == 0xE4);
    assert!(offset_of!(LarpQaRemoteV1, ped_z) == 0xE8);
    assert!(offset_of!(LarpQaRemoteV1, ped_heading) == 0xEC);
    assert!(offset_of!(LarpQaRemoteV1, cam_x) == 0xF0);
    assert!(offset_of!(LarpQaRemoteV1, cam_y) == 0xF4);
    assert!(offset_of!(LarpQaRemoteV1, cam_z) == 0xF8);
    assert!(offset_of!(LarpQaRemoteV1, cam_vel_mps) == 0xFC);
    assert!(offset_of!(LarpQaRemoteV1, cam_fov_deg) == 0x100);
    assert!(offset_of!(LarpQaRemoteV1, clock_h) == 0x104);
    assert!(offset_of!(LarpQaRemoteV1, clock_m) == 0x108);
    assert!(offset_of!(LarpQaRemoteV1, clock_s) == 0x10C);
    assert!(offset_of!(LarpQaRemoteV1, route_phase) == 0x110);
    assert!(offset_of!(LarpQaRemoteV1, route_zone_idx) == 0x114);
    assert!(offset_of!(LarpQaRemoteV1, route_adherence_permille) == 0x118);
    assert!(offset_of!(LarpQaRemoteV1, route_frame_idx) == 0x11C);
    assert!(offset_of!(LarpQaRemoteV1, interior_id) == 0x120);
    assert!(offset_of!(LarpQaRemoteV1, room_key) == 0x124);
    assert!(offset_of!(LarpQaRemoteV1, _reserved_world) == 0x128);
    assert!(offset_of!(LarpQaRemoteV1, mvf_enabled) == 0x140);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_flags) == 0x144);
    assert!(offset_of!(LarpQaRemoteV1, mvf_frames_analyzed) == 0x148);
    assert!(offset_of!(LarpQaRemoteV1, mvf_event_frames) == 0x150);
    assert!(offset_of!(LarpQaRemoteV1, mvf_nan_frames) == 0x154);
    assert!(offset_of!(LarpQaRemoteV1, mvf_black_frames) == 0x158);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_aba_px) == 0x15C);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_abba_px) == 0x160);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_nan_px) == 0x164);
    assert!(offset_of!(LarpQaRemoteV1, mvf_max_aba_px) == 0x168);
    assert!(offset_of!(LarpQaRemoteV1, mvf_max_spike_milli) == 0x16C);
    assert!(offset_of!(LarpQaRemoteV1, mvf_hdr_in_nan_total) == 0x170);
    assert!(offset_of!(LarpQaRemoteV1, mvf_hdr_out_nan_total) == 0x174);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_tile_mask) == 0x178);
    assert!(offset_of!(LarpQaRemoteV1, mvf_bbox_x0) == 0x180);
    assert!(offset_of!(LarpQaRemoteV1, mvf_bbox_y0) == 0x182);
    assert!(offset_of!(LarpQaRemoteV1, mvf_bbox_x1) == 0x184);
    assert!(offset_of!(LarpQaRemoteV1, mvf_bbox_y1) == 0x186);
    assert!(offset_of!(LarpQaRemoteV1, mvf_ring_w) == 0x188);
    assert!(offset_of!(LarpQaRemoteV1, mvf_ring_h) == 0x18A);
    assert!(offset_of!(LarpQaRemoteV1, mvf_worst_x) == 0x18C);
    assert!(offset_of!(LarpQaRemoteV1, mvf_worst_y) == 0x18E);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_valid_frac) == 0x190);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_mean_mv_px) == 0x194);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_mean_luma) == 0x198);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_luma_std) == 0x19C);
    assert!(offset_of!(LarpQaRemoteV1, mvf_last_event_frame) == 0x1A0);
    assert!(offset_of!(LarpQaRemoteV1, _reserved_mvf) == 0x1A8);
    assert!(offset_of!(LarpQaRemoteV1, _pad) == 0x1C0);
};

// ---------------------------------------------------------------------------
// Activation & map-name parsing
// ---------------------------------------------------------------------------

/// Resolves the Win32 file-mapping name from `LARP_QA_REMOTE` and process PID.
pub fn parse_map_name(raw: Option<&str>, pid: u32) -> Option<String> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => None,
        "1" | "true" | "on" => Some(format!("Local\\LarpQaRemoteV1_{pid}")),
        _ => Some(raw.to_owned()),
    }
}

fn configured_map_name() -> Option<&'static str> {
    static MAP_NAME: OnceLock<Option<String>> = OnceLock::new();
    MAP_NAME
        .get_or_init(|| {
            parse_map_name(
                std::env::var("LARP_QA_REMOTE").ok().as_deref(),
                std::process::id(),
            )
        })
        .as_deref()
}

/// Fast-path guard: single `OnceLock` load (~1 ns) when `LARP_QA_REMOTE` is unset.
#[inline]
pub fn enabled() -> bool {
    configured_map_name().is_some()
}

// ---------------------------------------------------------------------------
// Cross-crate lock-free publishers (zero circular crate dependencies)
// ---------------------------------------------------------------------------

static PRESENT_SEQ: AtomicU64 = AtomicU64::new(0);
static INBOX_SEQ: AtomicU64 = AtomicU64::new(0);

const PAUSE_UNKNOWN: u8 = 0;
const PAUSE_PLAYING: u8 = 1;
const PAUSE_NATIVE_MENU: u8 = 2;
const PAUSE_CUTSCENE: u8 = 3;
const PAUSE_FRONTEND: u8 = 4;
const PAUSE_LOADING: u8 = 5;

static PAUSE_STATE: AtomicU8 = AtomicU8::new(PAUSE_UNKNOWN);

// Ped & interior state published from `apps/larp` (`spawn_spot` / `bench_route`).
static PED_X_BITS: AtomicU32 = AtomicU32::new(0);
static PED_Y_BITS: AtomicU32 = AtomicU32::new(0);
static PED_Z_BITS: AtomicU32 = AtomicU32::new(0);
static PED_HEADING_BITS: AtomicU32 = AtomicU32::new(0);
static PED_IN_VEHICLE: AtomicBool = AtomicBool::new(false);
static INTERIOR_ID: AtomicU32 = AtomicU32::new(0);
static ROOM_KEY: AtomicU32 = AtomicU32::new(0);

// Camera state published from `apps/larp` (`hooks::camera` / `bench_route`).
static CAM_X_BITS: AtomicU32 = AtomicU32::new(0);
static CAM_Y_BITS: AtomicU32 = AtomicU32::new(0);
static CAM_Z_BITS: AtomicU32 = AtomicU32::new(0);
static CAM_VEL_MPS_BITS: AtomicU32 = AtomicU32::new(0);
static CAM_FOV_DEG_BITS: AtomicU32 = AtomicU32::new(0);
static CAM_LAST_QPC: AtomicU64 = AtomicU64::new(0);

// Game clock published from `apps/larp` (`spawn_spot` / `bench_route`).
static CLOCK_H: AtomicU32 = AtomicU32::new(0);
static CLOCK_M: AtomicU32 = AtomicU32::new(0);
static CLOCK_S: AtomicU32 = AtomicU32::new(0);

// Scripted camera route state published from `apps/larp/src/bench_route.rs`.
static ROUTE_PHASE: AtomicU32 = AtomicU32::new(ROUTE_IDLE);
static ROUTE_ZONE_IDX: AtomicU32 = AtomicU32::new(0);
static ROUTE_ADHERENCE_PERMILLE: AtomicU32 = AtomicU32::new(0);
static ROUTE_FRAME_IDX: AtomicU32 = AtomicU32::new(0);

/// Monotonic present counter (1-based after the first presented frame).
#[inline]
pub fn present_seq() -> u64 {
    PRESENT_SEQ.load(Ordering::Acquire)
}

/// Records the latest processed inbox command sequence (`inbox::last_inbox_seq()`).
#[inline]
pub fn set_inbox_seq(seq: u64) {
    INBOX_SEQ.store(seq, Ordering::Release);
}

/// Records the latest `GamePauseState` from `mousehook::pause_state()` / `overlay::ingame`.
#[inline]
pub fn set_pause_state(pause: GamePauseState) {
    let encoded = match pause {
        GamePauseState::Playing => PAUSE_PLAYING,
        GamePauseState::NativePauseMenu => PAUSE_NATIVE_MENU,
        GamePauseState::Cutscene => PAUSE_CUTSCENE,
        GamePauseState::Frontend => PAUSE_FRONTEND,
        GamePauseState::Loading => PAUSE_LOADING,
    };
    PAUSE_STATE.store(encoded, Ordering::Release);
}

fn decode_pause_state(raw: u8) -> Option<GamePauseState> {
    match raw {
        PAUSE_PLAYING => Some(GamePauseState::Playing),
        PAUSE_NATIVE_MENU => Some(GamePauseState::NativePauseMenu),
        PAUSE_CUTSCENE => Some(GamePauseState::Cutscene),
        PAUSE_FRONTEND => Some(GamePauseState::Frontend),
        PAUSE_LOADING => Some(GamePauseState::Loading),
        _ => None,
    }
}

/// Publishes player ped position/heading/vehicle/interior state from `apps/larp`.
#[inline]
pub fn set_ped_state(
    x: f32,
    y: f32,
    z: f32,
    heading: f32,
    in_vehicle: bool,
    interior_id: u32,
    room_key: u32,
) {
    if x.is_finite() {
        PED_X_BITS.store(x.to_bits(), Ordering::Relaxed);
    }
    if y.is_finite() {
        PED_Y_BITS.store(y.to_bits(), Ordering::Relaxed);
    }
    if z.is_finite() {
        PED_Z_BITS.store(z.to_bits(), Ordering::Relaxed);
    }
    if heading.is_finite() {
        PED_HEADING_BITS.store(heading.to_bits(), Ordering::Relaxed);
    }
    PED_IN_VEHICLE.store(in_vehicle, Ordering::Relaxed);
    INTERIOR_ID.store(interior_id, Ordering::Relaxed);
    ROOM_KEY.store(room_key, Ordering::Relaxed);
}

/// Publishes explicit camera pose, speed, and vertical FOV (used by `bench_route` and tests).
#[inline]
pub fn set_camera_state(x: f32, y: f32, z: f32, vel_mps: f32, fov_deg: f32) {
    if x.is_finite() {
        CAM_X_BITS.store(x.to_bits(), Ordering::Relaxed);
    }
    if y.is_finite() {
        CAM_Y_BITS.store(y.to_bits(), Ordering::Relaxed);
    }
    if z.is_finite() {
        CAM_Z_BITS.store(z.to_bits(), Ordering::Relaxed);
    }
    if vel_mps.is_finite() {
        CAM_VEL_MPS_BITS.store(vel_mps.to_bits(), Ordering::Relaxed);
    }
    if fov_deg.is_finite() {
        CAM_FOV_DEG_BITS.store(fov_deg.to_bits(), Ordering::Relaxed);
    }
}

/// The last published camera position.
pub fn camera_pos() -> [f32; 3] {
    [&CAM_X_BITS, &CAM_Y_BITS, &CAM_Z_BITS].map(|bits| f32::from_bits(bits.load(Ordering::Relaxed)))
}

/// Publishes live viewport camera position + FOV and estimates linear speed (m/s) from QPC delta.
/// Skips overwriting when a scripted `bench_route` flight is actively publishing exact pose/speed.
pub fn publish_camera_pos(x: f32, y: f32, z: f32, fov_deg: f32, qpc: u64) {
    if !enabled() {
        return;
    }
    let route_phase = ROUTE_PHASE.load(Ordering::Relaxed);
    if route_phase == ROUTE_SETTLE || route_phase == ROUTE_FLY {
        return;
    }
    if ![x, y, z].into_iter().all(f32::is_finite) {
        return;
    }
    let prev_x = f32::from_bits(CAM_X_BITS.swap(x.to_bits(), Ordering::Relaxed));
    let prev_y = f32::from_bits(CAM_Y_BITS.swap(y.to_bits(), Ordering::Relaxed));
    let prev_z = f32::from_bits(CAM_Z_BITS.swap(z.to_bits(), Ordering::Relaxed));
    if fov_deg.is_finite() {
        CAM_FOV_DEG_BITS.store(fov_deg.to_bits(), Ordering::Relaxed);
    }
    let prev_qpc = CAM_LAST_QPC.swap(qpc, Ordering::Relaxed);
    if prev_qpc != 0 && qpc > prev_qpc {
        let freq = larp_core::flight::qpc_freq().max(1);
        let dt = (qpc - prev_qpc) as f64 / freq as f64;
        if (0.001..=2.0).contains(&dt) {
            let dx = f64::from(x) - f64::from(prev_x);
            let dy = f64::from(y) - f64::from(prev_y);
            let dz = f64::from(z) - f64::from(prev_z);
            let speed = ((dx * dx + dy * dy + dz * dz).sqrt() / dt) as f32;
            if speed.is_finite() && speed <= 500.0 {
                CAM_VEL_MPS_BITS.store(speed.to_bits(), Ordering::Relaxed);
            }
        }
    }
}

/// Publishes in-game clock hours/minutes/seconds.
#[inline]
pub fn set_clock(h: u32, m: u32, s: u32) {
    CLOCK_H.store(h, Ordering::Relaxed);
    CLOCK_M.store(m, Ordering::Relaxed);
    CLOCK_S.store(s, Ordering::Relaxed);
}

/// Publishes scripted camera route state from `apps/larp/src/bench_route.rs`.
#[inline]
pub fn set_route_state(phase: u32, zone_idx: u32, adherence_permille: u32, frame_idx: u32) {
    ROUTE_PHASE.store(phase, Ordering::Relaxed);
    ROUTE_ZONE_IDX.store(zone_idx, Ordering::Relaxed);
    ROUTE_ADHERENCE_PERMILLE.store(adherence_permille.min(1000), Ordering::Relaxed);
    ROUTE_FRAME_IDX.store(frame_idx, Ordering::Relaxed);
}

/// Returns the latest published route phase (`ROUTE_*`).
#[inline]
pub fn route_phase() -> u32 {
    ROUTE_PHASE.load(Ordering::Relaxed)
}

/// Snapshot of `crate::mv_flicker` watchdog telemetry published into `LarpQaRemoteV1` (`0x140..0x1BF`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MvFlickerSnapshot {
    pub enabled: u32,
    pub last_flags: u32,
    pub frames_analyzed: u64,
    pub event_frames: u32,
    pub nan_frames: u32,
    pub black_frames: u32,
    pub last_aba_px: u32,
    pub last_abba_px: u32,
    pub last_nan_px: u32,
    pub max_aba_px: u32,
    pub max_spike_milli: u32,
    pub hdr_in_nan_total: u32,
    pub hdr_out_nan_total: u32,
    pub last_tile_mask: u64,
    pub bbox_x0: u16,
    pub bbox_y0: u16,
    pub bbox_x1: u16,
    pub bbox_y1: u16,
    pub ring_w: u16,
    pub ring_h: u16,
    pub worst_x: u16,
    pub worst_y: u16,
    pub last_valid_frac: f32,
    pub last_mean_mv_px: f32,
    pub last_mean_luma: f32,
    pub last_luma_std: f32,
    pub last_event_frame: u64,
}

static MVF_SNAPSHOT: Mutex<MvFlickerSnapshot> = Mutex::new(MvFlickerSnapshot {
    enabled: 0,
    last_flags: 0,
    frames_analyzed: 0,
    event_frames: 0,
    nan_frames: 0,
    black_frames: 0,
    last_aba_px: 0,
    last_abba_px: 0,
    last_nan_px: 0,
    max_aba_px: 0,
    max_spike_milli: 0,
    hdr_in_nan_total: 0,
    hdr_out_nan_total: 0,
    last_tile_mask: 0,
    bbox_x0: 0,
    bbox_y0: 0,
    bbox_x1: 0,
    bbox_y1: 0,
    ring_w: 0,
    ring_h: 0,
    worst_x: 0,
    worst_y: 0,
    last_valid_frac: 0.0,
    last_mean_mv_px: 0.0,
    last_mean_luma: 0.0,
    last_luma_std: 0.0,
    last_event_frame: 0,
});

/// Publishes the latest `crate::mv_flicker` telemetry snapshot for `LarpQaRemoteV1` (`0x140..0x1BF`).
pub fn set_mv_flicker(snap: MvFlickerSnapshot) {
    let mut g = MVF_SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    *g = snap;
}

static LAST_SCREEN_STATE: AtomicU32 = AtomicU32::new(SCREEN_BOOT);

/// Returns the current classified screen state (`SCREEN_*`), even when `LARP_QA_REMOTE` is disabled.
pub fn current_screen_state() -> u32 {
    if enabled() {
        return LAST_SCREEN_STATE.load(Ordering::Relaxed);
    }
    let (prewarm_active, _, _) = crate::overlay::ingame::prewarm_counts();
    let world_entered = crate::host::world_entered();
    let gameplay_ready = crate::host::gameplay_ready();
    let pause = decode_pause_state(PAUSE_STATE.load(Ordering::Acquire));
    let seq = PRESENT_SEQ.load(Ordering::Relaxed);
    classify_screen_state(pause, prewarm_active, false, world_entered, gameplay_ready, seq)
}

// ---------------------------------------------------------------------------
// Classification helpers (pure, unit-tested)
// ---------------------------------------------------------------------------

/// Maps engine pause/prewarm/bink/world-readiness signals into `LarpQaRemoteV1::screen_state`.
pub fn classify_screen_state(
    pause: Option<GamePauseState>,
    prewarm_active: bool,
    bink_active: bool,
    world_entered: bool,
    gameplay_ready: bool,
    present_seq: u64,
) -> u32 {
    if prewarm_active {
        return SCREEN_PREWARM;
    }
    if bink_active && !world_entered {
        return SCREEN_BINK;
    }
    match pause {
        Some(GamePauseState::Cutscene) => SCREEN_CUTSCENE,
        Some(GamePauseState::NativePauseMenu) => SCREEN_NATIVE_PAUSE,
        Some(GamePauseState::Frontend) => SCREEN_FRONTEND,
        Some(GamePauseState::Loading) => {
            if present_seq == 0 && !world_entered {
                SCREEN_BOOT
            } else {
                SCREEN_LOADING
            }
        }
        Some(GamePauseState::Playing) => {
            if world_entered || gameplay_ready {
                SCREEN_PLAYING
            } else if present_seq == 0 {
                SCREEN_BOOT
            } else {
                SCREEN_LOADING
            }
        }
        None => {
            if world_entered || gameplay_ready {
                SCREEN_PLAYING
            } else {
                SCREEN_BOOT
            }
        }
    }
}

/// Maps `crate::dlss::*` constants to the `LarpQaRemoteV1::upscaler_id` ABI.
pub const fn map_upscaler_id(dlss_mode: u32) -> u32 {
    match dlss_mode {
        crate::dlss::OWN => UPSCALER_NATIVE,
        crate::dlss::DLSS => UPSCALER_DLSS_SR,
        crate::dlss::DLSS_RR => UPSCALER_DLSS_RR,
        crate::dlss::FSR => UPSCALER_FSR,
        crate::dlss::XESS => UPSCALER_XESS,
        crate::dlss::DITTO => UPSCALER_DITTOSR,
        _ => UPSCALER_NATIVE,
    }
}

/// Classifies live frame-generation telemetry into `(fg_backend, fg_health, fg_shown_per_frame)`.
#[allow(clippy::too_many_arguments)]
pub const fn classify_fg_state(
    sl_live: bool,
    sl_shown: u32,
    sl_asked: u32,
    sl_on: bool,
    xe_presents: bool,
    xe_shown: u32,
    xe_asked: u32,
    xe_on: bool,
    native_running: bool,
    native_generated_each: u32,
) -> (u32, u32, u32) {
    if sl_live {
        let health = if sl_shown > 1 {
            FG_HEALTH_ACTIVE
        } else if sl_asked > 0 && sl_on {
            FG_HEALTH_FALLBACK
        } else if sl_asked > 0 {
            FG_HEALTH_PAUSED
        } else {
            FG_HEALTH_OFF
        };
        (FG_BACKEND_STREAMLINE, health, sl_shown)
    } else if xe_presents {
        let health = if xe_shown > 1 {
            FG_HEALTH_ACTIVE
        } else if xe_asked > 0 && xe_on {
            FG_HEALTH_PAUSED
        } else {
            FG_HEALTH_OFF
        };
        (FG_BACKEND_XEFG, health, xe_shown)
    } else if native_running {
        if native_generated_each > 0 {
            (
                FG_BACKEND_NATIVE,
                FG_HEALTH_ACTIVE,
                native_generated_each.saturating_add(1),
            )
        } else {
            (FG_BACKEND_NATIVE, FG_HEALTH_OFF, 1)
        }
    } else {
        (FG_BACKEND_OFF, FG_HEALTH_OFF, 1)
    }
}

// ---------------------------------------------------------------------------
// Boehm seqlock writer & reader
// ---------------------------------------------------------------------------

/// Writes a full `LarpQaRemoteV1` snapshot into `dst` using the Boehm seqlock protocol:
/// 1. Increment `seq` to odd (`Relaxed`) + `fence(Release)`
/// 2. Volatile writes of header + payload fields (`0x00..0x10`, `0x18..0x140`, skipping `_pad`)
/// 3. `fence(Release)` + store even `seq` (`Release`).
///
/// # Safety
/// `dst` must point to a valid, 8-byte aligned, writable `LarpQaRemoteV1` buffer with a single
/// serialized writer (or exclusive ownership).
pub unsafe fn write_seqlock(dst: *mut LarpQaRemoteV1, snap: &LarpQaRemoteV1) {
    // SAFETY: `seq` is 8-byte aligned at offset 0x10 in `LarpQaRemoteV1`.
    let seq_atom = unsafe { &*((&raw const (*dst).seq).cast::<AtomicU64>()) };
    let cur = seq_atom.load(Ordering::Relaxed);
    let odd = cur.wrapping_add(1) | 1;
    let even = odd.wrapping_add(1);

    seq_atom.store(odd, Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::Release);

    // SAFETY: volatile writes to all active header & payload fields; `_pad` stays zeroed.
    unsafe {
        std::ptr::write_volatile(&raw mut (*dst).magic, snap.magic);
        std::ptr::write_volatile(&raw mut (*dst).version, snap.version);
        std::ptr::write_volatile(&raw mut (*dst).size_bytes, snap.size_bytes);
        std::ptr::write_volatile(&raw mut (*dst).pid, snap.pid);

        std::ptr::write_volatile(&raw mut (*dst).qpc, snap.qpc);
        std::ptr::write_volatile(&raw mut (*dst).qpc_freq, snap.qpc_freq);
        std::ptr::write_volatile(&raw mut (*dst).frame, snap.frame);
        std::ptr::write_volatile(&raw mut (*dst).present_seq, snap.present_seq);
        std::ptr::write_volatile(&raw mut (*dst).unix_ms, snap.unix_ms);

        std::ptr::write_volatile(&raw mut (*dst).screen_state, snap.screen_state);
        std::ptr::write_volatile(&raw mut (*dst).flags, snap.flags);
        std::ptr::write_volatile(&raw mut (*dst).hwnd, snap.hwnd);
        std::ptr::write_volatile(&raw mut (*dst).client_w, snap.client_w);
        std::ptr::write_volatile(&raw mut (*dst).client_h, snap.client_h);
        std::ptr::write_volatile(&raw mut (*dst).render_w, snap.render_w);
        std::ptr::write_volatile(&raw mut (*dst).render_h, snap.render_h);
        std::ptr::write_volatile(&raw mut (*dst).prewarm_made, snap.prewarm_made);
        std::ptr::write_volatile(&raw mut (*dst).prewarm_of, snap.prewarm_of);
        std::ptr::write_volatile(&raw mut (*dst).refresh_hz, snap.refresh_hz);
        std::ptr::write_volatile(&raw mut (*dst).display_mode, snap.display_mode);

        std::ptr::write_volatile(&raw mut (*dst).inbox_seq, snap.inbox_seq);
        std::ptr::write_volatile(&raw mut (*dst).reset_done_gen, snap.reset_done_gen);

        std::ptr::write_volatile(&raw mut (*dst).frame_draws, snap.frame_draws);
        std::ptr::write_volatile(&raw mut (*dst).dropped_total, snap.dropped_total);
        std::ptr::write_volatile(&raw mut (*dst).pso_making, snap.pso_making);
        std::ptr::write_volatile(&raw mut (*dst).steady_streak_frames, snap.steady_streak_frames);
        std::ptr::write_volatile(&raw mut (*dst).upscaler_id, snap.upscaler_id);
        std::ptr::write_volatile(&raw mut (*dst).upscaler_scale, snap.upscaler_scale);
        std::ptr::write_volatile(&raw mut (*dst).fg_backend, snap.fg_backend);
        std::ptr::write_volatile(&raw mut (*dst).fg_health, snap.fg_health);
        std::ptr::write_volatile(&raw mut (*dst).fg_shown_per_frame, snap.fg_shown_per_frame);
        std::ptr::write_volatile(&raw mut (*dst).rr_fallbacks, snap.rr_fallbacks);
        std::ptr::write_volatile(&raw mut (*dst).present_interval_us, snap.present_interval_us);
        std::ptr::write_volatile(&raw mut (*dst).sl_tag_drops, snap.sl_tag_drops);

        std::ptr::write_volatile(&raw mut (*dst).vram_used_mib, snap.vram_used_mib);
        std::ptr::write_volatile(&raw mut (*dst).vram_budget_mib, snap.vram_budget_mib);
        std::ptr::write_volatile(&raw mut (*dst).nonlocal_mib, snap.nonlocal_mib);
        std::ptr::write_volatile(&raw mut (*dst).ram_private_mib, snap.ram_private_mib);
        std::ptr::write_volatile(&raw mut (*dst).texheap_pool_mib, snap.texheap_pool_mib);
        std::ptr::write_volatile(&raw mut (*dst).texheap_taken_mib, snap.texheap_taken_mib);
        std::ptr::write_volatile(&raw mut (*dst).pso_wait_ms_sum, snap.pso_wait_ms_sum);
        std::ptr::write_volatile(&raw mut (*dst).reflex_latency_p50_ms, snap.reflex_latency_p50_ms);
        std::ptr::write_volatile(&raw mut (*dst)._reserved_gpu, snap._reserved_gpu);

        std::ptr::write_volatile(&raw mut (*dst).ped_x, snap.ped_x);
        std::ptr::write_volatile(&raw mut (*dst).ped_y, snap.ped_y);
        std::ptr::write_volatile(&raw mut (*dst).ped_z, snap.ped_z);
        std::ptr::write_volatile(&raw mut (*dst).ped_heading, snap.ped_heading);
        std::ptr::write_volatile(&raw mut (*dst).cam_x, snap.cam_x);
        std::ptr::write_volatile(&raw mut (*dst).cam_y, snap.cam_y);
        std::ptr::write_volatile(&raw mut (*dst).cam_z, snap.cam_z);
        std::ptr::write_volatile(&raw mut (*dst).cam_vel_mps, snap.cam_vel_mps);
        std::ptr::write_volatile(&raw mut (*dst).cam_fov_deg, snap.cam_fov_deg);
        std::ptr::write_volatile(&raw mut (*dst).clock_h, snap.clock_h);
        std::ptr::write_volatile(&raw mut (*dst).clock_m, snap.clock_m);
        std::ptr::write_volatile(&raw mut (*dst).clock_s, snap.clock_s);
        std::ptr::write_volatile(&raw mut (*dst).route_phase, snap.route_phase);
        std::ptr::write_volatile(&raw mut (*dst).route_zone_idx, snap.route_zone_idx);
        std::ptr::write_volatile(
            &raw mut (*dst).route_adherence_permille,
            snap.route_adherence_permille,
        );
        std::ptr::write_volatile(&raw mut (*dst).route_frame_idx, snap.route_frame_idx);
        std::ptr::write_volatile(&raw mut (*dst).interior_id, snap.interior_id);
        std::ptr::write_volatile(&raw mut (*dst).room_key, snap.room_key);
        std::ptr::write_volatile(&raw mut (*dst)._reserved_world, snap._reserved_world);

        std::ptr::write_volatile(&raw mut (*dst).mvf_enabled, snap.mvf_enabled);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_flags, snap.mvf_last_flags);
        std::ptr::write_volatile(&raw mut (*dst).mvf_frames_analyzed, snap.mvf_frames_analyzed);
        std::ptr::write_volatile(&raw mut (*dst).mvf_event_frames, snap.mvf_event_frames);
        std::ptr::write_volatile(&raw mut (*dst).mvf_nan_frames, snap.mvf_nan_frames);
        std::ptr::write_volatile(&raw mut (*dst).mvf_black_frames, snap.mvf_black_frames);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_aba_px, snap.mvf_last_aba_px);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_abba_px, snap.mvf_last_abba_px);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_nan_px, snap.mvf_last_nan_px);
        std::ptr::write_volatile(&raw mut (*dst).mvf_max_aba_px, snap.mvf_max_aba_px);
        std::ptr::write_volatile(&raw mut (*dst).mvf_max_spike_milli, snap.mvf_max_spike_milli);
        std::ptr::write_volatile(&raw mut (*dst).mvf_hdr_in_nan_total, snap.mvf_hdr_in_nan_total);
        std::ptr::write_volatile(&raw mut (*dst).mvf_hdr_out_nan_total, snap.mvf_hdr_out_nan_total);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_tile_mask, snap.mvf_last_tile_mask);
        std::ptr::write_volatile(&raw mut (*dst).mvf_bbox_x0, snap.mvf_bbox_x0);
        std::ptr::write_volatile(&raw mut (*dst).mvf_bbox_y0, snap.mvf_bbox_y0);
        std::ptr::write_volatile(&raw mut (*dst).mvf_bbox_x1, snap.mvf_bbox_x1);
        std::ptr::write_volatile(&raw mut (*dst).mvf_bbox_y1, snap.mvf_bbox_y1);
        std::ptr::write_volatile(&raw mut (*dst).mvf_ring_w, snap.mvf_ring_w);
        std::ptr::write_volatile(&raw mut (*dst).mvf_ring_h, snap.mvf_ring_h);
        std::ptr::write_volatile(&raw mut (*dst).mvf_worst_x, snap.mvf_worst_x);
        std::ptr::write_volatile(&raw mut (*dst).mvf_worst_y, snap.mvf_worst_y);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_valid_frac, snap.mvf_last_valid_frac);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_mean_mv_px, snap.mvf_last_mean_mv_px);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_mean_luma, snap.mvf_last_mean_luma);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_luma_std, snap.mvf_last_luma_std);
        std::ptr::write_volatile(&raw mut (*dst).mvf_last_event_frame, snap.mvf_last_event_frame);
        std::ptr::write_volatile(&raw mut (*dst)._reserved_mvf, snap._reserved_mvf);
    }

    std::sync::atomic::fence(Ordering::Release);
    seq_atom.store(even, Ordering::Release);
}

/// Reads a consistent `LarpQaRemoteV1` snapshot via the Boehm seqlock protocol.
///
/// # Safety
/// `src` must point to a valid, 8-byte aligned, readable `LarpQaRemoteV1` mapping.
pub unsafe fn read_seqlock(src: *const LarpQaRemoteV1) -> Option<LarpQaRemoteV1> {
    let seq_atom = unsafe { &*((&raw const (*src).seq).cast::<AtomicU64>()) };
    for _ in 0..32 {
        let s1 = seq_atom.load(Ordering::Relaxed);
        if s1 == 0 || (s1 & 1) != 0 {
            std::hint::spin_loop();
            continue;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let mut snap = unsafe { std::ptr::read_volatile(src) };
        std::sync::atomic::fence(Ordering::Acquire);
        let s2 = seq_atom.load(Ordering::Relaxed);
        if s1 == s2 {
            if snap.magic != QA_REMOTE_MAGIC
                || snap.version != QA_REMOTE_VERSION
                || snap.size_bytes != QA_REMOTE_SIZE
            {
                return None;
            }
            snap.seq = s1;
            return Some(snap);
        }
        std::hint::spin_loop();
    }
    None
}

// ---------------------------------------------------------------------------
// Win32 shared-memory publisher & per-present update
// ---------------------------------------------------------------------------

struct ShmHandle {
    handle: HANDLE,
    view: *mut c_void,
}

// SAFETY: Mapped Windows shared memory view owned by the publisher Mutex.
unsafe impl Send for ShmHandle {}

impl Drop for ShmHandle {
    fn drop(&mut self) {
        if !self.view.is_null() {
            // SAFETY: view came from `MapViewOfFile`.
            unsafe {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view });
            }
        }
        if !self.handle.is_null() {
            // SAFETY: handle came from `CreateFileMappingW`.
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

fn wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn create_shm(name: &str) -> Option<ShmHandle> {
    let wname = wide_nul(name);
    // SAFETY: creating/opening an anonymous page-file backed shared memory section of 4096 bytes.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            QA_REMOTE_SIZE,
            wname.as_ptr(),
        )
    };
    if handle.is_null() {
        return None;
    }
    // SAFETY: `handle` is valid and sized to `QA_REMOTE_SIZE`.
    let view =
        unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, QA_REMOTE_SIZE as usize) }.Value;
    if view.is_null() {
        unsafe {
            let _ = CloseHandle(handle);
        }
        return None;
    }
    // Zero the entire 4096-byte page once so `_pad` and reserved words start clean.
    // SAFETY: `view` is writable for `QA_REMOTE_SIZE` bytes.
    unsafe {
        std::ptr::write_bytes(view.cast::<u8>(), 0, QA_REMOTE_SIZE as usize);
    }
    Some(ShmHandle { handle, view })
}

#[derive(Default)]
struct SlowCache {
    last_qpc: u64,
    last_hwnd: u64,
    client_w: u32,
    client_h: u32,
    refresh_hz: u32,
    vram_used_mib: f32,
    vram_budget_mib: f32,
    nonlocal_mib: f32,
    ram_private_mib: f32,
    texheap_pool_mib: f32,
    texheap_taken_mib: f32,
}

struct Publisher {
    shm: ShmHandle,
    pid: u32,
    qpc_freq: u64,
    prev_dropped_total: u64,
    steady_streak_frames: u32,
    last_bink_calls: u64,
    last_bink_change_qpc: u64,
    slow: SlowCache,
}

enum PublisherSlot {
    Uninit,
    Ready(Publisher),
    Failed,
}

static PUBLISHER: Mutex<PublisherSlot> = Mutex::new(PublisherSlot::Uninit);

fn mib(bytes: u64) -> f32 {
    (bytes as f64 / (1024.0 * 1024.0)) as f32
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u128::from(u64::MAX)) as u64)
}

fn init_publisher_locked(slot: &mut PublisherSlot) {
    if !matches!(*slot, PublisherSlot::Uninit) {
        return;
    }
    let Some(name) = configured_map_name() else {
        *slot = PublisherSlot::Failed;
        return;
    };
    let Some(shm) = create_shm(name) else {
        tracing::warn!(map_name = name, "qa_remote: CreateFileMappingW/MapViewOfFile failed");
        *slot = PublisherSlot::Failed;
        return;
    };
    let pid = std::process::id();
    let qpc_freq = larp_core::flight::qpc_freq().max(1);
    let qpc = larp_core::flight::qpc_now();
    let initial = LarpQaRemoteV1 {
        pid,
        qpc,
        qpc_freq,
        unix_ms: unix_ms_now(),
        screen_state: SCREEN_BOOT,
        ..LarpQaRemoteV1::default()
    };
    // SAFETY: `shm.view` is an owned, aligned 4096-byte writable mapping.
    unsafe { write_seqlock(shm.view.cast::<LarpQaRemoteV1>(), &initial) };
    tracing::info!(map_name = name, pid, "qa_remote: shared-memory state block mapped");
    *slot = PublisherSlot::Ready(Publisher {
        shm,
        pid,
        qpc_freq,
        prev_dropped_total: 0,
        steady_streak_frames: 0,
        last_bink_calls: 0,
        last_bink_change_qpc: 0,
        slow: SlowCache::default(),
    });
}

fn refresh_slow_cache(slow: &mut SlowCache, qpc: u64, qpc_freq: u64, hwnd: u64) {
    let elapsed_us = if slow.last_qpc == 0 {
        u64::MAX
    } else {
        larp_core::flight::qpc_to_us(qpc.saturating_sub(slow.last_qpc), qpc_freq)
    };
    if elapsed_us < SLOW_QUERY_INTERVAL_US && slow.last_hwnd == hwnd {
        return;
    }
    slow.last_qpc = qpc;

    if let Some([cw, ch]) = crate::host::shown_client_size() {
        slow.client_w = cw;
        slow.client_h = ch;
    } else {
        let [sw, sh] = crate::host::shown_swap_size();
        if sw > 0 && sh > 0 {
            slow.client_w = sw;
            slow.client_h = sh;
        }
    }

    if hwnd != 0 && (slow.last_hwnd != hwnd || slow.refresh_hz == 0 || elapsed_us >= 1_000_000) {
        if let Some(r) = crate::outputrate::exact_refresh(hwnd as usize) {
            if r.den > 0 {
                slow.refresh_hz = (f64::from(r.num) / f64::from(r.den)).round().max(0.0) as u32;
            }
        }
    }
    slow.last_hwnd = hwnd;

    if let Some(groups) = crate::host::host_if_initialized().and_then(|h| h.video_memory_groups()) {
        slow.vram_budget_mib = mib(groups[0][0]);
        slow.vram_used_mib = mib(groups[0][1]);
        slow.nonlocal_mib = mib(groups[1][1]);
    }
    slow.ram_private_mib = mib(crate::host::private_bytes());
    let tex = crate::texheap::vram_snapshot();
    slow.texheap_pool_mib = mib(tex.pooled_bytes);
    slow.texheap_taken_mib = mib(tex.taken);
}

/// Captures the current cross-crate published world/ped/cam/clock/route state into `snap`.
fn populate_published_world(snap: &mut LarpQaRemoteV1) {
    snap.inbox_seq = INBOX_SEQ.load(Ordering::Acquire);
    snap.ped_x = f32::from_bits(PED_X_BITS.load(Ordering::Relaxed));
    snap.ped_y = f32::from_bits(PED_Y_BITS.load(Ordering::Relaxed));
    snap.ped_z = f32::from_bits(PED_Z_BITS.load(Ordering::Relaxed));
    snap.ped_heading = f32::from_bits(PED_HEADING_BITS.load(Ordering::Relaxed));
    snap.cam_x = f32::from_bits(CAM_X_BITS.load(Ordering::Relaxed));
    snap.cam_y = f32::from_bits(CAM_Y_BITS.load(Ordering::Relaxed));
    snap.cam_z = f32::from_bits(CAM_Z_BITS.load(Ordering::Relaxed));
    snap.cam_vel_mps = f32::from_bits(CAM_VEL_MPS_BITS.load(Ordering::Relaxed));
    snap.cam_fov_deg = f32::from_bits(CAM_FOV_DEG_BITS.load(Ordering::Relaxed));
    snap.clock_h = CLOCK_H.load(Ordering::Relaxed);
    snap.clock_m = CLOCK_M.load(Ordering::Relaxed);
    snap.clock_s = CLOCK_S.load(Ordering::Relaxed);
    snap.route_phase = ROUTE_PHASE.load(Ordering::Relaxed);
    snap.route_zone_idx = ROUTE_ZONE_IDX.load(Ordering::Relaxed);
    snap.route_adherence_permille = ROUTE_ADHERENCE_PERMILLE.load(Ordering::Relaxed);
    snap.route_frame_idx = ROUTE_FRAME_IDX.load(Ordering::Relaxed);
    snap.interior_id = INTERIOR_ID.load(Ordering::Relaxed);
    snap.room_key = ROOM_KEY.load(Ordering::Relaxed);

    let mvf = *MVF_SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    snap.mvf_enabled = mvf.enabled;
    snap.mvf_last_flags = mvf.last_flags;
    snap.mvf_frames_analyzed = mvf.frames_analyzed;
    snap.mvf_event_frames = mvf.event_frames;
    snap.mvf_nan_frames = mvf.nan_frames;
    snap.mvf_black_frames = mvf.black_frames;
    snap.mvf_last_aba_px = mvf.last_aba_px;
    snap.mvf_last_abba_px = mvf.last_abba_px;
    snap.mvf_last_nan_px = mvf.last_nan_px;
    snap.mvf_max_aba_px = mvf.max_aba_px;
    snap.mvf_max_spike_milli = mvf.max_spike_milli;
    snap.mvf_hdr_in_nan_total = mvf.hdr_in_nan_total;
    snap.mvf_hdr_out_nan_total = mvf.hdr_out_nan_total;
    snap.mvf_last_tile_mask = mvf.last_tile_mask;
    snap.mvf_bbox_x0 = mvf.bbox_x0;
    snap.mvf_bbox_y0 = mvf.bbox_y0;
    snap.mvf_bbox_x1 = mvf.bbox_x1;
    snap.mvf_bbox_y1 = mvf.bbox_y1;
    snap.mvf_ring_w = mvf.ring_w;
    snap.mvf_ring_h = mvf.ring_h;
    snap.mvf_worst_x = mvf.worst_x;
    snap.mvf_worst_y = mvf.worst_y;
    snap.mvf_last_valid_frac = mvf.last_valid_frac;
    snap.mvf_last_mean_mv_px = mvf.last_mean_mv_px;
    snap.mvf_last_mean_luma = mvf.last_mean_luma;
    snap.mvf_last_luma_std = mvf.last_luma_std;
    snap.mvf_last_event_frame = mvf.last_event_frame;
}

/// Called once per host Present from `crates/larp-gpu/src/host.rs::Meter::frame`.
/// When `LARP_QA_REMOTE` is unset, returns immediately after one relaxed `OnceLock` check.
pub(crate) fn publish_frame(qpc: u64, hwnd: u64, frame_draws: u64, interval_us: u32) {
    let seq = PRESENT_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    if !enabled() {
        return;
    }
    let Ok(mut guard) = PUBLISHER.lock() else {
        return;
    };
    if matches!(*guard, PublisherSlot::Uninit) {
        init_publisher_locked(&mut guard);
    }
    let PublisherSlot::Ready(pub_state) = &mut *guard else {
        return;
    };

    refresh_slow_cache(&mut pub_state.slow, qpc, pub_state.qpc_freq, hwnd);

    let making = crate::pipeline::making();
    let dropped_total = crate::draw::dropped_total();
    let dropped_frame = dropped_total.saturating_sub(pub_state.prev_dropped_total);
    pub_state.prev_dropped_total = dropped_total;
    if making == 0 && dropped_frame == 0 && frame_draws >= MIN_GAMEPLAY_DRAWS {
        pub_state.steady_streak_frames = pub_state.steady_streak_frames.saturating_add(1);
    } else {
        pub_state.steady_streak_frames = 0;
    }

    // Track Bink decode activity within a 500 ms window.
    let bink_calls = larp_core::flight::bink_snapshot().calls;
    if bink_calls > pub_state.last_bink_calls {
        pub_state.last_bink_calls = bink_calls;
        pub_state.last_bink_change_qpc = qpc;
    }
    let bink_active = pub_state.last_bink_change_qpc != 0
        && larp_core::flight::qpc_to_us(
            qpc.saturating_sub(pub_state.last_bink_change_qpc),
            pub_state.qpc_freq,
        ) <= BINK_ACTIVE_WINDOW_US;

    let (prewarm_active, prewarm_made, prewarm_of) = crate::overlay::ingame::prewarm_counts();
    let window_focused = crate::frame::window_focused();
    let world_entered = crate::host::world_entered();
    let gameplay_ready = crate::host::gameplay_ready();
    let menu_accept_window = crate::host::menu_accept_window();
    let overlay_f10_open = crate::overlay::ingame::is_open();
    let hdr_active = crate::hdr::hdr_active();
    let vrr_active = crate::overlay::ingame::variable_refresh();
    let rr_active = crate::dlss::rr_active();
    let in_vehicle = PED_IN_VEHICLE.load(Ordering::Relaxed);

    let pause = decode_pause_state(PAUSE_STATE.load(Ordering::Acquire));
    let screen_state = classify_screen_state(
        pause,
        prewarm_active,
        bink_active,
        world_entered,
        gameplay_ready,
        seq,
    );
    LAST_SCREEN_STATE.store(screen_state, Ordering::Relaxed);

    let mut flags = 0u32;
    if window_focused {
        flags |= FLAG_WINDOW_FOCUSED;
    }
    if world_entered {
        flags |= FLAG_WORLD_ENTERED;
    }
    if gameplay_ready {
        flags |= FLAG_GAMEPLAY_READY;
    }
    if menu_accept_window {
        flags |= FLAG_MENU_ACCEPT_WINDOW;
    }
    if overlay_f10_open {
        flags |= FLAG_OVERLAY_F10_OPEN;
    }
    if prewarm_active {
        flags |= FLAG_PREWARM_ACTIVE;
    }
    if bink_active {
        flags |= FLAG_BINK_ACTIVE;
    }
    if hdr_active {
        flags |= FLAG_HDR_ACTIVE;
    }
    if vrr_active {
        flags |= FLAG_VRR_ACTIVE;
    }
    if rr_active {
        flags |= FLAG_RR_ACTIVE;
    }
    if in_vehicle {
        flags |= FLAG_IN_VEHICLE;
    }

    let [swap_w, swap_h] = crate::host::shown_swap_size();
    let out_w = if swap_w > 0 { swap_w } else { pub_state.slow.client_w };
    let out_h = if swap_h > 0 { swap_h } else { pub_state.slow.client_h };
    let (render_w, render_h) = crate::dlss::current_render_dims(out_w, out_h);

    let upscaler_id = map_upscaler_id(crate::dlss::upscaler_mode());
    let raw_scale = crate::dlss::current_render_scale();
    let upscaler_scale = if upscaler_id == UPSCALER_NATIVE && raw_scale == 0.0 {
        1.0
    } else if raw_scale.is_finite() {
        raw_scale
    } else {
        1.0
    };

    let (fg_backend, fg_health, fg_shown_per_frame) = classify_fg_state(
        crate::slfg::live(),
        crate::slfg::shown_per_frame(),
        crate::dlssfg::asked_count(),
        crate::slfg::is_on(),
        crate::xefg::presents(),
        crate::xefg::shown_each(),
        crate::xefg::requested_generated(),
        crate::xefg::on(),
        crate::dlssfg::running().is_some(),
        crate::dlssfg::generated_each(),
    );

    let sl_tag_drops = crate::slfg::driving_counts()[2].min(u64::from(u32::MAX)) as u32;

    let mut snap = LarpQaRemoteV1 {
        magic: QA_REMOTE_MAGIC,
        version: QA_REMOTE_VERSION,
        size_bytes: QA_REMOTE_SIZE,
        pid: pub_state.pid,
        seq: 0,
        qpc,
        qpc_freq: pub_state.qpc_freq,
        frame: crate::frame::current(),
        present_seq: seq,
        unix_ms: unix_ms_now(),
        screen_state,
        flags,
        hwnd,
        client_w: pub_state.slow.client_w,
        client_h: pub_state.slow.client_h,
        render_w,
        render_h,
        prewarm_made,
        prewarm_of,
        refresh_hz: pub_state.slow.refresh_hz,
        display_mode: crate::host::display_mode(),
        inbox_seq: 0,
        reset_done_gen: crate::dlss::reset_done_gen(),
        frame_draws: frame_draws.min(u64::from(u32::MAX)) as u32,
        dropped_total: dropped_total.min(u64::from(u32::MAX)) as u32,
        pso_making: making.min(u64::from(u32::MAX)) as u32,
        steady_streak_frames: pub_state.steady_streak_frames,
        upscaler_id,
        upscaler_scale,
        fg_backend,
        fg_health,
        fg_shown_per_frame,
        rr_fallbacks: crate::dlss::rr_fallback_total(),
        present_interval_us: interval_us,
        sl_tag_drops,
        vram_used_mib: pub_state.slow.vram_used_mib,
        vram_budget_mib: pub_state.slow.vram_budget_mib,
        nonlocal_mib: pub_state.slow.nonlocal_mib,
        ram_private_mib: pub_state.slow.ram_private_mib,
        texheap_pool_mib: pub_state.slow.texheap_pool_mib,
        texheap_taken_mib: pub_state.slow.texheap_taken_mib,
        pso_wait_ms_sum: (crate::pipeline::make::blocked_us() as f64 / 1000.0) as f32,
        reflex_latency_p50_ms: crate::reflex::last_latency_p50_ms(),
        ..LarpQaRemoteV1::default()
    };
    populate_published_world(&mut snap);

    // SAFETY: `pub_state.shm.view` is an owned, aligned 4096-byte writable mapping serialized by `PUBLISHER`.
    unsafe { write_seqlock(pub_state.shm.view.cast::<LarpQaRemoteV1>(), &snap) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn layout_matches_exact_4096b_abi_offsets() {
        assert_eq!(size_of::<LarpQaRemoteV1>(), 4096);
        assert_eq!(align_of::<LarpQaRemoteV1>(), 8);
        assert_eq!(offset_of!(LarpQaRemoteV1, magic), 0x00);
        assert_eq!(offset_of!(LarpQaRemoteV1, version), 0x04);
        assert_eq!(offset_of!(LarpQaRemoteV1, size_bytes), 0x08);
        assert_eq!(offset_of!(LarpQaRemoteV1, pid), 0x0C);
        assert_eq!(offset_of!(LarpQaRemoteV1, seq), 0x10);
        assert_eq!(offset_of!(LarpQaRemoteV1, qpc), 0x18);
        assert_eq!(offset_of!(LarpQaRemoteV1, qpc_freq), 0x20);
        assert_eq!(offset_of!(LarpQaRemoteV1, frame), 0x28);
        assert_eq!(offset_of!(LarpQaRemoteV1, present_seq), 0x30);
        assert_eq!(offset_of!(LarpQaRemoteV1, unix_ms), 0x38);
        assert_eq!(offset_of!(LarpQaRemoteV1, screen_state), 0x40);
        assert_eq!(offset_of!(LarpQaRemoteV1, flags), 0x44);
        assert_eq!(offset_of!(LarpQaRemoteV1, hwnd), 0x48);
        assert_eq!(offset_of!(LarpQaRemoteV1, client_w), 0x50);
        assert_eq!(offset_of!(LarpQaRemoteV1, client_h), 0x54);
        assert_eq!(offset_of!(LarpQaRemoteV1, render_w), 0x58);
        assert_eq!(offset_of!(LarpQaRemoteV1, render_h), 0x5C);
        assert_eq!(offset_of!(LarpQaRemoteV1, prewarm_made), 0x60);
        assert_eq!(offset_of!(LarpQaRemoteV1, prewarm_of), 0x64);
        assert_eq!(offset_of!(LarpQaRemoteV1, refresh_hz), 0x68);
        assert_eq!(offset_of!(LarpQaRemoteV1, display_mode), 0x6C);
        assert_eq!(offset_of!(LarpQaRemoteV1, inbox_seq), 0x70);
        assert_eq!(offset_of!(LarpQaRemoteV1, reset_done_gen), 0x78);
        assert_eq!(offset_of!(LarpQaRemoteV1, frame_draws), 0x80);
        assert_eq!(offset_of!(LarpQaRemoteV1, dropped_total), 0x84);
        assert_eq!(offset_of!(LarpQaRemoteV1, pso_making), 0x88);
        assert_eq!(offset_of!(LarpQaRemoteV1, steady_streak_frames), 0x8C);
        assert_eq!(offset_of!(LarpQaRemoteV1, upscaler_id), 0x90);
        assert_eq!(offset_of!(LarpQaRemoteV1, upscaler_scale), 0x94);
        assert_eq!(offset_of!(LarpQaRemoteV1, fg_backend), 0x98);
        assert_eq!(offset_of!(LarpQaRemoteV1, fg_health), 0x9C);
        assert_eq!(offset_of!(LarpQaRemoteV1, fg_shown_per_frame), 0xA0);
        assert_eq!(offset_of!(LarpQaRemoteV1, rr_fallbacks), 0xA4);
        assert_eq!(offset_of!(LarpQaRemoteV1, present_interval_us), 0xA8);
        assert_eq!(offset_of!(LarpQaRemoteV1, sl_tag_drops), 0xAC);
        assert_eq!(offset_of!(LarpQaRemoteV1, vram_used_mib), 0xB0);
        assert_eq!(offset_of!(LarpQaRemoteV1, vram_budget_mib), 0xB4);
        assert_eq!(offset_of!(LarpQaRemoteV1, nonlocal_mib), 0xB8);
        assert_eq!(offset_of!(LarpQaRemoteV1, ram_private_mib), 0xBC);
        assert_eq!(offset_of!(LarpQaRemoteV1, texheap_pool_mib), 0xC0);
        assert_eq!(offset_of!(LarpQaRemoteV1, texheap_taken_mib), 0xC4);
        assert_eq!(offset_of!(LarpQaRemoteV1, pso_wait_ms_sum), 0xC8);
        assert_eq!(offset_of!(LarpQaRemoteV1, reflex_latency_p50_ms), 0xCC);
        assert_eq!(offset_of!(LarpQaRemoteV1, _reserved_gpu), 0xD0);
        assert_eq!(offset_of!(LarpQaRemoteV1, ped_x), 0xE0);
        assert_eq!(offset_of!(LarpQaRemoteV1, ped_y), 0xE4);
        assert_eq!(offset_of!(LarpQaRemoteV1, ped_z), 0xE8);
        assert_eq!(offset_of!(LarpQaRemoteV1, ped_heading), 0xEC);
        assert_eq!(offset_of!(LarpQaRemoteV1, cam_x), 0xF0);
        assert_eq!(offset_of!(LarpQaRemoteV1, cam_y), 0xF4);
        assert_eq!(offset_of!(LarpQaRemoteV1, cam_z), 0xF8);
        assert_eq!(offset_of!(LarpQaRemoteV1, cam_vel_mps), 0xFC);
        assert_eq!(offset_of!(LarpQaRemoteV1, cam_fov_deg), 0x100);
        assert_eq!(offset_of!(LarpQaRemoteV1, clock_h), 0x104);
        assert_eq!(offset_of!(LarpQaRemoteV1, clock_m), 0x108);
        assert_eq!(offset_of!(LarpQaRemoteV1, clock_s), 0x10C);
        assert_eq!(offset_of!(LarpQaRemoteV1, route_phase), 0x110);
        assert_eq!(offset_of!(LarpQaRemoteV1, route_zone_idx), 0x114);
        assert_eq!(offset_of!(LarpQaRemoteV1, route_adherence_permille), 0x118);
        assert_eq!(offset_of!(LarpQaRemoteV1, route_frame_idx), 0x11C);
        assert_eq!(offset_of!(LarpQaRemoteV1, interior_id), 0x120);
        assert_eq!(offset_of!(LarpQaRemoteV1, room_key), 0x124);
        assert_eq!(offset_of!(LarpQaRemoteV1, _reserved_world), 0x128);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_enabled), 0x140);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_flags), 0x144);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_frames_analyzed), 0x148);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_event_frames), 0x150);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_nan_frames), 0x154);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_black_frames), 0x158);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_aba_px), 0x15C);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_abba_px), 0x160);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_nan_px), 0x164);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_max_aba_px), 0x168);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_max_spike_milli), 0x16C);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_hdr_in_nan_total), 0x170);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_hdr_out_nan_total), 0x174);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_tile_mask), 0x178);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_bbox_x0), 0x180);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_bbox_y0), 0x182);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_bbox_x1), 0x184);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_bbox_y1), 0x186);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_ring_w), 0x188);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_ring_h), 0x18A);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_worst_x), 0x18C);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_worst_y), 0x18E);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_valid_frac), 0x190);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_mean_mv_px), 0x194);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_mean_luma), 0x198);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_luma_std), 0x19C);
        assert_eq!(offset_of!(LarpQaRemoteV1, mvf_last_event_frame), 0x1A0);
        assert_eq!(offset_of!(LarpQaRemoteV1, _reserved_mvf), 0x1A8);
        assert_eq!(offset_of!(LarpQaRemoteV1, _pad), 0x1C0);
    }

    #[test]
    fn set_mv_flicker_populates_shm_fields_and_round_trips_seqlock() {
        set_mv_flicker(MvFlickerSnapshot {
            enabled: 1,
            last_flags: MVF_FLAG_ABA_DARK | MVF_FLAG_HDR_OUT_NAN,
            frames_analyzed: 420,
            event_frames: 7,
            nan_frames: 2,
            black_frames: 1,
            last_aba_px: 128,
            last_abba_px: 32,
            last_nan_px: 4,
            max_aba_px: 512,
            max_spike_milli: 315,
            hdr_in_nan_total: 0,
            hdr_out_nan_total: 9,
            last_tile_mask: 0x0000_0018_1800_0000,
            bbox_x0: 100,
            bbox_y0: 50,
            bbox_x1: 300,
            bbox_y1: 200,
            ring_w: 960,
            ring_h: 540,
            worst_x: 180,
            worst_y: 120,
            last_valid_frac: 0.91,
            last_mean_mv_px: 2.75,
            last_mean_luma: 0.44,
            last_luma_std: 0.19,
            last_event_frame: 419,
        });
        let mut snap = LarpQaRemoteV1::default();
        populate_published_world(&mut snap);
        assert_eq!(snap.mvf_enabled, 1);
        assert_eq!(snap.mvf_last_flags, MVF_FLAG_ABA_DARK | MVF_FLAG_HDR_OUT_NAN);
        assert_eq!(snap.mvf_frames_analyzed, 420);
        assert_eq!(snap.mvf_event_frames, 7);
        assert_eq!(snap.mvf_nan_frames, 2);
        assert_eq!(snap.mvf_black_frames, 1);
        assert_eq!(snap.mvf_last_aba_px, 128);
        assert_eq!(snap.mvf_last_abba_px, 32);
        assert_eq!(snap.mvf_last_nan_px, 4);
        assert_eq!(snap.mvf_max_aba_px, 512);
        assert_eq!(snap.mvf_max_spike_milli, 315);
        assert_eq!(snap.mvf_hdr_in_nan_total, 0);
        assert_eq!(snap.mvf_hdr_out_nan_total, 9);
        assert_eq!(snap.mvf_last_tile_mask, 0x0000_0018_1800_0000);
        assert_eq!((snap.mvf_bbox_x0, snap.mvf_bbox_y0, snap.mvf_bbox_x1, snap.mvf_bbox_y1), (100, 50, 300, 200));
        assert_eq!((snap.mvf_ring_w, snap.mvf_ring_h, snap.mvf_worst_x, snap.mvf_worst_y), (960, 540, 180, 120));
        assert_eq!(snap.mvf_last_valid_frac, 0.91);
        assert_eq!(snap.mvf_last_mean_mv_px, 2.75);
        assert_eq!(snap.mvf_last_mean_luma, 0.44);
        assert_eq!(snap.mvf_last_luma_std, 0.19);
        assert_eq!(snap.mvf_last_event_frame, 419);

        let mut page = Box::new(LarpQaRemoteV1::default());
        unsafe { write_seqlock(&raw mut *page, &snap) };
        let read_back = unsafe { read_seqlock(&raw const *page) }.expect("seqlock read");
        assert_eq!(read_back.mvf_last_flags, snap.mvf_last_flags);
        assert_eq!(read_back.mvf_last_tile_mask, snap.mvf_last_tile_mask);
        assert_eq!(read_back.mvf_last_event_frame, 419);
        set_mv_flicker(MvFlickerSnapshot::default());
    }

    #[test]
    fn parse_map_name_handles_default_off_and_custom_names() {
        for off in [
            None,
            Some(""),
            Some("  "),
            Some("0"),
            Some("false"),
            Some("FALSE"),
            Some("off"),
            Some(" Off "),
        ] {
            assert_eq!(parse_map_name(off, 4242), None, "{off:?}");
        }
        for on in [Some("1"), Some("true"), Some("TRUE"), Some("on"), Some(" On ")] {
            assert_eq!(
                parse_map_name(on, 4242).as_deref(),
                Some("Local\\LarpQaRemoteV1_4242"),
                "{on:?}"
            );
        }
        assert_eq!(
            parse_map_name(Some("Local\\CustomQaShm_7"), 4242).as_deref(),
            Some("Local\\CustomQaShm_7")
        );
    }

    #[test]
    fn screen_state_classification_covers_all_states_and_in_world_bink() {
        assert_eq!(classify_screen_state(None, false, false, false, false, 0), SCREEN_BOOT);
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Loading), true, false, false, false, 1),
            SCREEN_PREWARM
        );
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Loading), false, true, false, false, 5),
            SCREEN_BINK
        );
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Loading), false, false, false, false, 5),
            SCREEN_LOADING
        );
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Frontend), false, false, false, false, 10),
            SCREEN_FRONTEND
        );
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Playing), false, false, true, true, 20),
            SCREEN_PLAYING
        );
        // In-world Bink TV after world_entered must remain PLAYING, never BINK.
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Playing), false, true, true, true, 25),
            SCREEN_PLAYING
        );
        assert_eq!(
            classify_screen_state(
                Some(GamePauseState::NativePauseMenu),
                false,
                false,
                true,
                true,
                30
            ),
            SCREEN_NATIVE_PAUSE
        );
        assert_eq!(
            classify_screen_state(Some(GamePauseState::Cutscene), false, false, true, true, 35),
            SCREEN_CUTSCENE
        );
    }

    #[test]
    fn upscaler_and_fg_classification_match_abi_ids() {
        assert_eq!(map_upscaler_id(crate::dlss::OWN), UPSCALER_NATIVE);
        assert_eq!(map_upscaler_id(crate::dlss::DLSS), UPSCALER_DLSS_SR);
        assert_eq!(map_upscaler_id(crate::dlss::DLSS_RR), UPSCALER_DLSS_RR);
        assert_eq!(map_upscaler_id(crate::dlss::FSR), UPSCALER_FSR);
        assert_eq!(map_upscaler_id(crate::dlss::XESS), UPSCALER_XESS);
        assert_eq!(map_upscaler_id(crate::dlss::DITTO), UPSCALER_DITTOSR);

        assert_eq!(
            classify_fg_state(true, 4, 3, true, false, 0, 0, false, false, 0),
            (FG_BACKEND_STREAMLINE, FG_HEALTH_ACTIVE, 4)
        );
        assert_eq!(
            classify_fg_state(true, 1, 2, true, false, 0, 0, false, false, 0),
            (FG_BACKEND_STREAMLINE, FG_HEALTH_FALLBACK, 1)
        );
        assert_eq!(
            classify_fg_state(true, 1, 2, false, false, 0, 0, false, false, 0),
            (FG_BACKEND_STREAMLINE, FG_HEALTH_PAUSED, 1)
        );
        assert_eq!(
            classify_fg_state(false, 1, 0, false, true, 2, 1, true, false, 0),
            (FG_BACKEND_XEFG, FG_HEALTH_ACTIVE, 2)
        );
        assert_eq!(
            classify_fg_state(false, 1, 0, false, false, 0, 0, false, true, 1),
            (FG_BACKEND_NATIVE, FG_HEALTH_ACTIVE, 2)
        );
        assert_eq!(
            classify_fg_state(false, 1, 0, false, false, 0, 0, false, false, 0),
            (FG_BACKEND_OFF, FG_HEALTH_OFF, 1)
        );
    }

    #[test]
    fn seqlock_round_trip_and_concurrent_consistency() {
        let mut page = Box::new(LarpQaRemoteV1::default());
        let ptr: *mut LarpQaRemoteV1 = &mut *page;
        // Before first write, seq is 0 so read_seqlock returns None.
        assert!(unsafe { read_seqlock(ptr) }.is_none());

        let mut s = LarpQaRemoteV1::default();
        s.pid = 1337;
        s.qpc = 99_000;
        s.qpc_freq = 10_000_000;
        s.frame = 42;
        s.present_seq = 7;
        s.screen_state = SCREEN_PLAYING;
        s.flags = FLAG_WINDOW_FOCUSED | FLAG_WORLD_ENTERED | FLAG_GAMEPLAY_READY | FLAG_IN_VEHICLE;
        s.inbox_seq = 19;
        s.route_phase = ROUTE_FLY;
        s.route_zone_idx = 2;
        s.route_adherence_permille = 995;
        s.route_frame_idx = 123;
        unsafe { write_seqlock(ptr, &s) };

        let got = unsafe { read_seqlock(ptr) }.expect("valid snapshot after write");
        assert_eq!(got.magic, *b"LRQA");
        assert_eq!(got.version, 1);
        assert_eq!(got.size_bytes, 4096);
        assert_eq!(got.seq, 2);
        assert_eq!(got.pid, 1337);
        assert_eq!(got.frame, 42);
        assert_eq!(got.present_seq, 7);
        assert_eq!(got.screen_state, SCREEN_PLAYING);
        assert_eq!(got.flags, s.flags);
        assert_eq!(got.inbox_seq, 19);
        assert_eq!(got.route_phase, ROUTE_FLY);
        assert_eq!(got.route_adherence_permille, 995);
        assert_eq!(got.route_frame_idx, 123);

        // Concurrent writer/reader stress test: every observed snapshot must have matching
        // frame, qpc, inbox_seq, and route_frame_idx (no torn reads).
        struct SharedPtr(*mut LarpQaRemoteV1);
        unsafe impl Send for SharedPtr {}
        unsafe impl Sync for SharedPtr {}
        let shared = Arc::new(SharedPtr(ptr));
        let done = Arc::new(AtomicBool::new(false));
        let reader_ptr = Arc::clone(&shared);
        let reader_done = Arc::clone(&done);
        let reader = std::thread::spawn(move || {
            let mut reads = 0u64;
            while !reader_done.load(Ordering::Acquire) || reads < 100 {
                if let Some(snap) = unsafe { read_seqlock(reader_ptr.0) } {
                    assert_eq!(snap.seq & 1, 0, "observed odd seqlock sequence");
                    if snap.pid == 9999 {
                        let k = snap.frame;
                        assert_eq!(snap.qpc, k * 1000, "torn read on qpc");
                        assert_eq!(snap.inbox_seq, k + 7, "torn read on inbox_seq");
                        assert_eq!(snap.route_frame_idx, k as u32, "torn read on route_frame_idx");
                        assert_eq!(snap.ped_x.to_bits(), (k as f32).to_bits(), "torn read on ped_x");
                        reads += 1;
                    }
                }
            }
            reads
        });

        for k in 1u64..=4000 {
            let mut snap = LarpQaRemoteV1::default();
            snap.pid = 9999;
            snap.frame = k;
            snap.qpc = k * 1000;
            snap.inbox_seq = k + 7;
            snap.route_frame_idx = k as u32;
            snap.ped_x = k as f32;
            unsafe { write_seqlock(shared.0, &snap) };
        }
        done.store(true, Ordering::Release);
        let reads = reader.join().expect("reader thread");
        assert!(reads >= 100);
    }

    #[test]
    fn cross_crate_publishers_populate_world_fields() {
        set_inbox_seq(88);
        set_ped_state(10.5, -20.25, 3.5, 1.25, true, 7, 0xCAFE_BABE);
        set_camera_state(11.0, -21.0, 5.0, 12.5, 55.0);
        set_clock(14, 35, 59);
        set_route_state(ROUTE_FLY, 3, 987, 456);

        let mut snap = LarpQaRemoteV1::default();
        populate_published_world(&mut snap);
        assert_eq!(snap.inbox_seq, 88);
        assert_eq!(snap.ped_x, 10.5);
        assert_eq!(snap.ped_y, -20.25);
        assert_eq!(snap.ped_z, 3.5);
        assert_eq!(snap.ped_heading, 1.25);
        assert!(PED_IN_VEHICLE.load(Ordering::Relaxed));
        assert_eq!(snap.interior_id, 7);
        assert_eq!(snap.room_key, 0xCAFE_BABE);
        assert_eq!(snap.cam_x, 11.0);
        assert_eq!(snap.cam_y, -21.0);
        assert_eq!(snap.cam_z, 5.0);
        assert_eq!(snap.cam_vel_mps, 12.5);
        assert_eq!(snap.cam_fov_deg, 55.0);
        assert_eq!((snap.clock_h, snap.clock_m, snap.clock_s), (14, 35, 59));
        assert_eq!(snap.route_phase, ROUTE_FLY);
        assert_eq!(snap.route_zone_idx, 3);
        assert_eq!(snap.route_adherence_permille, 987);
        assert_eq!(snap.route_frame_idx, 456);
    }

    #[test]
    fn win32_file_mapping_round_trip_opens_read_only_and_decodes_seqlock() {
        use windows_sys::Win32::System::Memory::{FILE_MAP_READ, OpenFileMappingW};

        let map_name = format!("Local\\LarpQaRemoteV1_Test_{}", std::process::id());
        let writer = create_shm(&map_name).expect("CreateFileMappingW writer");
        let mut expected = LarpQaRemoteV1::default();
        expected.pid = std::process::id();
        expected.qpc = 123_456_789;
        expected.qpc_freq = 10_000_000;
        expected.present_seq = 55;
        expected.screen_state = SCREEN_PLAYING;
        expected.flags = FLAG_WINDOW_FOCUSED | FLAG_WORLD_ENTERED | FLAG_GAMEPLAY_READY;
        expected.inbox_seq = 9;
        expected.route_phase = ROUTE_FLY;
        expected.route_adherence_permille = 998;
        unsafe { write_seqlock(writer.view.cast::<LarpQaRemoteV1>(), &expected) };

        let wname = wide_nul(&map_name);
        let ro_handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wname.as_ptr()) };
        assert!(!ro_handle.is_null(), "OpenFileMappingW(FILE_MAP_READ) failed");
        let ro_view = unsafe { MapViewOfFile(ro_handle, FILE_MAP_READ, 0, 0, QA_REMOTE_SIZE as usize) }.Value;
        assert!(!ro_view.is_null(), "MapViewOfFile(FILE_MAP_READ) failed");

        let got = unsafe { read_seqlock(ro_view.cast::<LarpQaRemoteV1>()) }.expect("seqlock read");
        assert_eq!(got.magic, *b"LRQA");
        assert_eq!(got.version, 1);
        assert_eq!(got.size_bytes, 4096);
        assert_eq!(got.seq, 2);
        assert_eq!(got.pid, expected.pid);
        assert_eq!(got.present_seq, 55);
        assert_eq!(got.screen_state, SCREEN_PLAYING);
        assert_eq!(got.flags, expected.flags);
        assert_eq!(got.inbox_seq, 9);
        assert_eq!(got.route_phase, ROUTE_FLY);
        assert_eq!(got.route_adherence_permille, 998);
        assert!(got._pad.iter().all(|&b| b == 0), "padding must be zeroed");

        unsafe {
            let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: ro_view });
            let _ = CloseHandle(ro_handle);
        }
        drop(writer);
    }
}
