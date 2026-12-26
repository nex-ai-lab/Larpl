//! RT Ultra: native tuning and correctness guards for the title's ray-traced reflections,
//! global illumination, and local shadows (RT Ultra quality preset overrides, GPL-3.0-or-later,
//! verified against retail build b99f876b).
//!
//! Three independent layers:
//! - **Always-on Q3 guards (bug fixes, never disabled):** patches the 5 degenerate `[1, 1, 1, 1]`
//!   roughness/remap vectors (`1 / (e1 - e0) = NaN`), keeps `+0x6B4DF58` (`SR_UPSCALE`) synchronized
//!   with active GI tier (eliminates the 8x8 blue/purple dot grid on cars/metal), and clears
//!   aliased tile-list pointers before `SR_DESTROY` (`+0x358D170`) to prevent double-free crashes.
//! - **Experimental RT (`LARP_RT_EXPERIMENTAL=default|on|off`):** strictly opt-in; off when unset
//!   or `default`/`auto` (always-on Q3/NaN/SR_DESTROY guards remain active); only `on`/`1`/`true`
//!   enables Q2+/Q3 experimental RT.
//! - **Live denoiser preset (`LARP_RT_ULTRA=auto|crisp|max|raw|rr|off`):** off when unset (always-on
//!   Q3/SR_DESTROY crash guards remain active); `auto`/`crisp`/`max`/`raw`/`rr` opt into tuning.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};

// Retail build ray-tracing quality table (stride 0x100): High (Q2) and Ultra (Q3) rows.
const Q2: usize = 0x06B4_D960;
const Q3: usize = 0x06B4_DA60;
const Q3_PROBE_SPACING: usize = Q3;
const Q3_PROBE_MULT: usize = Q3 + 0x04;
const Q3_PROBE_SCALE: usize = Q3 + 0x0C;
const Q3_CAPS: [usize; 3] = [Q3 + 0x2C, Q3 + 0x30, Q3 + 0x38];
const Q3_ROUGH: [usize; 2] = [Q3 + 0x60, Q3 + 0x70];
const Q3_REMAP: [usize; 3] = [Q3 + 0x80, Q3 + 0x90, Q3 + 0xA0];
const LIVE_ROUGH: [usize; 3] = [0x06B4_DF70, 0x06B4_DF80, 0x06B4_DF90];
const LIVE_REMAP: [usize; 3] = [0x0876_E160, 0x0876_E170, 0x0876_E180];
const GI_TIER: usize = 0x06B4_DEF4;
const SR_UPSCALE: usize = 0x06B4_DF58;
const PROBE_CLAMP: usize = 0x06B4_DC88;
const STOCK_PROBE_CLAMP: i32 = 32;
const HALF_RATE_ROWS: [usize; 3] = [Q2 - 0x200, Q2 - 0x100, Q2];
const OPAQUE_GRID_SHIFT: usize = 0x20;
const PANE_GRID_SHIFTS: [usize; PANES] = [0x24, 0x28];
const GRID_SHIFT_READS: [(usize, &[u8]); 5] = [
    (0x01EE_AA4A, &[0xE8, 0xC1, 0x73, 0x56, 0x03]),
    (0x0545_1E25, &[0x48, 0x8D, 0x05, 0x34, 0xB9, 0x6F, 0x01]),
    (0x01EE_AA56, &[0x44, 0x8A, 0x70, 0x20]),
    (0x01EE_AA5A, &[0x8A, 0x58, 0x24]),
    (0x01EE_AA5D, &[0x40, 0x8A, 0x78, 0x28]),
];
const OPAQUE_CULL_REMAP: usize = 0x80;
const NEVER_CULL: [f32; 2] = [-1.0, -0.5];
const TILE_BUF_A: usize = 0x0876_E640;
const TILE_VIEW_A: usize = 0x0876_E660;
const TILE_BUF_B: usize = 0x0876_E680;
const TILE_VIEW_B: usize = 0x0876_E6A0;
const SR_RESET: usize = 0x01EE_A9E0;
const SR_RESET_ENTRY: [u8; 7] = [0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const ALPHA_RESOLVE_PICK: usize = 0x004D_773E;
const WATER_RESOLVE_PICK: usize = 0x004D_75D3;
const FULL_GRID_TIER: u8 = 3;
const SR_FRAME_UPDATE: usize = 0x0022_AEE0;
const SR_FRAME_UPDATE_ENTRY: [u8; 6] = [0x56, 0x53, 0x48, 0x83, 0xEC, 0x28];
const SR_DESTROY: usize = 0x0358_D170;
const SR_DESTROY_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];
// Stochastic reflections.
const SR_MIN_ALPHA2: usize = 0x06B4_DF00;
const SR_CAP1: usize = 0x06B4_DF18;
const SR_CAP2: usize = 0x06B4_DF1C;
const SR_DENOISE: usize = 0x06B4_DF28;
const SR_LOBE_BIAS: usize = 0x06B4_DF30;
const SR_MIN_BLEND: usize = 0x06B4_DF40;
const SR_ACTIVE: usize = 0x0876_E10C;
const SR_DENOISER_ACTIVE: usize = 0x0876_E1C0;
const SR_RAMP: usize = 0x06B4_DF48;
const SR_TRACE4: usize = 0x06B4_E010;
const SR_SPATIAL: usize = 0x06B4_E030;
// RT global illumination.
const GI_SCREEN_WEIGHT: usize = 0x06B4_DC94;
const GI_SCREEN_HYST: usize = 0x06B4_DC98;
const GI_HYST1: usize = 0x06B4_DD94;
const GI_HYST2: usize = 0x06B4_DD9C;
const GI_ITERS: usize = 0x06B4_DE20;
const GI_BATCH: usize = 0x06B4_DE24;
const GI_HYST3: usize = 0x06B4_DE28;
// RT local shadows.
const LS_BLEND: usize = 0x06B5_31DC;
const LS_BASE1: usize = 0x06B5_321C;
const LS_BASE2: usize = 0x06B5_3224;

const STOCK_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_TRACE4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];
const STOCK_LS: [f32; 3] = [1.0, 0.25, 0.75];
const SAFE_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const SAFE_REMAP: [f32; 4] = [0.0, 0.25, 0.0, 0.0];

#[cfg(test)]
const NVIDIA_VENDOR_ID: u32 = 0x10DE;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Tune {
    denoise: bool,
    spatial: i32,
    cap: i32,
    ramp: f32,
    min_blend: f32,
    min_alpha_scale: f32,
    trace_scale: f32,
    screen_hyst: f32,
    screen_weight: f32,
    hyst: [f32; 3],
    iters: i32,
    batch: u32,
    ls: [f32; 3],
}

/// 2.0 default: 2-pass reflection denoiser, 1.5x trace distance, stock GI temporal smoothing.
const CRISP: Tune = Tune {
    denoise: true,
    spatial: 2,
    cap: 2,
    ramp: 3.0,
    min_blend: 0.15,
    min_alpha_scale: 2.0,
    trace_scale: 1.5,
    screen_hyst: 0.995,
    screen_weight: 8.0,
    hyst: [0.995, 0.95, 0.95],
    iters: 1,
    batch: 12,
    ls: STOCK_LS,
};

/// 1.x aggressive tuning preset.
const MAX: Tune = Tune {
    denoise: true,
    spatial: 1,
    cap: 1,
    ramp: 2.0,
    min_blend: 0.25,
    min_alpha_scale: 3.0,
    trace_scale: 3.0,
    screen_hyst: 0.86,
    screen_weight: 3.5,
    hyst: [0.90, 0.82, 0.85],
    iters: 3,
    batch: 24,
    ls: [0.88, 0.35, 0.82],
};

/// 2.0 raw bypass: reflection denoisers disabled, 1 sample straight to upscaler/RR.
const RAW: Tune = Tune {
    denoise: false,
    spatial: 0,
    cap: 1,
    ramp: 1.5,
    min_blend: 0.30,
    min_alpha_scale: 4.0,
    trace_scale: 1.5,
    screen_hyst: 0.995,
    screen_weight: 8.0,
    hyst: [0.995, 0.95, 0.95],
    iters: 1,
    batch: 12,
    ls: STOCK_LS,
};

const NAMES: [&str; 5] = ["off", "crisp", "max", "raw", "auto"];

/// Parses `LARP_RT_ULTRA`: 0 off/stock/keep (default when unset), 1 crisp, 2 max, 3 raw/rr, 4 auto (Crisp).
pub(crate) fn parse_mode(value: Option<&str>) -> u32 {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("off" | "0" | "false" | "stock" | "keep") => 0,
        Some("auto") => 4,
        Some("crisp") => 1,
        Some("max") => 2,
        Some("raw" | "rr") => 3,
        Some(other) => {
            tracing::warn!("LARP_RT_ULTRA={other}: expected auto, crisp, max, raw, rr, stock, keep, or off; leaving off");
            0
        }
    }
}

static MODE_INIT: std::sync::Once = std::sync::Once::new();
static MODE_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

fn ensure_mode_init() -> u32 {
    MODE_INIT.call_once(|| {
        let initial = parse_mode(std::env::var("LARP_RT_ULTRA").ok().as_deref());
        let _ = MODE_OVERRIDE.compare_exchange(u32::MAX, initial, Release, Relaxed);
    });
    let v = MODE_OVERRIDE.load(Acquire);
    if v == u32::MAX { 0 } else { v }
}

pub fn ask_mode(m: u32) {
    let clamped = if m <= 3 { m } else { 0 };
    MODE_OVERRIDE.store(clamped, Release);
    if clamped != 0 && STOCK_OK.load(Relaxed) {
        TUNING.store(true, Relaxed);
    }
}

fn mode() -> u32 {
    ensure_mode_init()
}

fn q3_probes() -> (i32, i32, f32) {
    static P: OnceLock<(i32, i32, f32)> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("LARP_RT_Q3_PROBES").as_deref().map(str::trim) {
        Ok("16") => (16, 2, 2.0),
        Ok("8") => (8, 1, 4.0),
        Ok("" | "32") | Err(_) => (32, 4, 2.0),
        Ok(other) => {
            tracing::warn!("LARP_RT_Q3_PROBES={other}: expected 32, 16, or 8; defaulting to 32");
            (32, 4, 2.0)
        }
    })
}

/// Resolves `LARP_RT_EXPERIMENTAL` (`off` | `default` | `on`; strictly opt-in).
/// Only explicit `1`/`on`/`true` enables Q2+/Q3 experimental RT; unset, `default`,
/// and `auto` all keep experimental RT off while Layer 1 Q3/NaN/SR_DESTROY guards stay active.
pub(crate) fn experimental_for(env: Option<&str>, _adapter: Option<(u32, u64)>) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("0" | "off" | "false" | "default" | "auto") => false,
        Some("1" | "on" | "true") => true,
        Some(other) => {
            tracing::warn!("LARP_RT_EXPERIMENTAL={other}: expected on, off, or default; leaving off");
            false
        }
    }
}

fn experimental_asked() -> bool {
    let env = std::env::var("LARP_RT_EXPERIMENTAL").ok();
    let adapter = larp_gpu::adapter_info();
    let on = experimental_for(env.as_deref(), adapter);
    if let Some((vendor, vram)) = adapter {
        tracing::info!(
            vendor_id = format_args!("{vendor:#06x}"),
            vram_mb = vram >> 20,
            experimental_rt = on,
            "RT Ultra: native GPU adapter detection for LARP_RT_EXPERIMENTAL"
        );
    }
    on
}

static EXPERIMENTAL: AtomicBool = AtomicBool::new(false);
static Q3_READY: AtomicBool = AtomicBool::new(false);
static Q3_VERIFIED: AtomicBool = AtomicBool::new(false);
pub static UPSCALE_OK: AtomicBool = AtomicBool::new(false);

/// Whether experimental ray tracing (Q2+) is active.
pub fn experimental() -> bool {
    EXPERIMENTAL.load(Relaxed)
}

/// Whether global illumination Ultra runs as full-res Q3 (otherwise clamped to High).
pub fn q3_ready() -> bool {
    Q3_READY.load(Acquire)
}

struct StockGlobals {
    tuning: OnceLock<TuningGlobals>,
    lobe_bias: OnceLock<AtomicU64>,
}

impl StockGlobals {
    unsafe fn sync_lobe_bias(&self, base: usize, cut: bool) {
        let live = unsafe { read::<f32>(base, SR_LOBE_BIAS) };
        let bits = live.to_bits();
        let pair = self.lobe_bias.get_or_init(|| {
            tracing::info!(stock = live, "RT Ultra: captured reflection lobe bias");
            AtomicU64::new((u64::from(bits) << 32) | u64::from(bits))
        });
        // The low word tracks what we left in the image. A tunable reload
        // changes those bits and becomes the new value to restore.
        let last = pair.load(Relaxed);
        let stock = if bits == last as u32 { (last >> 32) as u32 } else { bits };
        let next = if cut { 0.0f32.to_bits() } else { stock };
        if bits != next {
            unsafe { at::<f32>(base, SR_LOBE_BIAS).write_volatile(f32::from_bits(next)) };
        }
        let state = (u64::from(stock) << 32) | u64::from(next);
        if state != last {
            pair.store(state, Relaxed);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TuningGlobals {
    denoise: u8,
    spatial: i32,
    cap1: i32,
    cap2: i32,
    ramp: f32,
    min_blend: f32,
    min_alpha2: [f32; 2],
    trace4: [f32; 4],
    screen_hyst: f32,
    screen_weight: f32,
    hyst: [f32; 3],
    iters: i32,
    batch: u32,
    ls: [f32; 3],
}

static STOCK_GLOBALS: StockGlobals = StockGlobals {
    tuning: OnceLock::new(),
    lobe_bias: OnceLock::new(),
};
static STOCK_OK: AtomicBool = AtomicBool::new(false);
pub static BASE: AtomicUsize = AtomicUsize::new(0);
static TUNING: AtomicBool = AtomicBool::new(false);
static WROTE: AtomicU32 = AtomicU32::new(0);
static LIVE_FIXES: AtomicU32 = AtomicU32::new(0);
static DOUBLE_FREES: AtomicU32 = AtomicU32::new(0);
static FULL_RATE: AtomicBool = AtomicBool::new(false);

fn full_rate_asked(raw: Option<&str>, rr_requested: bool) -> Option<bool> {
    match raw.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "1" | "full" => Some(true),
        "grid" => Some(false),
        "" | "auto" | "default" => rr_requested.then_some(true),
        "0" | "off" | "false" | "no" | "half" => None,
        other => {
            tracing::warn!("LARP_RR_FULL_RATE={other} is not half, full, grid or auto; keeping half rate");
            None
        }
    }
}

const fn compare_global_byte(site: usize, global: usize, value: u8) -> [u8; 7] {
    let [a, b, c, d] = (global.wrapping_sub(site + 7) as i32).to_le_bytes();
    [0x80, 0x3D, a, b, c, d, value]
}

unsafe fn pick_resolves_by_grid(base: usize) -> bool {
    [ALPHA_RESOLVE_PICK, WATER_RESOLVE_PICK].into_iter().all(|site| {
        let by_opaque = compare_global_byte(site, SR_UPSCALE, 0);
        let by_grid = compare_global_byte(site, GI_TIER, FULL_GRID_TIER);
        unsafe { larp_loader::callhook::patch_bytes(base + site, &by_opaque, &by_grid) }
            .inspect_err(|e| tracing::warn!("RT Ultra: glass and water resolves still follow the opaque grid ({e})"))
            .is_ok()
    })
}

pub const PANES: usize = larp_gpu::rrdecode::frontdoor::PANES;

struct StockPanes {
    base: usize,
    shifts: [[u8; HALF_RATE_ROWS.len()]; PANES],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum PaneGrid {
    Half = 0,
    Full = 1,
    Recreating = 2,
}

static STOCK_PANES: Mutex<Option<StockPanes>> = Mutex::new(None);
static PANES_ARMED: AtomicBool = AtomicBool::new(false);
static PANES_OBSERVED: AtomicBool = AtomicBool::new(false);
static PANE_PICKS: AtomicUsize = AtomicUsize::new(0);
static PANE_RATES_ASKED: AtomicU8 = AtomicU8::new(0);
static PANES_FULL_RATE: [AtomicBool; PANES] = [const { AtomicBool::new(false) }; PANES];
static PANE_GRIDS: [AtomicU8; PANES] = [const { AtomicU8::new(PaneGrid::Half as u8) }; PANES];

pub fn observe_pane_recreation() {
    PANES_OBSERVED.store(true, Release);
}

fn pane_cut_enabled(pane: usize) -> bool {
    [larp_gpu::rrhit::glass_cut_enabled, larp_gpu::rrhit::water_cut_enabled][pane]()
}

fn pane_wants_full_rate(pane: usize) -> bool {
    pane_cut_enabled(pane) && larp_gpu::dlss::rr_requested()
}

pub fn panes_full_rate() -> [bool; PANES] {
    PANES_FULL_RATE.each_ref().map(|full| full.load(Acquire))
}

pub fn pane_rate_pending(pane: usize) -> bool {
    PANES_ARMED.load(Acquire)
        && (pane_wants_full_rate(pane) != panes_full_rate()[pane]
            || PANE_GRIDS[pane].load(Acquire) == PaneGrid::Recreating as u8)
}

pub fn pane_cut_runs(pane: usize) -> bool {
    pane_cut_enabled(pane)
        && (!larp_gpu::dlss::rr_requested() || PANE_GRIDS[pane].load(Acquire) == PaneGrid::Full as u8)
}

pub fn follow_pane_rates() {
    if !PANES_ARMED.load(Acquire) {
        return;
    }
    let bits = |rates: [bool; PANES]| rates.into_iter().enumerate().fold(0, |bits, (pane, on)| bits | u8::from(on) << pane);
    let wanted = bits(std::array::from_fn(pane_wants_full_rate));
    if PANE_RATES_ASKED.swap(wanted, AcqRel) != wanted && wanted != bits(panes_full_rate()) {
        larp_gpu::upscaler::control::request_pt_reset();
    }
}

pub fn panes_recreated(full: [bool; PANES]) {
    for (grid, full) in PANE_GRIDS.iter().zip(full) {
        grid.store(if full { PaneGrid::Full } else { PaneGrid::Half } as u8, Release);
    }
    unsafe { sync_pane_picks(BASE.load(Relaxed)) };
}

pub fn panes_short_of_full_rate() -> [bool; PANES] {
    let full = panes_full_rate();
    std::array::from_fn(|pane| full[pane] && PANE_GRIDS[pane].load(Acquire) == PaneGrid::Half as u8)
}

pub fn pane_seen_whole(pane: usize) {
    if panes_short_of_full_rate()[pane] {
        let _ = PANE_GRIDS[pane].compare_exchange(PaneGrid::Half as u8, PaneGrid::Full as u8, AcqRel, Relaxed);
    }
}

unsafe fn sync_pane_picks(base: usize) {
    let picks = PANE_PICKS.load(Acquire);
    if picks == 0 || base == 0 {
        return;
    }
    let tier = unsafe { read::<i32>(base, GI_TIER) }.clamp(0, 3) as usize;
    let row = [HALF_RATE_ROWS[0], HALF_RATE_ROWS[1], HALF_RATE_ROWS[2], Q3][tier];
    for (pane, shift) in PANE_GRID_SHIFTS.into_iter().enumerate() {
        let full = unsafe { read::<u8>(base, row + shift) } == 0;
        unsafe { write(picks, pane, u8::from(full)) };
    }
}

unsafe fn pick_resolves_by_pane(base: usize) -> bool {
    let Ok(picks) = larp_loader::near_data(base + ALPHA_RESOLVE_PICK, PANES) else { return false };
    let sites = [ALPHA_RESOLVE_PICK, WATER_RESOLVE_PICK];
    let by_grid = sites.map(|site| compare_global_byte(site, GI_TIER, FULL_GRID_TIER));
    if sites.iter().zip(&by_grid).any(|(&site, code)| unsafe { read::<[u8; 7]>(base, site) } != *code) {
        return false;
    }
    PANE_PICKS.store(picks, Release);
    unsafe { sync_pane_picks(base) };
    sites.into_iter().zip(by_grid).enumerate().all(|(pane, (site, by_grid))| {
        let by_pane = compare_global_byte(base + site, picks + pane, 1);
        unsafe { larp_loader::callhook::patch_bytes(base + site, &by_grid, &by_pane) }.is_ok()
    })
}

unsafe fn stock_panes(base: usize) -> Option<StockPanes> {
    let code = GRID_SHIFT_READS
        .iter()
        .all(|&(at, code)| unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) } == code);
    let rows = PANE_GRID_SHIFTS.iter().all(|shift| {
        HALF_RATE_ROWS.iter().all(|row| unsafe { read::<u32>(base, row + shift) } == 1)
            && unsafe { read::<u32>(base, Q3 + shift) } == 0
    });
    (code && rows).then(|| StockPanes {
        base,
        shifts: PANE_GRID_SHIFTS.map(|shift| HALF_RATE_ROWS.map(|row| unsafe { read(base, row + shift) })),
    })
}

unsafe fn arm_pane_rates(base: usize, reset_hooked: bool, destroy_hooked: bool, resolves_by_grid: bool) {
    let observed = PANES_OBSERVED.load(Acquire);
    let stock = unsafe { stock_panes(base) };
    let safe = observed && reset_hooked && destroy_hooked && resolves_by_grid && stock.is_some();
    if !safe || !unsafe { pick_resolves_by_pane(base) } {
        tracing::warn!(
            observed, reset_hooked, destroy_hooked, resolves_by_grid, stock = stock.is_some(),
            "RT Ultra: glass and water reflections keep the title's ray rate"
        );
        return;
    }
    *STOCK_PANES.lock().unwrap_or_else(|e| e.into_inner()) = stock;
    PANES_ARMED.store(true, Release);
}

unsafe fn take_pane_rates(base: usize) {
    let stock = STOCK_PANES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(stock) = stock.as_ref().filter(|stock| stock.base == base) else { return };
    for (pane, shift) in PANE_GRID_SHIFTS.into_iter().enumerate() {
        PANE_GRIDS[pane].store(PaneGrid::Recreating as u8, Release);
        let full = pane_wants_full_rate(pane);
        for (row, stock) in HALF_RATE_ROWS.into_iter().zip(stock.shifts[pane]) {
            unsafe { write(base, row + shift, if full { 0 } else { stock }) };
        }
        if PANES_FULL_RATE[pane].swap(full, AcqRel) != full {
            tracing::info!(pane = ["glass", "water"][pane], full, "RT Ultra: pane reflection rate taken");
        }
    }
}

/// How often the opaque reflections are traced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ReflectionRate {
    Half = 0,
    Grid = 1,
    Full = 2,
}

impl ReflectionRate {
    fn of_boot(asked: Option<bool>) -> Self {
        match asked {
            None => Self::Half,
            Some(false) => Self::Grid,
            Some(true) => Self::Full,
        }
    }

    fn load(rate: &AtomicU8) -> Self {
        match rate.load(Acquire) {
            1 => Self::Grid,
            2 => Self::Full,
            _ => Self::Half,
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "half" => Some(Self::Half),
            "grid" => Some(Self::Grid),
            "1" | "full" => Some(Self::Full),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Half => "half",
            Self::Grid => "grid",
            Self::Full => "full",
        }
    }
}

struct StockRows {
    base: usize,
    culls: [[f32; 2]; 4],
    diag_rate: Option<ReflectionRate>,
}

impl StockRows {
    fn desired_rate(&self, rr: bool) -> ReflectionRate {
        self.diag_rate.unwrap_or_else(|| ReflectionRate::of_boot(env_full_rate(rr)))
    }
}

static STOCK_ROWS: Mutex<Option<StockRows>> = Mutex::new(None);
static ASKED_RATE: AtomicU8 = AtomicU8::new(0);
static RUNNING_RATE: AtomicU8 = AtomicU8::new(0);

/// Asks for the opaque reflection rate the title's next reflection reset starts with.
pub fn ask_reflection_rate(rate: Option<ReflectionRate>) -> Result<ReflectionRate, &'static str> {
    let mut stock = STOCK_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    let stock = stock.as_mut().ok_or("the reflection rate cannot be changed safely on this game build")?;
    stock.diag_rate = rate;
    let rate = stock.desired_rate(larp_gpu::dlss::rr_requested());
    stage_reflection_rate(rate);
    Ok(rate)
}

pub fn follow_reflection_rate(rr_requested: bool) -> bool {
    let stock = STOCK_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(stock) = stock.as_ref() {
        return stage_reflection_rate(stock.desired_rate(rr_requested));
    }
    false
}

fn stage_reflection_rate(rate: ReflectionRate) -> bool {
    ASKED_RATE.store(rate as u8, Release);
    let pending = reflection_rate_pending();
    if pending {
        larp_gpu::upscaler::control::request_pt_reset();
    }
    pending
}

/// The opaque reflection rate the title runs with.
pub fn reflection_rate() -> ReflectionRate {
    ReflectionRate::load(&RUNNING_RATE)
}

/// Whether an asked reflection rate still waits for the title's reflection reset.
pub fn reflection_rate_pending() -> bool {
    ReflectionRate::load(&ASKED_RATE) != reflection_rate()
}

unsafe fn take_reflection_rate(base: usize, select: impl FnOnce(&StockRows) -> ReflectionRate) {
    let stock = STOCK_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(stock) = stock.as_ref().filter(|stock| stock.base == base) else { return };
    let rate = select(stock);
    ASKED_RATE.store(rate as u8, Release);
    if rate == reflection_rate() {
        return;
    }
    let cull = |i: usize| if rate == ReflectionRate::Full { NEVER_CULL } else { stock.culls[i] };
    for (i, row) in HALF_RATE_ROWS.into_iter().enumerate() {
        unsafe {
            write(base, row + OPAQUE_GRID_SHIFT, u32::from(rate == ReflectionRate::Half));
            write(base, row + OPAQUE_CULL_REMAP, cull(i));
        }
    }
    if unsafe { read::<u32>(base, Q3 + OPAQUE_GRID_SHIFT) } == 0 {
        unsafe { write(base, Q3 + OPAQUE_CULL_REMAP, cull(HALF_RATE_ROWS.len())) };
    }
    FULL_RATE.store(rate != ReflectionRate::Half, Relaxed);
    RUNNING_RATE.store(rate as u8, Release);
    tracing::info!(rate = rate.as_str(), "RT Ultra: opaque reflection rate taken");
}

unsafe fn arm_full_rate(base: usize, asked: Option<bool>, destroy_hooked: bool, resolves_by_grid: bool) {
    let stock = HALF_RATE_ROWS
        .iter()
        .all(|row| unsafe { read::<u32>(base, row + OPAQUE_GRID_SHIFT) } == 1);
    let upscale = UPSCALE_OK.load(Relaxed);
    if !(stock && upscale && destroy_hooked && resolves_by_grid) {
        if asked.is_some() {
            tracing::warn!(stock, upscale, destroy_hooked, resolves_by_grid, "LARP_RR_FULL_RATE: a safety check failed; keeping half rate");
        }
        return;
    }
    let [low, medium, high] = HALF_RATE_ROWS;
    let culls = [low, medium, high, Q3].map(|row| unsafe { read(base, row + OPAQUE_CULL_REMAP) });
    *STOCK_ROWS.lock().unwrap_or_else(|e| e.into_inner()) = Some(StockRows { base, culls, diag_rate: None });
    unsafe { take_reflection_rate(base, |_| ReflectionRate::of_boot(asked)) };
}

fn at<T: Copy>(base: usize, rva: usize) -> *mut T {
    (base + rva) as *mut T
}

/// # Safety
/// `base` is the mapped title image and `rva` points to writable data of type `T`.
unsafe fn read<T: Copy>(base: usize, rva: usize) -> T {
    unsafe { at::<T>(base, rva).read_volatile() }
}

/// # Safety
/// As [`read`].
unsafe fn write<T: Copy + PartialEq>(base: usize, rva: usize, v: T) {
    unsafe {
        if at::<T>(base, rva).read_volatile() != v {
            at::<T>(base, rva).write_volatile(v);
        }
    }
}

fn degenerate(v: [f32; 4]) -> bool {
    v.iter().any(|value| !value.is_finite()) || ((v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5)
}

unsafe fn stock_mismatches(base: usize) -> Vec<&'static str> {
    let mut bad = Vec::new();
    let f = |rva| unsafe { read::<f32>(base, rva) };
    let i = |rva| unsafe { read::<i32>(base, rva) };
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    if i(Q2 + 0x40) != 24 { bad.push("Q2 SSR steps") }
    if i(Q2 + 0xF0) != 16 { bad.push("Q2 probe atlas") }
    if !near(f(Q2 + 0x70), 0.5) || !near(f(Q2 + 0x74), 0.75) { bad.push("Q2 roughness") }
    if !near(f(SR_RAMP), 8.0) { bad.push("SR ramp") }
    if !near(f(SR_MIN_BLEND), 0.05) { bad.push("SR min blend") }
    if !near(f(SR_MIN_ALPHA2), 0.025) || !near(f(SR_MIN_ALPHA2 + 4), 0.05) { bad.push("SR min alpha") }
    if !near(f(SR_TRACE4), 75.0) || !near(f(SR_TRACE4 + 4), 150.0) { bad.push("SR trace distance") }
    if !near(f(GI_SCREEN_HYST), 0.995) || !near(f(GI_SCREEN_WEIGHT), 8.0) { bad.push("screen probes") }
    if !near(f(GI_HYST1), 0.995) || !near(f(GI_HYST2), 0.95) || !near(f(GI_HYST3), 0.95) { bad.push("radiance cache") }
    if i(GI_ITERS) != 1 || i(GI_BATCH) != 8 { bad.push("radiance cache rate") }
    if !near(f(LS_BLEND), 1.0) || !near(f(LS_BASE1), 0.25) || !near(f(LS_BASE2), 0.75) { bad.push("local shadows") }
    bad
}

unsafe fn q3_mismatches(base: usize) -> Vec<&'static str> {
    let mut bad = Vec::new();
    let i = |rva| unsafe { read::<i32>(base, rva) };
    let scale = unsafe { read::<f32>(base, Q3_PROBE_SCALE) };
    if i(Q3_PROBE_SPACING) != 8
        || i(Q3_PROBE_MULT) != 1
        || !scale.is_finite()
        || (scale - 4.0).abs() > 1e-4
    {
        bad.push("Q3 screen probes");
    }
    if Q3_CAPS.iter().any(|&c| i(c) != 16) {
        bad.push("Q3 reflection passes");
    }
    if i(PROBE_CLAMP) != STOCK_PROBE_CLAMP {
        bad.push("probe spacing clamp");
    }
    bad
}

unsafe fn guard_q3(base: usize) -> u32 {
    let mut n = 0;
    unsafe {
        for (rvas, safe) in [
            (&Q3_ROUGH[..], SAFE_ROUGH),
            (&Q3_REMAP[..], SAFE_REMAP),
            (&LIVE_ROUGH[..], SAFE_ROUGH),
            (&LIVE_REMAP[..], SAFE_REMAP),
        ] {
            for &rva in rvas {
                if degenerate(read(base, rva)) {
                    write(base, rva, safe);
                    n += 1;
                }
            }
        }
    }
    n
}

unsafe fn sync_upscale(base: usize) {
    unsafe { sync_pane_picks(base) };
    if UPSCALE_OK.load(Relaxed) {
        unsafe {
            let tier: i32 = read(base, GI_TIER);
            let full_res = FULL_RATE.load(Relaxed) || tier == 3 && q3_ready();
            write(base, SR_UPSCALE, u8::from(!full_res));
            larp_gpu::rrhit::set_full_res_reflections(full_res);
        }
    }
}

/// Opt-in override (`LARP_RT_PROBE_ATLAS_32=1`) for raising the radiance cache
/// probe atlas from stock 16 to 32. Off by default because 32 breaks interior
/// mirror reflections (render phase 43 neon pink/blue blowout).
fn parse_probe_atlas_32(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
}

fn probe_atlas_32_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_probe_atlas_32(std::env::var("LARP_RT_PROBE_ATLAS_32").ok().as_deref()))
}

/// Patches the Q2+ experimental RT row (`Q2 + 0x40` SSR steps -> 32; leaves `Q2 + 0xF0`
/// radiance probe atlas at stock 16 unless `atlas_32` is explicitly opted in).
unsafe fn apply_q2_plus_row(q2_row: *mut u8, atlas_32: bool) {
    unsafe {
        q2_row.add(0x40).cast::<i32>().write_unaligned(32i32);
        if atlas_32 {
            q2_row.add(0xF0).cast::<i32>().write_unaligned(32i32);
        }
    }
}

/// Clamps Q3 radiance probe atlas (`Q3 + 0xF0`, natively 32) back to stock 16 unless
/// `atlas_32` is explicitly opted in so interior mirror reflections never blow out neon.
unsafe fn apply_q3_probe_atlas(q3_row: *mut u8, atlas_32: bool) {
    if !atlas_32 {
        unsafe { q3_row.add(0xF0).cast::<i32>().write_unaligned(16i32) };
    }
}

fn q3_wanted() -> bool {
    experimental() || crate::settings::gi_ultra_requested()
}

unsafe fn write_q3_row(base: usize, reset_clamp: bool) {
    let (spacing, mult, scale) = q3_probes();
    let (cap, passes) = if denoise_active_now() { (2, 2) } else { (1, 0) };
    unsafe {
        write(base, Q3_PROBE_SPACING, spacing);
        write(base, Q3_PROBE_MULT, mult);
        write(base, Q3_PROBE_SCALE, scale);
        write(base, Q3_CAPS[0], cap);
        write(base, Q3_CAPS[1], cap);
        write(base, Q3_CAPS[2], passes);
        apply_q3_probe_atlas((base + Q3) as *mut u8, probe_atlas_32_enabled());
        if reset_clamp {
            write(base, PROBE_CLAMP, if q3_wanted() { spacing.max(8) } else { STOCK_PROBE_CLAMP });
        }
    }
}

pub unsafe extern "C" fn on_sr_reset(_regs: *mut larp_loader::callhook::Regs) {
    let base = BASE.load(Relaxed);
    unsafe {
        release_shared_tile_lists(base, "SR_RESET");
        guard_q3(base);
        if q3_ready() {
            write_q3_row(base, true);
        }
        // The menu changes the upscaler without staging a rate. Follow the mode
        // latched for this reset without requesting another one.
        let rr = larp_gpu::dlss::upscaler_mode() == larp_gpu::dlss::DLSS_RR;
        take_reflection_rate(base, |stock| stock.desired_rate(rr));
        take_pane_rates(base);
        sync_upscale(base);
    }
}

unsafe extern "C" fn on_sr_frame_update(_regs: *mut larp_loader::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base != 0 {
        let cut = larp_gpu::rrdecode::frontdoor::opaque_cut_active()
            && unsafe { read::<u8>(base, SR_ACTIVE) == 1 && read::<u8>(base, SR_DENOISER_ACTIVE) == 1 };
        unsafe {
            sync_upscale(base);
            STOCK_GLOBALS.sync_lobe_bias(base, cut);
        }
    }
}

/// # Safety
/// Install once on a verified title image before its render threads start.
pub unsafe fn install_baked_frame_update(base: usize) -> bool {
    unsafe {
        larp_loader::callhook::hook_entry(
            base + SR_FRAME_UPDATE,
            &SR_FRAME_UPDATE_ENTRY,
            on_sr_frame_update,
        )
    }
    .is_ok()
}

/// Holds `SR_UPSCALE` at full resolution for this frame while full-rate reflections are armed.
pub fn sync_armed_frame(base: usize) {
    if FULL_RATE.load(Relaxed) {
        unsafe { sync_upscale(base) };
    }
}

pub unsafe extern "C" fn on_sr_destroy(_regs: *mut larp_loader::callhook::Regs) {
    unsafe { release_shared_tile_lists(BASE.load(Relaxed), "SR_DESTROY") };
}

unsafe fn release_shared_tile_lists(base: usize, before: &str) {
    let mut cleared = 0;
    unsafe {
        for (a, b) in [(TILE_BUF_A, TILE_BUF_B), (TILE_VIEW_A, TILE_VIEW_B)] {
            for k in 0..3 {
                let x: u64 = read(base, a + k * 8);
                if x != 0 && x == read::<u64>(base, b + k * 8) {
                    at::<u64>(base, a + k * 8).write_volatile(0);
                    cleared += 1;
                }
            }
        }
    }
    if cleared > 0 && DOUBLE_FREES.fetch_add(1, Relaxed) < 4 {
        tracing::info!(
            cleared,
            before,
            "RT Ultra: cleared aliased reflection tile pointers to prevent double-free"
        );
    }
}

/// Installs always-on Q3 guards, SR_RESET/SR_DESTROY hooks, and optional Experimental RT / live preset.
pub fn install(base: usize) -> bool {
    let guarded = prepare_globals(base);
    let reset = unsafe { larp_loader::callhook::hook_entry(base + SR_RESET, &SR_RESET_ENTRY, on_sr_reset) };
    let destroy = unsafe { larp_loader::callhook::hook_entry(base + SR_DESTROY, &SR_DESTROY_ENTRY, on_sr_destroy) };
    let frame_update =
        unsafe { larp_loader::callhook::hook_entry(base + SR_FRAME_UPDATE, &SR_FRAME_UPDATE_ENTRY, on_sr_frame_update) };
    if let Err(e) = &frame_update {
        tracing::warn!("RT Ultra: sr_frame_update hook not placed ({e}); SR_UPSCALE is kept per-frame by the settings thread only");
    }
    if let Err(e) = &reset {
        tracing::warn!("RT Ultra: SR_RESET hook not placed ({e}); guards apply per-frame only");
    }
    if let Err(e) = &destroy {
        tracing::warn!("RT Ultra: SR_DESTROY hook not placed ({e}); GI Ultra stays held at High");
    }
    unsafe {
        let by_grid = pick_resolves_by_grid(base);
        arm_full_rate(base, boot_full_rate(), destroy.is_ok(), by_grid);
        arm_pane_rates(base, reset.is_ok(), destroy.is_ok(), by_grid);
    }
    install_tuning(base, guarded, reset.is_ok() && destroy.is_ok());
    reset.is_ok()
}

fn verify_q3(base: usize, hooks_in: bool) {
    if !hooks_in || !UPSCALE_OK.load(Relaxed) {
        tracing::warn!("RT Ultra: Q3 requires the reset and destroy hooks and a verified SR_UPSCALE switch");
        return;
    }
    let mismatch = unsafe { q3_mismatches(base) };
    if !mismatch.is_empty() {
        tracing::warn!("RT Ultra: Q3 safety clamps skipped because stock values differ ({})", mismatch.join(", "));
        return;
    }
    Q3_VERIFIED.store(true, Release);
}

fn arm_q3_at(base: usize) {
    if q3_ready() || !Q3_VERIFIED.load(Acquire) {
        return;
    }
    unsafe { write_q3_row(base, false) };
    Q3_READY.store(true, Release);
    unsafe { sync_upscale(base) };
    tracing::info!(probes = q3_probes().0, "RT Ultra: full-res Q3 safety clamps installed");
}

/// Makes the full-resolution Q3 row safe to select, or says why this run cannot.
pub fn arm_q3() -> Result<(), &'static str> {
    let base = BASE.load(Relaxed);
    if base == 0 && !crate::settings::applied() {
        return Ok(());
    }
    arm_q3_at(base);
    if q3_ready() { Ok(()) } else { Err("the Ultra GI safety guards are not available on this game build") }
}

fn install_tuning(base: usize, guarded: u32, hooks_in: bool) {
    let m = mode();
    let q2plus = experimental_asked();
    verify_q3(base, hooks_in);
    if q2plus || crate::settings::gi_ultra_requested() {
        arm_q3_at(base);
        if q3_ready() {
            unsafe { write(base, PROBE_CLAMP, q3_probes().0.max(8)) };
        }
    }
    if m == 0 && !q2plus {
        tracing::info!(guarded, "RT Ultra: always-on Q3 guards active; experimental RT and live denoiser preset off");
        return;
    }
    if !ensure_stock_captured(base) {
        return;
    }
    if q2plus {
        let atlas_32 = probe_atlas_32_enabled();
        unsafe { apply_q2_plus_row((base + Q2) as *mut u8, atlas_32) };
        EXPERIMENTAL.store(true, Relaxed);
        let (spacing, ..) = q3_probes();
        tracing::info!(
            guarded,
            full_res_q3 = q3_ready(),
            q3_probes = spacing,
            probe_atlas = if atlas_32 { 32 } else { 16 },
            "RT Ultra: experimental RT enabled (Q2+ 32 SSR steps, probe atlas at {} + full-res Q3)",
            if atlas_32 { "32 (opt-in)" } else { "stock 16" }
        );
    }
    if m != 0 {
        TUNING.store(true, Relaxed);
        tracing::info!(preset = NAMES[m as usize], "RT Ultra: live denoiser preset enabled (LARP_RT_ULTRA)");
    }
}

fn tune_for_mode(m: u32) -> (u32, Tune) {
    match m {
        2 => (2, MAX),
        3 => (3, RAW),
        _ => (1, CRISP),
    }
}

fn active_tune(m: u32) -> Option<(u32, Tune)> {
    (m != 0).then(|| tune_for_mode(m))
}

fn denoise_active_now() -> bool {
    active_tune(mode()).is_none_or(|(_, t)| t.denoise)
}

unsafe fn read_stock_globals(base: usize) -> TuningGlobals {
    unsafe {
        TuningGlobals {
            denoise: read(base, SR_DENOISE),
            spatial: read(base, SR_SPATIAL),
            cap1: read(base, SR_CAP1),
            cap2: read(base, SR_CAP2),
            ramp: read(base, SR_RAMP),
            min_blend: read(base, SR_MIN_BLEND),
            min_alpha2: read(base, SR_MIN_ALPHA2),
            trace4: read(base, SR_TRACE4),
            screen_hyst: read(base, GI_SCREEN_HYST),
            screen_weight: read(base, GI_SCREEN_WEIGHT),
            hyst: [read(base, GI_HYST1), read(base, GI_HYST2), read(base, GI_HYST3)],
            iters: read(base, GI_ITERS),
            batch: read(base, GI_BATCH),
            ls: [read(base, LS_BLEND), read(base, LS_BASE1), read(base, LS_BASE2)],
        }
    }
}

unsafe fn apply_tune(base: usize, t: Tune) {
    unsafe {
        tune_reflections(base, t);
        tune_gi(base, t);
    }
}

unsafe fn tune_reflections(base: usize, t: Tune) {
    unsafe {
        write(base, SR_DENOISE, u8::from(t.denoise));
        write(base, SR_SPATIAL, if t.denoise { t.spatial } else { 0 });
        write(base, SR_CAP1, t.cap);
        write(base, SR_CAP2, t.cap);
        write(base, SR_RAMP, t.ramp);
        write(base, SR_MIN_BLEND, t.min_blend);
        let alpha = STOCK_MIN_ALPHA2.map(|a| (a * t.min_alpha_scale).clamp(0.005, 0.5));
        write(base, SR_MIN_ALPHA2, alpha);
        write(base, SR_TRACE4, STOCK_TRACE4.map(|d| (d * t.trace_scale).clamp(50.0, 600.0)));
    }
}

unsafe fn tune_gi(base: usize, t: Tune) {
    unsafe {
        write(base, GI_SCREEN_HYST, t.screen_hyst);
        write(base, GI_SCREEN_WEIGHT, t.screen_weight);
        write(base, GI_HYST1, t.hyst[0]);
        write(base, GI_HYST2, t.hyst[1]);
        write(base, GI_HYST3, t.hyst[2]);
        write(base, GI_ITERS, t.iters);
        write(base, GI_BATCH, t.batch);
        write(base, LS_BLEND, t.ls[0]);
        write(base, LS_BASE1, t.ls[1]);
        write(base, LS_BASE2, t.ls[2]);
    }
}

unsafe fn restore_stock_globals(base: usize, s: &TuningGlobals) {
    unsafe {
        restore_reflections(base, s);
        restore_gi(base, s);
    }
}

unsafe fn restore_reflections(base: usize, s: &TuningGlobals) {
    unsafe {
        write(base, SR_DENOISE, s.denoise);
        write(base, SR_SPATIAL, s.spatial);
        write(base, SR_CAP1, s.cap1);
        write(base, SR_CAP2, s.cap2);
        write(base, SR_RAMP, s.ramp);
        write(base, SR_MIN_BLEND, s.min_blend);
        write(base, SR_MIN_ALPHA2, s.min_alpha2);
        write(base, SR_TRACE4, s.trace4);
    }
}

unsafe fn restore_gi(base: usize, s: &TuningGlobals) {
    unsafe {
        write(base, GI_SCREEN_HYST, s.screen_hyst);
        write(base, GI_SCREEN_WEIGHT, s.screen_weight);
        write(base, GI_HYST1, s.hyst[0]);
        write(base, GI_HYST2, s.hyst[1]);
        write(base, GI_HYST3, s.hyst[2]);
        write(base, GI_ITERS, s.iters);
        write(base, GI_BATCH, s.batch);
        write(base, LS_BLEND, s.ls[0]);
        write(base, LS_BASE1, s.ls[1]);
        write(base, LS_BASE2, s.ls[2]);
    }
}

/// Per-frame RT guard and live denoiser update (invoked from `settings::asking` or fallback thread).
pub fn frame() {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    unsafe {
        let n = guard_q3(base);
        if n > 0 && LIVE_FIXES.fetch_add(1, Relaxed) < 4 {
            tracing::info!(n, "RT Ultra: patched degenerate ultra reflection vector to finite range");
        }
        sync_upscale(base);
    }
    follow_pane_rates();
    let m = mode();
    if m != 0 && !STOCK_OK.load(Relaxed) && !ensure_stock_captured(base) {
        return;
    }
    if !TUNING.load(Relaxed) && !STOCK_OK.load(Relaxed) {
        return;
    }
    match active_tune(m) {
        Some((which, t)) => {
            unsafe { apply_tune(base, t) };
            if WROTE.swap(which, Relaxed) != which {
                if q3_ready() {
                    unsafe { write_q3_row(base, false) };
                }
                tracing::info!(
                    preset = ["", "crisp", "max", "raw (reflection denoisers off)"][which as usize],
                    "RT Ultra: live denoiser preset applied"
                );
            }
        }
        None => {
            if WROTE.swap(0, Relaxed) != 0 {
                if let Some(stock) = STOCK_GLOBALS.tuning.get() {
                    unsafe { restore_stock_globals(base, stock) };
                }
                if q3_ready() {
                    unsafe { write_q3_row(base, false) };
                }
                tracing::info!("RT Ultra: restored the stock reflection denoiser");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lobe_bias_restores_the_latest_stock_bits_when_the_cut_stops() {
        let mock = title_guard::Guarded::new(SR_LOBE_BIAS + 0x1000);
        let stock = StockGlobals { tuning: OnceLock::new(), lobe_bias: OnceLock::new() };
        unsafe {
            let base = mock.base;
            let live = at::<f32>(base, SR_LOBE_BIAS);
            live.write_volatile(0.2);
            stock.sync_lobe_bias(base, true);
            assert_eq!(live.read_volatile().to_bits(), 0);
            live.write_volatile(0.35);
            stock.sync_lobe_bias(base, true);
            stock.sync_lobe_bias(base, true);
            assert_eq!(live.read_volatile().to_bits(), 0);
            stock.sync_lobe_bias(base, false);
            assert_eq!(live.read_volatile().to_bits(), 0.35f32.to_bits());

            // An external write of -0.0 differs from our +0.0 on the wire.
            stock.sync_lobe_bias(base, true);
            live.write_volatile(-0.0);
            stock.sync_lobe_bias(base, true);
            stock.sync_lobe_bias(base, false);
            assert_eq!(live.read_volatile().to_bits(), (-0.0f32).to_bits());
        }
    }

    #[test]
    fn the_presets_keep_the_values_in_range() {
        for t in [CRISP, MAX, RAW] {
            assert!(t.ramp >= 1.0 && t.min_blend <= 0.5 && t.trace_scale <= 3.0);
            assert!(t.hyst.iter().all(|h| (0.5..1.0).contains(h)));
        }
        assert!(!RAW.denoise && RAW.spatial == 0);
        assert_eq!(CRISP.spatial, 2);
        assert_eq!(CRISP.trace_scale, 1.5);
        assert_eq!((CRISP.screen_hyst, CRISP.screen_weight), (0.995, 8.0));
        assert_eq!(CRISP.hyst, [0.995, 0.95, 0.95]);
        assert_eq!((RAW.screen_hyst, RAW.screen_weight), (0.995, 8.0));
        assert_eq!(RAW.hyst, [0.995, 0.95, 0.95]);
    }

    #[test]
    fn the_safe_vectors_are_finite_and_the_stock_one_is_not() {
        assert!(degenerate([1.0; 4]));
        for v in [SAFE_ROUGH, SAFE_REMAP] {
            assert!(!degenerate(v));
            assert!((1.0 / (v[1] - v[0])).is_finite());
        }
    }

    #[test]
    fn writes_only_what_differs_and_reads_back() {
        let mut mem = vec![0u128; 4];
        let base = mem.as_mut_ptr() as usize;
        unsafe {
            write(base, 16, [1.0f32; 4]);
            assert_eq!(read::<[f32; 4]>(base, 16), [1.0; 4]);
            write(base, 16, SAFE_ROUGH);
            assert_eq!(read::<[f32; 4]>(base, 16), SAFE_ROUGH);
        }
    }

    #[test]
    fn mode_selection_defaults_off_and_supports_all_modes() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("")), 0);
        assert_eq!(parse_mode(Some("off")), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("unknown")), 0);
        assert_eq!(parse_mode(Some("auto")), 4);
        assert_eq!(tune_for_mode(4), (1, CRISP));
        assert_eq!(parse_mode(Some("crisp")), 1);
        assert_eq!(parse_mode(Some("max")), 2);
        assert_eq!(tune_for_mode(2), (2, MAX));
        assert_eq!(parse_mode(Some("raw")), 3);
        assert_eq!(parse_mode(Some("rr")), 3);
        assert_eq!(tune_for_mode(3), (3, RAW));
    }

    #[test]
    fn ultra_gi_opt_in_installs_q3_safety_clamps_without_experimental_rt() {
        const CHILD: &str = "LARP_TEST_ULTRA_GI_GUARDS";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env("LARP_RT_GI_ULTRA", "1")
                .env_remove("LARP_RT_EXPERIMENTAL")
                .env("LARP_RT_ULTRA", "off")
                .env("LARP_RT_Q3_PROBES", "16")
                .env_remove("LARP_RT_PROBE_ATLAS_32")
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
            return;
        }

        let mock = title_guard::Guarded::new(0x0880_0000);
        let base = mock.base;
        unsafe {
            write(base, Q2 + 0x40, 24i32);
            write(base, Q3_PROBE_SPACING, 8i32);
            write(base, Q3_PROBE_MULT, 1i32);
            write(base, Q3_PROBE_SCALE, f32::NAN);
            for cap in Q3_CAPS {
                write(base, cap, 16i32);
            }
            write(base, PROBE_CLAMP, 32i32);
            write(base, Q3 + 0xF0, 32i32);
            write(base, Q3_ROUGH[0], [1.0f32; 4]);
            write(base, LIVE_REMAP[0], [f32::NAN, 1.0, 1.0, 1.0]);
            write(base, GI_TIER, 3i32);
            write(base, SR_UPSCALE, 1u8);
        }
        UPSCALE_OK.store(true, Relaxed);
        let guarded = unsafe { guard_q3(base) };
        assert_eq!(guarded, 2);

        install_tuning(base, guarded, true);
        assert!(!q3_ready(), "a nonfinite stock probe scale fails the Q3 identity check");
        unsafe { write(base, Q3_PROBE_SCALE, 4.0f32) };
        install_tuning(base, guarded, false);
        assert!(!q3_ready(), "missing hooks hold Q3 off");
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 1);

        install_tuning(base, guarded, true);
        assert!(q3_ready());
        assert!(!experimental());
        assert_eq!(unsafe { read::<i32>(base, Q2 + 0x40) }, 24);
        assert_eq!(unsafe { read::<i32>(base, Q3_PROBE_SPACING) }, 16);
        assert_eq!(unsafe { read::<i32>(base, Q3_PROBE_MULT) }, 2);
        assert_eq!(unsafe { read::<f32>(base, Q3_PROBE_SCALE) }, 2.0);
        assert_eq!(Q3_CAPS.map(|rva| unsafe { read::<i32>(base, rva) }), [2, 2, 2]);
        assert_eq!(unsafe { read::<i32>(base, PROBE_CLAMP) }, 16);
        assert_eq!(unsafe { read::<i32>(base, Q3 + 0xF0) }, 16);
        assert_eq!(unsafe { read::<[f32; 4]>(base, Q3_ROUGH[0]) }, SAFE_ROUGH);
        assert_eq!(unsafe { read::<[f32; 4]>(base, LIVE_REMAP[0]) }, SAFE_REMAP);
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 0);
    }

    #[test]
    fn experimental_rt_defaults_off_unless_explicitly_opted_in() {
        let gb = 1024u64 * 1024 * 1024;
        for off in [None, Some(""), Some("default"), Some("auto"), Some("off"), Some("0"), Some("false"), Some("typo")] {
            assert!(!experimental_for(off, Some((NVIDIA_VENDOR_ID, 32 * gb))));
            assert!(!experimental_for(off, Some((NVIDIA_VENDOR_ID, 16 * gb))));
            assert!(!experimental_for(off, Some((NVIDIA_VENDOR_ID, 12 * gb))));
            assert!(!experimental_for(off, Some((NVIDIA_VENDOR_ID, 8 * gb))));
            assert!(!experimental_for(off, Some((0x1002, 24 * gb))));
            assert!(!experimental_for(off, None));
        }
        assert!(experimental_for(Some("on"), Some((NVIDIA_VENDOR_ID, 32 * gb))));
        assert!(experimental_for(Some("on"), Some((NVIDIA_VENDOR_ID, 8 * gb))));
        assert!(experimental_for(Some("1"), Some((0x1002, 8 * gb))));
        assert!(experimental_for(Some("true"), None));
        assert!(experimental_for(Some(" ON "), Some((NVIDIA_VENDOR_ID, 16 * gb))));
    }

    #[test]
    fn probe_atlas_32_defaults_off_to_protect_interior_mirrors() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("16")] {
            assert!(!parse_probe_atlas_32(off), "{off:?}");
        }
        for on in [Some("1"), Some("on"), Some("ON"), Some("true"), Some(" 1 ")] {
            assert!(parse_probe_atlas_32(on), "{on:?}");
        }
    }

    #[test]
    fn experimental_q2_and_q3_keep_probe_atlas_16_by_default_and_preserve_32_ssr_steps() {
        const ROW_STRIDE: usize = Q3 - Q2;
        assert_eq!(ROW_STRIDE, 0x100);

        let mut table = [0u8; ROW_STRIDE * 2];
        let q2 = table.as_mut_ptr();
        let q3 = unsafe { q2.add(ROW_STRIDE) };
        let read_i32 = |ptr: *const u8, off: usize| unsafe { ptr.add(off).cast::<i32>().read_unaligned() };
        let write_i32 = |ptr: *mut u8, off: usize, v: i32| unsafe { ptr.add(off).cast::<i32>().write_unaligned(v) };

        // Stock console table values: Q2 has 16 SSR steps and probe atlas 16; Q3 natively has probe atlas 32.
        write_i32(q2, 0x40, 16);
        write_i32(q2, 0xF0, 16);
        write_i32(q3, 0xF0, 32);

        // Default (`atlas_32 = false`): Q2+ raises SSR steps to 32, leaves Q2 probe atlas at 16,
        // and clamps Q3 probe atlas back to 16 so interior mirrors never blow out neon.
        unsafe {
            apply_q2_plus_row(q2, false);
            apply_q3_probe_atlas(q3, false);
        }
        assert_eq!(read_i32(q2, 0x40), 32);
        assert_eq!(read_i32(q2, 0xF0), 16);
        assert_eq!(read_i32(q3, 0xF0), 16);

        // Opt-in (`LARP_RT_PROBE_ATLAS_32=1` -> `atlas_32 = true`): both rows allow 32.
        write_i32(q3, 0xF0, 32);
        unsafe {
            apply_q2_plus_row(q2, true);
            apply_q3_probe_atlas(q3, true);
        }
        assert_eq!(read_i32(q2, 0x40), 32);
        assert_eq!(read_i32(q2, 0xF0), 32);
        assert_eq!(read_i32(q3, 0xF0), 32);
    }

    #[test]
    fn only_a_named_preset_tunes_the_reflection_denoiser() {
        for off in [None, Some(""), Some("   "), Some("OFF"), Some("0"), Some("false"), Some("stock"), Some("keep")] {
            assert_eq!(active_tune(parse_mode(off)), None, "{off:?}");
        }
        for (name, tuned) in [("crisp", (1, CRISP)), ("max", (2, MAX)), ("raw", (3, RAW)), ("auto", (1, CRISP))] {
            assert_eq!(active_tune(parse_mode(Some(name))), Some(tuned), "{name}");
        }
    }

    #[test]
    fn a_boot_without_ultra_gi_verifies_q3_and_arms_it_only_when_asked() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let base = mock.base;
        unsafe {
            write(base, Q3_PROBE_SPACING, 8i32);
            write(base, Q3_PROBE_MULT, 1i32);
            write(base, Q3_PROBE_SCALE, 4.0f32);
            for cap in Q3_CAPS {
                write(base, cap, 16i32);
            }
            write(base, PROBE_CLAMP, 32i32);
            write(base, SR_UPSCALE, 1u8);
            write(base, GI_TIER, 2i32);
        }
        let row = || (unsafe { read::<i32>(base, Q3_PROBE_SPACING) }, Q3_CAPS.map(|cap| unsafe { read::<i32>(base, cap) }));
        prepare_baked(base);
        assert!(!q3_ready());
        assert_eq!(row(), (8, [16; 3]));

        crate::settings::ask_gi_ultra(true).unwrap();
        assert!(q3_ready());
        assert_eq!(row(), (32, [2; 3]));
        unsafe {
            write(base, GI_TIER, 3i32);
            on_sr_reset(std::ptr::null_mut());
        }
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 0);

        crate::settings::ask_gi_ultra(false).unwrap();
        unsafe {
            write(base, PROBE_CLAMP, 8i32);
            write(base, GI_TIER, 2i32);
            on_sr_reset(std::ptr::null_mut());
        }
        assert_eq!(unsafe { (read::<i32>(base, PROBE_CLAMP), read::<u8>(base, SR_UPSCALE)) }, (32, 1));

        Q3_READY.store(false, Release);
        Q3_VERIFIED.store(false, Release);
        UPSCALE_OK.store(false, Relaxed);
        BASE.store(0, Relaxed);
        larp_gpu::rrhit::set_full_res_reflections(false);
    }

    #[test]
    fn install_on_an_unset_boot_touches_nothing_on_the_raw_switch_page() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let page = SR_SPATIAL & !0xfff;
        mock.guard(page, page + 0x1000);
        assert!(!install(mock.base));
        frame();
        unsafe { on_sr_reset(std::ptr::null_mut()) };
        BASE.store(0, Relaxed);
        UPSCALE_OK.store(false, Relaxed);
        assert_eq!(mock.hits(), 0);
        let _ = unsafe { read::<i32>(mock.base, SR_SPATIAL) };
        assert_eq!(mock.hits(), 1);
    }

    #[test]
    fn an_unset_boot_with_a_tune_live_runs_the_release_writes() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let base = mock.base;
        unsafe {
            write(base, SR_UPSCALE, 1u8);
            write(base, GI_TIER, 3i32);
            write(base, SR_SPATIAL, 4i32);
        }
        assert!(!install(base));
        assert!(!q3_ready());
        unsafe { on_sr_reset(std::ptr::null_mut()) };
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 1);
        frame();
        let stock = unsafe { read_stock_globals(base) };
        let _ = STOCK_GLOBALS.tuning.set(stock);
        TUNING.store(true, Relaxed);
        STOCK_OK.store(true, Relaxed);
        unsafe { apply_tune(base, RAW) };
        assert_eq!(unsafe { read::<i32>(base, SR_SPATIAL) }, 0);
        WROTE.store(3, Relaxed);
        frame();
        assert_eq!((WROTE.load(Relaxed), unsafe { read::<i32>(base, SR_SPATIAL) }), (0, 4));
        unsafe {
            apply_tune(base, RAW);
            restore_stock_globals(base, &stock);
            write(base, SR_UPSCALE, 1u8);
            sync_upscale(base);
        }
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 1);
        BASE.store(0, Relaxed);
        TUNING.store(false, Relaxed);
        STOCK_OK.store(false, Relaxed);
        UPSCALE_OK.store(false, Relaxed);
    }

    #[test]
    fn full_rate_follows_the_default_only_when_no_value_is_named() {
        for rr in [false, true] {
            for (raw, asked) in [
                (None, rr.then_some(true)),
                (Some(""), rr.then_some(true)),
                (Some(" Auto "), rr.then_some(true)),
                (Some("default"), rr.then_some(true)),
                (Some("0"), None),
                (Some("half"), None),
                (Some("OFF"), None),
                (Some("false"), None),
                (Some("no"), None),
                (Some("on"), None),
                (Some("2"), None),
                (Some(" GRID "), Some(false)),
                (Some("1"), Some(true)),
                (Some("full"), Some(true)),
            ] {
                assert_eq!(full_rate_asked(raw, rr), asked, "{raw:?} {rr}");
            }
        }
    }

    #[test]
    fn never_cull_is_armed_at_boot_only_for_ray_reconstruction() {
        use larp_gpu::dlss;
        const CHILD: &str = "LARP_TEST_BOOT_FULL_RATE";
        if std::env::var_os(CHILD).is_none() {
            for value in [None, Some("0"), Some("grid")] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", std::thread::current().name().unwrap()]).env(CHILD, "1");
                match value {
                    Some(value) => child.env("LARP_RR_FULL_RATE", value),
                    None => child.env_remove("LARP_RR_FULL_RATE"),
                };
                let output = child.output().unwrap();
                assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
            }
            return;
        }
        let [stock, rr] = match std::env::var("LARP_RR_FULL_RATE").as_deref() {
            Ok("0") => [None, None],
            Ok("grid") => [Some(false), Some(false)],
            _ => [None, Some(true)],
        };
        for other in [None, Some(dlss::OWN), Some(dlss::DLSS), Some(dlss::FSR), Some(dlss::DITTO), Some(dlss::XESS)] {
            dlss::ask_upscaler(other);
            assert_eq!(boot_full_rate(), stock, "{other:?}");
        }
        dlss::ask_upscaler(Some(dlss::DLSS_RR));
        assert_eq!(boot_full_rate(), rr);
    }

    #[test]
    fn full_rate_switch_only_updates_the_requested_retail_opaque_fields() {
        let _serial = title_guard::serial();
        let stock_cull = [0.0f32, 0.25];
        for (asked, stock_grid, upscale_ok, hooked, by_grid, expected_grid, expected_cull) in [
            (None, [1, 1, 1], true, true, true, [1, 1, 1], stock_cull),
            (Some(false), [1, 1, 1], true, true, true, [0, 0, 0], stock_cull),
            (Some(true), [1, 1, 1], true, true, true, [0, 0, 0], [-1.0, -0.5]),
            (Some(true), [1, 1, 2], true, true, true, [1, 1, 2], stock_cull),
            (Some(true), [1, 1, 1], false, true, true, [1, 1, 1], stock_cull),
            (Some(true), [1, 1, 1], true, false, true, [1, 1, 1], stock_cull),
            (Some(false), [1, 1, 1], true, false, true, [1, 1, 1], stock_cull),
            (Some(false), [1, 1, 1], true, true, false, [1, 1, 1], stock_cull),
        ] {
            let mock = title_guard::Guarded::new(0x0880_0000);
            let base = mock.base;
            let (rows, q3, upscale, armed) = unsafe {
                for (row, grid) in HALF_RATE_ROWS.into_iter().zip(stock_grid) {
                    write(base, row + 0x20, [grid, 1u32, 2]);
                    write(base, row + 0x80, stock_cull);
                }
                write(base, Q3 + OPAQUE_CULL_REMAP, stock_cull);
                write(base, GI_TIER, 2i32);
                write(base, SR_UPSCALE, 1u8);
                UPSCALE_OK.store(upscale_ok, Relaxed);
                arm_full_rate(base, asked, hooked, by_grid);
                sync_upscale(base);
                (
                    HALF_RATE_ROWS.map(|row| (read::<[u32; 3]>(base, row + 0x20), read::<[f32; 2]>(base, row + 0x80))),
                    read::<[f32; 2]>(base, Q3 + OPAQUE_CULL_REMAP),
                    read::<u8>(base, SR_UPSCALE),
                    FULL_RATE.swap(false, Relaxed),
                )
            };
            UPSCALE_OK.store(false, Relaxed);
            larp_gpu::rrhit::set_full_res_reflections(false);
            assert_eq!(rows, expected_grid.map(|grid| ([grid, 1, 2], expected_cull)), "{asked:?}");
            assert_eq!(q3, expected_cull, "Q3 cull {asked:?}");
            assert_eq!(armed, expected_grid == [0; 3], "{asked:?}");
            assert_eq!(upscale, u8::from(!armed), "{asked:?}");
        }
    }

    #[test]
    fn explicit_full_rate_keeps_never_cull_across_cut_changes() {
        let title = testing::ReflectionTitle::booted(Some(true));
        let base = BASE.load(Relaxed);
        ask_reflection_rate(Some(ReflectionRate::Full)).unwrap();
        let armed = title.rows();
        assert_eq!(armed.1, [NEVER_CULL; 4]);
        for cut in [true, false, true] {
            larp_gpu::rrhit::set_reflection_cut_enabled(cut);
            unsafe {
                STOCK_GLOBALS.sync_lobe_bias(base, cut);
                on_sr_frame_update(std::ptr::null_mut());
            }
            title.frame_reset();
            frame();
            let (grids, culls, _) = title.rows();
            assert_eq!((grids, culls), (armed.0, armed.1), "cut {cut}");
            assert_eq!(reflection_rate(), ReflectionRate::Full, "cut {cut}");
        }
        ask_reflection_rate(Some(ReflectionRate::Half)).unwrap();
        title.frame_reset();
        assert_eq!(title.rows().1, [testing::STOCK_CULL; 4], "only an asked half rate gives the title its cull back");
    }

    #[test]
    fn the_reflection_rate_switches_at_the_reset_and_half_rate_gives_the_title_its_rows_back() {
        use testing::{ReflectionTitle, STOCK_CULL};
        let rows = |grid: u32, cull: [f32; 2]| ([[grid, 1, 1]; 3], [cull; 4], grid as u8);
        for (boot, booted) in [
            (None, ReflectionRate::Half),
            (Some(false), ReflectionRate::Grid),
            (Some(true), ReflectionRate::Full),
        ] {
            let title = ReflectionTitle::booted(boot);
            ask_reflection_rate(Some(booted)).unwrap();
            title.frame_reset();
            assert_eq!((reflection_rate(), reflection_rate_pending()), (booted, false));
            for (rate, after) in [
                (ReflectionRate::Full, rows(0, NEVER_CULL)),
                (ReflectionRate::Half, rows(1, STOCK_CULL)),
                (ReflectionRate::Grid, rows(0, STOCK_CULL)),
                (ReflectionRate::Full, rows(0, NEVER_CULL)),
                (ReflectionRate::Grid, rows(0, STOCK_CULL)),
                (ReflectionRate::Half, rows(1, STOCK_CULL)),
            ] {
                let (before, running) = (title.rows(), reflection_rate());
                ask_reflection_rate(Some(rate)).unwrap();
                assert_eq!(title.rows(), before, "nothing changes before the title's reset");
                assert_eq!((reflection_rate(), reflection_rate_pending()), (running, rate != running));
                title.frame_reset();
                assert_eq!(title.rows(), after, "{boot:?} {rate:?}");
                assert_eq!((reflection_rate(), reflection_rate_pending()), (rate, false));
            }
        }
        assert!(ask_reflection_rate(Some(ReflectionRate::Full)).is_err(), "no checked rows, no switch");
        assert!(!reflection_rate_pending());
    }

    const LIST_A: [[u64; 3]; 2] = [[0x1100, 0x1200, 0x1300], [0x2100, 0x2200, 0x2300]];
    const LIST_B: [[u64; 3]; 2] = [[0x3100, 0x3200, 0x3300], [0x4100, 0x4200, 0x4300]];

    #[test]
    fn a_reset_that_leaves_full_rate_hands_each_shared_tile_list_to_one_owner() {
        let title = testing::ReflectionTitle::booted(Some(true));
        let [buffers, views] = LIST_B;
        title.make_tile_lists([buffers, views, buffers, views]);
        ask_reflection_rate(Some(ReflectionRate::Half)).unwrap();
        title.frame_reset();
        assert_eq!(reflection_rate(), ReflectionRate::Half);
        assert_eq!(title.tile_lists(), [[0; 3], [0; 3], buffers, views], "the title would release both names of one list");
    }

    #[test]
    fn tile_lists_of_their_own_are_kept_by_the_reset_and_the_teardown() {
        let title = testing::ReflectionTitle::booted(None);
        let [buffers, views] = LIST_A;
        let [other_buffers, other_views] = LIST_B;
        let mut one_shared = [buffers, views, other_buffers, other_views];
        for made in [[[0; 3]; 4], one_shared] {
            title.make_tile_lists(made);
            title.frame_reset();
            unsafe { on_sr_destroy(std::ptr::null_mut()) };
            assert_eq!(title.tile_lists(), made);
        }
        one_shared[0][1] = other_buffers[1];
        title.make_tile_lists(one_shared);
        unsafe { on_sr_destroy(std::ptr::null_mut()) };
        one_shared[0][1] = 0;
        assert_eq!(title.tile_lists(), one_shared, "only the shared name goes");
    }

    struct ResolvePicks(title_guard::Guarded);

    impl ResolvePicks {
        fn retail() -> Self {
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mock = title_guard::Guarded::new(0x0880_0000);
            let mut was = 0;
            let executable =
                unsafe { VirtualProtect((mock.base + 0x4D_7000) as *const _, 0x1000, PAGE_EXECUTE_READWRITE, &mut was) };
            assert_ne!(executable, 0);
            for (at, code) in [
                (0x4D_75D3, &[0x80, 0x3D, 0x7E, 0x69, 0x67, 0x06, 0x00, 0xB8, 0x16, 0, 0, 0, 0x0F, 0x84, 0x6D, 0x01, 0, 0][..]),
                (0x4D_75E5, &[0x80, 0x3D, 0x6D, 0x69, 0x67, 0x06, 0x00, 0xB8, 0x0F, 0, 0, 0, 0x0F, 0x84, 0x5B, 0x01, 0, 0]),
                (0x4D_75F7, &[0x5B, 0xC3]),
                (0x4D_7700, &[0x53, 0x89, 0xCB, 0x83, 0xFB, 0x02, 0x0F, 0x84, 0xC7, 0xFE, 0xFF, 0xFF, 0xEB, 0x24]),
                (0x4D_7732, &[0xB8, 0x14, 0, 0, 0, 0xEB, 0x05]),
                (0x4D_773E, &[0x80, 0x3D, 0x13, 0x68, 0x67, 0x06, 0x00, 0x74, 0x0B, 0x83, 0xFB, 0x01]),
                (0x4D_774A, &[0xB9, 0x0E, 0, 0, 0, 0x0F, 0x44, 0xC1, 0x5B, 0xC3]),
            ] {
                unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (mock.base + at) as *mut u8, code.len()) };
            }
            unsafe { write(mock.base, 0x06B4_DF59, 1u8) };
            Self(mock)
        }

        fn passes(&self, upscale: u8, tier: i32) -> [u32; 2] {
            let pick: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(self.0.base + 0x4D_7700) };
            unsafe {
                write(self.0.base, SR_UPSCALE, upscale);
                write(self.0.base, GI_TIER, tier);
            }
            [1, 2].map(|layer| pick(layer))
        }
    }

    #[test]
    fn glass_and_water_resolve_for_their_own_grid_whatever_the_opaque_grid_is() {
        const HALF_GRID: [u32; 2] = [0x0E, 0x0F];
        const FULL_GRID: [u32; 2] = [0x14, 0x16];
        let _serial = title_guard::serial();
        let picks = ResolvePicks::retail();
        assert_eq!([1, 0].map(|upscale| picks.passes(upscale, 2)), [HALF_GRID, FULL_GRID]);

        assert!(unsafe { pick_resolves_by_grid(picks.0.base) });
        for upscale in [0, 1] {
            assert_eq!(
                [0, 1, 2, 3].map(|tier| picks.passes(upscale, tier)),
                [HALF_GRID, HALF_GRID, HALF_GRID, FULL_GRID],
                "opaque upscale {upscale}"
            );
        }
    }

    #[test]
    fn each_pane_resolves_for_the_grid_its_own_row_gives_it() {
        const HALF: [u32; 2] = [0x0E, 0x0F];
        const FULL: [u32; 2] = [0x14, 0x16];
        let _serial = title_guard::serial();
        let picks = ResolvePicks::retail();
        let base = picks.0.base;
        unsafe {
            for row in HALF_RATE_ROWS {
                write(base, row + OPAQUE_GRID_SHIFT, [1u32; 3]);
            }
            assert!(!pick_resolves_by_pane(base), "the picks do not follow the grid yet");
            assert_eq!(PANE_PICKS.load(Relaxed), 0);
            assert!(pick_resolves_by_grid(base) && pick_resolves_by_pane(base));
        }
        for full in [[false, false], [true, false], [false, true], [true, true]] {
            for (shift, full) in PANE_GRID_SHIFTS.into_iter().zip(full) {
                for row in HALF_RATE_ROWS {
                    unsafe { write(base, row + shift, u8::from(!full)) };
                }
            }
            for (upscale, tier) in [(0, 0), (1, 0), (0, 1), (1, 2), (0, 3), (1, 3)] {
                let _ = picks.passes(upscale, tier);
                unsafe { sync_pane_picks(base) };
                let expected: [u32; 2] = std::array::from_fn(|pane| if full[pane] || tier == 3 { FULL } else { HALF }[pane]);
                assert_eq!(picks.passes(upscale, tier), expected, "{full:?} tier {tier} opaque upscale {upscale}");
            }
        }
        testing::forget_panes();
    }

    fn in_a_child_of_its_own() -> bool {
        const CHILD: &str = "LARP_TEST_PANE_RATES";
        if std::env::var_os(CHILD).is_some() {
            return false;
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", std::thread::current().name().unwrap()]).env(CHILD, "1");
        for cut in ["LARP_RR_GLASS_CUT", "LARP_RR_WATER_CUT"] {
            child.env(cut, "0");
        }
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        true
    }

    fn ray_reconstruction(on: bool) {
        use larp_gpu::dlss;
        dlss::ask_upscaler(Some(if on { dlss::DLSS_RR } else { dlss::OWN }));
        assert_eq!(dlss::rr_requested(), on);
    }

    const HALF_ROWS: [u32; 4] = [1, 1, 1, 0];
    const FULL_ROWS: [u32; 4] = [0; 4];

    #[test]
    fn each_pane_cut_flips_its_own_rows_at_the_reset_and_gives_the_stock_bytes_back() {
        if in_a_child_of_its_own() {
            return;
        }
        use larp_gpu::rrhit::{set_glass_cut_enabled, set_water_cut_enabled};
        let title = testing::ReflectionTitle::booted(None);
        ray_reconstruction(true);
        ask_reflection_rate(Some(ReflectionRate::Half)).unwrap();
        let opaque = title.rows().0.map(|row| row[0]);
        let shifts = |full: [bool; PANES]| full.map(|full| if full { FULL_ROWS } else { HALF_ROWS });
        let mut running = [false; PANES];
        assert_eq!(title.pane_shifts(), shifts(running));
        for wanted in [[true, false], [true, true], [false, true], [false, false], [true, true], [false, false]] {
            set_glass_cut_enabled(wanted[0]);
            set_water_cut_enabled(wanted[1]);
            assert_eq!(title.pane_shifts(), shifts(running), "nothing changes before the title's reset");
            assert_eq!([0, 1].map(pane_rate_pending), [0, 1].map(|pane| wanted[pane] != running[pane]));
            title.frame_reset();
            assert_eq!(title.pane_shifts(), shifts(wanted));
            assert_eq!(panes_full_rate(), wanted);
            assert_eq!([0, 1].map(pane_rate_pending), [true; PANES], "the targets are not made yet");
            assert_eq!([0, 1].map(pane_cut_runs), [false; PANES]);
            panes_recreated(wanted);
            assert_eq!([0, 1].map(pane_rate_pending), [false; PANES]);
            assert_eq!([0, 1].map(pane_cut_runs), wanted);
            assert_eq!(title.rows().0.map(|row| row[0]), opaque, "the opaque rate is its own");
            assert_eq!(reflection_rate(), ReflectionRate::Half);
            running = wanted;
        }
        ray_reconstruction(false);
    }

    #[test]
    fn the_opaque_rate_leaves_the_panes_alone() {
        if in_a_child_of_its_own() {
            return;
        }
        let title = testing::ReflectionTitle::booted(None);
        ray_reconstruction(true);
        larp_gpu::rrhit::set_water_cut_enabled(true);
        for rate in [ReflectionRate::Full, ReflectionRate::Half, ReflectionRate::Grid, ReflectionRate::Half] {
            ask_reflection_rate(Some(rate)).unwrap();
            title.recreates();
            assert_eq!(title.pane_shifts(), [HALF_ROWS, FULL_ROWS], "{rate:?}");
            assert_eq!(reflection_rate(), rate);
        }
        ray_reconstruction(false);
    }

    #[test]
    fn panes_take_the_full_rate_only_under_ray_reconstruction_in_both_boot_orders() {
        if in_a_child_of_its_own() {
            return;
        }
        for rr_first in [true, false] {
            let title = testing::ReflectionTitle::booted(None);
            larp_gpu::rrhit::set_glass_cut_enabled(true);
            for rr in [rr_first, !rr_first, rr_first, !rr_first] {
                ray_reconstruction(rr);
                title.recreates();
                assert_eq!(title.pane_shifts(), [if rr { FULL_ROWS } else { HALF_ROWS }, HALF_ROWS], "RR first {rr_first}, RR {rr}");
                assert!(pane_cut_runs(0) && !pane_rate_pending(0));
            }
        }
        ray_reconstruction(false);
    }

    #[test]
    fn a_pane_whose_targets_do_not_match_is_not_acknowledged() {
        if in_a_child_of_its_own() {
            return;
        }
        let title = testing::ReflectionTitle::booted(None);
        ray_reconstruction(true);
        larp_gpu::rrhit::set_glass_cut_enabled(true);
        title.frame_reset();
        panes_recreated([false; PANES]);
        assert!(!pane_rate_pending(0) && !pane_cut_runs(0));
        ray_reconstruction(false);
    }

    #[test]
    fn a_pane_seen_whole_after_its_recreation_runs_only_while_its_full_rate_is_taken() {
        if in_a_child_of_its_own() {
            return;
        }
        let title = testing::ReflectionTitle::booted(None);
        ray_reconstruction(true);
        larp_gpu::rrhit::set_glass_cut_enabled(true);
        pane_seen_whole(0);
        assert!(!pane_cut_runs(0), "the reset has not taken the rate");
        title.frame_reset();
        pane_seen_whole(0);
        assert!(!pane_cut_runs(0) && pane_rate_pending(0), "a resolve of the old targets proves nothing");
        panes_recreated([false; PANES]);
        assert_eq!(panes_short_of_full_rate(), [true, false]);
        pane_seen_whole(1);
        assert_eq!([0, 1].map(pane_cut_runs), [false; PANES]);
        pane_seen_whole(0);
        assert_eq!([0, 1].map(pane_cut_runs), [true, false]);
        assert_eq!(panes_short_of_full_rate(), [false; PANES]);
        larp_gpu::rrhit::set_glass_cut_enabled(false);
        title.recreates();
        pane_seen_whole(0);
        larp_gpu::rrhit::set_glass_cut_enabled(true);
        assert!(!pane_cut_runs(0) && pane_rate_pending(0));
        ray_reconstruction(false);
    }

    #[test]
    fn pane_rates_are_refused_on_an_image_that_is_not_retail() {
        if in_a_child_of_its_own() {
            return;
        }
        let _serial = title_guard::serial();
        ray_reconstruction(true);
        let rows: Vec<(usize, u8)> = PANE_GRID_SHIFTS
            .into_iter()
            .flat_map(|shift| HALF_RATE_ROWS.map(|row| (row + shift, 2)).into_iter().chain([(Q3 + shift, 1)]))
            .collect();
        let code = GRID_SHIFT_READS.into_iter().flat_map(|(at, code)| (0..code.len()).map(move |i| (at + i, !code[i])));
        for (at, other) in rows.into_iter().chain(code) {
            let mock = title_guard::Guarded::new(0x0880_0000);
            let base = mock.base;
            unsafe {
                testing::retail_grid_shifts(base);
                assert!(stock_panes(base).is_some());
                write(base, at, other);
                BASE.store(base, Relaxed);
                assert!(pick_resolves_by_grid(base));
                observe_pane_recreation();
                arm_pane_rates(base, true, true, true);
                larp_gpu::rrhit::set_glass_cut_enabled(true);
                larp_gpu::rrhit::set_water_cut_enabled(true);
                let before = PANE_GRID_SHIFTS.map(|shift| HALF_RATE_ROWS.map(|row| read::<u32>(base, row + shift)));
                on_sr_reset(std::ptr::null_mut());
                assert_eq!(PANE_GRID_SHIFTS.map(|shift| HALF_RATE_ROWS.map(|row| read::<u32>(base, row + shift))), before);
                assert_eq!(read::<[u8; 7]>(base, ALPHA_RESOLVE_PICK), compare_global_byte(ALPHA_RESOLVE_PICK, GI_TIER, FULL_GRID_TIER));
            }
            assert!(!pane_rate_pending(0) && !pane_cut_runs(0), "{at:#x}");
            testing::forget_panes();
            BASE.store(0, Relaxed);
        }
        ray_reconstruction(false);
    }

    #[test]
    fn pane_rates_need_every_hook() {
        let _serial = title_guard::serial();
        for missing in 0..4 {
            let mock = title_guard::Guarded::new(0x0880_0000);
            let [observed, reset, destroy, by_grid] = std::array::from_fn(|hook| hook != missing);
            unsafe {
                testing::retail_grid_shifts(mock.base);
                assert!(pick_resolves_by_grid(mock.base));
                if observed {
                    observe_pane_recreation();
                }
                arm_pane_rates(mock.base, reset, destroy, by_grid);
            }
            assert!(!PANES_ARMED.load(Relaxed) && PANE_PICKS.load(Relaxed) == 0, "{missing}");
            testing::forget_panes();
        }
    }

    #[test]
    fn the_resolve_picks_are_left_alone_on_code_that_is_not_retail() {
        let _serial = title_guard::serial();
        let picks = ResolvePicks::retail();
        let other = [0x80u8, 0x3D, 0, 0, 0, 0, 1];
        unsafe {
            write(picks.0.base, ALPHA_RESOLVE_PICK, other);
            assert!(!pick_resolves_by_grid(picks.0.base));
            assert_eq!(read::<[u8; 7]>(picks.0.base, ALPHA_RESOLVE_PICK), other);
        }
    }

    #[test]
    fn the_armed_frame_sync_undoes_a_title_rewrite_only_while_full_rate_is_armed() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let base = mock.base;
        UPSCALE_OK.store(true, Relaxed);
        let results = [(false, 2i32), (true, 0), (true, 2), (true, 3)].map(|(armed, tier)| {
            FULL_RATE.store(armed, Relaxed);
            larp_gpu::rrhit::set_full_res_reflections(false);
            let upscale = [(); 2].map(|()| unsafe {
                write(base, GI_TIER, tier);
                write(base, SR_UPSCALE, 1u8);
                sync_armed_frame(base);
                read::<u8>(base, SR_UPSCALE)
            });
            (armed, upscale, larp_gpu::rrhit::full_res_reflections())
        });
        FULL_RATE.store(false, Relaxed);
        UPSCALE_OK.store(false, Relaxed);
        larp_gpu::rrhit::set_full_res_reflections(false);
        for (armed, upscale, published) in results {
            assert_eq!(upscale, [u8::from(!armed); 2]);
            assert_eq!(published, armed);
        }
    }

    #[test]
    fn the_frame_update_hook_puts_the_resolve_back_after_the_time_of_day_update_flips_it() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let base = mock.base;
        BASE.store(base, Relaxed);
        UPSCALE_OK.store(true, Relaxed);
        Q3_READY.store(true, Release);
        for (tier, expected) in [(3i32, 0u8), (2, 1), (0, 1)] {
            unsafe {
                write(base, GI_TIER, tier);
                write(base, SR_UPSCALE, 1u8);
                on_sr_frame_update(std::ptr::null_mut());
            }
            assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, expected, "tier {tier}");
        }
        unsafe {
            write(base, GI_TIER, 3i32);
            write(base, SR_UPSCALE, 1u8);
        }
        UPSCALE_OK.store(false, Relaxed);
        unsafe { on_sr_frame_update(std::ptr::null_mut()) };
        assert_eq!(unsafe { read::<u8>(base, SR_UPSCALE) }, 1);
        Q3_READY.store(false, Release);
        BASE.store(0, Relaxed);
        unsafe { on_sr_frame_update(std::ptr::null_mut()) };
        larp_gpu::rrhit::set_full_res_reflections(false);
    }

    #[test]
    fn the_frame_update_entry_is_three_whole_instructions_of_the_retail_build() {
        assert_eq!(SR_FRAME_UPDATE, 0x22_AEE0);
        assert_eq!(SR_FRAME_UPDATE_ENTRY, [0x56, 0x53, 0x48, 0x83, 0xEC, 0x28]);
        assert!(SR_FRAME_UPDATE_ENTRY.len() >= 5);
        assert_eq!(SR_FRAME_UPDATE_ENTRY[..2], [0x56, 0x53]);
        assert_eq!(SR_FRAME_UPDATE_ENTRY[2..], [0x48, 0x83, 0xEC, 0x28]);
    }

    #[test]
    fn the_frame_update_hook_is_refused_on_code_that_is_not_the_retail_entry() {
        let _serial = title_guard::serial();
        let mock = title_guard::Guarded::new(0x0880_0000);
        let refused = unsafe {
            larp_loader::callhook::hook_entry(mock.base + SR_FRAME_UPDATE, &SR_FRAME_UPDATE_ENTRY, on_sr_frame_update)
        };
        assert!(refused.is_err());
    }

}

fn ensure_stock_captured(base: usize) -> bool {
    if STOCK_OK.load(Relaxed) && STOCK_GLOBALS.tuning.get().is_some() {
        return true;
    }
    let bad = unsafe { stock_mismatches(base) };
    if !bad.is_empty() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("RT Ultra: stock globals mismatch ({}); leaving tuning off", bad.join(", "));
        }
        return false;
    }
    let _ = STOCK_GLOBALS.tuning.set(unsafe { read_stock_globals(base) });
    STOCK_OK.store(true, Relaxed);
    true
}

pub fn tuning_status() -> (bool, bool) {
    (STOCK_OK.load(Relaxed) && STOCK_GLOBALS.tuning.get().is_some(), TUNING.load(Relaxed))
}

fn prepare_globals(base: usize) -> u32 {
    BASE.store(base, Relaxed);
    let guarded = unsafe { guard_q3(base) };
    let upscale = unsafe { read::<u8>(base, SR_UPSCALE) };
    UPSCALE_OK.store(upscale == 1, Relaxed);
    if upscale != 1 {
        tracing::warn!(upscale, "RT Ultra: SR_UPSCALE is not retail 1; leaving upscale switch alone");
    }
    guarded
}

fn env_full_rate(rr_requested: bool) -> Option<bool> {
    full_rate_asked(std::env::var("LARP_RR_FULL_RATE").ok().as_deref(), rr_requested)
}

fn boot_full_rate() -> Option<bool> {
    env_full_rate(larp_gpu::dlss::rr_requested())
}

/// The validated image already supplies the reset and destroy entry points.
pub fn prepare_baked(base: usize) {
    let guarded = prepare_globals(base);
    unsafe {
        let by_grid = pick_resolves_by_grid(base);
        arm_full_rate(base, boot_full_rate(), true, by_grid);
        arm_pane_rates(base, true, true, by_grid);
    }
    install_tuning(base, guarded, true);
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub(crate) struct Q3(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    pub(crate) fn q3_ready() -> Q3 {
        let serial = title_guard::serial();
        Q3_READY.store(true, Release);
        Q3(serial)
    }

    pub(crate) const STOCK_CULL: [f32; 2] = [0.0, 0.25];

    pub(crate) unsafe fn retail_grid_shifts(base: usize) {
        unsafe {
            for row in HALF_RATE_ROWS {
                write(base, row + OPAQUE_GRID_SHIFT, [1u32; 3]);
            }
            write(base, super::Q3 + OPAQUE_GRID_SHIFT, [0u32; 3]);
            for (at, code) in GRID_SHIFT_READS {
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + at) as *mut u8, code.len());
            }
            for site in [ALPHA_RESOLVE_PICK, WATER_RESOLVE_PICK] {
                write(base, site, compare_global_byte(site, SR_UPSCALE, 0));
            }
        }
    }

    pub(crate) fn forget_panes() {
        *STOCK_PANES.lock().unwrap_or_else(|e| e.into_inner()) = None;
        PANES_ARMED.store(false, Release);
        PANES_OBSERVED.store(false, Release);
        PANE_PICKS.store(0, Release);
        PANE_RATES_ASKED.store(0, Release);
        for (full, grid) in PANES_FULL_RATE.iter().zip(&PANE_GRIDS) {
            full.store(false, Release);
            grid.store(PaneGrid::Half as u8, Release);
        }
        larp_gpu::rrhit::set_glass_cut_enabled(false);
        larp_gpu::rrhit::set_water_cut_enabled(false);
    }

    pub(crate) struct ReflectionTitle {
        mock: title_guard::Guarded,
        _serial: std::sync::MutexGuard<'static, ()>,
    }

    impl ReflectionTitle {
        pub(crate) fn booted_from_env() -> Self {
            Self::booted(boot_full_rate())
        }

        pub(crate) fn enable_q3(&self) {
            Q3_VERIFIED.store(true, Release);
            arm_q3().unwrap();
        }

        pub(crate) fn booted(asked: Option<bool>) -> Self {
            let serial = title_guard::serial();
            let mock = title_guard::Guarded::new(0x0880_0000);
            RUNNING_RATE.store(0, Release);
            unsafe {
                retail_grid_shifts(mock.base);
                for row in HALF_RATE_ROWS {
                    write(mock.base, row + OPAQUE_CULL_REMAP, STOCK_CULL);
                }
                write(mock.base, super::Q3 + OPAQUE_CULL_REMAP, STOCK_CULL);
                write(mock.base, GI_TIER, 2i32);
                write(mock.base, SR_UPSCALE, 1u8);
                UPSCALE_OK.store(true, Relaxed);
                BASE.store(mock.base, Relaxed);
                assert!(pick_resolves_by_grid(mock.base));
                arm_full_rate(mock.base, asked, true, true);
                observe_pane_recreation();
                arm_pane_rates(mock.base, true, true, true);
            }
            Self { mock, _serial: serial }
        }

        pub(crate) fn frame_reset(&self) {
            unsafe { on_sr_reset(std::ptr::null_mut()) };
        }

        pub(crate) fn recreates(&self) {
            self.frame_reset();
            let row = [HALF_RATE_ROWS[0], HALF_RATE_ROWS[1], HALF_RATE_ROWS[2], super::Q3]
                [unsafe { read::<i32>(self.mock.base, GI_TIER) } as usize];
            panes_recreated(PANE_GRID_SHIFTS.map(|shift| unsafe { read::<u8>(self.mock.base, row + shift) } == 0));
        }

        pub(crate) fn pane_shifts(&self) -> [[u32; 4]; PANES] {
            let [low, medium, high] = HALF_RATE_ROWS;
            PANE_GRID_SHIFTS.map(|shift| [low, medium, high, super::Q3].map(|row| unsafe { read(self.mock.base, row + shift) }))
        }

        pub(crate) fn tile_lists(&self) -> [[u64; 3]; 4] {
            [TILE_BUF_A, TILE_VIEW_A, TILE_BUF_B, TILE_VIEW_B].map(|list| unsafe { read(self.mock.base, list) })
        }

        pub(crate) fn make_tile_lists(&self, lists: [[u64; 3]; 4]) {
            for (at, list) in [TILE_BUF_A, TILE_VIEW_A, TILE_BUF_B, TILE_VIEW_B].into_iter().zip(lists) {
                unsafe { write(self.mock.base, at, list) };
            }
        }

        pub(crate) fn rows(&self) -> ([[u32; 3]; 3], [[f32; 2]; 4], u8) {
            let [low, medium, high] = HALF_RATE_ROWS;
            unsafe {
                (
                    HALF_RATE_ROWS.map(|row| read(self.mock.base, row + OPAQUE_GRID_SHIFT)),
                    [low, medium, high, super::Q3].map(|row| read(self.mock.base, row + OPAQUE_CULL_REMAP)),
                    read(self.mock.base, SR_UPSCALE),
                )
            }
        }
    }

    impl Drop for ReflectionTitle {
        fn drop(&mut self) {
            *STOCK_ROWS.lock().unwrap_or_else(|e| e.into_inner()) = None;
            forget_panes();
            ASKED_RATE.store(0, Release);
            RUNNING_RATE.store(0, Release);
            FULL_RATE.store(false, Relaxed);
            UPSCALE_OK.store(false, Relaxed);
            BASE.store(0, Relaxed);
            larp_gpu::rrhit::set_full_res_reflections(false);
        }
    }

    impl Drop for Q3 {
        fn drop(&mut self) {
            let _ = crate::settings::ask_gi_ultra(false);
            Q3_READY.store(false, Release);
        }
    }
}

#[cfg(test)]
mod title_guard {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
    use windows_sys::Win32::Foundation::STATUS_GUARD_PAGE_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };

    struct Slot {
        from: AtomicUsize,
        to: AtomicUsize,
        hits: AtomicU32,
    }

    static SLOTS: [Slot; 8] =
        [const { Slot { from: AtomicUsize::new(0), to: AtomicUsize::new(0), hits: AtomicU32::new(0) } }; 8];

    unsafe extern "system" fn on_guard(info: *mut EXCEPTION_POINTERS) -> i32 {
        let record = unsafe { &*(*info).ExceptionRecord };
        if record.ExceptionCode != STATUS_GUARD_PAGE_VIOLATION {
            return 0;
        }
        let at = record.ExceptionInformation[1];
        match SLOTS.iter().find(|s| s.from.load(Relaxed) <= at && at < s.to.load(Relaxed)) {
            Some(slot) => {
                slot.hits.fetch_add(1, Relaxed);
                -1
            }
            None => 0,
        }
    }

    pub(crate) struct Guarded {
        pub(crate) base: usize,
        slot: &'static Slot,
    }

    impl Guarded {
        pub(crate) fn new(len: usize) -> Self {
            static HANDLER: OnceLock<usize> = OnceLock::new();
            HANDLER.get_or_init(|| unsafe { AddVectoredExceptionHandler(1, Some(on_guard)) } as usize);
            let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0);
            let slot = SLOTS
                .iter()
                .find(|s| s.from.compare_exchange(0, usize::MAX, Relaxed, Relaxed).is_ok())
                .expect("a free guard slot");
            slot.hits.store(0, Relaxed);
            Guarded { base, slot }
        }

        pub(crate) fn guard(&self, from: usize, to: usize) {
            let mut was = 0;
            let ok = unsafe { VirtualProtect((self.base + from) as *const _, to - from, PAGE_READWRITE | PAGE_GUARD, &mut was) };
            assert_ne!(ok, 0);
            self.slot.to.store(self.base + to, Relaxed);
            self.slot.from.store(self.base + from, Relaxed);
        }

        pub(crate) fn hits(&self) -> u32 {
            self.slot.hits.load(Relaxed)
        }
    }

    impl Drop for Guarded {
        fn drop(&mut self) {
            self.slot.to.store(0, Relaxed);
            self.slot.from.store(0, Relaxed);
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }
}
