//! Uncapped Phase 19 PC light stream (`LARP_PT_UNCAPPED_LIGHTS=1`), verified
//! attenuation math, and fence-retired GPU upload ring (no 2048-light or 8/cell cap).

use crate::host::{Host, HostList, QueueFence};
use crate::hostmem::Pool;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;

pub const PC_LIGHT_BYTES: usize = 96;
pub const PC_LIGHT_TYPE_SPOT: u32 = 2;
/// Hard ceiling for one frame's uncapped PC light upload (8x the console 2,048 cap).
pub const MAX_PC_LIGHTS: usize = 40_000;
const RING_SLICES: usize = 8;

/// Wide 96-byte PC light record matching `pt_brdf.hlsli::PtPcLight` (6 x 16-byte groups).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct PcLightRecord {
    /// Camera-relative position (xyz) and radius (w).
    pub pos_radius: [f32; 4],
    /// Direction (xyz, valid for type 2 spot) and cosOuter (w).
    pub dir_cos_outer: [f32; 4],
    /// Projection basis (xyz) and invWidth = 1 / max(cosInner - cosOuter, 1e-6) (w).
    pub basis_inv_width: [f32; 4],
    /// Linear RGB color (xyz) and intensity (w).
    pub rgb_intensity: [f32; 4],
    /// Clipping plane (disabled when xyz == 0).
    pub clip_plane: [f32; 4],
    /// [type, flags, stable_id, cookie_slot].
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<PcLightRecord>() == PC_LIGHT_BYTES);

/// Converts packed RGB8 (R low byte, G next, B next, high byte zero — shuffle 00 04 08 80)
/// to linear RGB in [0, 1].
pub fn rgb8_to_linear(packed: u32) -> [f32; 3] {
    let ch = |shift: u32| -> f32 {
        let s = ((packed >> shift) & 0xFF) as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    [ch(0), ch(8), ch(16)]
}

/// Verified Phase 19 attenuation formula (`edge * cone * plane * intensity`), matching
/// `pt_brdf.hlsli::PtEvalPcLightRadiance` and disassembled resolve lines 21067-21165.
pub fn eval_attenuation(light: &PcLightRecord, p: [f32; 3]) -> f32 {
    let radius = light.pos_radius[3];
    let intensity = light.rgb_intensity[3];
    if !(radius > 1e-6) || !(intensity > 0.0) || !radius.is_finite() || !intensity.is_finite() {
        return 0.0;
    }
    let d = [
        light.pos_radius[0] - p[0],
        light.pos_radius[1] - p[1],
        light.pos_radius[2] - p[2],
    ];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if r2 >= radius * radius || !(r2 > 1e-12) {
        return 0.0;
    }
    let dist = r2.sqrt();
    let l = [d[0] / dist, d[1] / dist, d[2] / dist];
    let u = r2 / (radius * radius);
    let edge_base = (1.0 - u * u).clamp(0.0, 1.0);
    let edge = edge_base * edge_base;
    let cone = if light.meta[0] == PC_LIGHT_TYPE_SPOT {
        let dot_dl = (light.dir_cos_outer[0] * (-l[0])
            + light.dir_cos_outer[1] * (-l[1])
            + light.dir_cos_outer[2] * (-l[2]))
            .clamp(0.0, 1.0);
        let c = ((dot_dl - light.dir_cos_outer[3]) * light.basis_inv_width[3]).clamp(0.0, 1.0);
        let c2 = c * c;
        c * (c2 * c2 * (3.0 - 2.0 * c2) + c - c2)
    } else {
        1.0
    };
    let cp = light.clip_plane;
    let plane = if cp[0] != 0.0 || cp[1] != 0.0 || cp[2] != 0.0 {
        let pv = (cp[0] * (-d[0]) + cp[1] * (-d[1]) + cp[2] * (-d[2]) + cp[3]).clamp(0.0, 1.0);
        pv * pv
    } else {
        1.0
    };
    edge * cone * plane * intensity
}

/// CPU-staged frame snapshot published by the Phase 19 native light collector.
#[derive(Clone, Debug, Default)]
pub struct PcLightFrame {
    pub generation: u64,
    pub frame: u64,
    pub camera_origin: [f32; 3],
    pub records: Vec<PcLightRecord>,
}

static STAGED_LIGHTS: Mutex<Option<Arc<PcLightFrame>>> = Mutex::new(None);
static PUBLISHED_FRAMES: AtomicU64 = AtomicU64::new(0);
static TOTAL_PRE_FILTER: AtomicU64 = AtomicU64::new(0);
static TOTAL_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static TOTAL_OVERFLOWS: AtomicU64 = AtomicU64::new(0);
static TOTAL_CELL_FULL: AtomicU64 = AtomicU64::new(0);
static TOTAL_NINTH_DROPS: AtomicU64 = AtomicU64::new(0);
static PEAK_LIGHTS: AtomicU64 = AtomicU64::new(0);
static TOTAL_TRUNCATED: AtomicU64 = AtomicU64::new(0);
static SECOND_COLLECTOR_CALLS: AtomicU64 = AtomicU64::new(0);
static GATE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static ANGULAR_CULLED: AtomicU64 = AtomicU64::new(0);

/// Publishes one frame's uncapped PC light stream. On overflow (`records.len() > MAX_PC_LIGHTS`),
/// rejects the entire update, counts it, and retains the previous frame / stock fallback.
pub fn publish_pc_lights(
    records: Vec<PcLightRecord>,
    camera_origin: [f32; 3],
    generation: u64,
    pre_filter_count: u64,
) -> bool {
    TOTAL_PRE_FILTER.fetch_add(pre_filter_count, Relaxed);
    if records.len() > MAX_PC_LIGHTS {
        TOTAL_OVERFLOWS.fetch_add(1, Relaxed);
        return false;
    }
    let count = records.len() as u64;
    TOTAL_ACCEPTED.fetch_add(count, Relaxed);
    PEAK_LIGHTS.fetch_max(count, Relaxed);
    PUBLISHED_FRAMES.fetch_add(1, Relaxed);
    let frame = Arc::new(PcLightFrame {
        generation,
        frame: crate::frame::current(),
        camera_origin,
        records,
    });
    *STAGED_LIGHTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(frame);
    true
}

/// Takes ownership of `records` without cloning, swapping out any previously staged vector
/// whose sole owner is the staging slot so the caller can reuse its allocation next frame.
pub fn publish_pc_lights_swap(
    records: &mut Vec<PcLightRecord>,
    camera_origin: [f32; 3],
    generation: u64,
    pre_filter_count: u64,
) -> bool {
    TOTAL_PRE_FILTER.fetch_add(pre_filter_count, Relaxed);
    if records.len() > MAX_PC_LIGHTS {
        TOTAL_OVERFLOWS.fetch_add(1, Relaxed);
        return false;
    }
    let count = records.len() as u64;
    TOTAL_ACCEPTED.fetch_add(count, Relaxed);
    PEAK_LIGHTS.fetch_max(count, Relaxed);
    PUBLISHED_FRAMES.fetch_add(1, Relaxed);
    let incoming = std::mem::take(records);
    let next = Arc::new(PcLightFrame {
        generation,
        frame: crate::frame::current(),
        camera_origin,
        records: incoming,
    });
    let prev = STAGED_LIGHTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(next);
    if let Some(old_arc) = prev
        && let Ok(mut old_frame) = Arc::try_unwrap(old_arc)
    {
        old_frame.records.clear();
        *records = old_frame.records;
    }
    true
}

pub fn record_legacy_cell_diag(cell_full: u64, ninth_plus_drops: u64) {
    if cell_full != 0 {
        TOTAL_CELL_FULL.fetch_add(cell_full, Relaxed);
    }
    if ninth_plus_drops != 0 {
        TOTAL_NINTH_DROPS.fetch_add(ninth_plus_drops, Relaxed);
    }
}

pub fn record_truncated_lights(dropped: u64) {
    if dropped != 0 {
        TOTAL_TRUNCATED.fetch_add(dropped, Relaxed);
    }
}

pub fn truncated_lights_count() -> u64 {
    TOTAL_TRUNCATED.load(Relaxed)
}

pub fn record_second_collector_call() {
    SECOND_COLLECTOR_CALLS.fetch_add(1, Relaxed);
}

pub fn second_collector_calls_count() -> u64 {
    SECOND_COLLECTOR_CALLS.load(Relaxed)
}

pub fn record_collector_gate_skip() {
    GATE_SKIPPED.fetch_add(1, Relaxed);
}

pub fn record_angular_culled(culled: u64) {
    if culled != 0 {
        ANGULAR_CULLED.fetch_add(culled, Relaxed);
    }
}

pub(super) fn forget_lights() {
    *STAGED_LIGHTS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn staged_lights() -> Option<Arc<PcLightFrame>> {
    STAGED_LIGHTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

#[derive(Clone, Copy)]
enum SliceState {
    Idle,
    Pending,
    Sent(QueueFence),
    Discarded,
    Lost,
}

struct LightSlice {
    buffer: ID3D12Resource,
    ptr: *mut u8,
    capacity: usize,
    state: Mutex<SliceState>,
}

unsafe impl Send for LightSlice {}
unsafe impl Sync for LightSlice {}

impl LightSlice {
    fn new(host: &Host, capacity: usize) -> Option<Self> {
        let cap = capacity.max(256).next_power_of_two().min(MAX_PC_LIGHTS);
        let bytes = (cap * PC_LIGHT_BYTES) as u64;
        let (buffer, ptr) = host.upload_buffer(Pool::Upload, bytes)?;
        unsafe { ptr.write_bytes(0, bytes as usize) };
        Some(Self {
            buffer,
            ptr,
            capacity: cap,
            state: Mutex::new(SliceState::Idle),
        })
    }

    fn free(&self) -> bool {
        match *self.state.lock().unwrap_or_else(|e| e.into_inner()) {
            SliceState::Idle | SliceState::Discarded => true,
            SliceState::Pending | SliceState::Lost => false,
            SliceState::Sent(f) => f.is_complete(),
        }
    }

    fn lost(&self) -> bool {
        matches!(*self.state.lock().unwrap_or_else(|e| e.into_inner()), SliceState::Lost)
    }

    fn gpu(&self) -> u64 {
        unsafe { self.buffer.GetGPUVirtualAddress() }
    }
}

struct SliceSubmission(Arc<LightSlice>);

impl SliceSubmission {
    fn sent(self, fence: QueueFence) {
        let next = if fence.value != 0 && fence.value != u64::MAX {
            SliceState::Sent(fence)
        } else if fence.value == 0 {
            SliceState::Discarded
        } else {
            SliceState::Lost
        };
        *self.0.state.lock().unwrap_or_else(|e| e.into_inner()) = next;
    }
}

impl Drop for SliceSubmission {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*st, SliceState::Pending) {
            *st = SliceState::Discarded;
        }
    }
}

struct PcLightGpuRing {
    slices: Vec<Arc<LightSlice>>,
}

impl PcLightGpuRing {
    const fn new() -> Self {
        Self { slices: Vec::new() }
    }

    fn upload(
        &mut self,
        host: &Host,
        list: &HostList,
        records: &[PcLightRecord],
    ) -> Option<(u64, u32)> {
        if records.is_empty() || records.len() > MAX_PC_LIGHTS {
            return None;
        }
        // Retire lost slices via host::retire (matching CountedPool).
        self.slices
            .extract_if(.., |s| s.lost())
            .for_each(crate::host::retire);
        let want = records.len();
        let chosen = if let Some(s) = self
            .slices
            .iter()
            .find(|s| s.free() && s.capacity >= want)
        {
            Arc::clone(s)
        } else {
            if self.slices.len() >= RING_SLICES {
                // Evict a free undersized slice before growing.
                if let Some(pos) = self.slices.iter().position(|s| s.free()) {
                    let old = self.slices.swap_remove(pos);
                    crate::host::retire(old);
                } else {
                    return None;
                }
            }
            let fresh = Arc::new(LightSlice::new(host, want)?);
            self.slices.push(Arc::clone(&fresh));
            fresh
        };
        let bytes = want * PC_LIGHT_BYTES;
        unsafe {
            std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), chosen.ptr, bytes);
        }
        let gpu = chosen.gpu();
        *chosen.state.lock().unwrap_or_else(|e| e.into_inner()) = SliceState::Pending;
        list.keep(&chosen.buffer);
        list.hold(Box::new(Arc::clone(&chosen)));
        let sub = SliceSubmission(chosen);
        list.after_signal(move |fence| sub.sent(fence));
        Some((gpu, want as u32))
    }
}

static GPU_RING: Mutex<PcLightGpuRing> = Mutex::new(PcLightGpuRing::new());

pub(super) fn usable_lights() -> Option<Arc<PcLightFrame>> {
    super::uncapped_lights_enabled().then(staged_lights).flatten().filter(|staged| {
        !staged.records.is_empty()
            && staged.camera_origin.iter().all(|v| v.is_finite())
            && crate::frame::current().saturating_sub(staged.frame) <= 2
    })
}

/// Uploads the current frame's uncapped PC light stream into a fence-retired GPU slice,
/// validating freshness and finite camera origin so stale/mismatched light sets are never bound.
/// Returns `(gpu_va, light_count)` or `None` when disabled, stale, or empty.
pub(crate) fn upload_frame_lights(
    host: &Host,
    list: &HostList,
    expected_origin: Option<[f32; 3]>,
) -> Option<(u64, u32)> {
    let staged = usable_lights()?;
    if let Some(exp) = expected_origin {
        let d2: f32 = staged
            .camera_origin
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        if !d2.is_finite() || d2 > 4.0 {
            return None;
        }
    }
    let mut ring = GPU_RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.upload(host, list, &staged.records)
}

pub fn report_lights_exit() {
    let frames = PUBLISHED_FRAMES.load(Relaxed);
    let overflows = TOTAL_OVERFLOWS.load(Relaxed);
    let cell_full = TOTAL_CELL_FULL.load(Relaxed);
    let truncated_lights = TOTAL_TRUNCATED.load(Relaxed);
    let second_collector_calls = SECOND_COLLECTOR_CALLS.load(Relaxed);
    let gate_skipped = GATE_SKIPPED.load(Relaxed);
    let angular_culled = ANGULAR_CULLED.load(Relaxed);
    if frames == 0 && overflows == 0 && cell_full == 0 && truncated_lights == 0 && second_collector_calls == 0 && gate_skipped == 0 {
        return;
    }
    tracing::info!(
        frames,
        pre_filter = TOTAL_PRE_FILTER.load(Relaxed),
        accepted = TOTAL_ACCEPTED.load(Relaxed),
        peak_lights = PEAK_LIGHTS.load(Relaxed),
        overflows,
        truncated_lights,
        second_collector_calls,
        gate_skipped,
        angular_culled,
        legacy_cell_full = cell_full,
        legacy_ninth_plus_drops = TOTAL_NINTH_DROPS.load(Relaxed),
        "PT uncapped Phase 19 lights summary"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    static STAGING_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn spot_light(pos: [f32; 3], dir: [f32; 3], radius: f32, intensity: f32, id: u32) -> PcLightRecord {
        PcLightRecord {
            pos_radius: [pos[0], pos[1], pos[2], radius],
            dir_cos_outer: [dir[0], dir[1], dir[2], 0.5],
            basis_inv_width: [1.0, 0.0, 0.0, 2.5],
            rgb_intensity: [1.0, 1.0, 1.0, intensity],
            clip_plane: [0.0; 4],
            meta: [PC_LIGHT_TYPE_SPOT, 0, id, 255],
        }
    }

    #[test]
    fn attenuation_matches_verified_edge_cone_plane_and_guards_zeros() {
        let mut l = spot_light([0.0, 0.0, 2.0], [0.0, 0.0, -1.0], 10.0, 5.0, 1);
        let at_origin = eval_attenuation(&l, [0.0, 0.0, 0.0]);
        assert!(at_origin > 4.0 && at_origin <= 5.0, "center spot={at_origin}");

        // Outside radius -> exactly 0.
        assert_eq!(eval_attenuation(&l, [0.0, 0.0, 15.0]), 0.0);
        // Zero radius -> guarded 0.
        l.pos_radius[3] = 0.0;
        assert_eq!(eval_attenuation(&l, [0.0, 0.0, 0.0]), 0.0);
        l.pos_radius[3] = 10.0;

        // Clipping plane cuts off behind plane (dot(clip.xyz, -d) + clip.w <= 0).
        // d = (0, 0, 2), -d = (0, 0, -2). With clip = (0, 0, 1, 1.0) -> -2 + 1 = -1 -> clamped 0.
        l.clip_plane = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(eval_attenuation(&l, [0.0, 0.0, 0.0]), 0.0);
        // With clip = (0, 0, 1, 3.0) -> -2 + 3 = 1 -> plane = 1.
        l.clip_plane = [0.0, 0.0, 1.0, 3.0];
        assert!((eval_attenuation(&l, [0.0, 0.0, 0.0]) - at_origin).abs() < 1e-6);

        // RGB8 linear decode: 0x00_FF_80_00 -> R=0, G~0.2158, B=1.0
        let lin = rgb8_to_linear(0x00_FF_80_00);
        assert_eq!(lin[0], 0.0);
        assert!((lin[1] - 0.21586).abs() < 1e-3);
        assert!((lin[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn uncapped_stream_accepts_more_than_8_overlapping_and_more_than_2048_with_zero_id_aliasing() {
        let _guard = STAGING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 3000 overlapping lights (>2048 ring cap and >8 cell cap) with unique 32-bit stable IDs.
        let records: Vec<PcLightRecord> = (0..3000u32)
            .map(|i| spot_light([0.0, 0.0, 2.0 + (i as f32) * 1e-3], [0.0, 0.0, -1.0], 20.0, 1.0, i + 1))
            .collect();
        assert!(publish_pc_lights(records.clone(), [0.0; 3], 77, 3000));
        let staged = staged_lights().expect("staged");
        assert_eq!(staged.records.len(), 3000);
        // Verify zero 11-bit ID aliasing (ID 2049 != ID 1!).
        assert_eq!(staged.records[0].meta[2], 1);
        assert_eq!(staged.records[8].meta[2], 9);
        assert_eq!(staged.records[2048].meta[2], 2049);
        assert_eq!(staged.records[2999].meta[2], 3000);
        // Light #9+ contributes non-zero attenuation at the origin.
        assert!(eval_attenuation(&staged.records[8], [0.0; 3]) > 0.5);
        assert!(eval_attenuation(&staged.records[2500], [0.0; 3]) > 0.5);

        // Overflow rejects whole update without clobbering the previous valid snapshot.
        let huge = vec![PcLightRecord::default(); MAX_PC_LIGHTS + 1];
        assert!(!publish_pc_lights(huge, [0.0; 3], 78, (MAX_PC_LIGHTS + 1) as u64));
        assert_eq!(staged_lights().unwrap().generation, 77);
    }

    #[test]
    fn cap_is_40000_and_truncation_counter_tracks_drops() {
        let _guard = STAGING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(MAX_PC_LIGHTS, 40_000);
        let at_cap = vec![PcLightRecord::default(); MAX_PC_LIGHTS];
        assert!(publish_pc_lights(at_cap, [0.0; 3], 901, MAX_PC_LIGHTS as u64));
        let over_cap = vec![PcLightRecord::default(); MAX_PC_LIGHTS + 1];
        assert!(!publish_pc_lights(over_cap, [0.0; 3], 902, (MAX_PC_LIGHTS + 1) as u64));
        let before = truncated_lights_count();
        record_truncated_lights(17);
        assert_eq!(truncated_lights_count(), before + 17);
        let sec_before = second_collector_calls_count();
        record_second_collector_call();
        assert_eq!(second_collector_calls_count(), sec_before + 1);
    }
}
