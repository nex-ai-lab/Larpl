//! Hooks the Phase 19 light collector (`0xf7e60 -> 0x4f90330`) with exact Windows x64 ABI
//! (`a4_cull: f32` in `xmm3`), invokes the title's own expander (`0x4e50940`) and clip-plane
//! packer (`0x4e50630` / `0x4e506f0`) into a 16-byte aligned stack buffer, and publishes an
//! uncapped 96-byte PC light stream beyond both the 2,048 ring cap and 8-lights/cell grid cap
//! while forwarding every argument untouched to the stock collector.

use super::reflection_cut::{read, slot};
use anyhow::Result;
use larp_gpu::pt::lights::{
    MAX_PC_LIGHTS, PC_LIGHT_TYPE_SPOT, PcLightRecord, publish_pc_lights_swap,
    record_angular_culled, record_collector_gate_skip, record_second_collector_call,
    record_truncated_lights, report_lights_exit,
};
use larp_gpu::pt::uncapped_lights_enabled;
use std::cell::RefCell;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// Verified RVAs (image base `0x140000000`) from static binary disassembly.
const COLLECTOR_CALL_RVA: usize = 0xf7e60;
const SECOND_COLLECTOR_CALL_RVA: usize = 0x229e3c;
const COLLECTOR_CALLEE_RVA: usize = 0x4f90330;
const GATE_FN_RVA: usize = 0x82c660;
const WEATHER_RADIUS_RVA: usize = 0x4e507f0;
const EXPAND_LIGHT_RVA: usize = 0x4e50940;
const CLIP_INDEX_RVA: usize = 0x4e50630;
const CLIP_PACK_RVA: usize = 0x4e506f0;
const LIGHT_SOURCE_COUNT_RVA: usize = 0x898228c;
const LIGHT_SOURCE_ARRAY_RVA: usize = 0x8982290;
const VIEWPORT_ORIGIN_BASE_RVA: usize = 0xa94bca0;
const VIEWPORT_STRIDE: usize = 0x730;
const SOURCE_DESC_STRIDE: usize = 32;

/// Captured bytes from the target image for strict ABI verification before hooking.
const COLLECTOR_CALL_BYTES: [u8; 5] = [0xe8, 0xcb, 0x84, 0xe9, 0x04];
const SECOND_COLLECTOR_CALL_BYTES: [u8; 5] = [0xe8, 0xef, 0x64, 0xd6, 0x04];
const GATE_PROLOGUE_BYTES: [u8; 8] = [0x48, 0x83, 0xec, 0x28, 0x8b, 0x05, 0xc2, 0xc4];
const WEATHER_RADIUS_PROLOGUE_BYTES: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x58, 0xc5, 0x78];
const EXPAND_PROLOGUE_BYTES: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const CLIP_INDEX_BYTES: [u8; 4] = [0x0f, 0xb7, 0xc1, 0xc3];
const CLIP_PACK_BYTES: [u8; 8] = [0xc5, 0xf8, 0x28, 0x02, 0xc5, 0xf0, 0x57, 0xc9];

static BASE: AtomicUsize = AtomicUsize::new(0);
static GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Reusable per-thread buffer swapped with the staging slot (zero per-frame clone/alloc).
    static SCRATCH_LIGHTS: RefCell<Vec<PcLightRecord>> = const { RefCell::new(Vec::new()) };
}

fn base() -> usize {
    BASE.load(Acquire)
}

/// 16-byte aligned stack output written by `0x4e50940` (matching `[rsp+0x140]` in `0x4f90330`).
#[repr(C, align(16))]
struct ExpandedLight([u8; 0x100]);

impl ExpandedLight {
    fn zeroed() -> Self {
        Self([0u8; 0x100])
    }

    fn read_f32(&self, off: usize) -> f32 {
        f32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }

    fn read_f32x3(&self, off: usize) -> [f32; 3] {
        [self.read_f32(off), self.read_f32(off + 4), self.read_f32(off + 8)]
    }

    fn read_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }
}

/// Packs a verified expanded light (`0x4e50940` output) and clip plane (`0x4e506f0` output)
/// into our wide 96-byte PC light record.
/// Verified offsets from `0x4e50c70` and `0x4f90de0`:
/// - `+0x00`: world position (`[f32; 3]`)
/// - `+0x10`: linear RGB color (`[f32; 3]`)
/// - `+0x20`: spot direction (`[f32; 3]`)
/// - `+0x30`: projection basis (`[f32; 3]`)
/// - `+0x40`: radius (`f32`), `+0x44`: intensity (`f32`)
/// - `+0x50`: cosInner (`f32`), `+0x54`: cosOuter (`f32`)
/// - `+0x84`: light type (`u32`, `2` = spot)
fn passes_angular_cull(kind: u32, radius: f32, capsule_len: f32, pos_rel: [f32; 3], p9_ang_deg: f32) -> bool {
    if !(p9_ang_deg > 0.0) {
        return true;
    }
    let r = if kind == 4 { radius + capsule_len * 0.5 } else { radius };
    let dist_sq = pos_rel[0] * pos_rel[0] + pos_rel[1] * pos_rel[1] + pos_rel[2] * pos_rel[2];
    let mut ang = r.atan2(dist_sq.sqrt());
    if r < 0.0 {
        ang += std::f32::consts::TAU;
    }
    57.295776f32 * ang > p9_ang_deg
}

fn stable_light_id(owner0: usize, owner1: usize, index: u32) -> u32 {
    let mix = |value: u64| {
        let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    };
    let id = mix(mix(mix(owner0 as u64) ^ owner1 as u64) ^ u64::from(index));
    ((id >> 32) as u32).max(1)
}

fn pack_expanded_light_with_radius(
    exp: &ExpandedLight,
    radius_override: Option<f32>,
    clip_plane: [f32; 4],
    origin: [f32; 3],
    flags: u8,
    stable_id: u32,
) -> Option<PcLightRecord> {
    let kind = exp.read_u32(0x84);
    if kind != PC_LIGHT_TYPE_SPOT {
        return None;
    }
    let pos_world = exp.read_f32x3(0x00);
    let linear_rgb = exp.read_f32x3(0x10);
    let dir = exp.read_f32x3(0x20);
    let basis = exp.read_f32x3(0x30);
    let radius = radius_override.unwrap_or_else(|| exp.read_f32(0x40));
    let intensity = exp.read_f32(0x44);
    let cos_inner = exp.read_f32(0x50);
    let cos_outer = exp.read_f32(0x54);

    if !(radius > 1e-4) || !(intensity > 0.0) || !radius.is_finite() || !intensity.is_finite() {
        return None;
    }
    let pos_rel = [
        pos_world[0] - origin[0],
        pos_world[1] - origin[1],
        pos_world[2] - origin[2],
    ];
    if !pos_rel.iter().all(|v| v.is_finite())
        || !linear_rgb.iter().all(|v| v.is_finite() && *v >= 0.0)
        || !dir.iter().all(|v| v.is_finite())
        || !basis.iter().all(|v| v.is_finite())
        || !cos_inner.is_finite()
        || !cos_outer.is_finite()
        || !clip_plane.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let inv_width = 1.0f32 / (cos_inner - cos_outer).max(1e-6);
    Some(PcLightRecord {
        pos_radius: [pos_rel[0], pos_rel[1], pos_rel[2], radius],
        dir_cos_outer: [dir[0], dir[1], dir[2], cos_outer],
        basis_inv_width: [basis[0], basis[1], basis[2], inv_width],
        rgb_intensity: [linear_rgb[0], linear_rgb[1], linear_rgb[2], intensity],
        clip_plane,
        meta: [PC_LIGHT_TYPE_SPOT, u32::from(flags), stable_id, 255],
    })
}

#[cfg(test)]
fn pack_expanded_light(
    exp: &ExpandedLight,
    clip_plane: [f32; 4],
    origin: [f32; 3],
    flags: u8,
    stable_id: u32,
) -> Option<PcLightRecord> {
    pack_expanded_light_with_radius(exp, None, clip_plane, origin, flags, stable_id)
}

/// Evaluates the exact clip plane for descriptor `(owner0, owner2, idx)` matching
/// `0x4f908cb..0x4f9092a` (`0x4e50630` + `0x4e506f0`).
unsafe fn read_clip_plane(b: usize, owner0: usize, owner2: usize, idx: usize) -> [f32; 4] {
    if owner0 == 0 || owner2 == 0 {
        return [0.0; 4];
    }
    unsafe {
        if read::<u16>(owner0 + 0x88) == 0 {
            return [0.0; 4];
        }
        let clip_indices = read::<usize>(owner0 + 0x80);
        if clip_indices == 0 {
            return [0.0; 4];
        }
        let clip_word = read::<u32>(clip_indices + 4 * idx);
        if clip_word == 0 {
            return [0.0; 4];
        }
        let clip_idx_fn: unsafe extern "system" fn(u32) -> u32 =
            std::mem::transmute(b + CLIP_INDEX_RVA);
        let plane_idx = clip_idx_fn(clip_word) as usize;
        let planes = read::<usize>(owner2);
        let scales = read::<usize>(owner2 + 0x10);
        if planes == 0 || scales == 0 {
            return [0.0; 4];
        }
        #[repr(C, align(16))]
        struct AlignedF4([f32; 4]);
        let raw_plane = AlignedF4(read::<[f32; 4]>(planes + 16 * plane_idx));
        let scale = read::<f32>(scales + 4 * plane_idx);
        let mut out_plane = AlignedF4([0.0; 4]);
        let clip_pack_fn: unsafe extern "system" fn(*mut [f32; 4], *const [f32; 4], f32, f32) =
            std::mem::transmute(b + CLIP_PACK_RVA);
        clip_pack_fn(&mut out_plane.0, &raw_plane.0, raw_plane.0[3], scale);
        out_plane.0
    }
}

/// Iterates the live light source descriptors (`0x8982290`, count `u32[0x898228c]`),
/// calls `0x4e50940` into a local aligned stack buffer, reads the exact clip plane,
/// subtracts viewport origin, and swaps the wide 96-byte PC light stream into staging
/// (including publishing an empty list when `src_count == 0` so stale lights never persist).
unsafe fn collect_uncapped_pc_lights(p9_ang_deg: f32) {
    let b = base();
    if b == 0 {
        return;
    }
    let gate_fn: unsafe extern "system" fn() -> u8 = unsafe { std::mem::transmute(b + GATE_FN_RVA) };
    if unsafe { gate_fn() } == 0 {
        record_collector_gate_skip();
        return;
    }
    let vp = slot().unwrap_or(0);
    let origin = unsafe { read::<[f32; 3]>(b + VIEWPORT_ORIGIN_BASE_RVA + VIEWPORT_STRIDE * vp) };
    let src_count = unsafe { read::<u32>(b + LIGHT_SOURCE_COUNT_RVA) } as usize;
    let mut truncated = src_count.saturating_sub(MAX_PC_LIGHTS) as u64;
    let bounded = src_count.min(MAX_PC_LIGHTS);

    let expand_fn: unsafe extern "system" fn(
        usize,
        usize,
        u32,
        u8,
        *mut ExpandedLight,
        f32,
        u8,
    ) -> f32 = unsafe { std::mem::transmute(b + EXPAND_LIGHT_RVA) };
    let weather_radius_fn: unsafe extern "system" fn(*const ExpandedLight) -> f32 =
        unsafe { std::mem::transmute(b + WEATHER_RADIUS_RVA) };

    let mut culled: u64 = 0;
    SCRATCH_LIGHTS.with(|cell| {
        let mut out = cell.borrow_mut();
        out.clear();
        for i in 0..bounded {
            let desc = b + LIGHT_SOURCE_ARRAY_RVA + SOURCE_DESC_STRIDE * i;
            let flags = unsafe { read::<u8>(desc + 0x1f) };
            if (flags & 2) == 0 {
                continue;
            }
            let owner0 = unsafe { read::<usize>(desc) };
            let owner1 = unsafe { read::<usize>(desc + 0x08) };
            let owner2 = unsafe { read::<usize>(desc + 0x10) };
            if owner0 == 0 || owner1 == 0 {
                continue;
            }
            let type_arr = unsafe { read::<usize>(owner1 + 0x90) };
            if type_arr == 0 {
                continue;
            }
            let idx = u32::from(unsafe { read::<u16>(desc + 0x1c) });
            let kind = unsafe { read::<u8>(type_arr + idx as usize) };
            if kind != PC_LIGHT_TYPE_SPOT as u8 {
                continue;
            }
            let weight = unsafe { read::<u8>(desc + 0x1e) };
            let weight_f = f32::from(weight) * (1.0f32 / 255.0f32);
            let mut expanded = ExpandedLight::zeroed();
            let ret = unsafe { expand_fn(owner0, owner1, idx, flags & 1, &mut expanded, weight_f, 1) };
            if ret == 0.0 || !ret.is_finite() {
                continue;
            }
            let weather_radius = unsafe { weather_radius_fn(&expanded) };
            if !weather_radius.is_finite() || !(weather_radius > 1e-4) {
                continue;
            }
            let pos_world = expanded.read_f32x3(0x00);
            let pos_rel = [
                pos_world[0] - origin[0],
                pos_world[1] - origin[1],
                pos_world[2] - origin[2],
            ];
            let exp_kind = expanded.read_u32(0x84);
            let raw_radius = expanded.read_f32(0x40);
            let capsule_len = expanded.read_f32(0x70);
            if !passes_angular_cull(exp_kind, raw_radius, capsule_len, pos_rel, p9_ang_deg) {
                culled += 1;
                continue;
            }
            let clip_plane = unsafe { read_clip_plane(b, owner0, owner2, idx as usize) };
            if let Some(rec) = pack_expanded_light_with_radius(
                &expanded,
                Some(weather_radius),
                clip_plane,
                origin,
                flags,
                stable_light_id(owner0, owner1, idx),
            ) {
                if out.len() >= MAX_PC_LIGHTS {
                    truncated += 1;
                    continue;
                }
                out.push(rec);
            }
        }
        record_angular_culled(culled);
        record_truncated_lights(truncated);
        let generation = GENERATION.fetch_add(1, Relaxed);
        let _ = publish_pc_lights_swap(&mut out, origin, generation, bounded as u64);
    });
}

/// Exact Windows x64 ABI wrapper around `0xf7e60 -> 0x4f90330`.
/// Preserves `a4_cull: f32` in `xmm3` and every stack argument untouched for stock consumers.
unsafe extern "system" fn phase19_collector_hook(
    a1: usize,
    a2: usize,
    a3: usize,
    a4_cull: f32,
    p5_cap: u32,
    p6: usize,
    p7: u8,
    p8: u8,
    p9: f32,
    p10: u8,
) -> usize {
    if uncapped_lights_enabled() {
        unsafe { collect_uncapped_pc_lights(p9) };
    }
    let orig: unsafe extern "system" fn(
        usize,
        usize,
        usize,
        f32,
        u32,
        usize,
        u8,
        u8,
        f32,
        u8,
    ) -> usize = unsafe { std::mem::transmute(base() + COLLECTOR_CALLEE_RVA) };
    unsafe { orig(a1, a2, a3, a4_cull, p5_cap, p6, p7, p8, p9, p10) }
}

unsafe extern "system" fn phase19_second_collector_hook(
    a1: usize,
    a2: usize,
    a3: usize,
    a4_cull: f32,
    p5_cap: u32,
    p6: usize,
    p7: u8,
    p8: u8,
    p9: f32,
    p10: u8,
) -> usize {
    record_second_collector_call();
    let orig: unsafe extern "system" fn(
        usize,
        usize,
        usize,
        f32,
        u32,
        usize,
        u8,
        u8,
        f32,
        u8,
    ) -> usize = unsafe { std::mem::transmute(base() + COLLECTOR_CALLEE_RVA) };
    unsafe { orig(a1, a2, a3, a4_cull, p5_cap, p6, p7, p8, p9, p10) }
}

pub(super) unsafe fn install(image: usize) -> Result<()> {
    let call_at = image + COLLECTOR_CALL_RVA;
    let second_call_at = image + SECOND_COLLECTOR_CALL_RVA;
    let call_actual = unsafe { read::<[u8; 5]>(call_at) };
    let second_call_actual = unsafe { read::<[u8; 5]>(second_call_at) };
    let gate_actual = unsafe { read::<[u8; 8]>(image + GATE_FN_RVA) };
    let weather_actual = unsafe { read::<[u8; 8]>(image + WEATHER_RADIUS_RVA) };
    let expand_actual = unsafe { read::<[u8; 8]>(image + EXPAND_LIGHT_RVA) };
    let clip_idx_actual = unsafe { read::<[u8; 4]>(image + CLIP_INDEX_RVA) };
    let clip_pack_actual = unsafe { read::<[u8; 8]>(image + CLIP_PACK_RVA) };
    if call_actual != COLLECTOR_CALL_BYTES
        || second_call_actual != SECOND_COLLECTOR_CALL_BYTES
        || gate_actual != GATE_PROLOGUE_BYTES
        || weather_actual != WEATHER_RADIUS_PROLOGUE_BYTES
        || expand_actual != EXPAND_PROLOGUE_BYTES
        || clip_idx_actual != CLIP_INDEX_BYTES
        || clip_pack_actual != CLIP_PACK_BYTES
    {
        tracing::warn!(
            rva = format_args!("{:#x}", COLLECTOR_CALL_RVA),
            ?call_actual,
            ?second_call_actual,
            ?gate_actual,
            ?weather_actual,
            ?expand_actual,
            "PT Phase 19 light collector hook refused due to unexpected image bytes; uncapped lights disabled"
        );
        return Ok(());
    }
    BASE.store(image, Release);
    if let Err(err) = unsafe {
        larp_loader::call_site(call_at, &COLLECTOR_CALL_BYTES, phase19_collector_hook as *const () as usize)
    } {
        tracing::warn!(?err, "PT Phase 19 light collector call_site failed; uncapped lights disabled");
        return Ok(());
    }
    if let Err(err) = unsafe {
        larp_loader::call_site(
            second_call_at,
            &SECOND_COLLECTOR_CALL_BYTES,
            phase19_second_collector_hook as *const () as usize,
        )
    } {
        tracing::warn!(?err, "PT Phase 19 second light collector call_site failed");
    }
    larp_gpu::pt::lights_hooked();
    larp_hle::modules::lifecycle::log_at_exit(report_lights_exit);
    tracing::info!("PT Phase 19 uncapped light collector hooks installed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_call_matches_captured_image_bytes() {
        let mut encoded = [0xe8u8; 5];
        let rel = (COLLECTOR_CALLEE_RVA as i32) - (COLLECTOR_CALL_RVA as i32) - 5;
        encoded[1..].copy_from_slice(&rel.to_le_bytes());
        assert_eq!(encoded, COLLECTOR_CALL_BYTES);
        assert_eq!(COLLECTOR_CALL_BYTES, [0xe8, 0xcb, 0x84, 0xe9, 0x04]);
    }

    #[test]
    fn pack_expanded_light_uses_exact_verified_offsets_and_subtracts_origin() {
        let mut exp = ExpandedLight::zeroed();
        let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // World pos at +0x00
        put_f32(&mut exp.0, 0x00, 102.0);
        put_f32(&mut exp.0, 0x04, 203.0);
        put_f32(&mut exp.0, 0x08, 15.0);
        // Linear RGB float color at +0x10
        put_f32(&mut exp.0, 0x10, 0.8);
        put_f32(&mut exp.0, 0x14, 0.4);
        put_f32(&mut exp.0, 0x18, 0.2);
        // Spot direction at +0x20
        put_f32(&mut exp.0, 0x20, 0.0);
        put_f32(&mut exp.0, 0x24, 0.0);
        put_f32(&mut exp.0, 0x28, -1.0);
        // Projection basis at +0x30
        put_f32(&mut exp.0, 0x30, 1.0);
        put_f32(&mut exp.0, 0x34, 0.0);
        put_f32(&mut exp.0, 0x38, 0.0);
        // Radius at +0x40, intensity at +0x44
        put_f32(&mut exp.0, 0x40, 12.0);
        put_f32(&mut exp.0, 0x44, 7.5);
        // cosInner at +0x50, cosOuter at +0x54
        put_f32(&mut exp.0, 0x50, 0.9);
        put_f32(&mut exp.0, 0x54, 0.5);
        // Type 2 spot at +0x84
        exp.0[0x84..0x88].copy_from_slice(&2u32.to_le_bytes());

        let clip = [0.0, 0.0, 1.0, 4.0];
        let rec = pack_expanded_light(&exp, clip, [100.0, 200.0, 10.0], 2, 42).expect("valid spot");
        assert_eq!(rec.pos_radius, [2.0, 3.0, 5.0, 12.0]);
        assert_eq!(rec.dir_cos_outer, [0.0, 0.0, -1.0, 0.5]);
        assert_eq!(rec.rgb_intensity, [0.8, 0.4, 0.2, 7.5]);
        assert!((rec.basis_inv_width[3] - 2.5).abs() < 1e-5);
        assert_eq!(rec.clip_plane, clip);
        assert_eq!(rec.meta, [2, 2, 42, 255]);

        // Non-spot type must be rejected cleanly.
        exp.0[0x84..0x88].copy_from_slice(&4u32.to_le_bytes());
        assert!(pack_expanded_light(&exp, clip, [0.0; 3], 2, 43).is_none());
    }

    #[test]
    fn a_light_keeps_its_id_wherever_the_list_puts_it_and_shares_it_with_no_other() {
        let owners = (0..64usize).map(|n| 0x1_4000_0000 + 0x40 * n);
        let lights: Vec<_> = owners.flat_map(|owner| (0..32u32).map(move |index| (owner, owner + 0x9000, index))).collect();
        let ids = |lights: &[(usize, usize, u32)]| -> Vec<u32> {
            lights.iter().map(|&(owner0, owner1, index)| stable_light_id(owner0, owner1, index)).collect()
        };
        let mut forward = ids(&lights);
        let reversed: Vec<_> = lights.iter().rev().copied().collect();
        assert!(forward.iter().eq(ids(&reversed).iter().rev()));
        forward.sort_unstable();
        forward.dedup();
        assert_eq!(forward.len(), lights.len());
        assert_ne!(forward[0], 0);
    }

    #[test]
    fn second_collector_call_matches_captured_image_bytes() {
        let mut encoded = [0xe8u8; 5];
        let rel = (COLLECTOR_CALLEE_RVA as i32) - (SECOND_COLLECTOR_CALL_RVA as i32) - 5;
        encoded[1..].copy_from_slice(&rel.to_le_bytes());
        assert_eq!(encoded, SECOND_COLLECTOR_CALL_BYTES);
        assert_eq!(SECOND_COLLECTOR_CALL_BYTES, [0xe8, 0xef, 0x64, 0xd6, 0x04]);
    }

    #[test]
    fn angular_cull_matches_five_degree_title_threshold() {
        assert!(passes_angular_cull(PC_LIGHT_TYPE_SPOT, 5.0, 0.0, [0.0, 10.0, 0.0], 5.0));
        assert!(!passes_angular_cull(PC_LIGHT_TYPE_SPOT, 0.5, 0.0, [0.0, 100.0, 0.0], 5.0));
        assert!(passes_angular_cull(PC_LIGHT_TYPE_SPOT, 0.5, 0.0, [0.0, 100.0, 0.0], 0.0));
        assert!(passes_angular_cull(4, 2.0, 20.0, [0.0, 100.0, 0.0], 5.0));
        assert!(!passes_angular_cull(4, 2.0, 2.0, [0.0, 100.0, 0.0], 5.0));
    }

    #[test]
    fn weather_scaled_radius_overrides_raw_expanded_radius() {
        let mut exp = ExpandedLight::zeroed();
        let put_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put_f32(&mut exp.0, 0x10, 1.0);
        put_f32(&mut exp.0, 0x28, -1.0);
        put_f32(&mut exp.0, 0x30, 1.0);
        put_f32(&mut exp.0, 0x40, 12.0);
        put_f32(&mut exp.0, 0x44, 5.0);
        put_f32(&mut exp.0, 0x50, 0.9);
        put_f32(&mut exp.0, 0x54, 0.5);
        exp.0[0x84..0x88].copy_from_slice(&2u32.to_le_bytes());
        let rec = pack_expanded_light_with_radius(&exp, Some(3.25), [0.0; 4], [0.0; 3], 2, 1).unwrap();
        assert_eq!(rec.pos_radius[3], 3.25);
    }
}
