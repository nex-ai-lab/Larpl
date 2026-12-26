pub mod live_shaders;
mod camera;
mod config;
mod frontdoor;
mod gpu;
pub mod lights;
pub mod plants;
pub mod probe_step1;
pub mod probe_timing;
pub mod radiance_cache;
pub mod reservoir;
mod reuse;
pub mod scene;
mod switches;
pub(crate) mod sun;
pub use radiance_cache::{pt_radiance_cache_enabled, set_pt_radiance_cache_enabled};
pub use reservoir::{pt_reservoirs_enabled, set_pt_reservoirs_enabled};
#[cfg(test)]
mod brdf_ref;
#[cfg(test)]
mod tests;
pub use scene::{
    LiveExposure, PinnedHitScene, PtSceneMetaCbv, PtSlotMeta, bin_is_supported, hit_probe_enabled,
    hit_probe_mode, pinned_hit_scene, publish_hit_scene, report_hit_probe_exit,
    supported_bins_all, supported_bins_empty, supported_bins_from_slice, supported_bins_standard,
};

pub use config::{ProfileMode, note_profile_var, profile_vars};
pub use switches::{
    gi_only_asked, gi_only_available, gi_only_enabled, hit_scene_hooked, hit_scene_needed,
    lights_hooked, pt_bounce_full_estimator_enabled, real_bounce_asked, real_bounce_enabled,
    request_retire_probe_resolve, retire_probe_resolve_epoch, retire_probe_resolve_requested,
    rtao_half_res_enabled,
    set_pt_bounce_full_estimator, set_real_bounce,
    set_rtao_half_res_enabled, set_sun_stats_enabled, set_uncapped_lights, sun_stats_enabled, uncapped_lights_asked,
    uncapped_lights_enabled,
};
pub(crate) use switches::bindless_hit_scene_needed;
pub(crate) use frontdoor::{
    tracks_material, tracks_stencil_write,
    Continuation, GuideExit, Ticket, active, claim, fallback_continuation,
    on_frame_reset, resolve_guide_scene, ticket,
};
pub use frontdoor::{
    KeyLight, Light, LightFallback, Material, Refusal, SceneHandle, ask_gi_only, ask_mode, ask_rtao, available, begin,
    gi_only_held, gi_only_running, light_tracing_asked, rtao_running, switch_pending,
    reads_material, track_material_stencil,
    clear_work, current_epoch, describe_title_id, install, install_reset_hook,
    install_scene_resolver, is_active, is_installed, last_error, owns_indirect, rtao_asked, rtao_held, lighting, lighting_enabled,
    lighting_fallback, lighting_policy, lighting_refused, material, pickable, publish, read_wet,
    record_refusal, report_exit, reset, resolve_scene, runtime_mode, suspended,
    wants_lighting, wants_targets, wet_views,
};

use crate::host::HostList;
use camera::{FAR_BOUND, Frame, Lens, NearSphere, STOCK_HITS, Shifts};
use gpu::{Dispatch, Pass, Passes, Ring, Scene, Source, SunRecords};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use live_shaders::Selected;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Lane {
    Sun = 0,
    Indirect = 1,
    Guide = 2,
}

impl Lane {
    fn zone(self) -> &'static str {
        match self {
            Self::Sun => "layer: path traced sun shadow",
            Self::Indirect => "layer: path traced indirect contact",
            Self::Guide => "layer: path traced hit distance guide",
        }
    }

    fn enabled(self, params: &config::Params) -> bool {
        match self {
            Self::Sun => params.enable_sun,
            Self::Indirect => params.enable_gi,
            Self::Guide => params.enable_guide_fill,
        }
    }
}

static RINGS: [Mutex<Option<Ring>>; 3] = [const { Mutex::new(None) }; 3];
static SUBMITTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const WARM_SLOTS: usize = 3;
static FILLED: AtomicU64 = AtomicU64::new(0);

fn passes_for(device: &ID3D12Device) -> Option<&'static Passes> {
    static PASSES: OnceLock<Passes> = OnceLock::new();
    if PASSES.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASSES.set(Passes::new(device).ok()?);
    }
    PASSES.get()
}

fn standalone_pass_for(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_pass(device, gpu::STANDALONE_SHADER).ok()?);
    }
    PASS.get()
}

fn selected_standalone_pass(device: &ID3D12Device) -> Option<Selected<'static, Pass>> {
    live_shaders::active().and_then(|live| live.pt("pt_standalone_ao"))
        .or_else(|| standalone_pass_for(device).map(Selected::Builtin))
}

fn ao_trace_pass_for(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_single_pass(device, gpu::AO_TRACE_SHADER).ok()?);
    }
    PASS.get()
}

fn ao_apply_pass_for(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_single_pass(device, gpu::AO_APPLY_SHADER).ok()?);
    }
    PASS.get()
}

fn hit_probe_pass_for(device: &ID3D12Device) -> Option<&'static gpu::Pass> {
    static PASS: OnceLock<gpu::Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_single_pass(device, gpu::HIT_PROBE_SHADER).ok()?);
    }
    PASS.get()
}

fn real_bounce_pass_for(device: &ID3D12Device) -> Option<&'static gpu::Pass> {
    static PASS: OnceLock<gpu::Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_single_pass(device, gpu::REAL_BOUNCE_SHADER).ok()?);
    }
    PASS.get()
}

static SUN_RECEIVER_SKIPPED: AtomicU64 = AtomicU64::new(0);
static SUN_UNKNOWN_RECORD: AtomicU64 = AtomicU64::new(0);
static SUN_RAYS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static SUN_ALPHA: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static BOUNCE_GPU: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const FIRST_UNKNOWN_REASON: usize = 16;
const UNKNOWN_REASONS: usize = 13;
const FIRST_OOB_SUBCASE: usize = FIRST_UNKNOWN_REASON + UNKNOWN_REASONS;
const OOB_SUBCASES: usize = 9;
static BOUNCE_UNKNOWN: [AtomicU64; UNKNOWN_REASONS] = [const { AtomicU64::new(0) }; UNKNOWN_REASONS];
static BOUNCE_OOB_SUBCASE: [AtomicU64; OOB_SUBCASES] = [const { AtomicU64::new(0) }; OOB_SUBCASES];
#[derive(Clone, Copy, Debug)]
struct Packed53Context {
    scene: scene::PinnedHitScene,
    tlas: [u64; 2],
    tlas_builds: [u64; 2],
    records_gpu: u64,
    meta_gpu: u64,
    frame: u32,
}

struct Packed53Sample {
    context: Packed53Context,
    words: [u32; gpu::PACKED53_SAMPLE_WORDS],
}

static PACKED53_FIRST: OnceLock<Packed53Sample> = OnceLock::new();

fn record_packed53_sample(context: Packed53Context, words: [u32; gpu::PACKED53_SAMPLE_WORDS]) {
    let _ = PACKED53_FIRST.set(Packed53Sample { context, words });
}

fn report_packed53_sample() {
    let Some(sample) = PACKED53_FIRST.get() else { return };
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if REPORTED.swap(true, Relaxed) {
        return;
    }
    let Packed53Context { scene, tlas, tlas_builds, records_gpu, meta_gpu, frame } = sample.context;
    let [
        predicate, partition, instance, contribution, geometry, primitive, record_index,
        dw1, dw3, dw6, ib_bias, ib_len, header0, header1, meta_word, descriptor_bytes, instance_id,
    ] = sample.words;
    let failed_predicate = match predicate {
        5 => "oob_p53_f_gt_len",
        6 => "oob_p53_prim_ge_words",
        7 => "oob_p53_prim_gt_cap",
        8 => "oob_p53_words_gt_cap",
        _ => "unrecognized",
    };
    let slot = dw3 & 0x07ff_ffff;
    let meta = PtSlotMeta { word0: meta_word, raw_bias: ib_bias, byte_length: ib_len };
    let live = crate::descriptor::with_identity_host_heap(|heap, pc| {
        (pc.pt_slot_meta_gpu() == Some(meta_gpu))
            .then(|| heap.packed53_slot_details(slot))
            .flatten()
    }).flatten();
    let slot_unchanged = live.as_ref().is_some_and(|(now, _)| *now == meta);
    tracing::info!(
        failed_predicate, partition, instance, instance_id, contribution, geometry, primitive,
        record_index, dw1, dw3, dw6, slot, ib_bias, ib_len, header0, header1, ?meta, descriptor_bytes,
        slot_unchanged, ?live, ?scene, ?tlas, ?tlas_builds, records_gpu, meta_gpu, frame,
        "PT first packed-53 triangle failure"
    );
}

type HalfAo = (gpu::HalfAoRing, gpu::HalfAoHistory);
static HALF_AO_STATE: Mutex<Option<HalfAo>> = Mutex::new(None);

struct RetiringAo(HalfAo);

impl Drop for RetiringAo {
    fn drop(&mut self) {
        let (ring, _) = &self.0;
        retire_half_ao_stats(ring);
    }
}

struct RetiringOutput(Ring);

impl Drop for RetiringOutput {
    fn drop(&mut self) {
        retire_counts(&self.0);
    }
}

fn uses_half_ao(owner: Option<config::Owner>, half: bool) -> bool {
    owner == Some(config::Owner::Rtao) && half
}

fn release_inactive_outputs(owner: Option<config::Owner>, half: bool) {
    let half = uses_half_ao(owner, half);
    if !half {
        let old = HALF_AO_STATE.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(old) = old {
            crate::host::retire(RetiringAo(old));
        }
    }
    let params = owner.map(|owner| config::current(0, owner));
    for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
        let traced_at_half = half && lane == Lane::Indirect;
        if !traced_at_half && params.as_ref().is_some_and(|params| lane.enabled(params)) {
            continue;
        }
        let old = RINGS[lane as usize].lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(old) = old {
            crate::host::retire(RetiringOutput(old));
        }
    }
}

fn owner_changed() {
    release_inactive_outputs(frontdoor::indirect_owner(), switches::rtao_half_res_enabled());
}

fn ensure_half_ao(
    state: &mut Option<HalfAo>,
    host: &crate::host::Host,
    size: [u32; 2],
) -> Result<Option<HalfAo>, &'static str> {
    let trace_size = camera::trace_size(size);
    if state.as_ref().is_some_and(|(ring, history)| ring.size == size && history.trace_size == trace_size) {
        return Ok(None);
    }
    let history = gpu::HalfAoHistory::new(&host.device, trace_size)?;
    Ok(state.replace((gpu::HalfAoRing::new(size, gpu::RING), history)))
}
static RTAO_HALF_FRAMES: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_TRACE_NS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_BARRIER_NS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_APPLY_NS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_TRACED_RAYS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_SKIPPED_RAYS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_HITS: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_MISSES: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_DIRECT_UAV: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_COPY_FALLBACK: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_SR_FRAMES: AtomicU64 = AtomicU64::new(0);
static RTAO_HALF_RR_FRAMES: AtomicU64 = AtomicU64::new(0);
const _: () = assert!(FIRST_OOB_SUBCASE + OOB_SUBCASES <= gpu::STATS);

fn retire_counts(ring: &Ring) {
    for stats in ring.retired_counts() {
        match ring.lane {
            Lane::Sun => {
                for (total, count) in SUN_RAYS.iter().zip(&stats[..5]) {
                    total.fetch_add(u64::from(*count), Relaxed);
                }
                SUN_RECEIVER_SKIPPED.fetch_add(u64::from(stats[5]), Relaxed);
                SUN_UNKNOWN_RECORD.fetch_add(u64::from(stats[6]), Relaxed);
                for (total, count) in SUN_ALPHA.iter().zip(&stats[7..14]) {
                    total.fetch_add(u64::from(*count), Relaxed);
                }
            }
            Lane::Guide => {
                FILLED.fetch_add(u64::from(stats[0]), Relaxed);
            }
            Lane::Indirect if stats[7] != 0 || stats[9] != 0 => {
                for (total, index) in BOUNCE_GPU.iter().zip([7, 0, 1, 2, 8, 3, 6, 10, 11, 12, 13, 14]) {
                    total.fetch_add(u64::from(stats[index]), Relaxed);
                }
                for (total, found) in BOUNCE_UNKNOWN.iter().zip(&stats[FIRST_UNKNOWN_REASON..FIRST_OOB_SUBCASE]) {
                    total.fetch_add(u64::from(*found), Relaxed);
                }
                for (total, found) in BOUNCE_OOB_SUBCASE.iter().zip(&stats[FIRST_OOB_SUBCASE..FIRST_OOB_SUBCASE + OOB_SUBCASES]) {
                    total.fetch_add(u64::from(*found), Relaxed);
                }
                frontdoor::note_bounce_completed();
            }
            Lane::Indirect => {}
        }
    }
}

fn ticks_to_ns(delta: u64, freq: u64) -> u64 {
    if freq == 0 {
        return 0;
    }
    ((u128::from(delta) * 1_000_000_000u128) / u128::from(freq)) as u64
}

fn retire_half_ao_stats(ring: &gpu::HalfAoRing) {
    let freq = crate::host::capture_timestamp_freq(crate::queues::GRAPHICS);
    for (stats, ticks) in ring.retired_stats() {
        RTAO_HALF_HITS.fetch_add(u64::from(stats[0]), Relaxed);
        RTAO_HALF_MISSES.fetch_add(u64::from(stats[1]), Relaxed);
        RTAO_HALF_TRACED_RAYS.fetch_add(u64::from(stats[2]), Relaxed);
        RTAO_HALF_SKIPPED_RAYS.fetch_add(u64::from(stats[3]), Relaxed);
        RTAO_HALF_FRAMES.fetch_add(1, Relaxed);
        if let Some([t0, t1, t2, t3]) = ticks {
            if t1 >= t0 && t2 >= t1 && t3 >= t2 {
                RTAO_HALF_TRACE_NS.fetch_add(ticks_to_ns(t1 - t0, freq), Relaxed);
                RTAO_HALF_BARRIER_NS.fetch_add(ticks_to_ns(t2 - t1, freq), Relaxed);
                RTAO_HALF_APPLY_NS.fetch_add(ticks_to_ns(t3 - t2, freq), Relaxed);
            }
        }
    }
}

fn retire_gpu_counts() {
    for ring in &RINGS {
        if let Some(ring) = ring.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            retire_counts(ring);
        }
    }
    if let Some((ring, _)) = HALF_AO_STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        retire_half_ao_stats(ring);
    }
}

fn percent(part: u64, whole: u64) -> f64 {
    100.0 * part as f64 / whole.max(1) as f64
}

fn report_gpu_counts() {
    reuse::report();
    retire_gpu_counts();
    let half_frames = RTAO_HALF_FRAMES.load(Relaxed);
    if half_frames > 0 || RTAO_HALF_DIRECT_UAV.load(Relaxed) > 0 || RTAO_HALF_COPY_FALLBACK.load(Relaxed) > 0 {
        let denom = half_frames.max(1) as f64 * 1_000_000.0;
        let trace_ms = RTAO_HALF_TRACE_NS.load(Relaxed) as f64 / denom;
        let barrier_ms = RTAO_HALF_BARRIER_NS.load(Relaxed) as f64 / denom;
        let apply_ms = RTAO_HALF_APPLY_NS.load(Relaxed) as f64 / denom;
        tracing::info!(
            frames = half_frames,
            traced_rays = RTAO_HALF_TRACED_RAYS.load(Relaxed),
            skipped_rays = RTAO_HALF_SKIPPED_RAYS.load(Relaxed),
            hits = RTAO_HALF_HITS.load(Relaxed),
            misses = RTAO_HALF_MISSES.load(Relaxed),
            direct_uav = RTAO_HALF_DIRECT_UAV.load(Relaxed),
            copy_fallback = RTAO_HALF_COPY_FALLBACK.load(Relaxed),
            sr_frames = RTAO_HALF_SR_FRAMES.load(Relaxed),
            rr_frames = RTAO_HALF_RR_FRAMES.load(Relaxed),
            trace_ms,
            barrier_ms,
            apply_ms,
            total_ms = trace_ms + barrier_ms + apply_ms,
            "PT half-res RTAO summary"
        );
    }
    let [
        exposure_valid, hits, misses, unknown_mat, replaced_pixels, stock_fallback,
        total_samples, invalid, below_horizon, visibility_unknown, ic_fallback, sun_refused,
    ] = BOUNCE_GPU.each_ref().map(|v| v.load(Relaxed));
    let [tested, committed, alpha_skip, alpha_unknown, alpha_limit, live_bias, live_parallax] = SUN_ALPHA.each_ref().map(|count| count.load(Relaxed));
    let [rays_blocked, rays_unknown, rays_clear, rays, dark_but_clear] = SUN_RAYS.each_ref().map(|count| count.load(Relaxed));
    tracing::info!(
        sun_stats = switches::sun_stats_enabled(),
        sun_rays = rays,
        sun_rays_blocked = rays_blocked,
        sun_rays_unknown = rays_unknown,
        sun_rays_clear = rays_clear,
        sun_dark_but_clear_pixels = dark_but_clear,
        sun_dark_but_clear_per_100_rays = percent(dark_but_clear, rays),
        sun_nonopaque_tested = tested,
        sun_nonopaque_committed = committed,
        sun_nonopaque_alpha_skip = alpha_skip,
        sun_nonopaque_unknown = alpha_unknown,
        sun_nonopaque_limit = alpha_limit,
        sun_live_bias_pixels = live_bias,
        sun_live_parallax_pixels = live_parallax,
        sun_receiver_skipped = SUN_RECEIVER_SKIPPED.load(Relaxed),
        sun_unknown_records = SUN_UNKNOWN_RECORD.load(Relaxed),
        exposure_valid, hits, misses, unknown_mat, invalid, below_horizon, total_samples,
        visibility_unknown, ic_fallback, sun_refused, replaced_pixels, stock_fallback,
        "PT GPU shadow and bounce summary"
    );
    sun::report();
    let [
        unk_record_oob, unk_bin_or_flags, unk_geometry_slot, unk_index_oob, unk_vertex_oob, unk_mat_oob,
        unk_no_textures, unk_texture_slot, unk_alpha, unk_light_ray, slot_missing, slot_stale, slot_wrong_kind,
    ] = BOUNCE_UNKNOWN.each_ref().map(|v| v.load(Relaxed));
    let [
        oob_plain_ib, oob_packed53_tri, oob_packed53_blk, oob_nonindexed, oob_null_ib,
        oob_p53_f_gt_len, oob_p53_prim_ge_words, oob_p53_prim_gt_cap, oob_p53_words_gt_cap,
    ] = BOUNCE_OOB_SUBCASE.each_ref().map(|v| v.load(Relaxed));
    report_packed53_sample();
    let (ic_bound, ic_not_bound, [ic_refused_not_captured, ic_refused_stale, ic_refused_slot, ic_refused_resource]) =
        scene::ic_bind_counts();
    tracing::info!(
        unk_record_oob, unk_bin_or_flags, unk_geometry_slot, unk_index_oob, unk_vertex_oob, unk_mat_oob,
        unk_no_textures, unk_texture_slot, unk_alpha, unk_light_ray, slot_missing, slot_stale, slot_wrong_kind,
        oob_plain_ib, oob_packed53_tri, oob_packed53_blk, oob_nonindexed, oob_null_ib,
        oob_p53_f_gt_len, oob_p53_prim_ge_words, oob_p53_prim_gt_cap, oob_p53_words_gt_cap,
        ic_bound, ic_not_bound, ic_refused_not_captured, ic_refused_stale, ic_refused_slot, ic_refused_resource,
        "PT bounce rays without a surface, by reason"
    );
}

pub(crate) fn retire_counter_samples() {
    retire_gpu_counts();
    reuse::retire_samples();
    probe_step1::retire_samples();
}

pub(crate) fn counter_snapshot(reset: bool) -> (serde_json::Value, serde_json::Value, serde_json::Value) {
    use serde_json::json;
    retire_gpu_counts();
    let count = |value| crate::diag_counters::count(value, reset);
    let bounce = BOUNCE_GPU.each_ref().map(count);
    let unknown = BOUNCE_UNKNOWN.each_ref().map(count);
    let oob = BOUNCE_OOB_SUBCASE.each_ref().map(count);
    let sun = SUN_ALPHA.each_ref().map(count);
    let sun_rays = SUN_RAYS.each_ref().map(count);
    let (ic_bound, ic_not_bound, [ic_not_captured, ic_stale, ic_slot, ic_resource]) = scene::ic_counts(reset);
    let mut bounce = serde_json::Value::Object([
        ("sun_receiver_skipped", count(&SUN_RECEIVER_SKIPPED)),
        ("sun_unknown_records", count(&SUN_UNKNOWN_RECORD)),
        ("sun_rays_blocked", sun_rays[0]),
        ("sun_rays_unknown", sun_rays[1]),
        ("sun_rays_clear", sun_rays[2]),
        ("sun_rays", sun_rays[3]),
        ("sun_dark_but_clear_pixels", sun_rays[4]),
        ("sun_nonopaque_tested", sun[0]),
        ("sun_nonopaque_committed", sun[1]),
        ("sun_nonopaque_alpha_skip", sun[2]),
        ("sun_nonopaque_unknown", sun[3]),
        ("sun_nonopaque_limit", sun[4]),
        ("sun_live_bias_pixels", sun[5]),
        ("sun_live_parallax_pixels", sun[6]),
        ("exposure_valid", bounce[0]),
        ("hits", bounce[1]),
        ("misses", bounce[2]),
        ("unknown_mat", bounce[3]),
        ("replaced_pixels", bounce[4]),
        ("stock_fallback", bounce[5]),
        ("total_samples", bounce[6]),
        ("invalid", bounce[7]),
        ("below_horizon", bounce[8]),
        ("visibility_unknown", bounce[9]),
        ("ic_fallback", bounce[10]),
        ("sun_refused", bounce[11]),
        ("unk_record_oob", unknown[0]),
        ("unk_bin_or_flags", unknown[1]),
        ("unk_geometry_slot", unknown[2]),
        ("unk_index_oob", unknown[3]),
        ("unk_vertex_oob", unknown[4]),
        ("unk_mat_oob", unknown[5]),
        ("unk_no_textures", unknown[6]),
        ("unk_texture_slot", unknown[7]),
        ("unk_alpha", unknown[8]),
        ("unk_light_ray", unknown[9]),
        ("slot_missing", unknown[10]),
        ("slot_stale", unknown[11]),
        ("slot_wrong_kind", unknown[12]),
        ("oob_plain_ib", oob[0]),
        ("oob_packed53_tri", oob[1]),
        ("oob_packed53_blk", oob[2]),
        ("oob_nonindexed", oob[3]),
        ("oob_null_ib", oob[4]),
        ("oob_p53_f_gt_len", oob[5]),
        ("oob_p53_prim_ge_words", oob[6]),
        ("oob_p53_prim_gt_cap", oob[7]),
        ("oob_p53_words_gt_cap", oob[8]),
        ("ic_bound", ic_bound),
        ("ic_not_bound", ic_not_bound),
        ("ic_refused_not_captured", ic_not_captured),
        ("ic_refused_stale", ic_stale),
        ("ic_refused_slot", ic_slot),
        ("ic_refused_resource", ic_resource),
    ].into_iter().map(|(name, count)| (name.into(), count.into())).collect());
    bounce["sun_stats"] = switches::sun_stats_enabled().into();
    bounce["sun_dark_but_clear_per_100_rays"] = percent(sun_rays[4], sun_rays[3]).into();
    let frames = count(&RTAO_HALF_FRAMES);
    let ms = |value| count(value) as f64 / (frames.max(1) as f64 * 1e6);
    let [trace, barrier, apply] = [&RTAO_HALF_TRACE_NS, &RTAO_HALF_BARRIER_NS, &RTAO_HALF_APPLY_NS].map(ms);
    let half = json!({
        "frames": frames,
        "trace_ms": trace,
        "barrier_ms": barrier,
        "apply_ms": apply,
        "total_ms": trace + barrier + apply,
        "traced_rays": count(&RTAO_HALF_TRACED_RAYS),
        "skipped_rays": count(&RTAO_HALF_SKIPPED_RAYS),
        "hits": count(&RTAO_HALF_HITS),
        "misses": count(&RTAO_HALF_MISSES),
        "direct_uav": count(&RTAO_HALF_DIRECT_UAV),
        "copy_fallback": count(&RTAO_HALF_COPY_FALLBACK),
        "sr_frames": count(&RTAO_HALF_SR_FRAMES),
        "rr_frames": count(&RTAO_HALF_RR_FRAMES),
    });
    (bounce, half, reuse::counter_snapshot(reset))
}

fn ring_of_size(ring: &mut Option<Ring>, lane: Lane, size: [u32; 2]) -> &mut Ring {
    if let Some(old) = ring.as_ref() {
        retire_counts(old);
        if old.size != size {
            *ring = None;
        }
    }
    ring.get_or_insert_with(|| Ring::new(lane, size, gpu::RING))
}

/// Makes the pipelines and the first three outputs of every enabled pass, so the first frames make none.
pub fn warm_targets(size: [u32; 2]) {
    let Some(owner) = frontdoor::indirect_owner() else {
        return;
    };
    if size.contains(&0) {
        return;
    }
    let Some(host) = crate::host::made_host() else {
        return;
    };
    let made = match owner {
        config::Owner::PathTracing(_) => passes_for(&host.device).is_some(),
        config::Owner::Rtao => {
            if switches::rtao_half_res_enabled() {
                ao_trace_pass_for(&host.device).is_some() && ao_apply_pass_for(&host.device).is_some()
            } else {
                standalone_pass_for(&host.device).is_some()
            }
        }
        config::Owner::GiOnly => real_bounce_pass_for(&host.device).is_some(),
    };
    if !made {
        return;
    }
    if uses_half_ao(Some(owner), switches::rtao_half_res_enabled()) {
        let old = {
            let mut state = HALF_AO_STATE.lock().unwrap_or_else(|e| e.into_inner());
            if !uses_half_ao(frontdoor::indirect_owner(), switches::rtao_half_res_enabled()) {
                return;
            }
            match ensure_half_ao(&mut state, host, size) {
                Ok(old) => old,
                Err(why) => {
                    tracing::warn!(why, "PT: half-AO histories are made as frames need them");
                    return;
                }
            }
        };
        if let Some(old) = old {
            crate::host::retire(RetiringAo(old));
        }
        return;
    }
    if owner == config::Owner::GiOnly || (matches!(owner, config::Owner::PathTracing(_)) && real_bounce_asked()) {
        reuse::warm(host);
    }
    let params = config::current(0, owner);
    for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
        if !lane.enabled(&params) {
            continue;
        }
        let mut ring = RINGS[lane as usize].lock().unwrap_or_else(|e| e.into_inner());
        if let Err(why) = ring_of_size(&mut ring, lane, size).warm(host, WARM_SLOTS) {
            tracing::warn!(?lane, why, "PT: outputs are made as frames need them");
        }
    }
}

fn dispatch_inner(
    list: &HostList,
    frame: Frame<'_>,
    reads: [Source<'_>; 3],
    scene_addrs: Scene,
    mut sun_records: Option<SunRecords>,
    allow_disabled: bool,
    passes_override: Option<&Passes>,
) -> Result<ID3D12Resource, Refusal> {
    gpu::on_the_direct_queue(list).map_err(|_| Refusal::Dispatch)?;
    let host = crate::host::host().ok_or(Refusal::Dispatch)?;
    let lane = frame.lane;
    if (!allow_disabled && !lane.enabled(frame.params)) || frame.size.contains(&0) {
        return Err(Refusal::Dispatch);
    }
    let pass = if let Some(passes) = passes_override {
        Some(Selected::Builtin(passes.of(lane, false)))
    } else if frame.standalone.is_some() {
        selected_standalone_pass(&host.device)
    } else {
        live_shaders::active().and_then(|live| live.pt(gpu::LIVE_SHADERS[lane as usize].0))
            .or_else(|| passes_for(&host.device).map(|passes| Selected::Builtin(passes.of(lane, false))))
    }
    .ok_or(Refusal::Dispatch)?;
    let mut ring = RINGS[lane as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ring = ring_of_size(&mut ring, lane, frame.size);
    let slot = ring.take(host).map_err(|_| Refusal::Dispatch)?;
    let views = slot
        .bind_views_with_sun(host, list, reads, sun_records.as_mut())
        .ok_or(Refusal::Dispatch)?;
    let dispatch = Dispatch {
        pass: &pass,
        slot: &slot,
        views,
        scene: scene_addrs,
        sun_records,
        sun_stats: switches::sun_stats_enabled(),
        bounce: None,
        size: frame.size,
        words: frame.words(),
    };
    crate::cardzones::own(list, lane.zone());
    dispatch.keep(list);
    dispatch.encode(list);
    for read in reads {
        list.keep(read.resource);
    }
    slot.lend(list);
    if !allow_disabled {
        list.after_signal(move |f| {
            if f.queue == crate::queues::GRAPHICS && !matches!(f.value, 0 | u64::MAX) {
                SUBMITTED[lane as usize].fetch_add(1, Relaxed);
            }
        });
    }
    Ok(slot.texture().clone())
}

/// Resolves and pins all host GPU VAs and live Identity slot metadata required by
/// `PT_SCENE_BINDLESS_ROOT` passes. Returns `None` if ANY required buffer, shadow translation,
/// TLAS generation match, or Identity slot metadata table is unavailable — callers MUST fall
/// back cleanly to `dispatch_inner` (standard contact AO), never dropping AO on a no-op!
pub(super) struct ResolvedBindlessScene {
    pub(super) hit_records_gpu: u64,
    pub(super) slot_meta_gpu: u64,
    pub(super) slot_meta_count: u32,
    pub(super) material_buf_slot: u32,
    pub(super) exposure_gpu: Option<u64>,
}

fn resolve_hit_records(
    list: &HostList,
    upscaled: &crate::rt::PtUpscaledScene,
    hit_scene: &scene::PinnedHitScene,
) -> Option<SunRecords> {
    if hit_scene.tlas_roots != upscaled.tlas_roots {
        return None;
    }
    let count = u32::from(hit_scene.hit_record_count);
    let bytes = u64::from(count) * scene::PT_HIT_RECORD_BYTES as u64;
    if bytes == 0 || hit_scene.hit_records_bytes < bytes {
        return None;
    }
    let gpu = scene::resolve_shadow_root_srv(list, hit_scene.hit_records_title_va, bytes)?;
    Some(SunRecords { gpu, count, slots: None, live: Default::default() })
}

pub(super) fn resolve_bindless_scene(
    list: &HostList,
    upscaled: &crate::rt::PtUpscaledScene,
    hit_scene: &scene::PinnedHitScene,
    exposure: Option<LiveExposure>,
) -> Option<ResolvedBindlessScene> {
    let hit_records_gpu = resolve_hit_records(list, upscaled, hit_scene)?.gpu;

    let exposure_gpu = match exposure {
        Some(live) => Some(live.bind(list)?),
        None => None,
    };

    // 4. Resolve material table shadow (`*[0x75df140]`) + publish/reuse persistent Identity
    //    RawBuffer view + live GPU `PtSlotMeta` table (requires slot_meta_count > 0).
    let (mat_shadow, mat_len) = scene::resolve_shadow_material(list, hit_scene.material_table_title_va)?;
    crate::descriptor::record_pt_slot_meta();
    let (material_buf_slot, slot_meta_gpu, slot_meta_count) =
        crate::descriptor::with_identity_heap(|pc| {
            pc.ensure_pt_material_view(list, &mat_shadow, hit_scene.material_table_title_va, mat_len)
        })
        .flatten()?;
    if material_buf_slot == 0 || slot_meta_gpu == 0 || slot_meta_count == 0 {
        return None;
    }

    Some(ResolvedBindlessScene {
        hit_records_gpu,
        slot_meta_gpu,
        slot_meta_count,
        material_buf_slot,
        exposure_gpu,
    })
}

fn dispatch_hit_probe(
    list: &HostList,
    frame: &Frame<'_>,
    reads: [Source<'_>; 3],
    upscaled: crate::rt::PtUpscaledScene,
    hit_scene: scene::PinnedHitScene,
) -> Option<ID3D12Resource> {
    gpu::on_the_direct_queue(list).ok()?;
    let host = crate::host::host()?;
    if frame.size.contains(&0) {
        return None;
    }
    let resolved = resolve_bindless_scene(list, &upscaled, &hit_scene, None)?;
    let pass = live_shaders::active().and_then(|live| live.pt("pt_hit_probe"))
        .or_else(|| hit_probe_pass_for(&host.device).map(Selected::Builtin))?;
    let zeros_va = crate::shadow::zeros()?;
    let mut ring = RINGS[Lane::Indirect as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ring = ring_of_size(&mut ring, Lane::Indirect, frame.size);
    let slot = ring.take(host).ok()?;
    if let Some(diag_words) = slot.read_diag_if_present() {
        scene::accumulate_diag_words(&diag_words);
    }
    let diag = slot.diag_buffers(host, true).ok()?;
    let mut scene_flags = 0u32;
    if upscaled.near_positions.is_some() {
        scene_flags |= scene::PT_SCENE_FLAG_POSITIONS_NEAR;
    }
    if upscaled.far_positions.is_some() {
        scene_flags |= scene::PT_SCENE_FLAG_POSITIONS_FAR;
    }
    let meta = scene::PtSceneMetaCbv {
        hit_record_count: u32::from(hit_scene.hit_record_count),
        slot_meta_count: resolved.slot_meta_count,
        material_buf_slot: resolved.material_buf_slot,
        pc_light_count: 0,
        near_radius: upscaled.near_radius,
        far_overlap_scale: 0.92195445,
        probe_mode: scene::hit_probe_mode(),
        diag_enabled: 1,
        exposure_word_offset: 0,
        scene_flags,
        supported_bins: scene::supported_bins_all(),
        ..scene::PtSceneMetaCbv::default()
    };
    diag.write_meta(&meta);
    let views = slot.bind_views(host, list, reads)?;
    let bindings = gpu::BindlessSceneBindings {
        pool: upscaled.pool,
        near_positions: upscaled.near_positions,
        far_positions: upscaled.far_positions,
        meta_cbv: diag.meta_gpu(),
        hit_records: resolved.hit_records_gpu,
        slot_meta: resolved.slot_meta_gpu,
        pc_lights: zeros_va,
        exposure: resolved.exposure_gpu.unwrap_or(zeros_va),
        diag_uav: diag.diag_gpu(),
    };
    let bd = gpu::BindlessDispatch {
        pass: &pass,
        slot: &slot,
        views,
        scene: Scene {
            near: upscaled.near,
            far: Some(upscaled.far),
        },
        bindings,
        diag: Some(&diag),
        size: frame.size,
        words: frame.words(),
    };
    crate::cardzones::own(list, "layer: path traced hit probe");
    bd.keep(list);
    bd.encode(list);
    for read in reads {
        list.keep(read.resource);
    }
    slot.lend(list);
    scene::record_hit_probe_dispatch();
    Some(slot.texture().clone())
}

/// Full-bindless real 1-bounce diffuse PT dispatch (`LARP_PT_REAL_BOUNCE=1`),
/// using `pt_gi_real_bounce.dxil` (`pt_scene.hlsli` + `pt_brdf.hlsli` + uncapped Phase 19 lights).
/// Returns `None` (without incrementing bounce admission counters) if any required host shadow,
/// exposure buffer, positions pool, TLAS generation match, or Identity slot metadata table is
/// missing, allowing the caller to fall back cleanly to stock contact AO.
fn dispatch_real_bounce(
    list: &HostList,
    frame: &Frame<'_>,
    reads: [Source<'_>; 3],
    upscaled: crate::rt::PtUpscaledScene,
    hit_scene: scene::PinnedHitScene,
    exposure: LiveExposure,
) -> Option<ID3D12Resource> {
    gpu::on_the_direct_queue(list).ok()?;
    let host = crate::host::host()?;
    if frame.size.contains(&0) || upscaled.near_positions.is_none() {
        return None;
    }
    let resolved = resolve_bindless_scene(list, &upscaled, &hit_scene, Some(exposure))?;
    let exposure_gpu = resolved.exposure_gpu?;
    let zeros_va = crate::shadow::zeros()?;
    let mut ring = RINGS[Lane::Indirect as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ring = ring_of_size(&mut ring, Lane::Indirect, frame.size);
    let slot = ring.take(host).ok()?;

    let mut frame_bound = frame.bound;
    let mut scene_flags = scene::PT_SCENE_FLAG_EXPOSURE_BOUND;
    if slot.prepare_packed53_sample(Packed53Context {
        scene: hit_scene,
        tlas: [upscaled.near, upscaled.far],
        tlas_builds: upscaled.tlas_builds,
        records_gpu: resolved.hit_records_gpu,
        meta_gpu: resolved.slot_meta_gpu,
        frame: frame.index,
    }) {
        scene_flags |= scene::PT_SCENE_FLAG_PACKED53_SAMPLE;
    }
    if upscaled.near_positions.is_some() {
        scene_flags |= scene::PT_SCENE_FLAG_POSITIONS_NEAR;
        frame_bound |= camera::NEAR_POSITIONS;
    }
    if upscaled.far_positions.is_some() {
        scene_flags |= scene::PT_SCENE_FLAG_POSITIONS_FAR;
        frame_bound |= camera::FAR_POSITIONS;
    }
    if frame.params.bounce_sun && frame.sun_color.iter().any(|&v| v > 0.0) {
        frame_bound |= camera::BOUNCE_SUN;
    }
    let full_est = switches::pt_bounce_full_estimator_enabled();
    let reuse_mode = reuse::Mode::asked();
    let mut ic_consts_slot = 0u32;
    let mut ic_table_slot = 0u32;
    let mut ic_sh_slot = 0u32;
    let mut ic_depth_slot = 0u32;
    if full_est {
        scene_flags |= scene::PT_SCENE_FLAG_FULL_ESTIMATOR;
    }
    if full_est || reuse_mode != reuse::Mode::OFF {
        if let Some(bound_ic) = scene::bind_live_ic(list, resolved.slot_meta_count) {
            scene_flags |= scene::PT_SCENE_FLAG_IC_BOUND;
            ic_consts_slot = bound_ic.consts_slot;
            ic_table_slot = bound_ic.table_slot;
            ic_sh_slot = bound_ic.sh_slot;
            ic_depth_slot = bound_ic.depth_slot;
        }
    }

    let mut meta = scene::PtSceneMetaCbv {
        hit_record_count: u32::from(hit_scene.hit_record_count),
        slot_meta_count: resolved.slot_meta_count,
        material_buf_slot: resolved.material_buf_slot,
        pc_light_count: 0,
        near_radius: upscaled.near_radius,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 0,
        exposure_word_offset: 0,
        scene_flags,
        ic_consts_slot,
        ic_table_slot,
        ic_sh_slot,
        ic_depth_slot,
        supported_bins: scene::supported_bins_all(),
        ..scene::PtSceneMetaCbv::default()
    };

    let views = slot.bind_views(host, list, reads)?;
    let mut bindings = gpu::BindlessSceneBindings {
        pool: upscaled.pool,
        near_positions: upscaled.near_positions,
        far_positions: upscaled.far_positions,
        meta_cbv: zeros_va,
        hit_records: resolved.hit_records_gpu,
        slot_meta: resolved.slot_meta_gpu,
        pc_lights: zeros_va,
        exposure: exposure_gpu,
        diag_uav: zeros_va,
    };
    let mut words = frame.words();
    words[23] |= frame_bound;
    if let Some(spp_override) = switches::gi_spp_env_override() {
        words[24] = spp_override;
    }
    let structures = Scene {
        near: upscaled.near,
        far: Some(upscaled.far),
    };
    crate::cardzones::own(list, "layer: path traced real 1-bounce GI");
    let inputs = reuse::Inputs {
        slot: &slot,
        views,
        scene: structures,
        bindings,
        meta,
        size: frame.size,
        words,
        camera: frame.eye.map(|eye| reuse::Camera { eye, lens: frame.lens }),
        sun: [frame.to_sun, frame.sun_color],
    };
    if !reuse::trace(host, list, reuse_mode, &inputs) {
        let pass = live_shaders::active().and_then(|live| live.pt("pt_gi_real_bounce"))
            .or_else(|| real_bounce_pass_for(&host.device).map(Selected::Builtin))?;
        let diag = slot.diag_buffers(host, false).ok()?;
        if let Some((gpu, count)) = lights::upload_frame_lights(host, list, None) {
            bindings.pc_lights = gpu;
            meta.pc_light_count = count;
            meta.scene_flags |= scene::PT_SCENE_FLAG_LIGHTS_BOUND;
        }
        diag.write_meta(&meta);
        bindings.meta_cbv = diag.meta_gpu();
        bindings.diag_uav = diag.diag_gpu();
        let bd = gpu::BindlessDispatch {
            pass: &pass,
            slot: &slot,
            views,
            scene: structures,
            bindings,
            diag: Some(&diag),
            size: frame.size,
            words,
        };
        bd.keep(list);
        bd.encode(list);
    }
    for read in reads {
        list.keep(read.resource);
    }
    slot.lend(list);
    frontdoor::note_bounce_admitted();
    list.after_signal(move |f| {
        if f.queue == crate::queues::GRAPHICS && !matches!(f.value, 0 | u64::MAX) {
            SUBMITTED[Lane::Indirect as usize].fetch_add(1, Relaxed);
            frontdoor::note_bounce_submitted();
        }
    });
    Some(slot.texture().clone())
}

fn dispatch_half_res_rtao(
    list: &HostList,
    frame: Frame<'_>,
    reads: [Source<'_>; 3],
    scene_addrs: Scene,
) -> Result<ID3D12Resource, Refusal> {
    gpu::on_the_direct_queue(list).map_err(|_| Refusal::Dispatch)?;
    let host = crate::host::host().ok_or(Refusal::Dispatch)?;
    if !frame.params.enable_gi || frame.size.contains(&0) {
        return Err(Refusal::Dispatch);
    }
    let (trace, apply) = live_shaders::active().map_or((None, None), |live| {
        (live.pt("pt_ao_trace"), live.pt("pt_ao_apply"))
    });
    let trace_pass = trace.or_else(|| ao_trace_pass_for(&host.device).map(Selected::Builtin)).ok_or(Refusal::Dispatch)?;
    let apply_pass = apply.or_else(|| ao_apply_pass_for(&host.device).map(Selected::Builtin)).ok_or(Refusal::Dispatch)?;
    let half_params = frame.params.rtao_half_params();
    let trace_size = camera::trace_size(frame.size);
    let epoch = frontdoor::current_epoch();
    let half_epoch = switches::rtao_half_epoch();
    let rr_denoising = crate::upscaler::control::rr_denoising();
    let (old, dispatch) = {
        let mut guard = HALF_AO_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !uses_half_ao(frontdoor::indirect_owner(), switches::rtao_half_res_enabled()) {
            return Err(Refusal::Dispatch);
        }
        let old = ensure_half_ao(&mut guard, host, frame.size).map_err(|_| Refusal::Dispatch)?;
        let (ring, hist) = guard.as_mut().ok_or(Refusal::Dispatch)?;
        retire_half_ao_stats(ring);
        let step = hist.advance(epoch, half_epoch, rr_denoising);
        if step.reset {
            ring.clear_identity_caches();
        }
        (old, ring.take(host).map(|slot| (slot, step)))
    };
    if let Some(old) = old {
        crate::host::retire(RetiringAo(old));
    }
    let (slot, step) = dispatch.map_err(|_| Refusal::Dispatch)?;
    let mut bound = frame.bound;
    if step.use_history {
        bound |= camera::AO_SR_HISTORY | ((step.prior_frames & 15) << camera::AO_HISTORY_SHIFT);
    }
    let half_frame = Frame {
        params: &half_params,
        bound,
        standalone: Some(
            frame
                .standalone
                .unwrap_or_else(|| NearSphere::of_live(Some(frame.near_radius))),
        ),
        ..frame
    };
    let words = half_frame.words();
    if rr_denoising {
        RTAO_HALF_RR_FRAMES.fetch_add(1, Relaxed);
    } else {
        RTAO_HALF_SR_FRAMES.fetch_add(1, Relaxed);
    }
    let encode_into = |out_tex: &ID3D12Resource,
                       out_fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
                       out_needs_barrier: bool|
     -> Result<ID3D12Resource, Refusal> {
        let (trace_views, apply_views) = slot
            .bind_views(
                host,
                list,
                step.curr_idx,
                reads,
                &step.prev,
                &step.curr,
                out_tex,
                out_fmt,
            )
            .ok_or(Refusal::Dispatch)?;
        let dispatch = gpu::HalfAoDispatch {
            trace_pass: &trace_pass,
            apply_pass: &apply_pass,
            slot: &slot,
            trace_views,
            apply_views,
            scene: scene_addrs,
            prev_half: &step.prev,
            curr_half: &step.curr,
            out_target: out_tex,
            out_needs_barrier,
            size: frame.size,
            trace_size,
            words,
        };
        dispatch.keep(list);
        dispatch.encode(list);
        for read in reads {
            list.keep(read.resource);
        }
        slot.lend(list);
        list.after_signal(move |f| {
            if f.queue == crate::queues::GRAPHICS && !matches!(f.value, 0 | u64::MAX) {
                SUBMITTED[Lane::Indirect as usize].fetch_add(1, Relaxed);
            }
        });
        Ok(out_tex.clone())
    };
    if let Some(result) = crate::rrdecode::frontdoor::direct_light_output(list, |out_tex, out_fmt| {
        encode_into(out_tex, out_fmt, false)
    }) {
        if result.is_ok() {
            RTAO_HALF_DIRECT_UAV.fetch_add(1, Relaxed);
        }
        return result;
    }
    let fallback = slot.fallback_output().map_err(|_| Refusal::Dispatch)?;
    let result = encode_into(fallback.texture(), Lane::Indirect.format(), true);
    if result.is_ok() {
        RTAO_HALF_COPY_FALLBACK.fetch_add(1, Relaxed);
    }
    result
}

fn dispatch(
    list: &HostList,
    frame: Frame<'_>,
    reads: [Source<'_>; 3],
    scene: &crate::rt::PtScene,
    owner: config::Owner,
    exposure: Option<LiveExposure>,
    hit_scene: Option<scene::PinnedHitScene>,
) -> Result<ID3D12Resource, Refusal> {
    let upscaled = crate::rt::pt_upscale_scene_full(list, scene).ok_or(Refusal::TlasUnready)?;
    if owner == config::Owner::Rtao && switches::rtao_half_res_enabled() {
        return dispatch_half_res_rtao(
            list,
            frame,
            reads,
            Scene {
                near: upscaled.near,
                far: None,
            },
        );
    }
    let active_hit_scene = scene::select_hit_scene(hit_scene);
    if owner == config::Owner::GiOnly {
        let out = active_hit_scene
            .filter(scene::PinnedHitScene::is_valid_for_probe)
            .zip(exposure)
            .and_then(|(hit_scene, exposure)| dispatch_real_bounce(list, &frame, reads, upscaled, hit_scene, exposure));
        if out.is_none() {
            frontdoor::note_bounce_fallback();
        }
        return out.ok_or(Refusal::Dispatch);
    }
    if owner != config::Owner::Rtao && frame.lane == Lane::Indirect {
        if scene::hit_probe_enabled()
            && let Some(hit_scene) =
                active_hit_scene.filter(scene::PinnedHitScene::is_valid_for_probe)
            && let Some(out) = dispatch_hit_probe(list, &frame, reads, upscaled, hit_scene)
        {
            return Ok(out);
        }
        if real_bounce_asked() && frame.params.bounces() {
            if let Some(exposure) = exposure
                && let Some(hit_scene) =
                    active_hit_scene.filter(scene::PinnedHitScene::is_valid_for_probe)
                && let Some(out) = dispatch_real_bounce(list, &frame, reads, upscaled, hit_scene, exposure)
            {
                return Ok(out);
            }
            frontdoor::note_bounce_fallback();
        }
    }
    let sun_records = if frame.lane == Lane::Sun {
        crate::descriptor::record_pt_slot_meta();
        active_hit_scene.and_then(|hit| resolve_hit_records(list, &upscaled, &hit))
    } else {
        None
    };
    dispatch_inner(
        list,
        frame,
        reads,
        Scene {
            near: upscaled.near,
            far: Some(upscaled.far),
        },
        sun_records,
        false,
        None,
    )
}

fn dispatch_gi_passthrough(
    list: &HostList,
    size: [u32; 2],
    reads: [Source<'_>; 3],
    scene: Option<&crate::rt::PtScene>,
) -> Option<ID3D12Resource> {
    dispatch_gi_passthrough_with(list, size, reads, scene, None)
}

fn dispatch_gi_passthrough_with(
    list: &HostList,
    size: [u32; 2],
    reads: [Source<'_>; 3],
    scene: Option<&crate::rt::PtScene>,
    passes_override: Option<&Passes>,
) -> Option<ID3D12Resource> {
    let scene_addrs = scene
        .and_then(|s| crate::rt::pt_upscale_scene(list, s))
        .map_or(Scene { near: 0, far: None }, |[near, far]| Scene {
            near,
            far: Some(far),
        });
    let params = config::Params {
        mode: config::Mode::Final,
        enable_gi: true,
        gi_strength: 0.0,
        gi_override: config::Override::One,
        split_x: 0.0,
        ..config::Params::default()
    };
    let lens = Lens {
        rays: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        depth: [1.0, 1.0, 0.0],
        inv_size: size.map(|n| (n.max(1) as f32).recip()),
        jitter: [0.0; 2],
        depth_inverted: true,
    };
    let frame = Frame {
        lane: Lane::Indirect,
        lens,
        size,
        to_sun: [0.0; 3],
        sun_color: [0.0; 3],
        bound: 0,
        index: 0,
        seconds: 0.0,
        params: &params,
        shifts: Shifts::default(),
        near_radius: scene.map_or(0.0, |scene| scene.near_radius),
        eye: None,
        standalone: matches!(frontdoor::indirect_owner(), Some(config::Owner::Rtao))
            .then(|| NearSphere::of_live(scene.map(|scene| scene.near_radius))),
    };
    dispatch_inner(list, frame, reads, scene_addrs, None, true, passes_override).ok()
}

pub(crate) fn reset_memory() -> ([u64; 2], [u64; 2]) {
    let full = RINGS[Lane::Indirect as usize].lock().unwrap_or_else(|e| e.into_inner())
        .as_ref().map_or([0; 2], Ring::output_memory);
    let half = HALF_AO_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let half = half.as_ref().map_or([0; 2], |(ring, history)| {
        let [fallbacks, bytes] = ring.fallback_memory();
        [2 + fallbacks, bytes + history.memory()]
    });
    (full, half)
}

fn seconds() -> f32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f32()
}

pub(crate) fn record(
    list: &HostList,
    work: &Continuation,
    req: &crate::rrdecode::frontdoor::GuideRequest,
    depth: &ID3D12Resource,
    out: &crate::rrdecode::Outputs,
    stock: bool,
) -> Option<ID3D12Resource> {
    let mode = frontdoor::runtime_mode();
    if mode == 0 || work.epoch != frontdoor::current_epoch() {
        frontdoor::record_guide_exit(GuideExit::Other);
        return None;
    }
    let params = config::current_for_mode(work.serial, mode);
    let Some(lens) = Lens::of_matrices(&req.camera, req.size, work.jitter, req.inverted) else {
        frontdoor::record_guide_exit(GuideExit::NoLens);
        return None;
    };
    let (Some(d), Some(n), Some(h)) = (
        Source::new(depth, gpu::depth_view, req.size),
        Source::new(&out.normal_roughness, gpu::guide_view, req.size),
        Source::new(&out.hit_distance, gpu::guide_view, req.size),
    ) else {
        frontdoor::record_guide_exit(GuideExit::NoReads);
        return None;
    };
    let Some(scene) = &work.scene else {
        frontdoor::record_guide_exit(GuideExit::NoScene);
        return None;
    };
    let frame = Frame {
        lane: Lane::Guide,
        lens,
        size: req.size,
        to_sun: [0.; 3],
        sun_color: [0.; 3],
        bound: FAR_BOUND | if stock { STOCK_HITS } else { 0 },
        index: work.serial as u32,
        seconds: seconds(),
        params: &params,
        shifts: Shifts::default(),
        near_radius: scene.near_radius,
        eye: None,
        standalone: None,
    };
    match dispatch(list, frame, [d, n, h], scene, config::Owner::PathTracing(mode), None, None) {
        Ok(tex) => Some(tex),
        Err(Refusal::TlasUnready) => {
            frontdoor::record_guide_exit(GuideExit::TlasUnready);
            None
        }
        Err(Refusal::Dispatch) => {
            frontdoor::record_guide_exit(GuideExit::Dispatch);
            None
        }
        Err(_) => {
            frontdoor::record_guide_exit(GuideExit::Other);
            None
        }
    }
}

static WET_COUNTERS: Mutex<gpu::CountedPool> = Mutex::new(gpu::CountedPool::new(8));

pub(crate) struct WetCounter(std::sync::Arc<gpu::Counted>);
impl WetCounter {
    pub(crate) fn take() -> Option<Self> {
        let host = crate::host::host()?;
        let pooled = WET_COUNTERS.lock().unwrap_or_else(|e| e.into_inner()).take(host);
        let counted = pooled
            .or_else(|_| gpu::Counted::new(host, true).map(std::sync::Arc::new))
            .ok()?;
        counted.put(&[0]);
        Some(Self(counted))
    }
    pub(crate) fn lend(&self, list: &HostList) {
        list.hold(Box::new(self.0.clone()));
        self.0.lend(list);
    }
    #[cfg(test)]
    pub(crate) fn word0(&self) -> u32 {
        self.0.word0()
    }
    pub(crate) fn allow(&self) {
        self.0.put(&[1]);
    }
    pub(crate) fn begin(&self, list: &ID3D12GraphicsCommandList) {
        self.0.clear(list);
        unsafe {
            list.SetComputeRootUnorderedAccessView(2, self.0.counters());
            list.SetComputeRootShaderResourceView(3, self.0.constants());
        }
    }
    pub(crate) fn end(&self, list: &ID3D12GraphicsCommandList) {
        self.0.copy(list);
    }
    pub(crate) fn pixels(&self) -> u32 {
        self.0.counts().map_or(0, |c| c[0])
    }
}
