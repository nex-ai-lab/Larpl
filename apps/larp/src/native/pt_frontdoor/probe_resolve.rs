use super::{
    ExposureBuffer, backing, base, context, direct_scene, enabled, global, is_layer_zero,
    jitter_of, key_light, open, pt, read, render_key, resource, srv, target_extent, view_extent,
};
use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Relaxed, Release},
};

pub(super) const HISTORY_TARGETS: [usize; 13] = [
    0x876a240, 0x876a248, 0x876a270, 0x876a278, 0x876a290, 0x876a298, 0x876a2b0, 0x876a2b8, 0x876a310, 0x876a318,
    0x876e8f0, 0x876e8f8, 0x876e330,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    NotPtGi,
    NotFullEstimator,
    TitleGiDisabled,
    PtNotAdmittedBeforeGather,
    MissingSurface,
    MissingSignedDepth,
    MissingDiffuse,
    MissingTranslucentGi,
    MissingMetadata,
    MissingOctNormals,
    MissingBit2Targets,
    MissingHalfRes,
    MissingExposure,
    MissingScene,
    MissingIrradianceCache,
    DispatchFailed,
    NoReservoirs,
}

const REASONS: [&str; 17] = [
    "not_pt_gi",
    "not_full_estimator",
    "title_gi_disabled",
    "pt_not_admitted_before_gather",
    "missing_surface",
    "missing_signed_depth",
    "missing_diffuse",
    "missing_translucent_gi",
    "missing_metadata",
    "missing_octahedral_normals",
    "missing_bit2_targets",
    "missing_half_res",
    "missing_exposure",
    "missing_scene",
    "missing_irradiance_cache",
    "dispatch_failed",
    "no_reservoirs",
];

static REFUSED: [AtomicU64; REASONS.len()] = [const { AtomicU64::new(0) }; REASONS.len()];
static ADMITTED_COUNT: AtomicU64 = AtomicU64::new(0);
static SKIPPED_SITES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ROW7_TRANSITIONS: AtomicU64 = AtomicU64::new(0);
static STOCK_EDGE_CLEARS: AtomicU64 = AtomicU64::new(0);
static WAS_ADMITTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static ADMITTED: Cell<Option<(usize, u64)>> = const { Cell::new(None) };
}

struct AdmittedTargets {
    ctx: usize,
    viewport: usize,
    serial: u64,
    jitter: [f32; 2],
    size: [u32; 2],
    half_size: Option<[u32; 2]>,
    parity: usize,
    spec_parity: usize,
    depth_srv: usize,
    normal_srv: usize,
    stencil_view: usize,
    albedo_srv: usize,
    signed_depth_uav: usize,
    meta_uav: usize,
    oct_normals_uav: usize,
    spec_hist_uav: usize,
    spec_spatial_uav: usize,
    translucent_uav: usize,
    diffuse_uav: usize,
    half_res_uav: usize,
    exposure: ExposureBuffer,
    scene: pt::SceneHandle,
    hit_scene: Option<pt::PinnedHitScene>,
    camera: larp_gpu::dlssfg::Camera,
}

unsafe fn transition_raw(ctx: usize, res: usize, usage: u16) {
    if res == 0 {
        return;
    }
    unsafe {
        if read::<u16>(res + 0x12).wrapping_sub(1) >= read::<u16>(base() + 0xa943ab8) {
            return;
        }
        let range = [0xffff_ffffu32, 0x0000_ffffu32];
        ((ctx + 0x121a4) as *mut u8).write(1);
        let change: unsafe extern "system" fn(usize, usize, usize, *const u32, u16) =
            std::mem::transmute(base() + 0x4dbce00);
        change(ctx, 0, res, range.as_ptr(), usage);
    }
}

unsafe fn transition_target(ctx: usize, target: usize, usage: u16) {
    let tex = unsafe { backing(target) };
    if tex == 0 {
        return;
    }
    unsafe {
        if read::<u16>(tex + 0x12).wrapping_sub(1) >= read::<u16>(base() + 0xa943ab8) {
            return;
        }
        let mut range = [0u32; 2];
        std::ptr::copy_nonoverlapping((target + 0x18) as *const u8, range.as_mut_ptr().cast(), 6);
        ((ctx + 0x121a4) as *mut u8).write(1);
        let change: unsafe extern "system" fn(usize, usize, usize, *const u32, u16) =
            std::mem::transmute(base() + 0x4dbce00);
        change(ctx, 0, tex, range.as_ptr(), usage);
    }
}

unsafe fn preserve_retained_transitions(ctx: usize, parity: usize, spec_parity: usize) {
    unsafe {
        super::super::reflection_cut::transition(ctx, global(0x876a3c0 + 8 * parity), 0x103);
        transition_target(ctx, global(0x876a2d0), 0x103);
        transition_target(ctx, global(0x876a2e0), 0x103);
        transition_raw(ctx, global(0x876a520 + 8 * parity), 0x103);
        transition_raw(ctx, global(0x876a470 + 8 * parity), 0x103);
        transition_raw(ctx, global(0x876a5c0 + 8 * parity), 0x103);
        let coat = global(0x876e980 + 8 * spec_parity);
        if coat != 0 {
            let coat_tex = backing(coat);
            if coat_tex != 0 {
                let coat_srv = read::<usize>(coat_tex + 0x28);
                if coat_srv != 0 {
                    super::super::reflection_cut::transition(ctx, coat_srv, 0x103);
                }
            }
        }
    }
    ROW7_TRANSITIONS.fetch_add(1, Relaxed);
}

unsafe fn clear_stock_edge() {
    let Some(ctx) = context() else {
        return;
    };
    unsafe {
        let depth = global(0x7665bc0);
        let Some(size) = target_extent(depth) else {
            return;
        };
        let parity = read::<u32>(base() + 0x876a128);
        if parity > 1 {
            return;
        }
        let cur = 8 * parity as usize;
        let next = 8 * (1 - parity) as usize;
        let signed_depth_uav = global(0x876a280 + cur);
        let meta_uav = global(0x876a2c0 + cur);
        let oct_uav = if global(0x876a290 + cur) != 0 {
            global(0x876a2a0 + cur)
        } else {
            0
        };
        let trans_uav = global(0x876a250 + cur);
        let diff_uav = global(0x876a200 + cur);
        let (half_uav, half_size) = if global(0x876a300) != 0 {
            (
                global(0x876a320 + next),
                Some(size.map(|axis| axis.div_ceil(2))),
            )
        } else {
            (0, None)
        };
        for view in [signed_depth_uav, meta_uav, oct_uav, trans_uav, diff_uav, half_uav] {
            if view != 0 {
                super::super::reflection_cut::transition(ctx, view, 0x105);
            }
        }
        let ids = [signed_depth_uav, meta_uav, oct_uav, trans_uav, diff_uav, half_uav]
            .map(|v| if v != 0 { resource(v) } else { 0 });
        if pt::probe_step1::clear_stock_histories(open(ctx), size, half_size, 65504.0, ids) {
            STOCK_EDGE_CLEARS.fetch_add(1, Relaxed);
        }
    }
}

fn require_reservoirs(reservoirs: bool, cache: bool) -> Result<(), Refusal> {
    if reservoirs && cache {
        Ok(())
    } else {
        Err(Refusal::NoReservoirs)
    }
}

unsafe fn gather_targets() -> Result<AdmittedTargets, Refusal> {
    require_reservoirs(pt::pt_reservoirs_enabled(), pt::pt_radiance_cache_enabled())?;
    if !pt::gi_only_running() && !(pt::is_active() && pt::real_bounce_asked()) {
        return Err(Refusal::NotPtGi);
    }
    if !pt::pt_bounce_full_estimator_enabled() {
        return Err(Refusal::NotFullEstimator);
    }
    if !unsafe { enabled() } {
        return Err(Refusal::TitleGiDisabled);
    }
    let ctx = context().ok_or(Refusal::PtNotAdmittedBeforeGather)?;
    if !is_layer_zero() {
        return Err(Refusal::PtNotAdmittedBeforeGather);
    }
    let (viewport, serial) = render_key().ok_or(Refusal::PtNotAdmittedBeforeGather)?;
    let (jitter, _) = jitter_of(viewport as usize).ok_or(Refusal::PtNotAdmittedBeforeGather)?;
    if !pt::lighting_enabled(serial)[0] || !pt::wants_lighting() {
        return Err(Refusal::PtNotAdmittedBeforeGather);
    }
    if !pt::scene::has_live_ic() {
        return Err(Refusal::MissingIrradianceCache);
    }
    unsafe {
        let depth = global(0x7665bc0);
        let size = target_extent(depth).ok_or(Refusal::MissingSurface)?;
        let depth_srv = srv(depth).ok_or(Refusal::MissingSurface)?;
        let normal_srv = srv(global(0x9188b48)).ok_or(Refusal::MissingSurface)?;
        let stencil_view = global(0x8d41f78);
        if resource(stencil_view) == 0 {
            return Err(Refusal::MissingSurface);
        }
        let albedo_srv = srv(global(0x9188b40)).unwrap_or(0);
        let parity = read::<u32>(base() + 0x876a128);
        if parity > 1 {
            return Err(Refusal::MissingSignedDepth);
        }
        let next = 8 * (1 - parity) as usize;
        let signature = |target, uav, expected| {
            resource(target) != 0
                && resource(target) == resource(uav)
                && target_extent(target) == Some(expected)
                && view_extent(uav) == Some(expected)
        };
        for (target, uav, refusal) in [
            (0x876a270, 0x876a280, Refusal::MissingSignedDepth),
            (0x876a1f0, 0x876a200, Refusal::MissingDiffuse),
            (0x876a240, 0x876a250, Refusal::MissingTranslucentGi),
            (0x876a2b0, 0x876a2c0, Refusal::MissingMetadata),
        ] {
            if !signature(global(target + next), global(uav + next), size) {
                return Err(refusal);
            }
        }
        let oct_normals_uav = if global(0x876a290 + 8 * parity as usize) != 0 {
            if !signature(global(0x876a290 + next), global(0x876a2a0 + next), size) {
                return Err(Refusal::MissingOctNormals);
            }
            global(0x876a2a0 + next)
        } else {
            0
        };
        let spec_parity = read::<u32>(base() + 0x876e190);
        if spec_parity > 1 {
            return Err(Refusal::MissingBit2Targets);
        }
        let spec_spatial_uav = global(0x876e330);
        let spec_hist_uav = global(0x876e8f0 + 8 * spec_parity as usize);
        if [spec_spatial_uav, spec_hist_uav]
            .into_iter()
            .any(|view| resource(view) == 0 || view_extent(view) != Some(size))
        {
            return Err(Refusal::MissingBit2Targets);
        }
        let (half_res_uav, half_size) = if global(0x876a300) != 0 {
            let current = 8 * parity as usize;
            let expected = size.map(|axis| axis.div_ceil(2));
            if !signature(global(0x876a310 + current), global(0x876a320 + current), expected) {
                return Err(Refusal::MissingHalfRes);
            }
            (global(0x876a320 + current), Some(expected))
        } else {
            (0, None)
        };
        let exposure = ExposureBuffer::current()
            .filter(|e| e.live.bytes >= 8)
            .ok_or(Refusal::MissingExposure)?;
        let scene = direct_scene().ok_or(Refusal::MissingScene)?;
        let hit_scene = super::super::pt_scene_hook::current_hit_scene();
        if !hit_scene.or_else(pt::pinned_hit_scene).is_some_and(|s| s.is_valid_for_probe()) {
            return Err(Refusal::MissingScene);
        }
        let viewport_at = base() + 0xa94bbb0 + 0x730 * viewport as usize;
        let [near, far, fov_degrees, aspect] = read::<[f32; 4]>(viewport_at + 0x6d0);
        let camera = larp_gpu::dlssfg::Camera {
            matrix: read(viewport_at + 0xc0),
            near,
            far,
            fov_degrees,
            aspect,
        };
        Ok(AdmittedTargets {
            ctx,
            viewport: viewport as usize,
            serial,
            jitter,
            size,
            half_size,
            parity: parity as usize,
            spec_parity: spec_parity as usize,
            depth_srv,
            normal_srv,
            stencil_view,
            albedo_srv,
            signed_depth_uav: global(0x876a280 + next),
            meta_uav: global(0x876a2c0 + next),
            oct_normals_uav,
            spec_hist_uav,
            spec_spatial_uav,
            translucent_uav: global(0x876a250 + next),
            diffuse_uav: global(0x876a200 + next),
            half_res_uav,
            exposure,
            scene,
            hit_scene,
            camera,
        })
    }
}

fn map_step1_error(err: pt::probe_step1::Step1Error) -> Refusal {
    use pt::probe_step1::Step1Error;
    match err {
        Step1Error::IrradianceCache => Refusal::MissingIrradianceCache,
        Step1Error::Exposure => Refusal::MissingExposure,
        Step1Error::Scene => Refusal::MissingScene,
        Step1Error::NoReservoirs => Refusal::NoReservoirs,
        Step1Error::Surface | Step1Error::Format | Step1Error::Layout => Refusal::MissingSurface,
        Step1Error::NoContext | Step1Error::Pipeline | Step1Error::Dispatch => {
            Refusal::DispatchFailed
        }
    }
}

pub(super) fn try_admit_first_gather() -> bool {
    ADMITTED.set(None);
    if !pt::retire_probe_resolve_requested() {
        if WAS_ADMITTED.swap(false, AcqRel) {
            unsafe { clear_stock_edge() };
        }
        return false;
    }
    if is_layer_zero() {
        pt::probe_step1::cancel_reuse(render_key().map(|(v, _)| v));
    }
    let targets = match unsafe { gather_targets() } {
        Ok(t) => t,
        Err(why) => {
            REFUSED[why as usize].fetch_add(1, Relaxed);
            if WAS_ADMITTED.swap(false, AcqRel) {
                unsafe { clear_stock_edge() };
            }
            return false;
        }
    };
    unsafe {
        preserve_retained_transitions(targets.ctx, targets.parity, targets.spec_parity);
        for view in [
            targets.depth_srv,
            targets.normal_srv,
            targets.stencil_view,
            targets.albedo_srv,
        ] {
            if view != 0 {
                super::super::reflection_cut::transition(targets.ctx, view, 0x103);
            }
        }
        let live_exposure = targets.exposure.read_by_shaders(targets.ctx);
        for uav in [
            targets.signed_depth_uav,
            targets.meta_uav,
            targets.oct_normals_uav,
            targets.spec_hist_uav,
            targets.spec_spatial_uav,
            targets.translucent_uav,
            targets.diffuse_uav,
            targets.half_res_uav,
        ] {
            if uav != 0 {
                super::super::reflection_cut::transition(targets.ctx, uav, 0x105);
            }
        }
        let sun_light = key_light();
        let input = pt::probe_step1::ProbeStep1Input {
            viewport: targets.viewport as u32,
            render_id: targets.serial,
            size: targets.size,
            half_size: targets.half_size,
            read_ids: [
                resource(targets.depth_srv),
                resource(targets.normal_srv),
                resource(targets.stencil_view),
                0,
                if targets.albedo_srv != 0 {
                    resource(targets.albedo_srv)
                } else {
                    0
                },
            ],
            write_ids: [
                resource(targets.signed_depth_uav),
                resource(targets.meta_uav),
                if targets.oct_normals_uav != 0 {
                    resource(targets.oct_normals_uav)
                } else {
                    0
                },
                resource(targets.spec_hist_uav),
                resource(targets.spec_spatial_uav),
                resource(targets.translucent_uav),
                resource(targets.diffuse_uav),
                if targets.half_res_uav != 0 {
                    resource(targets.half_res_uav)
                } else {
                    0
                },
            ],
            history_parities: [targets.parity, targets.spec_parity],
            scene: targets.scene,
            hit_scene: targets.hit_scene,
            camera: targets.camera,
            jitter: targets.jitter,
            sun: sun_light.map(|l| l.direction),
            sun_radiance: sun_light.filter(|l| l.is_sun).map(|l| l.radiance),
            exposure: live_exposure,
            cam_linear: None,
            tile_reject_enable: false,
        };
        match pt::probe_step1::dispatch_title(open(targets.ctx), input) {
            Ok(()) => {
                ADMITTED.set(Some((targets.ctx, targets.serial)));
                WAS_ADMITTED.store(true, Release);
                ADMITTED_COUNT.fetch_add(1, Relaxed);
                SKIPPED_SITES[0].fetch_add(1, Relaxed);
                true
            }
            Err(why) => {
                REFUSED[map_step1_error(why) as usize].fetch_add(1, Relaxed);
                if WAS_ADMITTED.swap(false, AcqRel) {
                    clear_stock_edge();
                }
                false
            }
        }
    }
}

pub(super) fn should_skip_second_gather() -> bool {
    let Some((ctx, serial)) = ADMITTED.get() else {
        return false;
    };
    if context() == Some(ctx) && render_key().is_some_and(|(_, s)| s == serial) {
        SKIPPED_SITES[1].fetch_add(1, Relaxed);
        true
    } else {
        ADMITTED.set(None);
        false
    }
}

pub(super) fn take_skip_temporal_resolve() -> bool {
    let Some((ctx, serial)) = ADMITTED.take() else {
        return false;
    };
    if context() == Some(ctx) && render_key().is_some_and(|(_, s)| s == serial) {
        SKIPPED_SITES[2].fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

pub(super) fn on_reset() {
    ADMITTED.set(None);
    WAS_ADMITTED.store(false, Release);
}

pub(super) fn report_exit() {
    let admitted = ADMITTED_COUNT.load(Relaxed);
    let edge_clears = STOCK_EDGE_CLEARS.load(Relaxed);
    if admitted != 0 || edge_clears != 0 {
        tracing::info!(
            admitted,
            skipped_gather_1 = SKIPPED_SITES[0].load(Relaxed),
            skipped_gather_2 = SKIPPED_SITES[1].load(Relaxed),
            skipped_temporal = SKIPPED_SITES[2].load(Relaxed),
            row7_srv_transitions = ROW7_TRANSITIONS.load(Relaxed),
            stock_edge_clears = edge_clears,
            "screen probe retirement summary"
        );
    }
    for (reason, counter) in REASONS.into_iter().zip(&REFUSED) {
        let count = counter.load(Relaxed);
        if count != 0 {
            tracing::info!(reason, count, "screen probe retirement refused");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_current_reservoirs_refuses_retirement() {
        for modes in [(false, false), (true, false), (false, true)] {
            assert_eq!(require_reservoirs(modes.0, modes.1), Err(Refusal::NoReservoirs));
        }
        assert_eq!(require_reservoirs(true, true), Ok(()));
        assert_eq!(map_step1_error(pt::probe_step1::Step1Error::NoReservoirs), Refusal::NoReservoirs);
    }
}
