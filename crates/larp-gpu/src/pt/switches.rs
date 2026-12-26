use super::{config, frontdoor, lights, reservoir, reuse, scene};
use std::sync::{
    OnceLock,
    atomic::{
        AtomicBool, AtomicU64,
        Ordering::{AcqRel, Acquire, Release},
    },
};

struct Switch {
    var: &'static str,
    on: OnceLock<AtomicBool>,
}

impl Switch {
    const fn new(var: &'static str) -> Self {
        Self { var, on: OnceLock::new() }
    }

    fn cell(&self) -> &AtomicBool {
        self.on
            .get_or_init(|| AtomicBool::new(config::opted_in(std::env::var_os(self.var).as_deref())))
    }

    fn is_on(&self) -> bool {
        self.cell().load(Acquire)
    }
}

static GI_ONLY: Switch = Switch::new("LARP_PT_GI_ONLY");
static REAL_BOUNCE: Switch = Switch::new("LARP_PT_REAL_BOUNCE");
static UNCAPPED_LIGHTS: Switch = Switch::new("LARP_PT_UNCAPPED_LIGHTS");
static RTAO_HALF_RES: Switch = Switch::new("LARP_RTAO_HALF_RES");
static RTAO_HALF_EPOCH: AtomicU64 = AtomicU64::new(1);
static BOUNCE_FULL_ESTIMATOR: Switch = Switch::new("LARP_PT_BOUNCE_FULL_ESTIMATOR");
static RETIRE_PROBE_RESOLVE: Switch = Switch::new("LARP_PT_RETIRE_PROBE_RESOLVE");
static RETIRE_PROBE_RESOLVE_EPOCH: AtomicU64 = AtomicU64::new(1);
static SUN_STATS: Switch = Switch::new("LARP_PT_SUN_STATS");
static HIT_SCENE_HOOKED: AtomicBool = AtomicBool::new(false);
static LIGHTS_HOOKED: AtomicBool = AtomicBool::new(false);

const NO_HIT_SCENE: &str = "the ray hit records of this game build cannot be read";
const NO_LIGHTS: &str = "the light list of this game build cannot be read";

/// Reports that the title's hit records reach [`super::publish_hit_scene`] while they are needed.
pub fn hit_scene_hooked() {
    HIT_SCENE_HOOKED.store(true, Release);
}

/// Reports that the title's lights reach [`lights::publish_pc_lights_swap`] while they are needed.
pub fn lights_hooked() {
    LIGHTS_HOOKED.store(true, Release);
}

pub fn gi_only_asked() -> bool {
    GI_ONLY.is_on()
}

/// Whether standalone path traced GI is asked for or still tracing.
pub fn gi_only_enabled() -> bool {
    GI_ONLY.is_on() || frontdoor::gi_only_runs()
}

pub fn real_bounce_asked() -> bool {
    REAL_BOUNCE.is_on()
}

/// Whether a pass needs the hit scene to trace a real diffuse bounce.
pub fn real_bounce_enabled() -> bool {
    REAL_BOUNCE.is_on() || gi_only_enabled()
}

pub fn uncapped_lights_asked() -> bool {
    UNCAPPED_LIGHTS.is_on()
}

/// Whether the frame's lights are collected without the title's caps.
pub fn uncapped_lights_enabled() -> bool {
    UNCAPPED_LIGHTS.is_on() || gi_only_enabled() || (REAL_BOUNCE.is_on() && reservoir::pt_reservoirs_enabled())
}

pub(super) fn pt_sun_enabled() -> bool {
    let mode = frontdoor::runtime_mode();
    mode != 0 && config::current(0, config::Owner::PathTracing(mode)).enable_sun
}

pub(crate) fn bindless_hit_scene_needed() -> bool {
    scene::hit_probe_enabled() || real_bounce_enabled()
}

/// Whether the title's hit records are pinned each frame.
pub fn hit_scene_needed() -> bool {
    bindless_hit_scene_needed() || pt_sun_enabled()
}

pub(super) fn changing<R>(change: impl FnOnce() -> R) -> R {
    let needed = || (bindless_hit_scene_needed(), uncapped_lights_enabled());
    let before = needed();
    let result = change();
    let after = needed();
    if before.0 != after.0 {
        scene::forget_hit_scene();
    }
    if before.1 != after.1 {
        lights::forget_lights();
    }
    result
}

fn hooked(hook: &AtomicBool, why: &'static str) -> Result<(), &'static str> {
    if hook.load(Acquire) { Ok(()) } else { Err(why) }
}

/// Whether standalone path traced GI can run on this build and GPU at all.
pub fn gi_only_available() -> Result<(), &'static str> {
    frontdoor::available()?;
    hooked(&HIT_SCENE_HOOKED, NO_HIT_SCENE)
}

pub(super) fn swap_gi_only(on: bool) -> bool {
    changing(|| GI_ONLY.cell().swap(on, AcqRel))
}

/// Traces a real diffuse bounce in the Full path tracing profile from the next frame on.
pub fn set_real_bounce(on: bool) -> Result<(), &'static str> {
    if on {
        hooked(&HIT_SCENE_HOOKED, NO_HIT_SCENE)?;
    }
    changing(|| REAL_BOUNCE.cell().store(on, Release));
    reuse::release_unasked();
    Ok(())
}

/// Lights the real diffuse bounce with every light of the frame from the next frame on.
pub fn set_uncapped_lights(on: bool) -> Result<(), &'static str> {
    if on {
        hooked(&LIGHTS_HOOKED, NO_LIGHTS)?;
    }
    changing(|| UNCAPPED_LIGHTS.cell().store(on, Release));
    Ok(())
}

pub fn rtao_half_res_enabled() -> bool {
    RTAO_HALF_RES.is_on()
}

pub fn set_rtao_half_res_enabled(on: bool) {
    if RTAO_HALF_RES.cell().swap(on, AcqRel) != on {
        RTAO_HALF_EPOCH.fetch_add(1, AcqRel);
        super::owner_changed();
    }
}

pub(super) fn rtao_half_epoch() -> u64 {
    RTAO_HALF_EPOCH.load(Acquire)
}

pub fn pt_bounce_full_estimator_enabled() -> bool {
    BOUNCE_FULL_ESTIMATOR.is_on()
}

pub fn set_pt_bounce_full_estimator(on: bool) {
    BOUNCE_FULL_ESTIMATOR.cell().store(on, Release);
}

pub fn sun_stats_enabled() -> bool {
    SUN_STATS.is_on()
}

pub fn set_sun_stats_enabled(on: bool) {
    SUN_STATS.cell().store(on, Release);
}

pub(super) fn gi_spp_env_override() -> Option<u32> {
    static SPP: OnceLock<Option<u32>> = OnceLock::new();
    *SPP.get_or_init(|| {
        std::env::var("LARP_PT_GI_SPP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|v| v.clamp(1, 8))
    })
}

pub fn retire_probe_resolve_requested() -> bool {
    RETIRE_PROBE_RESOLVE.is_on()
}

pub fn request_retire_probe_resolve(on: bool) {
    if RETIRE_PROBE_RESOLVE.cell().swap(on, AcqRel) != on {
        RETIRE_PROBE_RESOLVE_EPOCH.fetch_add(1, AcqRel);
    }
}

pub fn retire_probe_resolve_epoch() -> u64 {
    RETIRE_PROBE_RESOLVE_EPOCH.load(Acquire)
}
