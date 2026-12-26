use super::switches;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

static SHADOWS: AtomicBool = AtomicBool::new(true);
static WIND_ACTIVE: AtomicBool = AtomicBool::new(false);
static SCENES: AtomicU64 = AtomicU64::new(0);
static WIND_SCENES: AtomicU64 = AtomicU64::new(0);
static DYNAMIC: Usage = Usage::new();
static INSTANCES: Usage = Usage::new();

struct Usage {
    last: AtomicU64,
    peak: AtomicU64,
    limit: AtomicU64,
    scenes_at_limit: AtomicU64,
}

impl Usage {
    const fn new() -> Self {
        Self {
            last: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            limit: AtomicU64::new(0),
            scenes_at_limit: AtomicU64::new(0),
        }
    }

    fn note(&self, [used, limit]: [u32; 2]) {
        self.last.store(used.into(), Relaxed);
        self.peak.fetch_max(used.into(), Relaxed);
        self.limit.store(limit.into(), Relaxed);
        self.scenes_at_limit.fetch_add(u64::from(limit != 0 && used >= limit), Relaxed);
    }

    fn snapshot(&self, reset: bool) -> serde_json::Value {
        let count = |value| crate::diag_counters::count(value, reset);
        serde_json::json!({
            "last": self.last.load(Relaxed),
            "peak": count(&self.peak),
            "limit": self.limit.load(Relaxed),
            "scenes_at_limit": count(&self.scenes_at_limit),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilledScene {
    pub wind: bool,
    pub dynamic_structures: [u32; 2],
    pub instances: [u32; 2],
}

pub fn plant_shadows_enabled() -> bool {
    SHADOWS.load(Acquire)
}

pub fn set_plant_shadows_enabled(on: bool) {
    SHADOWS.store(on, Release);
}

pub fn sun_needs_every_plant() -> bool {
    plant_shadows_enabled() && switches::pt_sun_enabled()
}

pub fn note_filled_scene(scene: FilledScene) {
    WIND_ACTIVE.store(scene.wind, Relaxed);
    SCENES.fetch_add(1, Relaxed);
    WIND_SCENES.fetch_add(u64::from(scene.wind), Relaxed);
    DYNAMIC.note(scene.dynamic_structures);
    INSTANCES.note(scene.instances);
}

pub fn clear_wind_override() {
    WIND_ACTIVE.store(false, Relaxed);
}

pub(crate) fn counter_snapshot(reset: bool) -> serde_json::Value {
    let count = |value| crate::diag_counters::count(value, reset);
    serde_json::json!({
        "pt_plant_shadows": plant_shadows_enabled(),
        "rt_plant_wind_active": WIND_ACTIVE.load(Relaxed),
        "scenes": count(&SCENES),
        "wind_scenes": count(&WIND_SCENES),
        "dynamic_structures": DYNAMIC.snapshot(reset),
        "instances": INSTANCES.snapshot(reset),
    })
}

pub(super) fn report() {
    let [dynamic, instances] = [&DYNAMIC, &INSTANCES].map(|usage| {
        [&usage.peak, &usage.limit, &usage.scenes_at_limit].map(|value| value.load(Relaxed))
    });
    tracing::info!(
        pt_plant_shadows = plant_shadows_enabled(),
        rt_plant_wind_active = WIND_ACTIVE.load(Relaxed),
        scenes = SCENES.load(Relaxed),
        wind_scenes = WIND_SCENES.load(Relaxed),
        dynamic_structures_peak = dynamic[0],
        dynamic_structures_limit = dynamic[1],
        scenes_at_dynamic_limit = dynamic[2],
        instances_peak = instances[0],
        instance_cap = instances[1],
        scenes_at_instance_cap = instances[2],
        "RT plants for path traced sun shadows"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_keeps_the_peak_and_counts_only_the_scenes_that_reached_the_limit() {
        let usage = Usage::new();
        for used in [[10, 1024], [1024, 1024], [30, 1024], [5, 0]] {
            usage.note(used);
        }
        let expected = serde_json::json!({"last": 5, "peak": 1024, "limit": 0, "scenes_at_limit": 1});
        assert_eq!(usage.snapshot(true), expected);
        let cleared = serde_json::json!({"last": 5, "peak": 0, "limit": 0, "scenes_at_limit": 0});
        assert_eq!(usage.snapshot(false), cleared);
    }
}
