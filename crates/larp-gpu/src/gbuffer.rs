//! The title's G-buffer, watched while DLSS Ray Reconstruction is the
//! upscaler (`crate::dlss`): its guides (diffuse and specular albedo,
//! normals, roughness) come from the targets of the title's opaque deferred
//! pass. Ray reconstruction guide extraction.
//!
//! The set (`known-pipelines.bin`: 5,427 opaque deferred pipelines declare
//! it) is `[29, 28, 28, 28, 34, 28]` with depth: RGBA8 sRGB, RGBA8 x3,
//! RG16F, RGBA8. Read from its pixel shaders' translations:
//!
//! - 0 (sRGB): `base * (1 - metalness)`, the diffuse albedo.
//! - 1: red smoothness (`1 - roughness`); green, blue, alpha a 24-bit
//!   octahedral world normal, 12 bits a side, low byte in green.
//! - 2: `sqrt(1 - sqrt(1 - F0))` per channel: the specular albedo, encoded.
//! - 4 (RG16F): motion vectors; 3 and 5: no guide.
//!
//! Slots 0 to 2 go through [`crate::rrdecode`] before they are handed to
//! ray reconstruction.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Binds are watched (ray reconstruction was asked for and can run).
static WATCHING: AtomicBool = AtomicBool::new(false);

pub(crate) fn watch(on: bool) {
    WATCHING.store(on, Relaxed);
}

pub(crate) fn watching() -> bool {
    WATCHING.load(Relaxed)
}

#[cfg(test)]
pub(crate) static WATCH_TEST_LOCK: Mutex<()> = Mutex::new(());

// The title publishes all three targets together. Only create, evaluate and
// teardown take this lock. Barrier/heap queries remain three atomic reads.
struct FrontDoor {
    slots: [AtomicUsize; 3],
    kept: [AtomicU32; 3],
    current: Mutex<Option<[usize; 3]>>,
}

impl FrontDoor {
    const fn new() -> Self {
        FrontDoor {
            slots: [const { AtomicUsize::new(0) }; 3],
            kept: [const { AtomicU32::new(UNDEFINED) }; 3],
            current: Mutex::new(None),
        }
    }

    fn set(&self, ids: [usize; 3]) -> bool {
        let [a, n, s] = ids;
        let next = (!ids.contains(&0) && a != n && a != s && n != s).then_some(ids);
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        if *current != next {
            for kept in &self.kept {
                kept.store(UNDEFINED, Relaxed);
            }
            for (slot, id) in self.slots.iter().zip(next.unwrap_or_default()) {
                slot.store(id, std::sync::atomic::Ordering::Release);
            }
            *current = next;
        }
        next.is_some()
    }

    fn slot(&self, id: usize) -> Option<usize> {
        if id == 0 { return None; }
        self.slots.iter().position(|s| s.load(std::sync::atomic::Ordering::Acquire) == id)
    }
}

static FRONT: FrontDoor = FrontDoor::new();

const UNDEFINED: u32 = crate::barriers::LAYOUT_UNDEFINED;
const DISCARD: u32 = 1;

/// Native resource identities, already unwrapped from SGA views.
pub fn register_front_door_guides(albedo_res: usize, normal_res: usize, spec_res: usize) -> bool {
    FRONT.set([albedo_res, normal_res, spec_res])
}

pub fn clear_front_door_guides() {
    FRONT.set([0; 3]);
}

pub(crate) fn front_door_guides() -> Option<[usize; 3]> {
    *FRONT.current.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn guide_slot(resource: usize) -> Option<usize> {
    FRONT.slot(resource)
}

/// Whether a title entry taking a guide target to the undefined layout keeps the host layout: no discard flag
/// and host memory of its own, so ray reconstruction still samples the guide written this frame.
pub(crate) fn keeps_guide_layout(layout: [u32; 2], flags: u32, guide: bool, pooled: bool, aliased: bool) -> bool {
    guide && !pooled && !aliased && flags & DISCARD == 0 && layout[0] != UNDEFINED && layout[1] == UNDEFINED
}

pub(crate) fn guide_retired(slot: usize, kept: Option<u32>) {
    FRONT.kept[slot].store(kept.unwrap_or(UNDEFINED), Relaxed);
}

pub(crate) fn kept_guide_layout(slot: usize, layout: [u32; 2], flags: u32) -> Option<u32> {
    let reads = layout[0] == UNDEFINED
        && layout[1] != UNDEFINED
        && flags & DISCARD == 0
        && crate::barriers::holds(layout[1], crate::barriers::ACCESS_SHADER_RESOURCE);
    reads.then(|| FRONT.kept[slot].load(Relaxed)).filter(|&kept| kept != UNDEFINED)
}

static GUIDES_PLANNED: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn guides_planned() {
    GUIDES_PLANNED.store(crate::frame::current(), Relaxed);
}

static GUIDE_DISCARDS: AtomicU64 = AtomicU64::new(0);

/// Logs, rate limited, a title entry taking the target of guide `slot` to the undefined layout.
pub(crate) fn guide_discarded(slot: usize, layout: [u32; 2], kept: bool, list: u64) {
    let seen = GUIDE_DISCARDS.fetch_add(1, Relaxed);
    if seen < 8 || seen % 4096 == 0 {
        let frame = crate::frame::current();
        tracing::info!(
            slot,
            ?layout,
            kept,
            list,
            frame,
            planned_this_frame = GUIDES_PLANNED.load(Relaxed) == frame,
            seen = seen + 1,
            "DLSS Ray Reconstruction: the title took a guide target to the undefined layout"
        );
    }
}

static GUIDE_DISCARD_FLAGS: AtomicU64 = AtomicU64::new(0);

/// Logs, rate limited, if the title ever sets `DISCARD` (`flags & 1 != 0`) on a guide slot (`0..=2`).
pub(crate) fn guide_discard_flagged(slot: usize, layout: [u32; 2], flags: u32, list: u64) {
    let seen = GUIDE_DISCARD_FLAGS.fetch_add(1, Relaxed) + 1;
    if seen <= 8 || seen.is_power_of_two() {
        let frame = crate::frame::current();
        tracing::info!(
            slot,
            ?layout,
            flags = format_args!("{flags:#x}"),
            list,
            frame,
            seen,
            "DLSS Ray Reconstruction: title barrier carried DISCARD flag on guide slot"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_guides_protect_only_a_complete_current_set() {
        let table = FrontDoor::new();
        assert!(table.set([7, 8, 9]));
        assert_eq!([7, 8, 9].map(|r| table.slot(r)), [Some(0), Some(1), Some(2)]);
        assert!(table.set([10, 11, 12]));
        assert_eq!(table.slot(7), None);
        for bad in [[1, 0, 3], [3, 3, 1], [0; 3]] {
            assert!(!table.set(bad));
            assert_eq!(table.slot(10), None);
            assert_eq!(table.slot(0), None);
        }
    }

    #[test]
    fn only_a_guide_with_memory_of_its_own_keeps_its_layout_over_a_title_undefined_entry() {
        let undefined = u32::MAX;
        assert!(keeps_guide_layout([1, undefined], 0, true, false, false));
        assert!(keeps_guide_layout([2, undefined], 0, true, false, false));
        assert!(!keeps_guide_layout([1, undefined], 1, true, false, false));
        assert!(!keeps_guide_layout([1, undefined], 0, false, false, false));
        assert!(!keeps_guide_layout([1, undefined], 0, true, true, false));
        assert!(!keeps_guide_layout([1, undefined], 0, true, false, true));
        assert!(!keeps_guide_layout([undefined, undefined], 0, true, false, false));
        assert!(!keeps_guide_layout([undefined, 2], 0, true, false, false));
        assert!(!keeps_guide_layout([1, 2], 0, true, false, false));
    }

    #[test]
    fn a_kept_guide_is_read_from_its_kept_layout_until_the_guides_change() {
        let _watch = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const SAMPLED: u32 = 6;
        assert!(register_front_door_guides(71, 72, 73));
        assert_eq!(kept_guide_layout(2, [UNDEFINED, SAMPLED], 0), None);
        guide_retired(2, Some(SAMPLED));
        assert_eq!(kept_guide_layout(2, [UNDEFINED, SAMPLED], 0), Some(SAMPLED));
        assert_eq!(kept_guide_layout(1, [UNDEFINED, SAMPLED], 0), None);
        for (layout, flags) in [([UNDEFINED, SAMPLED], DISCARD), ([UNDEFINED, 2], 0), ([SAMPLED, UNDEFINED], 0), ([2, SAMPLED], 0)] {
            assert_eq!(kept_guide_layout(2, layout, flags), None, "{layout:?} flags={flags}");
        }
        assert!(register_front_door_guides(71, 72, 73));
        assert_eq!(kept_guide_layout(2, [UNDEFINED, SAMPLED], 0), Some(SAMPLED));
        assert!(register_front_door_guides(71, 72, 74));
        assert_eq!(kept_guide_layout(2, [UNDEFINED, SAMPLED], 0), None);
        guide_retired(2, Some(SAMPLED));
        guide_retired(2, None);
        assert_eq!(kept_guide_layout(2, [UNDEFINED, SAMPLED], 0), None);
        clear_front_door_guides();
    }
}
