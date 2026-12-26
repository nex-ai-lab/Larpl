//! What the PC shader path takes from the title's binds: the material each is for, the end of a material, and tables
//! that name their views by index instead of copying them.

use std::sync::atomic::{AtomicUsize, Ordering};

use larp_gpu::pc_bindless::{self as pc, TABLE_REFERENCE_TAG};
use larp_recomp::dynslots;
use larp_recomp::tables::{self, References};

const _: () = assert!(TABLE_REFERENCE_TAG == tables::REFERENCE_TAG);
const _: () = assert!(pc::SLOT_TAG == dynslots::DYN_SLOT_TAG && pc::SLOT_NO_WINDOW == dynslots::NO_WINDOW);
const _: () = assert!(pc::SLOT_WINDOWS[0] == dynslots::WINDOW_STEP && pc::SLOT_WINDOWS[1] == dynslots::WINDOW_BYTES);
const _: () = assert!(pc::SLOT_CONSTANT == dynslots::KIND_CONSTANT && pc::SLOT_RAW == dynslots::KIND_RAW);
const _: () = assert!(pc::SLOT_TEXEL_SHIFT == dynslots::KIND_TEXEL_SHIFT);

const TITLE_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const BIND: (usize, &[u8]) = (0x4da_8bc0, &[0x48, 0x83, 0x79, 0x30, 0x00]);
const DESTROY: (usize, &[u8]) = (0x4fb_0030, &[0x41, 0x57, 0x41, 0x56, 0x56]);
const INSTANCES: usize = 0x30;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
static BIND_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static DESTROY_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

fn record_owner(material: u64, instances: u64) -> u64 {
    if instances == 0 { 0 } else { material }
}

extern "system" fn material_bound(material: usize, context: usize, descriptor: usize) -> u64 {
    let instances = unsafe { ((material + INSTANCES) as *const u64).read() };
    pc::material_bound(record_owner(material as u64, instances));
    let original: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(BIND_ORIGINAL.load(Ordering::Acquire)) };
    original(material, context, descriptor)
}

extern "system" fn material_destroyed(material: usize) -> u64 {
    pc::material_destroyed(material as u64);
    let original: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(DESTROY_ORIGINAL.load(Ordering::Acquire)) };
    original(material)
}

/// Fills a transient table with references for the PC path, in place of the title's fill; `false` when the title's
/// own fill has to run.
#[inline]
pub(crate) fn filled(compute: bool, context: u64, layout: u64, table: u64) -> bool {
    let image = IMAGE.load(Ordering::Relaxed);
    image != 0 && fill_references(image, compute, context, layout, table)
}

fn fill_references(image: usize, compute: bool, context: u64, layout: u64, table: u64) -> bool {
    let Some((census, records)) = pc::title_census() else { return false };
    let material = pc::bound_material()
        .map_or([0; 3], |key| [key.allocation as u32, (key.allocation >> 32) as u32, key.generation]);
    let to = References { image, heap: census.heap_base, records, material, signed: pc::signs_tables() };
    unsafe { tables::fill_references(context as *mut u8, layout as *const u8, table as *mut u8, compute, &to) };
    true
}

/// Places the material hooks and turns reference fills on, when this process draws through the title-index heap. Call
/// before the title runs.
pub(crate) fn install(blake3_hex: &str, base: usize) {
    if !pc::identity_mode() {
        return;
    }
    if blake3_hex != TITLE_BLAKE3 {
        tracing::warn!("pc binds: none for this build: materials get records for each list, tables copy their views");
        return;
    }
    let hooks = [
        ("material bind", BIND, material_bound as *const () as usize, &BIND_ORIGINAL),
        ("material destroy", DESTROY, material_destroyed as *const () as usize, &DESTROY_ORIGINAL),
    ];
    for (name, (rva, entry), hook, original) in hooks.into_iter().rev() {
        if let Err(error) = unsafe { larp_loader::detour(base + rva, entry, &[], hook, original) } {
            tracing::warn!(%error, "pc binds: {name} at title+{rva:#x} not placed: materials get records for each list");
            break;
        }
        tracing::info!("pc binds: {name} at title+{rva:#x}");
    }
    IMAGE.store(base, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_material_with_instances_owns_its_records() {
        assert_eq!(record_owner(0x7000, 0), 0);
        assert_eq!(record_owner(0x7000, 0x9000), 0x7000);
    }

    #[test]
    fn tables_are_left_to_the_title_until_the_hooks_are_placed() {
        assert!(!filled(false, 0, 0, 0));
        install("another build", 0);
        assert!(!filled(true, 0, 0, 0));
    }
}
