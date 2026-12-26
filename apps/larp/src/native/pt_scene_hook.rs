//! Hooks the exact `call 0x4e6cf90` at RVA `0x16f0430` (verified bytes `e8 5b cb 77 03`),
//! indexes the hit-record buffer ring (`[ring + 8*idx]`), captures the exact active TLAS root
//! pair and the material table base (`u64[0x75df140]`). Never passes raw title VAs to GPU root
//! SRVs — all translation to host `Shadow::gpu`, refresh, and `list.keep` happens in
//! `larp-gpu::pt::scene`.

use super::pt_frontdoor::{MAIN_RT_SELECTOR_GETTER_RVA, MAIN_RT_SELECTOR_RVA, partition_pair};
use super::reflection_cut::{global, read};
use anyhow::Result;
use larp_gpu::pt::PinnedHitScene;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// Verified RVAs (image base `0x140000000`) from static binary disassembly.
const HIT_RING_PREFIX_RVA: usize = 0x16f0426;
const HIT_RING_PUBLISH_CALL_RVA: usize = 0x16f0430;
const RING_INDEX_HELPER_RVA: usize = 0x4e6cf90;
const HIT_RECORD_RING_GLOBAL_RVA: usize = 0x8406368;
const MATERIAL_TABLE_BASE_RVA: usize = 0x75df140;
const MAIN_RT_SCENE_GLOBAL_RVA: usize = 0x8527dc8;

/// Captured bytes from the target image at `0x16f0426` (`mov rdi, [0x8406368]; mov rcx, rdi`).
const HIT_RING_PREFIX_BYTES: [u8; 10] = [0x48, 0x8b, 0x3d, 0x3b, 0x5f, 0xd1, 0x06, 0x48, 0x89, 0xf9];
/// Captured bytes from the target image at `0x16f0430` (`call 0x4e6cf90`).
const HIT_RING_CALL_BYTES: [u8; 5] = [0xe8, 0x5b, 0xcb, 0x77, 0x03];

static BASE: AtomicUsize = AtomicUsize::new(0);
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn base() -> usize {
    BASE.load(Acquire)
}

/// Extracts `(title_va, byte_len)` from a title `sga::Buffer` object (`+0x38` title VA,
/// `+0x08` element count, `+0x0c & 0xfff` element stride).
unsafe fn read_title_buffer_span(buf_obj: usize) -> Option<(u64, u64, u16)> {
    if buf_obj == 0 {
        return None;
    }
    unsafe {
        let title_va = read::<u64>(buf_obj + 0x38);
        if title_va == 0 {
            return None;
        }
        let elem_count = u64::from(read::<u32>(buf_obj + 0x08));
        let elem_stride = u64::from(read::<u16>(buf_obj + 0x0c) & 0x0fff);
        if elem_count == 0 || elem_stride != larp_gpu::pt::scene::PT_HIT_RECORD_BYTES as u64 {
            return None;
        }
        let count = u16::try_from(elem_count.min(u64::from(u16::MAX))).ok()?;
        let bytes = elem_count.checked_mul(elem_stride)?;
        (bytes >= u64::from(count) * elem_stride).then_some((title_va, bytes, count))
    }
}

unsafe fn read_ring_entry(ring: usize, idx: u32) -> Option<(u64, u64, u16)> {
    if ring == 0 || idx >= 16 {
        return None;
    }
    let buf_obj = unsafe { read::<usize>(ring + 8 * (idx as usize)) };
    unsafe { read_title_buffer_span(buf_obj) }
}

unsafe fn capture_hit_scene(ring: usize, ring_index: u32) -> Option<PinnedHitScene> {
    let b = base();
    if b == 0 || ring == 0 {
        return None;
    }
    let reset_epoch = larp_gpu::pt::current_epoch();
    unsafe {
        let (hit_records_title_va, hit_records_bytes, hit_record_count) =
            read_ring_entry(ring, ring_index)?;
        let material_table_title_va = read::<u64>(b + MATERIAL_TABLE_BASE_RVA);
        if material_table_title_va == 0 {
            return None;
        }

        let scene_ptr = global(MAIN_RT_SCENE_GLOBAL_RVA);
        if scene_ptr == 0 {
            return None;
        }
        let get_selector: unsafe extern "system" fn() -> u8 =
            std::mem::transmute(b + MAIN_RT_SELECTOR_GETTER_RVA);
        let sel = get_selector();
        let expected = read::<u8>(b + MAIN_RT_SELECTOR_RVA);
        let part_count = read::<u32>(scene_ptr + 0x10c);
        let pair = partition_pair(part_count, 0, u32::from(sel), expected)?;
        let builds = read::<usize>(scene_ptr + 0x18);
        if builds == 0 || read::<u32>(scene_ptr + 0x14) < part_count {
            return None;
        }
        let tlas_roots = pair.map(|i| read::<u64>(builds + 0x70 * i + 0x18));
        if tlas_roots.contains(&0) {
            return None;
        }

        let generation = GENERATION.fetch_add(1, Relaxed);
        Some(PinnedHitScene {
            generation,
            reset_epoch,
            tlas_roots,
            hit_records_title_va,
            hit_records_bytes,
            hit_record_count,
            ring_index,
            material_table_title_va,
        })
    }
}

pub(super) unsafe fn current_hit_scene() -> Option<PinnedHitScene> {
    let b = base();
    if b == 0 {
        return None;
    }
    let ring = unsafe { global(HIT_RECORD_RING_GLOBAL_RVA) };
    if ring == 0 {
        return None;
    }
    let get_ring_index: unsafe extern "system" fn(usize) -> u32 =
        unsafe { std::mem::transmute(b + RING_INDEX_HELPER_RVA) };
    let ring_index = unsafe { get_ring_index(ring) };
    unsafe { capture_hit_scene(ring, ring_index) }
}

pub(super) unsafe fn install(image: usize) -> Result<()> {
    let prefix_actual = unsafe { read::<[u8; 10]>(image + HIT_RING_PREFIX_RVA) };
    let call_at = image + HIT_RING_PUBLISH_CALL_RVA;
    let call_actual = unsafe { read::<[u8; 5]>(call_at) };
    if prefix_actual != HIT_RING_PREFIX_BYTES || call_actual != HIT_RING_CALL_BYTES {
        tracing::warn!(
            rva = format_args!("{:#x}", HIT_RING_PUBLISH_CALL_RVA),
            ?prefix_actual,
            ?call_actual,
            "PT hit-scene hook refused due to unexpected image bytes; experimental hit core disabled"
        );
        return Ok(());
    }
    BASE.store(image, Release);
    larp_gpu::pt::hit_scene_hooked();
    larp_hle::modules::lifecycle::log_at_exit(larp_gpu::pt::report_hit_probe_exit);
    tracing::info!("PT hit-scene consumer ring resolver verified at 0x16f0430");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_ring_call_matches_captured_image_bytes_at_0x16f0430() {
        let mut encoded = [0xe8u8; 5];
        let rel = (RING_INDEX_HELPER_RVA as i32) - (HIT_RING_PUBLISH_CALL_RVA as i32) - 5;
        encoded[1..].copy_from_slice(&rel.to_le_bytes());
        assert_eq!(encoded, HIT_RING_CALL_BYTES);
        assert_eq!(HIT_RING_CALL_BYTES, [0xe8, 0x5b, 0xcb, 0x77, 0x03]);
        // Verify prefix loads global 0x8406368 via RIP-relative displacement from 0x16f042d.
        let disp = i32::from_le_bytes(HIT_RING_PREFIX_BYTES[3..7].try_into().unwrap());
        assert_eq!((HIT_RING_PREFIX_RVA as i64 + 7 + i64::from(disp)) as usize, HIT_RECORD_RING_GLOBAL_RVA);
    }

    #[test]
    fn hit_ring_entry_indexes_by_ring_slot_and_reads_buffer_span() {
        // Synthetic sga::Buffer object at slot 2 of a 4-slot ring.
        let mut buf = [0u8; 0x48];
        buf[0x08..0x0c].copy_from_slice(&10u32.to_le_bytes()); // 10 records
        buf[0x0c..0x0e].copy_from_slice(&116u16.to_le_bytes()); // stride 116
        buf[0x38..0x40].copy_from_slice(&0x0000_7000_1234_0000u64.to_le_bytes());
        let ring: [usize; 4] = [0, 0, buf.as_ptr() as usize, 0];
        assert_eq!(unsafe { read_ring_entry(ring.as_ptr() as usize, 0) }, None);
        assert_eq!(
            unsafe { read_ring_entry(ring.as_ptr() as usize, 2) },
            Some((0x0000_7000_1234_0000, 1160, 10))
        );
        buf[0x0c..0x0e].copy_from_slice(&64u16.to_le_bytes());
        assert_eq!(unsafe { read_ring_entry(ring.as_ptr() as usize, 2) }, None);
    }

    #[test]
    fn scene_hook_reuses_exact_frontdoor_partition_selector() {
        assert_eq!(MAIN_RT_SELECTOR_RVA, 0x8527e02);
        assert_eq!(MAIN_RT_SELECTOR_GETTER_RVA, 0x5154180);
        assert_eq!(partition_pair(4, 0, 1, 1), Some([0, 1]));
        assert_eq!(partition_pair(4, 0, 2, 1), None);
    }
}
