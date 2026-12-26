//! Production Xbox (`scarlett.exe`) rip-out registry for live `.lsnap2` parity & `LARP_XBOX_RIP`.

use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn set_image_base(base: usize) {
    IMAGE_BASE.store(base, Ordering::Release);
    crate::lookup::set_image_base(base);
    crate::spatial::set_image_base(base);
    crate::sync::set_image_base(base);
    crate::alloc::set_image_base(base);
    crate::lod::set_image_base(base);
    crate::core_rt::set_image_base(base);
    crate::jobs::set_image_base(base);
    crate::stream_gc::set_image_base(base);
    #[cfg(target_arch = "x86_64")]
    crate::occlusion::set_image_base(base);
}

#[inline]
pub fn image_base() -> usize {
    IMAGE_BASE.load(Ordering::Acquire)
}

/// Return bits defined by the retail Win64 ABI for a registry entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnAbi {
    Void,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Xmm128,
}

#[derive(Debug, Clone, Copy)]
pub struct RipEntry {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub return_abi: ReturnAbi,
    pub needs_image_base: bool,
    pub live_verified_winner: bool,
}

fn shader_param_entry() -> RipEntry {
    RipEntry {
        rva: crate::lookup::LOOKUP_SHADER_PARAM_RVA as u32,
        func_key: "GAME+0x1d7580",
        group: "recomp_lookup",
        name: "recomp_lookup_shader_param",
        func_ptr: crate::lookup::lookup_shader_param_entry(),
        return_abi: ReturnAbi::U8,
        needs_image_base: false,
        live_verified_winner: false,
    }
}

fn occlusion_entries() -> Vec<RipEntry> {
    let mut out = Vec::new();
    // ---- recomp_occlusion (x86_64 ISA-pinned Win64 entry points via baked_entries) ----
    #[cfg(target_arch = "x86_64")]
    if let Some(entries) =
        crate::occlusion::baked_entries(image_base(), true)
    {
        out.extend_from_slice(&[
            RipEntry {
                rva: crate::occlusion::OCC_TRANSFORM_AND_BIN_MESH_RVA as u32,
                func_key: "GAME+0x4de9760",
                group: "recomp_occlusion",
                name: "recomp_occ_transform_and_bin_mesh",
                func_ptr: entries[0],
                return_abi: ReturnAbi::Void,
                needs_image_base: true,
                live_verified_winner: false,
            },
            RipEntry {
                rva: crate::occlusion::OCC_SETUP_AND_BIN_TRIANGLE_RVA as u32,
                func_key: "GAME+0x4de98b0",
                group: "recomp_occlusion",
                name: "recomp_occ_setup_and_bin_triangle",
                func_ptr: entries[1],
                return_abi: ReturnAbi::U8,
                needs_image_base: false,
                live_verified_winner: false,
            },
            #[cfg(feature = "experimental-xbox-rip")]
            RipEntry {
                rva: crate::occlusion::OCC_RASTERIZE_SMALL_RVA as u32,
                func_key: "GAME+0x52836e0",
                group: "recomp_occlusion",
                name: "recomp_occ_rasterize_small",
                func_ptr: entries[2],
                return_abi: ReturnAbi::Void,
                needs_image_base: false,
                live_verified_winner: false,
            },
            RipEntry {
                rva: crate::occlusion::OCC_RASTERIZE_LARGE_RVA as u32,
                func_key: "GAME+0x5283bf0",
                group: "recomp_occlusion",
                name: "recomp_occ_rasterize_large",
                func_ptr: entries[3],
                return_abi: ReturnAbi::Void,
                needs_image_base: false,
                live_verified_winner: false,
            },
        ]);
    }

    out
}

#[cfg(feature = "experimental-xbox-rip")]
fn existing_recomp_entries() -> Vec<RipEntry> {
    let mut out = vec![
        // ---- recomp_lookup (TLS-independent, excluding baked_v2 0x50cef40 & TLS 0x4f61f30) ----
        RipEntry {
            rva: crate::lookup::OPEN_HASH_LOOKUP_U32_RVA as u32,
            func_key: "GAME+0x47dc0",
            group: "recomp_lookup",
            name: "recomp_open_hash_lookup_u32",
            func_ptr: crate::lookup::recomp_open_hash_lookup_u32 as *const () as usize,
            return_abi: ReturnAbi::U8,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::lookup::FIND_NEXT_PRIME_RVA as u32,
            func_key: "GAME+0xf6200",
            group: "recomp_lookup",
            name: "recomp_find_next_prime",
            func_ptr: crate::lookup::recomp_find_next_prime as *const () as usize,
            return_abi: ReturnAbi::U32,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::lookup::LOOKUP_GLOBAL_CHAINED_U64_RVA as u32,
            func_key: "GAME+0x165d660",
            group: "recomp_lookup",
            name: "recomp_lookup_global_chained_u64",
            func_ptr: crate::lookup::recomp_lookup_global_chained_u64 as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::lookup::FIND_KEY_IN_CHAINED_TABLES_RVA as u32,
            func_key: "GAME+0x746e0",
            group: "recomp_lookup",
            name: "recomp_find_key_in_chained_tables",
            func_ptr: crate::lookup::recomp_find_key_in_chained_tables as *const () as usize,
            return_abi: ReturnAbi::U8,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::lookup::MURMUR3_LOOKUP_U16_RVA as u32,
            func_key: "GAME+0x8e8930",
            group: "recomp_lookup",
            name: "recomp_murmur3_lookup_u16",
            func_ptr: crate::lookup::recomp_murmur3_lookup_u16 as *const () as usize,
            return_abi: ReturnAbi::U16,
            needs_image_base: true,
            live_verified_winner: false,
        },
        // ---- recomp_spatial (TLS-independent) ----
        RipEntry {
            rva: crate::spatial::SPATIAL_RADIUS_CULL_RVA as u32,
            func_key: "GAME+0x54c03e0",
            group: "recomp_spatial",
            name: "recomp_spatial_radius_cull",
            func_ptr: crate::spatial::recomp_spatial_radius_cull as *const () as usize,
            return_abi: ReturnAbi::U32,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::spatial::ADVANCE_SPATIAL_GRID_ITER_RVA as u32,
            func_key: "GAME+0x4eaa760",
            group: "recomp_spatial",
            name: "recomp_advance_spatial_grid_iter",
            func_ptr: crate::spatial::recomp_advance_spatial_grid_iter as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        // ---- recomp_sync (TLS-independent, excluding baked_v2 0x4d9d9f0 & 0x4da41a0) ----
        RipEntry {
            rva: crate::sync::CRIT_SECTION_UNLOCK_RVA as u32,
            func_key: "GAME+0x4d9dab0",
            group: "recomp_sync",
            name: "recomp_critical_section_unlock",
            func_ptr: crate::sync::recomp_critical_section_unlock as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::NODE_SPIN_LOCK_RVA as u32,
            func_key: "GAME+0x4f4b5f0",
            group: "recomp_sync",
            name: "recomp_node_spin_lock",
            func_ptr: crate::sync::recomp_node_spin_lock as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::NODE_SPIN_TRY_LOCK_RVA as u32,
            func_key: "GAME+0x4f4b630",
            group: "recomp_sync",
            name: "recomp_node_spin_try_lock",
            func_ptr: crate::sync::recomp_node_spin_try_lock as *const () as usize,
            return_abi: ReturnAbi::U8,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::MPMC_DRAIN_QUEUE_RVA as u32,
            func_key: "GAME+0x4d9d900",
            group: "recomp_sync",
            name: "recomp_mpmc_drain_queue",
            func_ptr: crate::sync::recomp_mpmc_drain_queue as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::MARK_STREAMING_BIT_RVA as u32,
            func_key: "GAME+0x4d9ed60",
            group: "recomp_sync",
            name: "recomp_mark_streaming_bit",
            func_ptr: crate::sync::recomp_mark_streaming_bit as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::MARK_STREAMING_RAW_RVA as u32,
            func_key: "GAME+0x4d9edf0",
            group: "recomp_sync",
            name: "recomp_mark_streaming_bit_raw",
            func_ptr: crate::sync::recomp_mark_streaming_bit_raw as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::RWLOCK_REL_WRITE_RVA as u32,
            func_key: "GAME+0x465670",
            group: "recomp_sync",
            name: "recomp_rwlock_unlock_write",
            func_ptr: crate::sync::recomp_rwlock_unlock_write as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::sync::RWLOCK_REL_SHARED_DIRECT_RVA as u32,
            func_key: "GAME+0x323580",
            group: "recomp_sync",
            name: "recomp_rwlock_release_shared_direct",
            func_ptr: crate::sync::recomp_rwlock_release_shared_direct as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
        // ---- recomp_alloc (TLS-independent) ----
        RipEntry {
            rva: crate::alloc::ALIGN_DOWN_REL_RVA as u32,
            func_key: "GAME+0x55b0c00",
            group: "recomp_alloc",
            name: "recomp_align_down_rel",
            func_ptr: crate::alloc::recomp_align_down_rel as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::alloc::ALIGN_UP_REL_RVA as u32,
            func_key: "GAME+0x55b0890",
            group: "recomp_alloc",
            name: "recomp_align_up_rel",
            func_ptr: crate::alloc::recomp_align_up_rel as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::alloc::FILL_BUFFER_NT_0XFF_RVA as u32,
            func_key: "GAME+0x4f181e0",
            group: "recomp_alloc",
            name: "recomp_fill_buffer_nt_0xff",
            func_ptr: crate::alloc::recomp_fill_buffer_nt_0xff as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::alloc::ZERO_BUFFER_1024_NT_RVA as u32,
            func_key: "GAME+0x4d9f6c0",
            group: "recomp_alloc",
            name: "recomp_zero_buffer_1024_nt",
            func_ptr: crate::alloc::recomp_zero_buffer_1024_nt as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: false,
            live_verified_winner: false,
        },
        // ---- recomp_core_rt (TLS-independent) ----
        RipEntry {
            rva: crate::core_rt::COPY_CSTRING_BOUNDED_RVA as u32,
            func_key: "GAME+0x4dac8f0",
            group: "recomp_core_rt",
            name: "recomp_copy_cstring_bounded",
            func_ptr: crate::core_rt::recomp_copy_cstring_bounded as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::core_rt::PED_FIND_ACTIVE_TASK_IN_TREE_RVA as u32,
            func_key: "GAME+0x4f3ea40",
            group: "recomp_core_rt",
            name: "recomp_ped_find_active_task_in_tree",
            func_ptr: crate::core_rt::recomp_ped_find_active_task_in_tree as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::core_rt::AI_SEARCH_TASK_TREE_DFS_RVA as u32,
            func_key: "GAME+0x4f3eaa0",
            group: "recomp_core_rt",
            name: "recomp_ai_search_task_tree_dfs",
            func_ptr: crate::core_rt::recomp_ai_search_task_tree_dfs as *const () as usize,
            return_abi: ReturnAbi::U64,
            needs_image_base: false,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::core_rt::ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA as u32,
            func_key: "GAME+0x4f97ea0",
            group: "recomp_core_rt",
            name: "recomp_anim_check_clip_active_dispatch",
            func_ptr: crate::core_rt::recomp_anim_check_clip_active_dispatch as *const () as usize,
            return_abi: ReturnAbi::U8,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::core_rt::ANIM_CHECK_CLIP_ACTIVE_BASE_RVA as u32,
            func_key: "GAME+0x4f97ff0",
            group: "recomp_core_rt",
            name: "recomp_anim_check_clip_active_base",
            func_ptr: crate::core_rt::recomp_anim_check_clip_active_base as *const () as usize,
            return_abi: ReturnAbi::U8,
            needs_image_base: true,
            live_verified_winner: false,
        },
        // ---- recomp_jobs (TLS-independent) ----
        RipEntry {
            rva: crate::jobs::ALLOC_DEPENDENCY_SLOT_RING_RVA as u32,
            func_key: "GAME+0x55ae4b0",
            group: "recomp_jobs",
            name: "recomp_alloc_dependency_slot_ring",
            func_ptr: crate::jobs::recomp_alloc_dependency_slot_ring as *const () as usize,
            return_abi: ReturnAbi::U16,
            needs_image_base: true,
            live_verified_winner: false,
        },
        RipEntry {
            rva: crate::jobs::ENQUEUE_LOCK_FREE_NODE16_RVA as u32,
            func_key: "GAME+0x54d50",
            group: "recomp_jobs",
            name: "recomp_enqueue_lock_free_node16",
            func_ptr: crate::jobs::recomp_enqueue_lock_free_node16 as *const () as usize,
            return_abi: ReturnAbi::Void,
            needs_image_base: true,
            live_verified_winner: false,
        },
    ];
    out.extend(occlusion_entries());
    out
}

#[cfg(feature = "experimental-xbox-rip")]
fn parse_return_abi(tag: &str) -> ReturnAbi {
    match tag {
        "void" => ReturnAbi::Void,
        "u8" => ReturnAbi::U8,
        "u16" => ReturnAbi::U16,
        "u32" => ReturnAbi::U32,
        "u64" => ReturnAbi::U64,
        "f32" => ReturnAbi::F32,
        "f64" => ReturnAbi::F64,
        "xmm128" => ReturnAbi::Xmm128,
        other => panic!("unknown xbox_rip_w2 ReturnAbi tag: {other}"),
    }
}

pub use crate::xbox_rip_w1::skin_counters;

/// Reviewed runtime winners for `LARP_XBOX_RIP=winners`.
pub const LIVE_VERIFIED_WINNERS: &[u32] = &[0x4de9760, 0x4de98b0, 0x5283bf0, 0x534dba0];

const SUPERSEDED_BY_JOB_GRAPH_DRAINER_RVA: u32 = 0x4e53ef0;

pub const STATIC_BAKED_RVAS: &[u32] = &[];

pub const EXPLICIT_ONLY_RVAS: &[u32] = &[0x4e53470];

pub fn all_entries() -> Vec<RipEntry> {
    let mut out = crate::xbox_rip_w1::entries().to_vec();
    out.push(shader_param_entry());
    #[cfg(not(feature = "experimental-xbox-rip"))]
    out.extend(occlusion_entries());
    #[cfg(feature = "experimental-xbox-rip")]
    out.extend(experimental_entries());
    #[cfg(target_arch = "x86_64")]
    out.push(crate::xbox_rip_w2a::entry());
    out.retain(|entry| {
        !STATIC_BAKED_RVAS.contains(&entry.rva) && entry.rva != SUPERSEDED_BY_JOB_GRAPH_DRAINER_RVA
    });
    for entry in &mut out {
        entry.live_verified_winner = LIVE_VERIFIED_WINNERS.contains(&entry.rva);
    }
    out
}

#[cfg(feature = "experimental-xbox-rip")]
fn experimental_entries() -> Vec<RipEntry> {
    let mut out = Vec::new();
    out.extend(crate::xbox_rip_w2::raw_entries().iter().map(|e| RipEntry {
        rva: e.rva,
        func_key: e.func_key,
        group: e.group,
        name: e.name,
        func_ptr: e.func_ptr,
        return_abi: parse_return_abi(e.return_abi),
        needs_image_base: e.needs_image_base,
        live_verified_winner: false,
    }));
    out.extend(crate::xbox_rip_w3::raw_entries().iter().map(|e| RipEntry {
        rva: e.rva,
        func_key: e.func_key,
        group: e.group,
        name: e.name,
        func_ptr: e.func_ptr,
        return_abi: parse_return_abi(e.return_abi),
        needs_image_base: e.needs_image_base,
        live_verified_winner: false,
    }));
    out.extend(crate::xbox_rip_w4::raw_entries().iter().map(|e| RipEntry {
        rva: e.rva,
        func_key: e.func_key,
        group: e.group,
        name: e.name,
        func_ptr: e.func_ptr,
        return_abi: parse_return_abi(e.return_abi),
        needs_image_base: e.needs_image_base,
        live_verified_winner: false,
    }));
    out.extend(crate::xbox_rip_w5::raw_entries().iter().map(|e| RipEntry {
        rva: e.rva,
        func_key: e.func_key,
        group: e.group,
        name: e.name,
        func_ptr: e.func_ptr,
        return_abi: parse_return_abi(e.return_abi),
        needs_image_base: e.needs_image_base,
        live_verified_winner: false,
    }));
    out.extend(crate::xbox_rip_w8b::raw_entries().iter().map(|e| RipEntry {
        rva: e.rva,
        func_key: e.func_key,
        group: e.group,
        name: e.name,
        func_ptr: e.func_ptr,
        return_abi: parse_return_abi(e.return_abi),
        needs_image_base: e.needs_image_base,
        live_verified_winner: false,
    }));
    #[cfg(target_arch = "x86_64")]
    out.extend(crate::xbox_rip_w7a::entries());
    out.extend_from_slice(crate::xbox_rip_w7b::entries());
    out.extend(existing_recomp_entries());
    #[cfg(target_arch = "x86_64")]
    out.extend(crate::xbox_rip_w2b::entries());
    out.extend(crate::xbox_rip_w8a::entries());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[cfg(feature = "experimental-xbox-rip")]
    #[test]
    fn all_entries_non_empty_and_no_duplicate_rvas() {
        let entries = all_entries();
        assert!(!entries.is_empty(), "xbox_rip registry must not be empty");
        assert!(
            entries.len() >= 27,
            "expected at least 27 existing TLS-independent recomp entries, got {}",
            entries.len()
        );

        let mut seen_rvas = HashSet::new();
        let mut seen_names = HashSet::new();
        for entry in &entries {
            assert!(
                seen_rvas.insert(entry.rva),
                "duplicate RVA in xbox_rip registry: {:#x} ({})",
                entry.rva,
                entry.name
            );
            assert!(
                seen_names.insert(entry.name),
                "duplicate name in xbox_rip registry: {}",
                entry.name
            );
            assert_ne!(entry.func_ptr, 0, "null func_ptr for {}", entry.name);
            assert_eq!(
                entry.func_key,
                format!("GAME+{:#x}", entry.rva),
                "func_key mismatch for {}",
                entry.name
            );
            assert!(
                !crate::bridge::recomp_owns_body(entry.rva as usize),
                "RVA {:#x} ({}) overlaps baked_sga body",
                entry.rva,
                entry.name
            );
        }
    }

    #[cfg(feature = "experimental-xbox-rip")]
    #[test]
    fn existing_entries_do_not_overlap_baked_v2_or_wave1_or_tls() {
        let existing = existing_recomp_entries();
        const FORBIDDEN_RVAS: &[u32] = &[
            // baked_v2 / TLS exclusions
            0x50cef40, 0x4f61f30, 0x4d9d9f0, 0x4da41a0,
            // Wave 1 planned RVAs (owned by xbox_rip_w1)
            0x4e8f440, 0x4e94350, 0x4e9a620, 0x4e9a6d0, 0x4dccdd0, 0x4dcd7d0, 0x4e298a0,
            0x48355b0, 0xd31110, 0x5145290, 0x55d6820, 0x4da33f0, 0x4da2450, 0x4e66e10,
            0x534dba0, 0x4e53ef0, 0x51e6970, 0x33cc0,
        ];
        for entry in &existing {
            assert!(
                !entry.live_verified_winner,
                "existing entry {} must start with live_verified_winner=false",
                entry.name
            );
            assert!(
                !FORBIDDEN_RVAS.contains(&entry.rva),
                "existing entry {} ({:#x}) collides with baked_v2, TLS, or Wave 1",
                entry.name,
                entry.rva
            );
        }
    }

    #[cfg(not(feature = "experimental-xbox-rip"))]
    #[test]
    fn default_catalog_holds_the_four_winners_and_three_opt_in_bodies() {
        let mut rvas: Vec<u32> = all_entries().iter().map(|e| e.rva).collect();
        rvas.sort_unstable();
        assert_eq!(
            rvas,
            [0x1d7580, 0x4de9760, 0x4de98b0, 0x4e94350, 0x4eea9a0, 0x5283bf0, 0x534dba0]
        );
    }

    #[test]
    fn explicit_only_bodies_are_never_winners() {
        assert_eq!(EXPLICIT_ONLY_RVAS, [0x4e53470]);
        for rva in EXPLICIT_ONLY_RVAS {
            assert!(!LIVE_VERIFIED_WINNERS.contains(rva), "{rva:#x}");
            assert_eq!(all_entries().iter().any(|e| e.rva == *rva), cfg!(feature = "experimental-xbox-rip"));
        }
    }

    #[test]
    fn opt_in_bodies_are_listed_once_and_never_flagged_as_winners() {
        let entries = all_entries();
        for (rva, group) in [(0x1d7580, "recomp_lookup"), (0x4e94350, "wave1_live")] {
            let listed: Vec<&RipEntry> = entries.iter().filter(|e| e.rva == rva).collect();
            assert_eq!(listed.len(), 1, "{rva:#x}");
            assert_eq!(listed[0].group, group);
            assert_eq!(listed[0].return_abi, ReturnAbi::U8);
            assert!(!listed[0].live_verified_winner, "{rva:#x}");
        }
    }

    #[test]
    fn set_image_base_propagates_and_preserves_across_all_entries() {
        let prev = image_base();
        let sentinel = 0x1_4000_0000usize;
        set_image_base(sentinel);
        assert_eq!(image_base(), sentinel);
        // Calling all_entries() (which invokes occlusion::baked_entries) must not clobber image_base.
        let _ = all_entries();
        assert_eq!(image_base(), sentinel);
        set_image_base(prev);
        assert_eq!(image_base(), prev);
    }

    #[test]
    fn live_verified_winners_are_the_four_proven_branchless_bodies() {
        let mut winners = LIVE_VERIFIED_WINNERS.to_vec();
        winners.sort_unstable();
        assert_eq!(
            winners,
            [0x4de9760, 0x4de98b0, 0x5283bf0, 0x534dba0]
        );
    }

    #[cfg(feature = "experimental-xbox-rip")]
    #[test]
    fn stock_exe_catalog_exposes_every_runtime_toggle_exactly_once() {
        assert_eq!(STATIC_BAKED_RVAS, &[] as &[u32]);
        const DROP_A: [u32; 36] = [
            0x746e0, 0xd31110, 0x35d1000, 0x4d9e570, 0x4d9f670, 0x4da5740, 0x4da5ae0, 0x4da91d0,
            0x4dcd260, 0x4dcd580, 0x4dcd7d0, 0x4de9760, 0x4de98b0, 0x4e4f4f0, 0x4e8f440, 0x4e94350,
            0x4e9a620, 0x4e9a6d0, 0x4ebeeb0, 0x4ebef10, 0x4f3c8c0, 0x5145290, 0x5241d60, 0x5283bf0,
            0x5337000, 0x534dba0, 0x55baf60, 0x55d6280, 0x55d6820, 0x55d7930, 0x4e53470, 0x12a6ab0,
            0x4e38fb0, 0x4e4be50, 0x55d2700, 0x5337180,
        ];
        const FORMERLY_EXCLUDED: [u32; 4] = [0x47dc0, 0x4da2450, 0x4da33f0, 0x4e51f40];
        const WAVE_2: [u32; 2] = [0x8eee0, 0x4eea9a0];
        const LOOKUPS: [u32; 1] = [0x1d7580];
        let entries = all_entries();
        for rva in DROP_A.into_iter().chain(FORMERLY_EXCLUDED).chain(WAVE_2).chain(LOOKUPS) {
            let count = entries.iter().filter(|e| e.rva == rva).count();
            assert_eq!(count, 1, "{rva:#x}");
        }
    }

    #[test]
    fn catalog_flags_every_winner_exactly_once() {
        let mut flagged: Vec<u32> =
            all_entries().iter().filter(|e| e.live_verified_winner).map(|e| e.rva).collect();
        flagged.sort_unstable();
        let mut winners = LIVE_VERIFIED_WINNERS.to_vec();
        winners.sort_unstable();
        assert_eq!(flagged, winners);
    }

    #[test]
    fn catalog_and_winners_are_disjoint_from_static_baked_leaves() {
        let baked: HashSet<u32> = STATIC_BAKED_RVAS.iter().copied().collect();
        assert_eq!(LIVE_VERIFIED_WINNERS.len(), 4);
        assert!(baked.is_empty());
        assert!(LIVE_VERIFIED_WINNERS.iter().all(|rva| !baked.contains(rva)));
        for entry in all_entries() {
            assert!(!baked.contains(&entry.rva), "{:#x} is statically baked", entry.rva);
            assert_ne!(entry.rva, SUPERSEDED_BY_JOB_GRAPH_DRAINER_RVA);
        }
    }
}
