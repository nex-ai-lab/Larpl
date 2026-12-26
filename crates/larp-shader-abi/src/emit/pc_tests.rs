use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::emit::layout::{
    LAYER_CONSTANTS_REGISTER, LAYER_CONSTANTS_SPACE, RECT_DRAW_DWORDS, RECT_DRAW_REGISTER,
    RECT_DRAW_SPACE, SAMPLER_SPACE,
};
use crate::emit::sampler::TITLE_SAMPLERS;
use crate::emit::sites::{NVAPI_REGISTER, NVAPI_SPACE};

/// Canonical edge IDs spanning legacy mirror, title clamp, heap view, memory
/// copies, persistent pool, transient slice boundaries, globals, permanent top
/// default block, diagnostic/NVAPI markers, physical end clamp, 20-bit/24-bit
/// bitfield edges, and all-ones.
const EDGE_IDS: &[u32] = &[
    0,
    1,
    255,
    256,
    1_023,
    1_024,
    65_535,
    65_536,
    606_781,
    606_782,
    606_783,
    606_784,
    607_807,
    607_808,
    799_038,
    799_039,
    864_574,
    864_575,
    930_110,
    930_111,
    995_646,
    995_647,
    995_902,
    995_903,
    995_904,
    995_905,
    995_906,
    995_907,
    999_742,
    999_743,
    999_744,
    999_747,
    999_748,
    999_767,
    999_768,
    999_802,
    999_803,
    999_995,
    999_996,
    999_997,
    999_998,
    999_999,
    1_000_000,
    1_048_575,
    1_048_576,
    16_777_215,
    u32::MAX,
];

fn is_valid_pool_id_cuts12(id: u32) -> bool {
    (PC_PERSISTENT_POOL_START..PC_TRANSIENT_POOL_END).contains(&id)
}

fn is_valid_pool_or_fallback_id_cuts12(id: u32) -> bool {
    (PC_PERSISTENT_POOL_START..PC_GLOBALS_GENERAL_START).contains(&id)
        || (PC_SLOT_FALLBACK_CLASS_0..=PC_SLOT_FALLBACK_CLASS_3).contains(&id)
}

fn length_index(location: Option<PcBindingLocation>) -> u32 {
    match location {
        Some(PcBindingLocation::PassIdBlock(addr)) => addr.index,
        other => panic!("expected b5 length, found {other:?}"),
    }
}

fn make_spec(
    semantic_id: u32,
    array_element: u32,
    producer_id: u32,
    shape: PcResourceShape,
    statically_addressed: bool,
) -> PcBindingSpec {
    PcBindingSpec {
        semantic_id,
        array_element,
        producer_id,
        access: PcResourceAccess::ReadOnly,
        shape,
        comp_type: PcComponentType::F32,
        comp_count: 4,
        stride: 0,
        comparison: false,
        statically_addressed,
        metadata: PcBindingMetadataNeeds::NONE,
    }
}

#[test]
fn universal_root_signature_is_exact_48_dwords_with_unique_ordinals_and_27_samplers() {
    validate_universal_root_spec().expect("universal PC root spec must self-validate");
    assert_eq!(PC_ABI_VERSION, 9);
    assert_eq!(UNIVERSAL_PC_ROOT_PARAMS.len(), 19);
    assert_eq!(universal_root_dword_sum(), 48);
    assert_eq!(UNIVERSAL_PC_ROOT_DWORDS, 48);
    assert_eq!(UNIVERSAL_PC_STATIC_SAMPLER_COUNT, 27);
    assert_eq!(TITLE_SAMPLERS.len(), 27);
    assert_eq!(
        UNIVERSAL_PC_ROOT_FLAGS,
        ROOT_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
            | ROOT_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
            | ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
    );

    let expected = [
        (PcRootOrdinal::FrameCbv, PcRegisterKind::Cbv, 0, 0, 2),
        (PcRootOrdinal::ViewCbv, PcRegisterKind::Cbv, 1, 0, 2),
        (PcRootOrdinal::PassCbv, PcRegisterKind::Cbv, 2, 0, 2),
        (PcRootOrdinal::DrawMaterialCbv, PcRegisterKind::Cbv, 3, 0, 2),
        (
            PcRootOrdinal::InlineConstants,
            PcRegisterKind::Cbv,
            4,
            0,
            12,
        ),
        (PcRootOrdinal::PassIdBlockCbv, PcRegisterKind::Cbv, 5, 0, 2),
        (
            PcRootOrdinal::HdrLayerCbv,
            PcRegisterKind::Cbv,
            LAYER_CONSTANTS_REGISTER,
            LAYER_CONSTANTS_SPACE,
            2,
        ),
        (
            PcRootOrdinal::RectDrawConstants,
            PcRegisterKind::Cbv,
            RECT_DRAW_REGISTER,
            RECT_DRAW_SPACE,
            RECT_DRAW_DWORDS,
        ),
        (
            PcRootOrdinal::NvapiOp98MarkerUav,
            PcRegisterKind::Uav,
            NVAPI_REGISTER,
            NVAPI_SPACE,
            1,
        ),
        (PcRootOrdinal::MaterialIdCbv, PcRegisterKind::Cbv, 6, 0, 2),
        (PcRootOrdinal::PromoB7, PcRegisterKind::Cbv, 7, 0, 2),
        (PcRootOrdinal::PromoB8, PcRegisterKind::Cbv, 8, 0, 2),
        (PcRootOrdinal::PromoB9, PcRegisterKind::Cbv, 9, 0, 2),
        (PcRootOrdinal::PromoB10, PcRegisterKind::Cbv, 10, 0, 2),
        (PcRootOrdinal::PromoB11, PcRegisterKind::Cbv, 11, 0, 2),
        (PcRootOrdinal::PromoB12, PcRegisterKind::Cbv, 12, 0, 2),
        (PcRootOrdinal::PromoB13, PcRegisterKind::Cbv, 13, 0, 2),
        (PcRootOrdinal::PromoB14, PcRegisterKind::Cbv, 14, 0, 2),
        (PcRootOrdinal::StaticViews, PcRegisterKind::Srv, 0, 4, 1),
    ];

    let mut ordinals = BTreeSet::new();
    let mut reg_spaces = BTreeSet::new();
    let mut sum = 0u32;

    for (idx, (param, (ord, kind, reg, space, dwords))) in UNIVERSAL_PC_ROOT_PARAMS
        .iter()
        .zip(expected.iter())
        .enumerate()
    {
        assert_eq!(param.ordinal, *ord);
        assert_eq!(param.ordinal.as_usize(), idx);
        assert_eq!(PcRootOrdinal::from_u8(idx as u8), Some(*ord));
        assert!(ordinals.insert(param.ordinal));
        assert_eq!(param.register_kind, *kind);
        assert_eq!(param.shader_register, *reg);
        assert_eq!(param.register_space, *space);
        assert_eq!(param.dwords, *dwords);
        assert_eq!(param.dwords, param.kind.dwords());
        assert_eq!(param.visibility, PcShaderVisibility::All);
        assert!(reg_spaces.insert((*kind, *space, *reg)));
        sum += param.dwords;
    }
    assert_eq!(sum, 48);
    assert_eq!(PcRootOrdinal::from_u8(9), Some(PcRootOrdinal::MaterialIdCbv));
    assert_eq!(PcRootOrdinal::from_u8(19), None);

    // Ordinal 8 must be fixed NVAPI op98 marker at top-of-heap slot 999,998, offset 0, DATA_VOLATILE.
    assert_eq!(
        UNIVERSAL_PC_ROOT_PARAMS[8].kind,
        PcRootParamKind::DescriptorTableSingleUav {
            range_offset: 0,
            flags: PcDescriptorRangeFlags::DataVolatile,
            fixed_heap_slot: 999_998,
        }
    );

    // Static samplers s0..=s26 space0 must match TITLE_SAMPLERS verbatim.
    for i in 0..27 {
        let s = universal_static_sampler(i).expect("sampler must exist");
        assert_eq!(s.shader_register, i as u32);
        assert_eq!(s.register_space, SAMPLER_SPACE);
        assert_eq!(s.visibility, PcShaderVisibility::All);
        assert_eq!(s.words, TITLE_SAMPLERS[i]);
        assert!(reg_spaces.insert((PcRegisterKind::Sampler, s.register_space, s.shader_register)));
    }
    assert_eq!(universal_static_sampler(27), None);

    // Hash and build digest invariants.
    let h1 = universal_root_spec_hash();
    let h2 = universal_root_spec_hash();
    assert_eq!(h1, h2);
    assert_ne!(h1, [0u8; 32]);
    assert_ne!(PC_ABI_DIGEST, [0u8; 32]);
    assert_ne!(PC_ABI_DIGEST, crate::TRANSLATOR_DIGEST);

    // Ensure pc.rs / pc_tests.rs stay in AUX_SOURCES, not legacy SOURCES.
    assert!(crate::aux_sources().contains(&"abi/emit/pc.rs"));
    assert!(crate::aux_sources().contains(&"abi/emit/pc_tests.rs"));
    assert!(!crate::sources().contains(&"abi/emit/pc.rs"));
    assert!(!crate::sources().contains(&"abi/emit/pc_tests.rs"));
}

#[test]
fn top_of_heap_view_partition_is_contiguous_disjoint_and_stable_across_cuts() {
    assert_eq!(PC_VIEW_HEAP_CAPACITY, 1_000_000);
    assert_eq!(PC_MAX_VIEW_ID, 999_999);
    assert_eq!(PC_MAX_VIEW_ID, 0xF_423F);
    assert_eq!(PC_VIEW_ID_BITS, 20);

    // Exact Cuts 1–2 half-open partition segments covering [0, 1_000_000).
    let cuts12_segments: &[(u32, u32, PcSlotRole)] = &[
        (PC_LEGACY_MIRROR_START, PC_LEGACY_MIRROR_END, PcSlotRole::LegacyMirror),
        (
            PC_SLOT_LEGACY_TITLE_CLAMP_NULL,
            PC_SLOT_LEGACY_TITLE_CLAMP_NULL + 1,
            PcSlotRole::LegacyClampNull,
        ),
        (
            PC_SLOT_LEGACY_HEAP_VIEW,
            PC_SLOT_LEGACY_HEAP_VIEW + 1,
            PcSlotRole::LegacyHeapView,
        ),
        (
            PC_LEGACY_MEMORY_COPIES_START,
            PC_LEGACY_MEMORY_COPIES_END,
            PcSlotRole::LegacyMemoryCopy,
        ),
        (
            PC_PERSISTENT_POOL_START,
            PC_PERSISTENT_POOL_END,
            PcSlotRole::PersistentPool,
        ),
        (
            PC_TRANSIENT_POOL_START,
            PC_TRANSIENT_POOL_END,
            PcSlotRole::TransientPool,
        ),
        (
            PC_GLOBAL_PLANES_START,
            PC_GLOBAL_PLANES_END,
            PcSlotRole::GlobalPlane,
        ),
        (
            PC_SLOT_GLOBAL_STRIDE_SRV,
            PC_SLOT_GLOBAL_FAULT_UAV + 1,
            PcSlotRole::GlobalSideResource,
        ),
        (
            PC_GLOBALS_GENERAL_START,
            PC_GLOBALS_GENERAL_END,
            PcSlotRole::GlobalReserved,
        ),
        (
            PC_SLOT_INVALID_NULL_SRV,
            PC_SLOT_INVALID_NULL_SRV + 1,
            PcSlotRole::InvalidNull,
        ),
        (
            PC_SLOT_FALLBACK_CLASS_0,
            PC_SLOT_FALLBACK_CLASS_3 + 1,
            PcSlotRole::RetailFallback,
        ),
        (
            PC_TYPED_DEFAULT_START,
            PC_TYPED_DEFAULT_START + 15,
            PcSlotRole::TypedNull,
        ),
        (
            PC_TYPED_DEFAULT_START + 15,
            PC_TYPED_DEFAULT_END,
            PcSlotRole::TypedUavSink,
        ),
        (
            PC_TYPED_DEFAULT_EXT_END,
            PC_SLOT_LOOP_REPORT_UAV,
            PcSlotRole::DefaultBlockSpare,
        ),
        (
            PC_SLOT_LOOP_REPORT_UAV,
            PC_SLOT_MESH_REPORT_UAV + 1,
            PcSlotRole::DiagnosticMarker,
        ),
        (
            PC_SLOT_NVAPI_OP98_MARKER_UAV,
            PC_SLOT_NVAPI_OP98_MARKER_UAV + 1,
            PcSlotRole::NvapiOp98Marker,
        ),
        (
            PC_SLOT_PHYSICAL_END_CLAMP_NULL,
            PC_VIEW_HEAP_CAPACITY,
            PcSlotRole::PhysicalEndClamp,
        ),
    ];

    // Verify contiguity & boundary classification across all segments (plus extended catalog).
    assert_eq!(cuts12_segments.first().unwrap().0, 0);
    assert_eq!(cuts12_segments.last().unwrap().1, PC_VIEW_HEAP_CAPACITY);
    let mut covered = 0u32;
    for &(start, end, role) in cuts12_segments {
        assert!(start < end, "empty segment {start}..{end}");
        covered += end - start;
        assert_eq!(classify_view_slot(start, PcCutMode::Cuts1To2), Some(role));
        assert_eq!(classify_view_slot(end - 1, PcCutMode::Cuts1To2), Some(role));
    }
    // Add the extended typed default range [999_768..999_803) explicitly.
    covered += PC_TYPED_DEFAULT_EXT_COUNT;
    assert_eq!(covered, PC_VIEW_HEAP_CAPACITY);

    // Exhaustive verify every slot in [0..1_000_000) classifies in both modes and
    // fixed PC IDs [799_039..1_000_000) NEVER shift between Cuts 1–2 and Cut 3.
    let mut counts_c12 = [0u32; PcSlotRole::COUNT];
    let mut counts_c3 = [0u32; PcSlotRole::COUNT];
    for id in 0..PC_VIEW_HEAP_CAPACITY {
        let r12 = classify_view_slot(id, PcCutMode::Cuts1To2).expect("in-range Cuts1To2");
        let r3 = classify_view_slot(id, PcCutMode::Cut3Final).expect("in-range Cut3Final");
        counts_c12[r12 as usize] += 1;
        counts_c3[r3 as usize] += 1;
        if id >= PC_TRANSIENT_POOL_START {
            assert_eq!(r12, r3, "fixed top/transient/global slot {id} shifted in Cut 3!");
        }
    }
    assert_eq!(classify_view_slot(PC_VIEW_HEAP_CAPACITY, PcCutMode::Cuts1To2), None);
    assert_eq!(classify_view_slot(PC_VIEW_HEAP_CAPACITY, PcCutMode::Cut3Final), None);

    // Exact partition slot counts in Cuts 1–2.
    assert_eq!(counts_c12[PcSlotRole::LegacyMirror as usize], 606_782);
    assert_eq!(counts_c12[PcSlotRole::LegacyClampNull as usize], 1);
    assert_eq!(counts_c12[PcSlotRole::LegacyHeapView as usize], 1);
    assert_eq!(counts_c12[PcSlotRole::LegacyMemoryCopy as usize], 1_024);
    assert_eq!(counts_c12[PcSlotRole::Cut3ReservedZero as usize], 0);
    assert_eq!(counts_c12[PcSlotRole::PersistentPool as usize], 191_231);
    assert_eq!(counts_c12[PcSlotRole::TransientPool as usize], 196_608);
    assert_eq!(counts_c12[PcSlotRole::GlobalPlane as usize], 256);
    assert_eq!(counts_c12[PcSlotRole::GlobalSideResource as usize], 4);
    assert_eq!(counts_c12[PcSlotRole::GlobalReserved as usize], 3_836);
    assert_eq!(counts_c12[PcSlotRole::InvalidNull as usize], 1);
    assert_eq!(counts_c12[PcSlotRole::RetailFallback as usize], 4);
    assert_eq!(counts_c12[PcSlotRole::DiagnosticMarker as usize], 2);
    assert_eq!(counts_c12[PcSlotRole::NvapiOp98Marker as usize], 1);
    assert_eq!(counts_c12[PcSlotRole::PhysicalEndClamp as usize], 1);

    // Exact partition slot counts in Cut 3+.
    assert_eq!(counts_c3[PcSlotRole::LegacyMirror as usize], 0);
    assert_eq!(counts_c3[PcSlotRole::LegacyClampNull as usize], 0);
    assert_eq!(counts_c3[PcSlotRole::LegacyHeapView as usize], 0);
    assert_eq!(counts_c3[PcSlotRole::LegacyMemoryCopy as usize], 0);
    assert_eq!(counts_c3[PcSlotRole::Cut3ReservedZero as usize], 1);
    assert_eq!(counts_c3[PcSlotRole::PersistentPool as usize], 799_038);
    assert_eq!(counts_c3[PcSlotRole::TransientPool as usize], 196_608);

    // Exact transient slice boundaries.
    assert_eq!(PC_TRANSIENT_SLICE_BOUNDS, [799_039, 864_575, 930_111, 995_647]);
    assert_eq!(transient_slice_index(799_038), None);
    assert_eq!(transient_slice_index(799_039), Some(0));
    assert_eq!(transient_slice_index(864_574), Some(0));
    assert_eq!(transient_slice_index(864_575), Some(1));
    assert_eq!(transient_slice_index(930_110), Some(1));
    assert_eq!(transient_slice_index(930_111), Some(2));
    assert_eq!(transient_slice_index(995_646), Some(2));
    assert_eq!(transient_slice_index(995_647), None);

    // Exact top fixed markers & fallbacks.
    assert_eq!(PC_SLOT_INVALID_NULL_SRV, 999_743);
    assert_eq!(PC_SLOT_LOOP_REPORT_UAV, 999_996);
    assert_eq!(PC_SLOT_MESH_REPORT_UAV, 999_997);
    assert_eq!(PC_SLOT_NVAPI_OP98_MARKER_UAV, 999_998);
    assert_eq!(PC_SLOT_PHYSICAL_END_CLAMP_NULL, 999_999);

    for sel in 0u8..=3 {
        let cls = PcFallbackClass::from_selector(sel).expect("valid fallback selector");
        assert_eq!(cls.slot(), 999_744 + sel as u32);
    }
    for bad in [4u8, 5, 127, 255] {
        assert_eq!(
            PcFallbackClass::from_selector(bad),
            Err(PcAbiError::InvalidFallbackSelector { selector: bad })
        );
    }

    // Role-aware validation rejects legacy mirror in PC policies and accepts in Cut 3 persistent.
    assert_eq!(
        validate_view_slot_role(0, PcSlotRole::LegacyMirror, PcCutMode::Cuts1To2),
        Ok(0)
    );
    assert_eq!(
        validate_view_slot_role(0, PcSlotRole::Cut3ReservedZero, PcCutMode::Cut3Final),
        Ok(0)
    );
    assert_eq!(
        validate_view_slot_role(1, PcSlotRole::PersistentPool, PcCutMode::Cut3Final),
        Ok(1)
    );
    assert_eq!(
        validate_view_slot_role(1, PcSlotRole::PersistentPool, PcCutMode::Cuts1To2),
        Err(PcAbiError::WrongSlotRole {
            id: 1,
            expected: PcSlotRole::PersistentPool,
            actual: PcSlotRole::LegacyMirror,
        })
    );
    assert_eq!(
        validate_view_id_in_mode(995_904, PcSlotPolicy::GlobalOnly, PcCutMode::Cuts1To2),
        Ok(995_904)
    );
    assert_eq!(
        validate_view_id_in_mode(999_998, PcSlotPolicy::PoolOrFallback, PcCutMode::Cuts1To2),
        Err(PcAbiError::ReservedViewSlot { id: 999_998 })
    );
}

#[test]
fn top_of_heap_sampler_partition_is_contiguous_disjoint_and_stable_across_cuts() {
    assert_eq!(PC_SAMPLER_HEAP_CAPACITY, 2_048);
    assert_eq!(PC_MAX_SAMPLER_ID, 2_047);
    assert_eq!(PC_LEGACY_SAMPLER_MIRROR_START, 0);
    assert_eq!(PC_LEGACY_SAMPLER_MIRROR_END, 128);
    assert_eq!(PC_LEGACY_SAMPLER_CLAMP_SLOT, 255);
    assert_eq!(PC_SAMPLER_POOL_START, 256);
    assert_eq!(PC_SAMPLER_POOL_END, 2_045);
    assert_eq!(PC_SAMPLER_POOL_COUNT, 1_789);
    assert_eq!(PC_SAMPLER_SLOT_DEFAULT, 2_045);
    assert_eq!(PC_SAMPLER_SLOT_COMPARISON, 2_046);
    assert_eq!(PC_SAMPLER_SLOT_END_CLAMP, 2_047);

    let mut counts_c12 = [0u32; 8];
    let mut counts_c3 = [0u32; 8];
    for id in 0..PC_SAMPLER_HEAP_CAPACITY {
        let r12 = classify_sampler_slot(id, PcCutMode::Cuts1To2).expect("in-range Cuts1To2");
        let r3 = classify_sampler_slot(id, PcCutMode::Cut3Final).expect("in-range Cut3Final");
        counts_c12[r12 as usize] += 1;
        counts_c3[r3 as usize] += 1;
        if id >= PC_SAMPLER_SLOT_DEFAULT {
            assert_eq!(r12, r3, "fixed sampler slot {id} shifted in Cut 3!");
        }
    }
    assert_eq!(classify_sampler_slot(2_048, PcCutMode::Cuts1To2), None);
    assert_eq!(counts_c12[PcSamplerSlotRole::LegacyMirror as usize], 128);
    assert_eq!(counts_c12[PcSamplerSlotRole::LegacyPad as usize], 127);
    assert_eq!(counts_c12[PcSamplerSlotRole::LegacyClamp as usize], 1);
    assert_eq!(counts_c12[PcSamplerSlotRole::DynamicPool as usize], 1_789);
    assert_eq!(counts_c12[PcSamplerSlotRole::DefaultSampler as usize], 1);
    assert_eq!(counts_c12[PcSamplerSlotRole::ComparisonSampler as usize], 1);
    assert_eq!(counts_c12[PcSamplerSlotRole::PhysicalEndClamp as usize], 1);

    assert_eq!(counts_c3[PcSamplerSlotRole::Cut3ReservedZero as usize], 1);
    assert_eq!(counts_c3[PcSamplerSlotRole::DynamicPool as usize], 2_044);

    assert_eq!(PcSamplerId::DEFAULT.get(), 2_045);
    assert_eq!(PcSamplerId::COMPARISON.get(), 2_046);
    assert_eq!(PcSamplerId::END_CLAMP.get(), 2_047);

    for reserved in [0u32, 1, 127, 128, 255, 2_045, 2_046, 2_047] {
        assert_eq!(
            PcSamplerId::new_dynamic(reserved),
            Err(PcAbiError::ReservedSamplerSlot { id: reserved })
        );
    }
    assert_eq!(PcSamplerId::new_dynamic(256).unwrap().get(), 256);
    assert_eq!(PcSamplerId::new_dynamic(2_044).unwrap().get(), 2_044);
    assert_eq!(
        PcSamplerId::new_dynamic_in_mode(1, PcCutMode::Cut3Final)
            .unwrap()
            .get(),
        1
    );
    assert_eq!(
        PcSamplerId::new_dynamic_in_mode(0, PcCutMode::Cut3Final),
        Err(PcAbiError::ReservedSamplerSlot { id: 0 })
    );
    assert_eq!(
        PcSamplerId::new_dynamic(2_048),
        Err(PcAbiError::SamplerIdOutOfRange { id: 2_048 })
    );
    assert_eq!(
        PcSamplerId::from_slot(2_048),
        Err(PcAbiError::SamplerIdOutOfRange { id: 2_048 })
    );
}

#[test]
fn edge_ids_accepted_and_rejected_consistently_across_all_encoders() {
    for &id in EDGE_IDS {
        let ok_pool = is_valid_pool_id_cuts12(id);
        let ok_fb = is_valid_pool_or_fallback_id_cuts12(id);

        assert_eq!(
            validate_view_id(id, PcSlotPolicy::PoolOnly).is_ok(),
            ok_pool,
            "PoolOnly id={id}"
        );
        assert_eq!(
            validate_view_id(id, PcSlotPolicy::PoolOrFallback).is_ok(),
            ok_fb,
            "PoolOrFallback id={id}"
        );

        let p24_pool = PcPacked24::encode(0xAB, id, PcSlotPolicy::PoolOnly);
        assert_eq!(p24_pool.is_ok(), ok_pool, "PcPacked24 pool id={id}");
        if let Ok(word) = p24_pool {
            assert_eq!(PcPacked24::decode(word, PcSlotPolicy::PoolOnly), Ok((0xAB, id)));
        }
        let p24_fb = PcPacked24::encode(0xCD, id, PcSlotPolicy::PoolOrFallback);
        assert_eq!(p24_fb.is_ok(), ok_fb, "PcPacked24 fb id={id}");
        if let Ok(word) = p24_fb {
            assert_eq!(
                PcPacked24::decode(word, PcSlotPolicy::PoolOrFallback),
                Ok((0xCD, id))
            );
        }

        let p20_pool = PcPacked20::encode(0x0F5A, id, PcSlotPolicy::PoolOnly);
        assert_eq!(p20_pool.is_ok(), ok_pool, "PcPacked20 pool id={id}");
        if let Ok(word) = p20_pool {
            assert_eq!(PcPacked20::decode(word, PcSlotPolicy::PoolOnly), Ok((0x0F5A, id)));
        }
        let p20_fb = PcPacked20::encode(0x0ABC, id, PcSlotPolicy::PoolOrFallback);
        assert_eq!(p20_fb.is_ok(), ok_fb, "PcPacked20 fb id={id}");
        if let Ok(word) = p20_fb {
            assert_eq!(
                PcPacked20::decode(word, PcSlotPolicy::PoolOrFallback),
                Ok((0x0ABC, id))
            );
        }

        let mesh = PcMeshRootRecord::new(
            id,
            0x0010_0040,
            PcMeshRootRecord::FLAG_4DA1140,
            PcSlotPolicy::PoolOnly,
        );
        assert_eq!(mesh.is_ok(), ok_pool, "PcMeshRootRecord id={id}");
        if let Ok(rec) = mesh {
            let words = rec.to_words();
            assert_eq!(PcMeshRootRecord::from_words(words, PcSlotPolicy::PoolOnly), Ok(rec));
        }

        let aux = PcAuxIdRecord::new(id, 0xBEEF, PcSlotPolicy::PoolOnly);
        assert_eq!(aux.is_ok(), ok_pool, "PcAuxIdRecord id={id}");
        if let Ok(rec) = aux {
            let words = rec.to_words();
            assert_eq!(PcAuxIdRecord::from_words(words, PcSlotPolicy::PoolOnly), Ok(rec));
        }

        let pair_hi = PcIdPair64::encode(id, PC_PERSISTENT_POOL_START, PcSlotPolicy::PoolOnly);
        let pair_lo = PcIdPair64::encode(PC_PERSISTENT_POOL_START, id, PcSlotPolicy::PoolOnly);
        assert_eq!(pair_hi.is_ok(), ok_pool, "PcIdPair64 hi id={id}");
        assert_eq!(pair_lo.is_ok(), ok_pool, "PcIdPair64 lo id={id}");
        if let Ok(packed) = pair_hi {
            assert_eq!(
                PcIdPair64::decode(packed, PcSlotPolicy::PoolOnly),
                Ok((id, PC_PERSISTENT_POOL_START))
            );
        }
        if let Ok(packed) = pair_lo {
            assert_eq!(
                PcIdPair64::decode(packed, PcSlotPolicy::PoolOnly),
                Ok((PC_PERSISTENT_POOL_START, id))
            );
        }

        let flagged = PcBit31FlaggedId::new(id, true, PcSlotPolicy::PoolOnly);
        assert_eq!(flagged.is_ok(), ok_pool, "PcBit31FlaggedId id={id}");
        if let Ok(f) = flagged {
            assert_eq!(
                PcBit31FlaggedId::decode(f.encode(), PcSlotPolicy::PoolOnly),
                Ok(f)
            );
        }

        let handle = PcViewHandle::new_heap(id, 0, PcViewKind::TextureSrv, 7, PcSlotPolicy::PoolOnly);
        assert_eq!(handle.is_ok(), ok_pool, "PcViewHandle pool id={id}");
        if let Ok(h) = handle {
            assert_eq!(h.checked_id(PcViewKind::TextureSrv, 7), Ok(id));
        }
    }

    assert_eq!(
        PcPacked20::encode(0x1000, PC_PERSISTENT_POOL_START, PcSlotPolicy::PoolOnly),
        Err(PcAbiError::TagOutOfRange {
            tag: 0x1000,
            bits: 12
        })
    );
    assert_eq!(
        PcPacked20::decode((1u32 << 20) | 1_000_000, PcSlotPolicy::PoolOrFallback),
        Err(PcAbiError::ViewIdOutOfRange { id: 1_000_000 })
    );
    assert_eq!(
        PcPacked24::decode((0x5Au32 << 24) | 1_048_575, PcSlotPolicy::PoolOrFallback),
        Err(PcAbiError::ViewIdOutOfRange { id: 1_048_575 })
    );
    assert_eq!(
        PcPacked24::decode((0x5Au32 << 24) | PC_SLOT_NVAPI_OP98_MARKER_UAV, PcSlotPolicy::PoolOrFallback),
        Err(PcAbiError::ReservedViewSlot {
            id: PC_SLOT_NVAPI_OP98_MARKER_UAV
        })
    );
    assert_eq!(
        PcAuxIdRecord::from_words([PC_PERSISTENT_POOL_START, 0x0001_BEEF], PcSlotPolicy::PoolOnly),
        Err(PcAbiError::NonZeroPadding { pad: 1 })
    );
}

#[test]
fn old_10bit_and_16bit_encodings_collide_while_widened_records_roundtrip_cleanly() {
    let legacy_a = PcMeshRootRecord::legacy_10bit_collision_word(1_024, 0);
    let legacy_b = PcMeshRootRecord::legacy_10bit_collision_word(0, 16);
    assert_eq!(legacy_a, 0x400);
    assert_eq!(legacy_a, legacy_b);

    let wide_a = PcMeshRootRecord::new(
        PC_PERSISTENT_POOL_START + 1_024,
        0,
        PcMeshRootRecord::FLAG_4DA1140,
        PcSlotPolicy::PoolOnly,
    )
    .unwrap();
    let wide_b = PcMeshRootRecord::new(
        PC_PERSISTENT_POOL_START,
        16,
        PcMeshRootRecord::FLAG_4DA1140,
        PcSlotPolicy::PoolOnly,
    )
    .unwrap();
    let wide_max = PcMeshRootRecord::new(
        PC_TRANSIENT_POOL_END - 1,
        0xFFFF_FFF0,
        PcMeshRootRecord::FLAG_4DA1140 | (5u32 << PcMeshRootRecord::FLAG_4DA1150_SHIFT),
        PcSlotPolicy::PoolOnly,
    )
    .unwrap();
    assert_ne!(wide_a.to_words(), wide_b.to_words());
    assert_eq!(
        PcMeshRootRecord::from_words(wide_a.to_words(), PcSlotPolicy::PoolOnly),
        Ok(wide_a)
    );
    assert_eq!(
        PcMeshRootRecord::from_words(wide_b.to_words(), PcSlotPolicy::PoolOnly),
        Ok(wide_b)
    );
    assert_eq!(
        PcMeshRootRecord::from_words(wide_max.to_words(), PcSlotPolicy::PoolOnly),
        Ok(wide_max)
    );

    assert_eq!(
        PcAuxIdRecord::legacy_16bit_bextr_word(65_536, 0x1234),
        PcAuxIdRecord::legacy_16bit_bextr_word(0, 0x1234)
    );
    let aux_lo = PcAuxIdRecord::new(PC_PERSISTENT_POOL_START, 0x1234, PcSlotPolicy::PoolOnly).unwrap();
    let aux_hi =
        PcAuxIdRecord::new(PC_PERSISTENT_POOL_START + 65_536, 0x1234, PcSlotPolicy::PoolOnly).unwrap();
    let aux_max =
        PcAuxIdRecord::new(PC_TRANSIENT_POOL_END - 1, 0xFFFF, PcSlotPolicy::PoolOnly).unwrap();
    assert_ne!(aux_lo.to_words(), aux_hi.to_words());
    assert_eq!(
        PcAuxIdRecord::from_words(aux_lo.to_words(), PcSlotPolicy::PoolOnly),
        Ok(aux_lo)
    );
    assert_eq!(
        PcAuxIdRecord::from_words(aux_hi.to_words(), PcSlotPolicy::PoolOnly),
        Ok(aux_hi)
    );
    assert_eq!(
        PcAuxIdRecord::from_words(aux_max.to_words(), PcSlotPolicy::PoolOnly),
        Ok(aux_max)
    );
}

#[test]
fn view_handle_and_cb_slice_reject_stale_wrong_kind_reserved_bits_and_cpu_slices() {
    assert!(PcViewHandle::ABSENT.is_absent());
    assert_eq!(PcViewHandle::from_raw(0), Err(PcAbiError::AbsentHandle));
    assert_eq!(
        PcViewHandle::ABSENT.checked_id(PcViewKind::TextureSrv, 1),
        Err(PcAbiError::AbsentHandle)
    );

    let raw_id = PC_PERSISTENT_POOL_START + 42_000;
    let raw_h = PcViewHandle::new_heap(raw_id, 3, PcViewKind::RawSrv, 99, PcSlotPolicy::PoolOnly)
        .expect("valid raw srv handle");
    assert_eq!(raw_h.generation(), 99);
    assert_eq!(raw_h.raw_prefix_dwords(), 3);
    assert_eq!(raw_h.kind(), Ok(PcViewKind::RawSrv));
    assert_eq!(raw_h.checked_id(PcViewKind::RawSrv, 99), Ok(raw_id));

    // Role-specific policy check distinguishes PersistentOnly vs TransientOnly.
    assert_eq!(
        raw_h.checked_id_for_policy(
            PcViewKind::RawSrv,
            PcSlotPolicy::PersistentOnly,
            99,
            PcCutMode::Cuts1To2
        ),
        Ok(raw_id)
    );
    assert_eq!(
        raw_h.checked_id_for_policy(
            PcViewKind::RawSrv,
            PcSlotPolicy::TransientOnly,
            99,
            PcCutMode::Cuts1To2
        ),
        Err(PcAbiError::ReservedViewSlot { id: raw_id })
    );

    assert_eq!(
        raw_h.checked_id(PcViewKind::RawSrv, 100),
        Err(PcAbiError::StaleGeneration {
            handle_gen: 99,
            live_gen: 100
        })
    );
    assert_eq!(
        raw_h.checked_id(PcViewKind::RawSrv, 0),
        Err(PcAbiError::StaleGeneration {
            handle_gen: 99,
            live_gen: 0
        })
    );
    assert_eq!(
        raw_h.checked_id(PcViewKind::TextureSrv, 99),
        Err(PcAbiError::WrongViewKind {
            expected: PcViewKind::TextureSrv,
            actual: PcViewKind::RawSrv,
        })
    );

    let bad_reserved = raw_h.raw() | (1u64 << 26);
    assert_eq!(
        PcViewHandle::from_raw(bad_reserved),
        Err(PcAbiError::NonZeroReservedBits { bits: 1 })
    );
    assert_eq!(
        PcViewHandle(bad_reserved).checked_id(PcViewKind::RawSrv, 99),
        Err(PcAbiError::NonZeroReservedBits { bits: 1 })
    );

    assert_eq!(
        PcViewHandle::new_heap(
            PC_PERSISTENT_POOL_START,
            1,
            PcViewKind::TextureSrv,
            1,
            PcSlotPolicy::PoolOnly
        ),
        Err(PcAbiError::InvalidRawPrefix {
            prefix: 1,
            kind: PcViewKind::TextureSrv,
        })
    );
    assert_eq!(
        PcViewHandle::new_heap(
            PC_PERSISTENT_POOL_START,
            4,
            PcViewKind::RawSrv,
            1,
            PcSlotPolicy::PoolOnly
        ),
        Err(PcAbiError::RawPrefixOutOfRange { prefix: 4 })
    );
    assert_eq!(
        PcViewHandle::new_heap(
            PC_PERSISTENT_POOL_START,
            0,
            PcViewKind::TextureSrv,
            0,
            PcSlotPolicy::PoolOnly
        ),
        Err(PcAbiError::ZeroGeneration)
    );

    let slice = PcCbSlice::new(777, 5, 512, 1_024).expect("valid cb slice");
    let slice_handle = slice.to_handle().expect("slice handle");
    assert_eq!(slice_handle.kind(), Ok(PcViewKind::CpuCbSlice));
    assert_eq!(slice_handle.checked_cb_slice_token(5), Ok(777));
    assert_eq!(
        slice_handle.checked_cb_slice_token(6),
        Err(PcAbiError::StaleGeneration {
            handle_gen: 5,
            live_gen: 6
        })
    );
    assert_eq!(
        slice_handle.checked_id(PcViewKind::TextureSrv, 5),
        Err(PcAbiError::CpuSliceNotHeapView)
    );
    assert_eq!(
        slice_handle.checked_id(PcViewKind::CpuCbSlice, 5),
        Err(PcAbiError::CpuSliceNotHeapView)
    );
    assert_eq!(
        PcCbSlice::new(1, 1, 128, 256),
        Err(PcAbiError::CbSliceUnaligned { byte_offset: 128 })
    );
    assert_eq!(
        PcCbSlice::new(1, 1, 0, PC_CBV_MAX_BYTES + 1),
        Err(PcAbiError::CbSliceOutOfBounds {
            byte_offset: 0,
            byte_len: PC_CBV_MAX_BYTES + 1,
        })
    );
}

#[test]
fn typed_default_base_and_extended_catalogs_validate_strictly() {
    let base_slots: Vec<u32> = PC_TYPED_DEFAULTS.iter().map(|e| e.slot).collect();
    assert_eq!(base_slots, (999_748..999_768).collect::<Vec<u32>>());
    assert_eq!(
        (
            PC_TYPED_DEFAULT_START,
            PC_TYPED_DEFAULT_END,
            PC_TYPED_DEFAULT_COUNT
        ),
        (999_748, 999_768, 20)
    );
    let ext_slots: Vec<u32> = PC_TYPED_DEFAULTS_EXTENDED.iter().map(|e| e.slot).collect();
    assert_eq!(
        ext_slots,
        (PC_TYPED_DEFAULT_EXT_START..PC_TYPED_DEFAULT_EXT_END).collect::<Vec<u32>>()
    );
    const { assert!(PC_TYPED_DEFAULT_EXT_END <= PC_SLOT_LOOP_REPORT_UAV) };

    let base_views: BTreeSet<PcTypedView> = PC_TYPED_DEFAULTS.iter().map(|e| e.view).collect();
    assert_eq!(base_views.len(), 15);
    let tex2d = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture2D);
    assert_eq!(typed_default_slot(tex2d, PcTypedDefaultRole::Null), Some(999_749));

    for &view in &base_views {
        let null = typed_default_slot(view, PcTypedDefaultRole::Null).unwrap();
        assert_eq!(typed_default_at(null).unwrap().view, view);
        let sink = typed_default_slot(view, PcTypedDefaultRole::WritableSink);
        assert_eq!(sink.is_some(), view.is_uav(), "{view:?}");
        for word in [Some(null), sink].into_iter().flatten() {
            assert_eq!(validate_typed_gpu_view_word(word, view), Ok(word));
            assert!(is_valid_typed_default_for_kind(word, view));
            for &other in base_views.iter().filter(|other| **other != view) {
                assert_eq!(
                    validate_typed_gpu_view_word(word, other),
                    Err(PcAbiError::WrongTypedDefault {
                        id: word,
                        expected: other,
                        actual: view
                    })
                );
                assert!(!is_valid_typed_default_for_kind(word, other));
            }
        }
        // PC persistent and transient pool slots accepted in Cuts 1–2;
        // fixed globals require exact kind/shape match; undeclared GlobalReserved rejected.
        for word in [PC_PERSISTENT_POOL_START, PC_TRANSIENT_POOL_START] {
            assert_eq!(validate_typed_gpu_view_word(word, view), Ok(word));
        }
        for undeclared in [PC_GLOBALS_GENERAL_START, PC_GLOBALS_GENERAL_END - 1] {
            assert_eq!(
                validate_typed_gpu_view_word(undeclared, view),
                Err(PcAbiError::UndeclaredGlobalSlot { id: undeclared }),
                "undeclared global {undeclared} as {view:?}"
            );
        }
        for rejected in [
            0,
            606_781,
            PC_SLOT_LEGACY_TITLE_CLAMP_NULL,
            PC_SLOT_LEGACY_HEAP_VIEW,
            PC_LEGACY_MEMORY_COPIES_START,
            PC_SLOT_INVALID_NULL_SRV,
            PC_SLOT_FALLBACK_CLASS_0,
            PC_SLOT_FALLBACK_CLASS_3,
            PC_TYPED_DEFAULT_EXT_END,
            PC_SLOT_LOOP_REPORT_UAV,
            PC_SLOT_MESH_REPORT_UAV,
            PC_SLOT_NVAPI_OP98_MARKER_UAV,
            PC_SLOT_PHYSICAL_END_CLAMP_NULL,
        ] {
            assert_eq!(
                validate_typed_gpu_view_word(rejected, view),
                Err(PcAbiError::ReservedViewSlot { id: rejected }),
                "slot {rejected} as {view:?}"
            );
        }
    }

    // Extended MS / array / integer typed default coverage.
    let ms = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture2DMS);
    let ms_array = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture2DMSArray);
    let t1d_arr = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture1DArray);
    let tbuf_uav = PcTypedView::new(PcViewKind::TypedUav, PcResourceShape::BufferTyped);
    let t2d_arr_uav = PcTypedView::new(PcViewKind::TextureUav, PcResourceShape::Texture2DArray);

    let ms_slot =
        extended_typed_default_slot(ms, PcComponentType::F32, PcTypedDefaultRole::Null).unwrap();
    let ms_arr_slot =
        extended_typed_default_slot(ms_array, PcComponentType::F32, PcTypedDefaultRole::Null)
            .unwrap();
    let t1d_arr_slot =
        extended_typed_default_slot(t1d_arr, PcComponentType::F32, PcTypedDefaultRole::Null)
            .unwrap();
    let tbuf_u32_sink = extended_typed_default_slot(
        tbuf_uav,
        PcComponentType::U32,
        PcTypedDefaultRole::WritableSink,
    )
    .unwrap();
    let tbuf_i32_sink = extended_typed_default_slot(
        tbuf_uav,
        PcComponentType::I32,
        PcTypedDefaultRole::WritableSink,
    )
    .unwrap();
    let t2d_arr_sink = extended_typed_default_slot(
        t2d_arr_uav,
        PcComponentType::None,
        PcTypedDefaultRole::WritableSink,
    )
    .unwrap();

    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            ms_slot,
            ms,
            PcComponentType::F32,
            PcCutMode::Cuts1To2
        ),
        Ok(ms_slot)
    );
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            ms_arr_slot,
            ms_array,
            PcComponentType::F32,
            PcCutMode::Cuts1To2
        ),
        Ok(ms_arr_slot)
    );
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            t1d_arr_slot,
            t1d_arr,
            PcComponentType::F32,
            PcCutMode::Cuts1To2
        ),
        Ok(t1d_arr_slot)
    );
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            t2d_arr_sink,
            t2d_arr_uav,
            PcComponentType::None,
            PcCutMode::Cuts1To2
        ),
        Ok(t2d_arr_sink)
    );
    // Component class mismatch on same view kind is rejected explicitly.
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            tbuf_u32_sink,
            tbuf_uav,
            PcComponentType::I32,
            PcCutMode::Cuts1To2
        ),
        Err(PcAbiError::WrongTypedDefaultComponent {
            id: tbuf_u32_sink,
            expected: PcComponentType::I32,
            actual: PcComponentType::U32,
        })
    );
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(
            tbuf_i32_sink,
            tbuf_uav,
            PcComponentType::I32,
            PcCutMode::Cuts1To2
        ),
        Ok(tbuf_i32_sink)
    );
    // Cut 3 opens slot 1..607_808 for persistent typed views, while keeping 0 invalid.
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(1, tex2d, PcComponentType::None, PcCutMode::Cut3Final),
        Ok(1)
    );
    assert_eq!(
        validate_typed_gpu_view_word_in_mode(0, tex2d, PcComponentType::None, PcCutMode::Cut3Final),
        Err(PcAbiError::ReservedViewSlot { id: 0 })
    );

    // P1-1: Exact kind enforcement on fixed globals + rejection of undeclared GlobalReserved.
    let plane_view = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture2DArray);
    let raw_srv = PcTypedView::new(PcViewKind::RawSrv, PcResourceShape::BufferRaw);
    let raw_uav = PcTypedView::new(PcViewKind::RawUav, PcResourceShape::BufferRaw);
    let rtas_view = PcTypedView::new(PcViewKind::Rtas, PcResourceShape::AccelerationStructure);

    assert_eq!(fixed_global_view(PC_GLOBAL_PLANES_START), Some(plane_view));
    assert_eq!(fixed_global_view(PC_GLOBAL_PLANES_END - 1), Some(plane_view));
    assert_eq!(fixed_global_view(PC_SLOT_GLOBAL_STRIDE_SRV), Some(raw_srv));
    assert_eq!(fixed_global_view(PC_SLOT_GLOBAL_SHIFT_SRV), Some(raw_srv));
    assert_eq!(fixed_global_view(PC_SLOT_GLOBAL_DIRECTORY_SRV), Some(raw_srv));
    assert_eq!(fixed_global_view(PC_SLOT_GLOBAL_FAULT_UAV), Some(raw_uav));
    assert_eq!(fixed_global_view(PC_GLOBALS_GENERAL_START), None);
    assert_eq!(fixed_global_view(PC_GLOBALS_GENERAL_END - 1), None);

    // Matching fixed global views succeed.
    assert_eq!(validate_typed_gpu_view_word(PC_GLOBAL_PLANES_START, plane_view), Ok(PC_GLOBAL_PLANES_START));
    assert_eq!(validate_typed_gpu_view_word(PC_SLOT_GLOBAL_STRIDE_SRV, raw_srv), Ok(PC_SLOT_GLOBAL_STRIDE_SRV));
    assert_eq!(validate_typed_gpu_view_word(PC_SLOT_GLOBAL_SHIFT_SRV, raw_srv), Ok(PC_SLOT_GLOBAL_SHIFT_SRV));
    assert_eq!(validate_typed_gpu_view_word(PC_SLOT_GLOBAL_DIRECTORY_SRV, raw_srv), Ok(PC_SLOT_GLOBAL_DIRECTORY_SRV));
    assert_eq!(validate_typed_gpu_view_word(PC_SLOT_GLOBAL_FAULT_UAV, raw_uav), Ok(PC_SLOT_GLOBAL_FAULT_UAV));

    // Mismatched fixed global views MUST fail with WrongGlobalView.
    assert_eq!(
        validate_typed_gpu_view_word(PC_SLOT_GLOBAL_FAULT_UAV, rtas_view),
        Err(PcAbiError::WrongGlobalView {
            id: PC_SLOT_GLOBAL_FAULT_UAV,
            expected: rtas_view,
            actual: raw_uav,
        })
    );
    assert_eq!(
        validate_typed_gpu_view_word(PC_SLOT_GLOBAL_STRIDE_SRV, raw_uav),
        Err(PcAbiError::WrongGlobalView {
            id: PC_SLOT_GLOBAL_STRIDE_SRV,
            expected: raw_uav,
            actual: raw_srv,
        })
    );
    assert_eq!(
        validate_typed_gpu_view_word(PC_GLOBAL_PLANES_START, tex2d),
        Err(PcAbiError::WrongGlobalView {
            id: PC_GLOBAL_PLANES_START,
            expected: tex2d,
            actual: plane_view,
        })
    );
    assert_eq!(
        validate_typed_gpu_view_word(995_908, raw_srv),
        Err(PcAbiError::UndeclaredGlobalSlot { id: 995_908 })
    );
    assert_eq!(
        validate_view_id(995_908, PcSlotPolicy::GlobalOnly),
        Err(PcAbiError::UndeclaredGlobalSlot { id: 995_908 })
    );
    assert_eq!(
        PcViewHandle::new_heap(
            PC_SLOT_GLOBAL_FAULT_UAV,
            0,
            PcViewKind::Rtas,
            1,
            PcSlotPolicy::GlobalOnly
        ),
        Err(PcAbiError::WrongViewKind {
            expected: PcViewKind::RawUav,
            actual: PcViewKind::Rtas,
        })
    );
    assert_eq!(
        PcViewHandle::new_heap(
            995_908,
            0,
            PcViewKind::RawSrv,
            1,
            PcSlotPolicy::GlobalOnly
        ),
        Err(PcAbiError::UndeclaredGlobalSlot { id: 995_908 })
    );
}

#[test]
fn program_layout_is_deterministic_enforces_inline_8_and_b5_addressing() {
    let mut specs = Vec::new();
    for sem in 0..10u32 {
        specs.push(make_spec(sem, 0, 100 + sem, PcResourceShape::Texture2D, true));
    }
    specs.push(make_spec(20, 0, 200, PcResourceShape::BufferStructured, false));
    specs.push(make_spec(21, 0, 201, PcResourceShape::BufferRaw, false));

    let forward = PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 1, specs.clone())
        .expect("forward build");
    let mut reversed = specs;
    reversed.reverse();
    let backward = PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 1, reversed)
        .expect("reversed build");

    assert_eq!(forward, backward);
    assert_eq!(forward.schema_hash, backward.schema_hash);
    assert_eq!(forward.inline_count, 8);
    assert_eq!(forward.pass_id_block_dwords, 4);
    assert_eq!(forward.pass_id_block_rows, 1);

    for sem in 0..8u32 {
        assert_eq!(
            forward.lookup(sem, 0),
            Some(PcBindingLocation::InlineRoot { dword: sem as u8 })
        );
    }
    for (index, sem) in [8u32, 9, 20, 21].into_iter().enumerate() {
        assert_eq!(
            forward.lookup(sem, 0),
            Some(PcBindingLocation::PassIdBlock(PcPassBlockAddr {
                index: index as u32,
                row: index as u32 / 4,
                component: (index % 4) as u8,
            }))
        );
    }

    for k in [0u32, 1, 2, 3, 4, 7, 8, 16_383] {
        let addr = PcPassBlockAddr::from_index(k).expect("within 4096 uint4 rows");
        assert_eq!(addr.row, k >> 2);
        assert_eq!(addr.component, (k & 3) as u8);
    }
    assert_eq!(
        PcPassBlockAddr::from_index(16_384),
        Err(PcAbiError::PassIdBlockOverflow { index: 16_384 })
    );

    let dup = vec![
        make_spec(5, 0, 10, PcResourceShape::Texture2D, true),
        make_spec(5, 0, 11, PcResourceShape::BufferRaw, true),
    ];
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Graphics, PcStage::Ps, 0, dup),
        Err(PcAbiError::DuplicateStageBinding {
            stage: PcStage::Ps,
            semantic_id: 5,
            array_element: 0,
        })
    );
}

#[test]
fn contiguous_dynamic_array_ranges_never_interleave_and_reject_holes_splits_and_overflow() {
    // 1. Single-stage 4-element dynamic array with per-element indexed metadata blocks
    //    (P1-2: count IDs + count * active_meta_fields DWORDs = 4 + 4*4 = 20 DWORDs).
    let meta_needs = PcBindingMetadataNeeds {
        byte_length: true,
        stride: true,
        raw_bias: true,
        validity_word: true,
    };
    let mut single_specs = Vec::new();
    for elem in [3u32, 1, 0, 2] {
        let mut s = make_spec(10, elem, 100, PcResourceShape::BufferRaw, false);
        s.metadata = meta_needs;
        single_specs.push(s);
    }
    let cs = PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 7, single_specs)
        .expect("single-stage dynamic array");
    assert_eq!(cs.inline_count, 0);
    assert_eq!(cs.array_ranges.len(), 1);
    let r = &cs.array_ranges[0];
    assert_eq!(r.base.index, 0);
    assert_eq!(r.count, 4);
    assert_eq!(r.total_dwords(), 20);
    // Metadata base blocks immediately follow the contiguous [0..4) IDs:
    // byte_length=[4..8), stride=[8..12), raw_bias=[12..16), validity_word=[16..20).
    assert_eq!(length_index(r.metadata.byte_length), 4);
    assert_eq!(r.metadata.stride.unwrap().index, 8);
    assert_eq!(r.raw_bias_base().unwrap().index, 12);
    assert_eq!(r.metadata.validity_word.unwrap().index, 16);
    let mut used_b5 = BTreeSet::new();
    for i in 0..4u32 {
        let id_addr = r.element_addr(i).unwrap();
        assert_eq!(id_addr.index, i);
        assert!(used_b5.insert(id_addr.index));
        assert_eq!(
            cs.lookup(10, i),
            Some(PcBindingLocation::PassIdBlock(id_addr))
        );
        let elem_meta = cs.metadata_for(10, i).unwrap();
        assert_eq!(Some(elem_meta), r.element_metadata(i));
        assert_eq!(length_index(elem_meta.byte_length), 4 + i);
        assert_eq!(elem_meta.stride.unwrap().index, 8 + i);
        let bias = PcPassBlockAddr::from_index(12 + i).unwrap();
        assert_eq!(elem_meta.raw_bias, Some(PcBindingLocation::PassIdBlock(bias)));
        assert_eq!(elem_meta.validity_word.unwrap().index, 16 + i);
        assert!(used_b5.insert(length_index(elem_meta.byte_length)));
        assert!(used_b5.insert(elem_meta.stride.unwrap().index));
        assert!(used_b5.insert(bias.index));
        assert!(used_b5.insert(elem_meta.validity_word.unwrap().index));
    }
    assert_eq!(used_b5.len(), 20);
    assert_eq!(r.element_addr(4), None);
    assert_eq!(r.element_metadata(4), None);
    assert_eq!(cs.pass_id_block_dwords, 20);
    assert_eq!(cs.pass_id_block_rows, 5);

    // 2. Two-stage conflicting dynamic arrays for the SAME semantic_id=42 MUST get
    //    two disjoint contiguous ranges in b5 — NEVER interleaved by array_element!
    let vs_arr: Vec<PcBindingSpec> = (0..3u32)
        .map(|i| make_spec(42, i, 100, PcResourceShape::BufferStructured, false))
        .collect();
    let ps_arr: Vec<PcBindingSpec> = (0..3u32)
        .map(|i| make_spec(42, i, 200, PcResourceShape::Texture2D, false))
        .collect();
    let vs = PcProgramLayout::build(PcPipelineFamily::Graphics, PcStage::Vs, 9, vs_arr).unwrap();
    let ps = PcProgramLayout::build(PcPipelineFamily::Graphics, PcStage::Ps, 9, ps_arr).unwrap();

    let linked_vp = PcPassLayout::link(PcPipelineFamily::Graphics, 9, &[vs.clone(), ps.clone()])
        .expect("link vs+ps conflicting arrays");
    let linked_pv = PcPassLayout::link(PcPipelineFamily::Graphics, 9, &[ps, vs])
        .expect("link ps+vs conflicting arrays");
    assert_eq!(linked_vp, linked_pv);
    assert_eq!(linked_vp.link_hash, linked_pv.link_hash);
    assert_eq!(linked_vp.array_ranges.len(), 2);

    let vs_range = linked_vp.array_range_for(PcStage::Vs, 42).unwrap();
    let ps_range = linked_vp.array_range_for(PcStage::Ps, 42).unwrap();
    assert_eq!(vs_range.base.index, 0);
    assert_eq!(vs_range.count, 3);
    assert_eq!(ps_range.base.index, 3);
    assert_eq!(ps_range.count, 3);
    for i in 0..3u32 {
        assert_eq!(
            linked_vp.location_for(PcStage::Vs, 42, i),
            Some(PcBindingLocation::PassIdBlock(
                PcPassBlockAddr::from_index(i).unwrap()
            ))
        );
        assert_eq!(
            linked_vp.location_for(PcStage::Ps, 42, i),
            Some(PcBindingLocation::PassIdBlock(
                PcPassBlockAddr::from_index(3 + i).unwrap()
            ))
        );
    }

    // 2b. P1-3: Stage array extent mismatch (VS[2] vs PS[4] on identical producer) MUST NOT
    //     widen VS to 4 elements — allocate disjoint stage-scoped contiguous ranges instead!
    let vs_ext2_specs: Vec<PcBindingSpec> = (0..2u32)
        .map(|i| {
            let mut s = make_spec(77, i, 700, PcResourceShape::BufferRaw, false);
            s.metadata.byte_length = true;
            s
        })
        .collect();
    let ps_ext4_specs: Vec<PcBindingSpec> = (0..4u32)
        .map(|i| {
            let mut s = make_spec(77, i, 700, PcResourceShape::BufferRaw, false);
            s.metadata.byte_length = true;
            s
        })
        .collect();
    let vs_ext2 =
        PcProgramLayout::build(PcPipelineFamily::Graphics, PcStage::Vs, 11, vs_ext2_specs).unwrap();
    let ps_ext4 =
        PcProgramLayout::build(PcPipelineFamily::Graphics, PcStage::Ps, 11, ps_ext4_specs).unwrap();
    let linked_ext_a =
        PcPassLayout::link(PcPipelineFamily::Graphics, 11, &[vs_ext2.clone(), ps_ext4.clone()])
            .expect("link VS[2] + PS[4]");
    let linked_ext_b =
        PcPassLayout::link(PcPipelineFamily::Graphics, 11, &[ps_ext4, vs_ext2])
            .expect("link PS[4] + VS[2]");
    assert_eq!(linked_ext_a, linked_ext_b);
    assert_eq!(linked_ext_a.link_hash, linked_ext_b.link_hash);
    assert_eq!(linked_ext_a.array_ranges.len(), 2);

    let r_vs = linked_ext_a.array_range_for(PcStage::Vs, 77).unwrap();
    let r_ps = linked_ext_a.array_range_for(PcStage::Ps, 77).unwrap();
    assert_eq!(r_vs.stages, vec![PcStage::Vs]);
    assert_eq!(r_vs.count, 2);
    assert_eq!(r_vs.total_dwords(), 4);
    assert_eq!(r_vs.base.index, 0);
    assert_eq!(length_index(r_vs.metadata.byte_length), 2);
    assert_eq!(r_vs.element_addr(2), None);
    assert_eq!(r_vs.element_addr(3), None);
    assert_eq!(linked_ext_a.location_for(PcStage::Vs, 77, 2), None);
    assert_eq!(linked_ext_a.location_for(PcStage::Vs, 77, 3), None);

    assert_eq!(r_ps.stages, vec![PcStage::Ps]);
    assert_eq!(r_ps.count, 4);
    assert_eq!(r_ps.total_dwords(), 8);
    assert_eq!(r_ps.base.index, 4);
    assert_eq!(length_index(r_ps.metadata.byte_length), 8);
    for i in 0..4u32 {
        assert_eq!(
            linked_ext_a.location_for(PcStage::Ps, 77, i),
            Some(PcBindingLocation::PassIdBlock(
                PcPassBlockAddr::from_index(4 + i).unwrap()
            ))
        );
        assert_eq!(
            length_index(linked_ext_a.metadata_for(PcStage::Ps, 77, i).unwrap().byte_length),
            8 + i
        );
    }
    assert_eq!(linked_ext_a.pass_id_block_dwords, 12);

    // 3. Reject holes (missing element 1, or starting at element 1).
    let hole_mid = vec![
        make_spec(10, 0, 100, PcResourceShape::Texture2D, false),
        make_spec(10, 2, 100, PcResourceShape::Texture2D, false),
    ];
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, hole_mid),
        Err(PcAbiError::ArrayBindingHole {
            stage: Some(PcStage::Cs),
            semantic_id: 10,
            expected_element: 1,
            found_element: 2,
        })
    );
    let hole_zero = vec![make_spec(10, 1, 100, PcResourceShape::Texture2D, false)];
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, hole_zero),
        Err(PcAbiError::ArrayBindingHole {
            stage: Some(PcStage::Cs),
            semantic_id: 10,
            expected_element: 0,
            found_element: 1,
        })
    );

    // 4. Reject mixed inline (b4) + dynamic (b5) splits within a stage AND across stages.
    let mixed_in_stage = vec![
        make_spec(10, 0, 100, PcResourceShape::Texture2D, true),
        make_spec(10, 1, 100, PcResourceShape::Texture2D, false),
    ];
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, mixed_in_stage),
        Err(PcAbiError::MixedInlineDynamicArray {
            stage: Some(PcStage::Cs),
            semantic_id: 10,
        })
    );

    let vs_static_arr = PcProgramLayout::build(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        1,
        vec![
            make_spec(50, 0, 500, PcResourceShape::Texture2D, true),
            make_spec(50, 1, 500, PcResourceShape::Texture2D, true),
        ],
    )
    .unwrap();
    let ps_dyn_arr = PcProgramLayout::build(
        PcPipelineFamily::Graphics,
        PcStage::Ps,
        1,
        vec![
            make_spec(50, 0, 500, PcResourceShape::Texture2D, false),
            make_spec(50, 1, 500, PcResourceShape::Texture2D, false),
        ],
    )
    .unwrap();
    assert_eq!(
        PcPassLayout::link(PcPipelineFamily::Graphics, 1, &[vs_static_arr, ps_dyn_arr]),
        Err(PcAbiError::MixedInlineDynamicArray {
            stage: None,
            semantic_id: 50,
        })
    );

    // 5. Reject inconsistent producer descriptors within the same stage array.
    let inconsistent = vec![
        make_spec(10, 0, 100, PcResourceShape::Texture2D, false),
        make_spec(10, 1, 101, PcResourceShape::Texture2D, false),
    ];
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, inconsistent),
        Err(PcAbiError::InconsistentArrayProducer {
            stage: PcStage::Cs,
            semantic_id: 10,
            array_element: 1,
        })
    );

    // 6. Reject b5 overflow (> 16,384 DWORDs) — both raw IDs and indexed metadata overflow.
    let overflow_specs: Vec<PcBindingSpec> = (0..(PC_PASS_ID_BLOCK_MAX_DWORDS + 1))
        .map(|i| make_spec(99, i, 900, PcResourceShape::BufferRaw, false))
        .collect();
    assert_eq!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, overflow_specs),
        Err(PcAbiError::PassIdBlockOverflow {
            index: PC_PASS_ID_BLOCK_MAX_DWORDS,
        })
    );
    // 4,097 elements fit as raw IDs, but with 3 active metadata fields (4,097 * 4 = 16,388 > 16,384)
    // MUST fail with PassIdBlockOverflow!
    let meta_overflow_specs: Vec<PcBindingSpec> = (0..4_097u32)
        .map(|i| {
            let mut s = make_spec(98, i, 901, PcResourceShape::BufferRaw, false);
            s.metadata = PcBindingMetadataNeeds {
                byte_length: true,
                stride: true,
                raw_bias: true,
                validity_word: false,
            };
            s
        })
        .collect();
    assert!(matches!(
        PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, meta_overflow_specs),
        Err(PcAbiError::PassIdBlockOverflow { .. })
    ));
}

#[test]
fn explicit_access_flags_and_cbv_bank_spans_validate_and_merge_across_stages() {
    // Reject unaligned offset, unaligned length, > 65,536 byte span, and bank mismatch.
    assert_eq!(
        PcCbvBankSpan::new(PcCbvBank::FrameB0, 128, 256),
        Err(PcAbiError::CbSliceUnaligned { byte_offset: 128 })
    );
    assert_eq!(
        PcCbvBankSpan::new(PcCbvBank::ViewB1, 0, 128),
        Err(PcAbiError::CbBankSpanUnaligned {
            bank: PcCbvBank::ViewB1,
            byte_len: 128,
        })
    );
    assert_eq!(
        PcCbvBankSpan::new(PcCbvBank::PassB2, 256, PC_CBV_MAX_BYTES),
        Err(PcAbiError::CbSliceOutOfBounds {
            byte_offset: 256,
            byte_len: PC_CBV_MAX_BYTES,
        })
    );
    assert_eq!(
        PcCbvBankSpan::unused(PcCbvBank::FrameB0).union(PcCbvBankSpan::unused(PcCbvBank::ViewB1)),
        Err(PcAbiError::CbBankMismatch {
            expected: PcCbvBank::FrameB0,
            actual: PcCbvBank::ViewB1,
        })
    );
    // Reject unknown access flag bits.
    assert_eq!(
        PcAccessFlags::from_bits(1 << 31),
        Err(PcAbiError::UnknownAccessFlags { bits: 1 << 31 })
    );

    // Build VS + PS with disjoint CBV bank spans and access flags, plus RTAS + UAV bindings.
    let mut vs_banks = empty_cbv_banks();
    vs_banks[PcCbvBank::FrameB0.as_usize()] =
        PcCbvBankSpan::new(PcCbvBank::FrameB0, 0, 512).unwrap();
    vs_banks[PcCbvBank::ViewB1.as_usize()] =
        PcCbvBankSpan::new(PcCbvBank::ViewB1, 256, 1_024).unwrap();

    let mut ps_banks = empty_cbv_banks();
    ps_banks[PcCbvBank::FrameB0.as_usize()] =
        PcCbvBankSpan::new(PcCbvBank::FrameB0, 256, 1_024).unwrap();
    ps_banks[PcCbvBank::DrawMaterialB3.as_usize()] =
        PcCbvBankSpan::new(PcCbvBank::DrawMaterialB3, 0, 2_048).unwrap();

    let mut rtas_spec = make_spec(1, 0, 10, PcResourceShape::AccelerationStructure, true);
    rtas_spec.comp_type = PcComponentType::None;
    let mut uav_spec = make_spec(2, 0, 20, PcResourceShape::BufferRaw, true);
    uav_spec.access = PcResourceAccess::ReadWrite;

    let vs = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::RayQuery,
        PcStage::Vs,
        5,
        vec![rtas_spec],
        vs_banks,
        PcAccessFlags::USES_SIDE_SHIFT.union(PcAccessFlags::USES_LEGACY_MIRROR),
    )
    .unwrap();
    let ps = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::RayQuery,
        PcStage::Ps,
        5,
        vec![uav_spec],
        ps_banks,
        PcAccessFlags::USES_NVAPI_OP98
            .union(PcAccessFlags::USES_SIDE_STRIDE)
            .union(PcAccessFlags::USES_SIDE_DIRECTORY)
            .union(PcAccessFlags::USES_FAULT_UAV)
            .union(PcAccessFlags::USES_LOOP_REPORT)
            .union(PcAccessFlags::USES_MESH_REPORT)
            .union(PcAccessFlags::READS_RAYQUERY),
    )
    .unwrap();

    let linked = PcPassLayout::link(PcPipelineFamily::RayQuery, 5, &[vs, ps]).unwrap();

    // FrameB0 merged [0..512) U [256..1280) = [0..1280)
    assert_eq!(
        linked.cbv_bank(PcCbvBank::FrameB0),
        PcCbvBankSpan::new(PcCbvBank::FrameB0, 0, 1_280).unwrap()
    );
    assert_eq!(
        linked.cbv_bank(PcCbvBank::ViewB1),
        PcCbvBankSpan::new(PcCbvBank::ViewB1, 256, 1_024).unwrap()
    );
    assert_eq!(
        linked.cbv_bank(PcCbvBank::PassB2),
        PcCbvBankSpan::unused(PcCbvBank::PassB2)
    );
    assert_eq!(
        linked.cbv_bank(PcCbvBank::DrawMaterialB3),
        PcCbvBankSpan::new(PcCbvBank::DrawMaterialB3, 0, 2_048).unwrap()
    );

    // Every explicit flag materialized cleanly on PcPassAccessSummary.
    let s = linked.access_summary;
    assert!(s.uses_rtas);
    assert!(s.uses_nvapi_op98);
    assert!(s.uses_side_stride);
    assert!(s.uses_side_shift);
    assert!(s.uses_side_directory);
    assert!(s.uses_fault_uav);
    assert!(s.uses_legacy_mirror);
    assert!(s.uses_loop_report);
    assert!(s.uses_mesh_report);
    assert!(s.writes_uav);
    assert!(s.reads_rayquery);
    assert_eq!(s.to_flags(), linked.access_flags);
    assert_eq!(linked.access_flags.bits(), PcAccessFlags::ALL_MASK);
    assert!(s.needs_title_memory());
    assert!(s.needs_rtas_readiness());
    assert!(s.needs_side_tables());
    assert!(s.needs_diagnostics());
}

#[test]
fn golden_link_hash_is_order_independent_and_sensitive_to_every_contract_field() {
    let mut b0 = make_spec(1, 0, 10, PcResourceShape::BufferRaw, true);
    b0.metadata = PcBindingMetadataNeeds {
        byte_length: true,
        stride: false,
        raw_bias: true,
        validity_word: false,
    };
    let b1 = make_spec(2, 0, 20, PcResourceShape::BufferStructured, true);
    let b2 = make_spec(2, 0, 21, PcResourceShape::Texture2D, true);
    let arr_vs: Vec<PcBindingSpec> = (0..3u32)
        .map(|i| make_spec(30, i, 300, PcResourceShape::Texture2D, false))
        .collect();

    let mut banks = empty_cbv_banks();
    banks[PcCbvBank::PassB2.as_usize()] = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, 512).unwrap();

    // Forward order vs reversed specs & reversed stages MUST yield bit-for-bit identical link_hash.
    let mut vs_specs_fwd = vec![b0, b1];
    vs_specs_fwd.extend_from_slice(&arr_vs);
    let mut vs_specs_rev = vs_specs_fwd.clone();
    vs_specs_rev.reverse();

    let vs_fwd = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        3,
        vs_specs_fwd,
        banks,
        PcAccessFlags::USES_SIDE_SHIFT,
    )
    .unwrap();
    let vs_rev = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        3,
        vs_specs_rev,
        banks,
        PcAccessFlags::USES_SIDE_SHIFT,
    )
    .unwrap();
    let ps = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Ps,
        3,
        vec![b0, b2],
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .unwrap();

    let pass_a = PcPassLayout::link(PcPipelineFamily::Graphics, 3, &[vs_fwd.clone(), ps.clone()])
        .unwrap();
    let pass_b = PcPassLayout::link(PcPipelineFamily::Graphics, 3, &[ps.clone(), vs_rev]).unwrap();

    assert_eq!(pass_a, pass_b);
    assert_eq!(pass_a.link_hash, pass_b.link_hash);
    assert_ne!(pass_a.link_hash, [0u8; 32]);
    assert_eq!(pass_a.stages, vec![PcStage::Vs, PcStage::Ps]);
    // A shared producer's ID and metadata use b5 together.
    let id = Some(PcBindingLocation::PassIdBlock(PcPassBlockAddr::from_index(0).unwrap()));
    assert_eq!(pass_a.location_for(PcStage::Vs, 1, 0), id);
    assert_eq!(pass_a.location_for(PcStage::Ps, 1, 0), id);
    let meta = pass_a.metadata_for(PcStage::Vs, 1, 0).unwrap();
    assert!(meta.byte_length.is_some());
    assert!(meta.raw_bias.is_some());
    assert!(meta.stride.is_none());
    assert!(meta.validity_word.is_none());
    assert_eq!(pass_a.metadata_for(PcStage::Ps, 1, 0), Some(meta));

    // Mutating access flag changes link_hash.
    let vs_flag = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        3,
        vs_fwd.bindings.iter().map(|b| b.spec).collect(),
        banks,
        PcAccessFlags::USES_SIDE_SHIFT.union(PcAccessFlags::USES_NVAPI_OP98),
    )
    .unwrap();
    let pass_flag =
        PcPassLayout::link(PcPipelineFamily::Graphics, 3, &[vs_flag, ps.clone()]).unwrap();
    assert_ne!(pass_a.link_hash, pass_flag.link_hash);

    // Mutating CBV bank span changes link_hash.
    let mut banks2 = empty_cbv_banks();
    banks2[PcCbvBank::PassB2.as_usize()] = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, 768).unwrap();
    let vs_bank = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        3,
        vs_fwd.bindings.iter().map(|b| b.spec).collect(),
        banks2,
        PcAccessFlags::USES_SIDE_SHIFT,
    )
    .unwrap();
    let pass_bank = PcPassLayout::link(PcPipelineFamily::Graphics, 3, &[vs_bank, ps.clone()])
        .unwrap();
    assert_ne!(pass_a.link_hash, pass_bank.link_hash);

    // Error paths: duplicate stage, family mismatch, variant mismatch.
    assert_eq!(
        PcPassLayout::link(PcPipelineFamily::Graphics, 3, &[vs_fwd.clone(), vs_fwd.clone()]),
        Err(PcAbiError::DuplicateStageInPass { stage: PcStage::Vs })
    );
    assert_eq!(
        PcPassLayout::link(PcPipelineFamily::Mesh, 3, std::slice::from_ref(&vs_fwd)),
        Err(PcAbiError::PipelineFamilyMismatch {
            expected: PcPipelineFamily::Mesh,
            actual: PcPipelineFamily::Graphics,
        })
    );
    assert_eq!(
        PcPassLayout::link(PcPipelineFamily::Graphics, 4, &[vs_fwd]),
        Err(PcAbiError::PipelineVariantMismatch {
            expected: 4,
            actual: 3,
        })
    );
}

#[test]
fn identity_mode_gives_every_title_record_its_own_slot_and_moves_no_fixed_slot() {
    for (title_records, pool_start) in [
        (0, 607_808),
        (1, 607_808),
        (360_448, 607_808),
        (606_782, 607_808),
        (606_783, 606_784),
        (650_000, 650_001),
        (799_037, 799_038),
        (799_038, 799_039),
    ] {
        let mode = PcCutMode::identity(title_records).unwrap();
        assert_eq!((mode.title_records(), mode.persistent_pool_start()), (title_records, pool_start));
        for id in 0..PC_VIEW_HEAP_CAPACITY {
            let expected = if id < title_records {
                PcSlotRole::TitleIdentity
            } else if id < pool_start {
                PcSlotRole::TitleIdentityGuard
            } else if id < PC_PERSISTENT_POOL_END {
                PcSlotRole::PersistentPool
            } else {
                classify_view_slot(id, PcCutMode::Cuts1To2).unwrap()
            };
            assert_eq!(classify_view_slot(id, mode), Some(expected), "{id} of {title_records}");
        }
        assert_eq!(classify_view_slot(PC_VIEW_HEAP_CAPACITY, mode), None);
        for id in 0..PC_SAMPLER_HEAP_CAPACITY {
            assert_eq!(classify_sampler_slot(id, mode), classify_sampler_slot(id, PcCutMode::Cuts1To2), "{id}");
        }
    }
}

#[test]
fn identity_mode_refuses_records_that_reach_the_transient_ring() {
    for title_records in [799_039, 799_040, 1_000_000, 1_245_184, u32::MAX] {
        assert_eq!(
            PcCutMode::identity(title_records),
            Err(PcAbiError::TitleRecordsOutOfRange { title_records })
        );
        let forced = PcCutMode::Identity { title_records };
        for id in 0..PC_PERSISTENT_POOL_END {
            assert_ne!(classify_view_slot(id, forced), Some(PcSlotRole::PersistentPool), "{id} of {title_records}");
        }
    }
}

#[test]
fn identity_title_slots_are_readable_words_but_never_allocator_slots() {
    let mode = PcCutMode::identity(360_448).unwrap();
    let texture = PcTypedView::new(PcViewKind::TextureSrv, PcResourceShape::Texture2D);
    let word = |id, mode| validate_typed_gpu_view_word_in_mode(id, texture, PcComponentType::None, mode);
    let policies = [
        PcSlotPolicy::PoolOnly,
        PcSlotPolicy::PoolOrGlobal,
        PcSlotPolicy::PoolOrFallback,
        PcSlotPolicy::PersistentOnly,
        PcSlotPolicy::TransientOnly,
        PcSlotPolicy::GlobalOnly,
        PcSlotPolicy::LegacyMirrorOnly,
    ];
    for id in [0, 1, 360_447] {
        assert_eq!(word(id, mode), Ok(id));
        assert_eq!(validate_view_slot_role(id, PcSlotRole::TitleIdentity, mode), Ok(id));
        for policy in policies {
            assert_eq!(validate_view_id_in_mode(id, policy, mode), Err(PcAbiError::ReservedViewSlot { id }), "{policy:?}");
        }
    }
    for id in [360_448, 607_807] {
        assert_eq!(word(id, mode), Err(PcAbiError::ReservedViewSlot { id }));
        for policy in policies {
            assert_eq!(validate_view_id_in_mode(id, policy, mode), Err(PcAbiError::ReservedViewSlot { id }), "{policy:?}");
        }
    }
    assert_eq!(word(607_808, mode), Ok(607_808));
    assert_eq!(word(0, PcCutMode::Cuts1To2), Err(PcAbiError::ReservedViewSlot { id: 0 }));
}

#[test]
fn material_bindings_fill_one_record_and_leave_the_pass_block_to_the_rest() {
    let biased = |mut spec: PcBindingSpec| {
        spec.shape = PcResourceShape::BufferRaw;
        spec.metadata.raw_bias = true;
        spec
    };
    let writes = |mut spec: PcBindingSpec| {
        spec.access = PcResourceAccess::ReadWrite;
        spec
    };
    let texture = |semantic, producer| make_spec(semantic, 0, producer, PcResourceShape::Texture2D, true);
    let vs = PcProgramLayout::build(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        0,
        vec![biased(texture(30, 300)), texture(10, 100)],
    )
    .unwrap();
    let ps = PcProgramLayout::build(
        PcPipelineFamily::Graphics,
        PcStage::Ps,
        0,
        vec![
            texture(20, 200),
            biased(texture(30, 300)),
            texture(31, 310),
            biased(texture(32, 320)),
            writes(texture(33, 330)),
            make_spec(34, 0, 340, PcResourceShape::Texture2D, false),
            make_spec(35, 0, 350, PcResourceShape::Texture2D, true),
            make_spec(35, 1, 350, PcResourceShape::Texture2D, true),
        ],
    )
    .unwrap();
    let material: BTreeSet<u32> = (30..=35).collect();
    let link = |programs: &[PcProgramLayout]| {
        PcPassLayout::link_with_material(PcPipelineFamily::Graphics, 0, programs, &material).unwrap()
    };
    let pass = link(&[vs.clone(), ps.clone()]);
    assert_eq!(pass, link(&[ps.clone(), vs.clone()]));

    let record = PcMaterialHeader { payload_dwords: 5, ..PcMaterialHeader::default() };
    assert_eq!(pass.material, record);
    assert_eq!(record.total_dwords(), 3 + 1 + 2 * 2);
    assert_eq!(record.to_dwords(), [0, 5, 0]);
    let row = |dword| Some(PcBindingLocation::MaterialRow { dword });
    let bias = |stage, semantic| pass.metadata_for(stage, semantic, 0).unwrap().raw_bias;
    assert_eq!(pass.location_for(PcStage::Ps, 31, 0), row(5));
    for stage in [PcStage::Vs, PcStage::Ps] {
        assert_eq!((pass.location_for(stage, 30, 0), bias(stage, 30)), (row(3), row(4)));
    }
    assert_eq!((pass.location_for(PcStage::Ps, 32, 0), bias(PcStage::Ps, 32)), (row(6), row(7)));

    let in_record = |semantic, element| {
        matches!(pass.location_for(PcStage::Ps, semantic, element), Some(PcBindingLocation::MaterialRow { .. }))
    };
    for (semantic, element) in [(20, 0), (33, 0), (34, 0), (35, 0), (35, 1)] {
        assert!(pass.location_for(PcStage::Ps, semantic, element).is_some());
        assert!(!in_record(semantic, element), "{semantic}[{element}] is not one static read");
    }

    let plain = PcPassLayout::link(PcPipelineFamily::Graphics, 0, &[vs, ps]).unwrap();
    assert_eq!(plain.material, PcMaterialHeader::default());
    assert_ne!(plain.link_hash, pass.link_hash);
    assert!(plain.bindings.iter().all(|b| !matches!(b.location, PcBindingLocation::MaterialRow { .. })));
}

#[test]
fn compute_binding_payloads_stay_together_in_b4_and_b5() {
    let specs = (0..6).map(|id| {
        let mut spec = make_spec(id, 0, id, PcResourceShape::BufferRaw, true);
        spec.metadata.byte_length = id != 2 && id != 4;
        spec.metadata.raw_bias = true;
        spec
    }).collect();
    let program = PcProgramLayout::build(PcPipelineFamily::Compute, PcStage::Cs, 0, specs).unwrap();
    let pass = PcPassLayout::link(PcPipelineFamily::Compute, 0, std::slice::from_ref(&program)).unwrap();
    assert_eq!((program.inline_count, pass.inline_count), (8, 8));
    let inline = |dword| PcBindingLocation::InlineRoot { dword };
    let block = |index| PcBindingLocation::PassIdBlock(PcPassBlockAddr::from_index(index).unwrap());
    let expected = [
        (inline(0), Some(inline(2)), inline(1)),
        (inline(3), Some(inline(5)), inline(4)),
        (inline(6), None, inline(7)),
        (block(0), Some(block(1)), block(2)),
        (block(4), None, block(5)),
        (block(8), Some(block(9)), block(10)),
    ];
    for ((program, pass), want) in program.bindings.iter().zip(&pass.bindings).zip(expected) {
        assert_eq!((program.location, program.metadata.byte_length, program.metadata.raw_bias.unwrap()), want);
        assert_eq!((pass.location, pass.metadata.byte_length, pass.metadata.raw_bias.unwrap()), want);
    }
}

#[test]
fn raw_check_defaults_and_hybrid_resolve_by_runtime_and_family() {
    let default = PcRawCheck::from_setting(None, false);
    assert_eq!(default, DEFAULT_PC_RAW_CHECK);
    assert_eq!(PcTargetPolicy::at_start(None, false), PcTargetPolicy::NATIVE);
    assert_eq!(default.for_shader(PcPipelineFamily::Compute, 0x2bf9_1065_944b_cff4), PcRawCheck::G2);
    assert_eq!(default.for_shader(PcPipelineFamily::Compute, 0), PcRawCheck::Z1);
    assert_eq!(PcRawCheck::from_setting(Some("z1c5g2"), false), default);
    assert_eq!(PcRawCheck::from_setting(Some("loop_g1_g2"), false), PcRawCheck::LoopG1G2);
    assert_eq!(PcRawCheck::from_setting(None, true), PcRawCheck::G1);
    assert_eq!(PcRawCheck::from_setting(Some("g2"), true), PcRawCheck::G2);
    assert_eq!(PcRawCheck::from_setting(Some("g1"), false), PcRawCheck::G1);
    assert_eq!(PcRawCheck::from_setting(Some("z1"), false), PcRawCheck::Z1);
    let v5 = PcRawCheck::from_setting(Some("loopg1g2"), false);
    assert_eq!(v5.for_shader(PcPipelineFamily::Compute, 0x2bf9_1065_944b_cff4), PcRawCheck::LoopG1G2);
    assert_eq!(v5.for_site(true, false, 1, true), PcRawCheck::G2);
    assert_eq!(v5.for_site(true, true, 4, true), PcRawCheck::G1);
    assert_eq!(v5.for_site(false, false, 1, true), PcRawCheck::G1);
    let hybrid = PcRawCheck::from_setting(Some("hybrid"), false);
    assert_eq!(hybrid.for_family(PcPipelineFamily::Compute), PcRawCheck::G2);
    assert_eq!(hybrid.for_family(PcPipelineFamily::Graphics), PcRawCheck::Z1);
    assert_eq!(hybrid.for_family(PcPipelineFamily::Mesh), PcRawCheck::Z1);
}

#[test]
fn pc_target_policy_freezes_both_settings_on_first_read() {
    let current = PcTargetPolicy { raw_check: pc_raw_check(), exact_raw_bounds: pc_exact_raw_dword_bounds() };
    assert_eq!(pc_target_policy(), current);
    let other = PcTargetPolicy { exact_raw_bounds: !current.exact_raw_bounds, ..current };
    assert_eq!(set_pc_target_policy(other), Err(other));
    assert_eq!(pc_target_policy(), current);
    assert_eq!(current.exact_raw_bounds, !pc_on_wine());
}

#[test]
fn mesh_records_reserve_title_row_and_disambiguate_constant_slots() {
    let family = PcPipelineFamily::Mesh;
    let stage = |stage, slot| {
        let mut layout = PcProgramLayout::build(family, stage, 0, vec![]).unwrap();
        layout.title_constant_slot = slot;
        layout
    };
    for (ms, ps, expected) in [
        (None, None, PC_DRAW_RECORD_NO_SLOT),
        (Some(3), None, 3),
        (Some(4), Some(4), 4),
        (Some(3), Some(4), PC_DRAW_RECORD_NO_SLOT),
    ] {
        let mut layout = PcPassLayout::link(family, 0, &[stage(PcStage::Ms, ms), stage(PcStage::Ps, ps)]).unwrap();
        assert_eq!(layout.draw_record, Some(PcDrawRecord {
            stride_bytes: 16, title_constant_slot: expected, inline_first_row: 0, inline_rows: 0,
        }));
        assert_eq!(layout.pass_id_block_dwords, 4);
        assert_eq!(layout.inline_count, 0);
        assert_eq!(layout.recompute_link_hash(), layout.link_hash);
        layout.draw_record.as_mut().unwrap().title_constant_slot ^= 1;
        assert_ne!(layout.recompute_link_hash(), layout.link_hash);
    }
}

#[test]
fn pc_target_policy_profile_keys_differ_from_unprofiled_wine() {
    const CHILD: &str = "LARP_TEST_PC_POLICY_CHILD";
    let native = PcTargetPolicy::NATIVE;
    let wine = PcTargetPolicy { raw_check: PcRawCheck::G1, exact_raw_bounds: false };
    if let Ok(mode) = std::env::var(CHILD) {
        let expected = if mode == "native" { native } else { wine };
        if mode == "native" || !pc_on_wine() {
            set_pc_target_policy(expected).unwrap();
        }
        let pass = PcPassLayout::link(PcPipelineFamily::Mesh, 0, &[]).unwrap();
        assert_eq!((pc_raw_check(), pc_exact_raw_dword_bounds()), (expected.raw_check, expected.exact_raw_bounds));
        assert_eq!(set_pc_target_policy(native), Err(native));
        println!("policy-key={:02x?}", pass.link_hash);
        return;
    }
    let key = |mode| {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["pc_target_policy_profile_keys_differ_from_unprofiled_wine", "--nocapture"])
            .env(CHILD, mode).env_remove("LARP_PC_RAW_CHECK").output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).unwrap().split_once("policy-key=").unwrap().1.lines().next().unwrap().to_owned()
    };
    assert_ne!(key("native"), key("unprofiled"));
}

type InlineRows = BTreeMap<(u8, u16), (BTreeSet<u16>, u8)>;

const MS: u8 = 1 << PcStage::Ms as u8;
const PS: u8 = 1 << PcStage::Ps as u8;

fn inline_rows(sources: &[((u8, u16), &[u16], u8)]) -> InlineRows {
    sources.iter().map(|&(source, rows, stages)| (source, (rows.iter().copied().collect(), stages))).collect()
}

fn mesh_pair(ps_first: bool) -> PcPassLayout {
    let family = PcPipelineFamily::Mesh;
    let spec = |id, producer| make_spec(id, 0, producer, PcResourceShape::Texture2D, true);
    let ms = PcProgramLayout::build(family, PcStage::Ms, 0, vec![spec(1, 11)]).unwrap();
    let ps = PcProgramLayout::build(family, PcStage::Ps, 0, vec![spec(2, 12), spec(3, 13)]).unwrap();
    let stages = if ps_first { [ps, ms] } else { [ms, ps] };
    PcPassLayout::link(family, 0, &stages).unwrap()
}

fn sample_rows() -> InlineRows {
    inline_rows(&[((1, 7), &[0, 1, 4], MS), ((2, 4), &[2, 3], MS | PS)])
}

fn inlined_pair() -> PcPassLayout {
    mesh_pair(false).append_inline_cbvs(&sample_rows()).unwrap()
}

fn inline_reason(layout: &PcPassLayout) -> &'static str {
    match layout.validate_inline_cbvs() {
        Err(PcAbiError::InvalidInlineCbv { reason }) => reason,
        other => panic!("expected an inlined-row rejection, found {other:?}"),
    }
}

#[test]
fn inlined_rows_append_after_the_shared_words_in_source_order() {
    let plain = mesh_pair(false);
    let first = plain.pass_id_block_rows as u16;
    let layout = inlined_pair();
    let span = |table_slot, entry_idx, src_row, rows, dst_row, stages| PcInlineCbv {
        table_slot, entry_idx, src_row, rows, dst_row, stages,
    };
    assert_eq!(layout.inline_cbvs, [
        span(1, 7, 0, 2, first, MS),
        span(1, 7, 4, 1, first + 2, MS),
        span(2, 4, 2, 2, first + 3, MS | PS),
    ]);
    assert_eq!(layout.draw_record, Some(PcDrawRecord {
        stride_bytes: 16 * (u32::from(first) + 5),
        inline_first_row: first,
        inline_rows: 5,
        ..plain.draw_record.unwrap()
    }));
    assert_eq!(layout.pass_id_block_rows, u32::from(first) + 5);
    assert_eq!(layout.pass_id_block_dwords, 4 * layout.pass_id_block_rows);
    assert_eq!(layout.bindings, plain.bindings);
    assert_eq!(layout.recompute_link_hash(), layout.link_hash);
    assert_ne!(layout.link_hash, plain.link_hash);
    assert_eq!(layout.validate_inline_cbvs(), Ok(()));
}

#[test]
fn inlined_rows_link_the_same_for_either_stage_order() {
    let reversed = mesh_pair(true).append_inline_cbvs(&sample_rows()).unwrap();
    assert_eq!(reversed, inlined_pair());
}

#[test]
fn every_inlined_span_field_reaches_the_link_hash() {
    let layout = inlined_pair();
    let edits: [fn(&mut PcInlineCbv); 6] = [
        |span| span.table_slot ^= 1,
        |span| span.entry_idx ^= 1,
        |span| span.src_row ^= 1,
        |span| span.rows ^= 1,
        |span| span.dst_row ^= 1,
        |span| span.stages ^= PS,
    ];
    let mut hashes = BTreeSet::from([layout.link_hash]);
    for at in 0..layout.inline_cbvs.len() {
        for edit in edits {
            let mut changed = layout.clone();
            edit(&mut changed.inline_cbvs[at]);
            assert!(hashes.insert(changed.recompute_link_hash()), "span {at} edit collides");
        }
    }
    for edit in [|record: &mut PcDrawRecord| record.inline_first_row ^= 1, |record: &mut PcDrawRecord| record.inline_rows ^= 1] {
        let mut changed = layout.clone();
        edit(changed.draw_record.as_mut().unwrap());
        assert!(hashes.insert(changed.recompute_link_hash()));
    }
}

#[test]
fn passes_that_mix_sources_differently_never_share_a_link_hash() {
    let mut hashes = BTreeSet::new();
    let mut linked = 0;
    for slots in [[1, 1], [1, 2], [2, 2]] {
        for entries in [[4u16, 5], [4, 6], [5, 6], [5, 7]] {
            for rows in [[&[0u16, 1][..], &[2][..]], [&[0][..], &[1, 2][..]], [&[0, 2][..], &[1][..]]] {
                for stages in [[MS, PS], [PS, MS], [MS | PS, PS]] {
                    let sources = inline_rows(&[
                        ((slots[0], entries[0]), rows[0], stages[0]),
                        ((slots[1], entries[1]), rows[1], stages[1]),
                    ]);
                    let layout = mesh_pair(false).append_inline_cbvs(&sources).unwrap();
                    assert!(hashes.insert(layout.link_hash), "{sources:?} collides");
                    linked += 1;
                }
            }
        }
    }
    assert_eq!(hashes.len(), linked);
}

#[test]
fn inlined_rows_fill_the_record_limit_and_stay_direct_beyond_it() {
    let plain = mesh_pair(false);
    let room = PC_DRAW_RECORD_MAX_BYTES as u16 / 16 - plain.pass_id_block_rows as u16;
    let rows = |count: u16| inline_rows(&[((1, 7), &(0..count).collect::<Vec<_>>(), MS | PS)]);
    let full = plain.clone().append_inline_cbvs(&rows(room)).unwrap();
    assert_eq!(full.draw_record.unwrap().stride_bytes, PC_DRAW_RECORD_MAX_BYTES);
    assert_eq!(full.validate_inline_cbvs(), Ok(()));
    assert_eq!(plain.clone().append_inline_cbvs(&rows(room + 1)).unwrap(), plain);
    assert_eq!(plain.clone().append_inline_cbvs(&InlineRows::new()).unwrap(), plain);
}

#[test]
fn inlining_needs_a_fresh_mesh_and_pixel_record() {
    let rejects = |layout: PcPassLayout, rows: &InlineRows| {
        matches!(layout.append_inline_cbvs(rows), Err(PcAbiError::InvalidInlineCbv { .. }))
    };
    let rows = sample_rows();
    let link = |family, stages: &[PcStage]| {
        let stages: Vec<_> = stages.iter().map(|&stage| PcProgramLayout::build(family, stage, 0, vec![]).unwrap()).collect();
        PcPassLayout::link(family, 0, &stages).unwrap()
    };
    assert!(rejects(link(PcPipelineFamily::Graphics, &[PcStage::Vs, PcStage::Ps]), &rows));
    assert!(rejects(link(PcPipelineFamily::Compute, &[PcStage::Cs]), &rows));
    assert!(rejects(link(PcPipelineFamily::Mesh, &[PcStage::Ms]), &rows));
    assert!(rejects(link(PcPipelineFamily::Mesh, &[PcStage::As, PcStage::Ms, PcStage::Ps]), &rows));
    assert!(rejects(inlined_pair(), &rows));
    assert!(rejects(mesh_pair(false), &inline_rows(&[((0, 7), &[0], MS)])));
    assert!(rejects(mesh_pair(false), &inline_rows(&[((1, 7), &[], MS)])));
    assert!(rejects(mesh_pair(false), &inline_rows(&[((1, 7), &[0], 0)])));
    assert!(rejects(mesh_pair(false), &inline_rows(&[((1, 7), &[4096], MS)])));
    assert!(!rejects(mesh_pair(false), &inline_rows(&[((1, 7), &[4095], MS)])));
}

#[test]
fn malformed_inlined_rows_are_rejected() {
    let cases: [(&str, fn(&mut PcPassLayout)); 22] = [
        ("sources out of order", |l| {
            l.inline_cbvs.swap(0, 2);
            let first = l.draw_record.unwrap().inline_first_row;
            let mut next = first;
            for span in &mut l.inline_cbvs {
                span.dst_row = next;
                next += span.rows;
            }
        }),
        ("sources out of order", |l| l.inline_cbvs[1].src_row = 0),
        ("overlapping source rows", |l| l.inline_cbvs[1].src_row = 1),
        ("record rows do not tile the inlined range", |l| l.inline_cbvs[1].dst_row -= 1),
        ("record rows do not tile the inlined range", |l| l.inline_cbvs[1].dst_row += 1),
        ("record rows do not tile the inlined range", |l| l.inline_cbvs[2].rows = 1),
        ("record rows do not tile the inlined range", |l| l.inline_cbvs[2].rows = 3),
        ("source rows outside a constant buffer", |l| l.inline_cbvs[0].rows = 0),
        ("source rows outside a constant buffer", |l| l.inline_cbvs[2].src_row = 4095),
        ("an engine table source", |l| l.inline_cbvs[0].table_slot = 0),
        ("invalid stage mask", |l| l.inline_cbvs[0].stages = 0),
        ("invalid stage mask", |l| l.inline_cbvs[0].stages = 1 << PcStage::Vs as u8),
        ("invalid stage mask", |l| l.inline_cbvs[0].stages |= 1 << 7),
        ("the pass is not a mesh and pixel pair", |l| l.family = PcPipelineFamily::Graphics),
        ("the pass is not a mesh and pixel pair", |l| l.stages = vec![PcStage::Ms]),
        ("the pass has no draw record", |l| l.draw_record = None),
        ("inlined rows without a source", |l| l.inline_cbvs.clear()),
        ("inlined rows outside the record stride", |l| l.draw_record.as_mut().unwrap().stride_bytes += 16),
        ("inlined rows outside the record stride", |l| l.pass_id_block_rows += 1),
        ("inlined rows outside the record stride", |l| l.pass_id_block_dwords -= 1),
        ("inlined rows outside the record stride", |l| {
            let record = l.draw_record.as_mut().unwrap();
            record.inline_rows += 64;
            record.stride_bytes += 1024;
            l.pass_id_block_rows += 64;
            l.pass_id_block_dwords += 256;
        }),
        ("a binding word inside the inlined rows", |l| {
            let row = u32::from(l.draw_record.unwrap().inline_first_row);
            l.bindings[0].location = PcBindingLocation::PassIdBlock(PcPassBlockAddr::from_index(4 * row).unwrap());
        }),
    ];
    for (reason, corrupt) in cases {
        let mut layout = inlined_pair();
        corrupt(&mut layout);
        assert_eq!(inline_reason(&layout), reason);
    }
}

#[test]
fn metadata_words_inside_the_inlined_rows_are_rejected() {
    let edits: [fn(&mut PcBindingMetadata, PcPassBlockAddr); 4] = [
        |words, addr| words.byte_length = Some(PcBindingLocation::PassIdBlock(addr)),
        |words, addr| words.raw_bias = Some(PcBindingLocation::PassIdBlock(addr)),
        |words, addr| words.stride = Some(addr),
        |words, addr| words.validity_word = Some(addr),
    ];
    for edit in edits {
        let mut layout = inlined_pair();
        let row = layout.pass_id_block_rows - 1;
        edit(&mut layout.bindings[0].metadata, PcPassBlockAddr::from_index(4 * row + 3).unwrap());
        assert_eq!(inline_reason(&layout), "a binding word inside the inlined rows");
    }
}

#[test]
fn mesh_ids_take_inline_words_only_from_the_engine_table() {
    let family = PcPipelineFamily::Mesh;
    let raw = |id| {
        let mut spec = make_spec(id, 0, id, PcResourceShape::BufferRaw, true);
        spec.metadata.byte_length = true;
        spec
    };
    let plain = |id| make_spec(id, 0, id, PcResourceShape::Texture2D, true);
    let engine: BTreeSet<u32> = (10..24).collect();
    let programs = |engine_ids: std::ops::Range<u32>| {
        let ms = vec![plain(1), raw(10), plain(11), plain(30)];
        let ps = [plain(2), raw(12), plain(31)].into_iter().chain(engine_ids.map(plain)).collect();
        [(PcStage::Ms, ms), (PcStage::Ps, ps)].map(|(stage, specs)| PcProgramLayout::build(family, stage, 0, specs).unwrap())
    };
    for (ids, count) in [(13..13, 1), (13..16, 4), (13..20, 8), (13..24, 8)] {
        let programs = programs(ids);
        let link = |engine| PcPassLayout::link_with_tables(family, 0, &programs, &BTreeSet::new(), engine).unwrap();
        let layout = link(&engine);
        let reversed: Vec<_> = programs.iter().rev().cloned().collect();
        assert_eq!(PcPassLayout::link_with_tables(family, 0, &reversed, &BTreeSet::new(), &engine).unwrap(), layout);
        let mut inline = Vec::new();
        for binding in &layout.bindings {
            let words = binding.metadata;
            let block = [words.byte_length, words.raw_bias, words.stride.map(PcBindingLocation::PassIdBlock),
                words.validity_word.map(PcBindingLocation::PassIdBlock)];
            let block = block.into_iter().flatten().chain((binding.key.metadata.scalar_count() != 0).then_some(binding.location));
            assert!(block.into_iter().all(|at| matches!(at, PcBindingLocation::PassIdBlock(addr) if addr.index >= PC_DRAW_RECORD_TITLE_DWORDS)));
            if let PcBindingLocation::InlineRoot { dword } = binding.location {
                assert!(engine.contains(&binding.key.semantic_id), "{binding:?}");
                inline.push(dword);
            }
        }
        inline.sort_unstable();
        assert_eq!(inline, (0..count).collect::<Vec<u8>>());
        assert_eq!(layout.inline_count, count);
        assert!(link(&BTreeSet::new()).bindings.iter().all(|binding| matches!(binding.location, PcBindingLocation::PassIdBlock(_))));
    }
}
