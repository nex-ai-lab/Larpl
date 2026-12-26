//! Integration tests for Phase 2 Native PC SM 6.6 Bindless:
//! - 5-hash Beer RR `rr_raw` sibling **unified** union-schema layout parity
//!   across ALL 5 hashes × {stock, stripped, raw} plus strict collision rejection (P1-9)
//! - `AUTO_ZERO_GS` rect-mesh `MS`/`Mesh` stage/family parity + distinct cache digests (P1-12)
//! - `SUN_LEAF_ALPHA` + RayQuery normalized `(table_slot, table_dword)` coordinates (P1-11)
//! - `BLACKWELL_REG_OPT` coexistence under the universal 29-DWORD PC root

#[allow(dead_code)]
mod pc_tools;

use std::collections::BTreeSet;
use std::process::Command;

use larp_shader::emit::{
    PcSourceKey, RR_RAW_SIBLING_HASHES, distant_shadow, RectTransform, RectVsPlan, RrRaw, RrRtBlend,
    extract_pc_program, link_rr_raw_union_schema, set_host_max_wave, set_host_native_16bit,
    set_host_nvidia, set_host_nvidia_windows, translate_pc, translate_pc_rect_expanded,
    translate_pc_rect_list, translate_pc_rr_raw, translate_pc_rr_stripped,
    translate_pc_with_layout, verify_pc_dxil_bindings, with_blackwell_reg_opt,
};
use larp_shader::{Container, FourCC, HwStage, RootType, native_programs};
use larp_shader_abi::pc::{
    PcAbiError, PcAccessFlags, PcBindingMetadataNeeds, PcBindingSpec, PcComponentType,
    PcPipelineFamily, PcProgramLayout, PcResourceAccess, PcResourceShape, PcStage,
    empty_cbv_banks,
};

fn corpus_shader(h: u64) -> Option<Vec<u8>> {
    pc_tools::corpus_file(&format!("{h:016x}.dxbc"))
}

fn dxv_validate(dxil: &[u8], tag: &str) {
    let Some(dxv) = pc_tools::on_path("dxv") else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("larp_pc_rr_{tag}.dxil"));
    std::fs::write(&tmp, dxil).expect("write tmp dxil");
    let out = Command::new(&dxv).arg(&tmp).output().expect("run dxv");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "dxv failed on {tag}: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn rr_raw_union_schema_links_siblings_with_identical_offsets_and_rejects_mismatches() {
    // 1. Self-contained parity using shipped compute fixtures.
    let base_bytes = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    let sib_bytes = include_bytes!("rayquery-dead-lds/sparse_lds_cs.bin");
    let p_stock = extract_pc_program(base_bytes, 0).expect("extract stock");
    let p_sib = extract_pc_program(sib_bytes, 0).expect("extract sibling");

    let union_layout =
        link_rr_raw_union_schema(&[&p_stock, &p_sib], 0).expect("union schema link");
    let plan_a = translate_pc_with_layout(base_bytes, &union_layout).expect("translate a");
    let plan_b = translate_pc_with_layout(sib_bytes, &union_layout).expect("translate b");
    assert_eq!(plan_a.pass_layout.link_hash, union_layout.link_hash);
    assert_eq!(plan_b.pass_layout.link_hash, union_layout.link_hash);
    assert_eq!(plan_a.pass_layout.bindings, plan_b.pass_layout.bindings);
    assert_eq!(plan_a.pass_layout.cbv_banks, plan_b.pass_layout.cbv_banks);
    verify_pc_dxil_bindings(&plan_a.dxil).expect("audit a");
    verify_pc_dxil_bindings(&plan_b.dxil).expect("audit b");
    dxv_validate(&plan_a.dxil, "union_a");
    dxv_validate(&plan_b.dxil, "union_b");

    // 2. Negative control: mismatched NVAPI op98 requirement MUST be rejected!
    let mut bad_nvapi = p_stock.clone();
    bad_nvapi.uses_nvapi_op98 = !p_stock.uses_nvapi_op98;
    assert!(
        link_rr_raw_union_schema(&[&p_stock, &bad_nvapi], 0).is_err(),
        "union schema must reject siblings that disagree on NVAPI op98 requirement"
    );

    // 3. Negative control: mismatched stage MUST be rejected!
    let ps_bytes = include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin");
    let p_ps = extract_pc_program(ps_bytes, 0).expect("extract ps");
    assert_eq!(p_ps.stage, PcStage::Ps);
    assert!(
        link_rr_raw_union_schema(&[&p_stock, &p_ps], 0).is_err(),
        "union schema must reject mismatched stages"
    );

    // 4. P1-9: Incompatible typed producers (ReadOnly SRV vs ReadWrite UAV, Texture2D vs
    //    BufferRaw, comparison=false vs comparison=true) MUST receive DISJOINT stable slots
    //    inside ONE unified union schema (NEVER upgrading ReadOnly -> ReadWrite at the same slot!),
    //    while mixed static/dynamic or mismatched extents on the SAME typed producer MUST fail!
    let sem_id = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 2,
        is_sampler: false,
    }
    .semantic_id();
    let base_spec = PcBindingSpec {
        semantic_id: sem_id,
        array_element: 0,
        producer_id: 0xAAAA,
        access: PcResourceAccess::ReadOnly,
        shape: PcResourceShape::Texture2D,
        comp_type: PcComponentType::F32,
        comp_count: 4,
        stride: 0,
        comparison: false,
        statically_addressed: true,
        metadata: PcBindingMetadataNeeds::NONE,
    };

    let mk_prog = |specs: Vec<PcBindingSpec>| {
        let mut p = p_stock.clone();
        p.layout = PcProgramLayout::build_with_manifest(
            PcPipelineFamily::Compute,
            PcStage::Cs,
            0,
            specs,
            empty_cbv_banks(),
            PcAccessFlags::NONE,
        )
        .expect("build synthetic prog");
        p
    };

    // 4a. ReadOnly SRV vs ReadWrite UAV on the same console slot -> TWO disjoint stable slots!
    let p_srv = mk_prog(vec![base_spec]);
    let p_uav = mk_prog(vec![PcBindingSpec {
        producer_id: 0xBBBB,
        access: PcResourceAccess::ReadWrite,
        ..base_spec
    }]);
    let ro_rw_union = link_rr_raw_union_schema(&[&p_srv, &p_uav], 0)
        .expect("P1-9: ReadOnly SRV + ReadWrite UAV must link into disjoint union slots");
    assert_eq!(
        ro_rw_union.bindings.len(),
        2,
        "P1-9: ReadOnly SRV must NEVER be upgraded into ReadWrite UAV at the same slot"
    );
    assert_ne!(
        ro_rw_union.bindings[0].location, ro_rw_union.bindings[1].location,
        "P1-9: ReadOnly SRV and ReadWrite UAV must occupy strictly disjoint locations"
    );
    assert!(ro_rw_union.bindings.iter().any(|b| b.key.access == PcResourceAccess::ReadOnly));
    assert!(ro_rw_union.bindings.iter().any(|b| b.key.access == PcResourceAccess::ReadWrite));
    // Order-independence check: reversing input order yields the exact same link_hash!
    let ro_rw_union_rev = link_rr_raw_union_schema(&[&p_uav, &p_srv], 0).expect("rev union");
    assert_eq!(ro_rw_union.link_hash, ro_rw_union_rev.link_hash);

    // 4b. Shape difference (Texture2D vs BufferRaw) & comparison sampler mismatch -> disjoint slots!
    let p_raw = mk_prog(vec![PcBindingSpec {
        producer_id: 0xCCCC,
        shape: PcResourceShape::BufferRaw,
        comp_type: PcComponentType::None,
        comp_count: 0,
        ..base_spec
    }]);
    let tex_raw_union =
        link_rr_raw_union_schema(&[&p_srv, &p_raw], 0).expect("Texture2D + BufferRaw disjoint");
    assert_eq!(tex_raw_union.bindings.len(), 2);
    assert_ne!(tex_raw_union.bindings[0].location, tex_raw_union.bindings[1].location);

    let p_cmp_off = mk_prog(vec![PcBindingSpec {
        producer_id: 0xDDD0,
        shape: PcResourceShape::Sampler,
        comp_type: PcComponentType::None,
        comp_count: 0,
        comparison: false,
        ..base_spec
    }]);
    let p_cmp_on = mk_prog(vec![PcBindingSpec {
        producer_id: 0xDDD1,
        shape: PcResourceShape::Sampler,
        comp_type: PcComponentType::None,
        comp_count: 0,
        comparison: true,
        ..base_spec
    }]);
    let cmp_union =
        link_rr_raw_union_schema(&[&p_cmp_off, &p_cmp_on], 0).expect("cmp vs non-cmp disjoint");
    assert_eq!(cmp_union.bindings.len(), 2);
    assert_ne!(cmp_union.bindings[0].location, cmp_union.bindings[1].location);

    // 4c. Mixed static vs dynamic array addressing on the SAME typed producer -> MUST fail!
    let p_dyn2 = mk_prog(
        (0..2)
            .map(|e| PcBindingSpec {
                array_element: e,
                statically_addressed: false,
                ..base_spec
            })
            .collect(),
    );
    let mixed_err = link_rr_raw_union_schema(&[&p_srv, &p_dyn2], 0)
        .expect_err("P1-9: union schema must reject mixed static/dynamic array on same producer");
    assert!(matches!(mixed_err, PcAbiError::MixedInlineDynamicArray { .. }));

    // 4d. Mismatched dynamic array extents (2 vs 4) on the SAME typed producer -> MUST fail!
    let p_dyn4 = mk_prog(
        (0..4)
            .map(|e| PcBindingSpec {
                array_element: e,
                statically_addressed: false,
                ..base_spec
            })
            .collect(),
    );
    assert!(
        link_rr_raw_union_schema(&[&p_dyn2, &p_dyn4], 0).is_err(),
        "P1-9: union schema must reject mismatched dynamic array extents (2 vs 4)"
    );
}

#[test]
fn five_rr_raw_corpus_siblings_share_identical_union_layout_and_pass_dxv() {
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    assert_eq!(
        RR_RAW_SIBLING_HASHES,
        [
            0xfd83_93c7_f4e0_e3da,
            0x0494_59e0_c78e_0d50,
            0x1127_6d0c_8bbe_180a,
            0x03e3_e267_83a5_799b,
            0xf0c9_1b4d_2578_f5bf,
        ]
    );

    let mut by_hash: std::collections::BTreeMap<u64, (Vec<u8>, larp_shader::emit::PcExtractedProgram)> =
        std::collections::BTreeMap::new();
    for &h in &RR_RAW_SIBLING_HASHES {
        if let Some(bytes) = corpus_shader(h) {
            let ext = extract_pc_program(&bytes, 0)
                .unwrap_or_else(|e| panic!("extract {h:016x}: {e}"));
            assert!(ext.rr_raw_family);
            by_hash.insert(h, (bytes, ext));
        }
    }
    if by_hash.is_empty() {
        eprintln!("NOTICE: skipping 5-hash RR_RAW corpus union test (corpus absent)");
        return;
    }
    assert_eq!(
        by_hash.len(),
        5,
        "all 5 RR_RAW sibling hashes must be present when corpus exists"
    );

    // P1-9: Build ONE SINGLE unified 5-hash union schema covering ALL 5 RR_RAW hashes
    // (`fd8393c7f4e0e3da`, `049459e0c78e0d50`, `11276d0c8bbe180a`, `03e3e26783a5799b`,
    // `f0c91b4d2578f5bf`), and validate ALL 5 hashes × {stock, raw, stripped} (= 15 variants)
    // compile against that ONE shared union layout with disjoint stable slots for incompatible
    // producers (and ZERO ReadOnly -> ReadWrite SRV-to-UAV upgrades)!
    let all_refs: Vec<_> = RR_RAW_SIBLING_HASHES
        .iter()
        .filter_map(|h| by_hash.get(h).map(|(_, ext)| ext))
        .collect();
    let unified_5hash = link_rr_raw_union_schema(&all_refs, 0)
        .expect("P1-9: ALL 5 RR_RAW sibling hashes must link into ONE unified 5-hash union schema");

    // Verify order-independence across reversed hash order.
    let rev_refs: Vec<_> = all_refs.iter().rev().copied().collect();
    let unified_5hash_rev = link_rr_raw_union_schema(&rev_refs, 0)
        .expect("reversed 5-hash union must link identically");
    assert_eq!(
        unified_5hash.link_hash, unified_5hash_rev.link_hash,
        "P1-9: unified 5-hash union link_hash must be order-independent"
    );

    let mut per_hash_slot_1_2: std::collections::BTreeMap<u64, larp_shader_abi::pc::PcBindingLocation> =
        std::collections::BTreeMap::new();

    for &h in &RR_RAW_SIBLING_HASHES {
        let Some((bytes, ext)) = by_hash.get(&h) else {
            continue;
        };
        let stock_plan = translate_pc_with_layout(bytes, &unified_5hash)
            .unwrap_or_else(|e| panic!("stock {h:016x}: {e}"));
        let raw_plan = translate_pc_rr_raw(bytes, RrRaw::default(), Some(&unified_5hash))
            .unwrap_or_else(|e| panic!("raw {h:016x}: {e}"));
        let stripped_plan =
            translate_pc_rr_stripped(bytes, RrRtBlend::Off, Some(&unified_5hash))
                .unwrap_or_else(|e| panic!("stripped {h:016x}: {e}"));

        // Verify `(table_slot=1, entry_idx=2)` resolves to the exact typed binding for each hash
        // without aliasing incompatible shapes or upgrading SRV -> UAV!
        let k12 = PcSourceKey::TableEntry {
            table_slot: 1,
            entry_idx: 2,
            is_sampler: false,
        };
        if let Some(sb) = stock_plan.source_bindings.iter().find(|b| b.source == k12) {
            per_hash_slot_1_2.insert(h, sb.location);
            let orig_ref = ext.sources.get(&k12).expect("k12 in extracted sources");
            let pass_b = unified_5hash
                .bindings
                .iter()
                .find(|b| b.key.semantic_id == sb.semantic_id && b.key.array_element == 0)
                .expect("resolved semantic_id present in unified 5-hash union");
            assert_eq!(
                pass_b.key.access, orig_ref.access,
                "P1-9: {h:016x} must keep exact access (ZERO ReadOnly->ReadWrite upgrade!)"
            );
            assert_eq!(
                pass_b.key.shape, orig_ref.shape,
                "P1-9: {h:016x} must keep exact shape in unified 5-hash union"
            );
        }

        for (label, plan) in [
            ("stock", &stock_plan),
            ("raw", &raw_plan),
            ("stripped", &stripped_plan),
        ] {
            // Every one of the 15 variants MUST preserve the EXACT unified 5-hash union slots!
            assert_eq!(
                plan.pass_layout.bindings, unified_5hash.bindings,
                "P1-9/P1-10: {h:016x} ({label}) must preserve unified 5-hash bindings verbatim"
            );
            assert_eq!(
                plan.pass_layout.array_ranges, unified_5hash.array_ranges,
                "P1-9/P1-10: {h:016x} ({label}) must preserve unified 5-hash array_ranges verbatim"
            );
            assert_eq!(
                plan.pass_layout.cbv_banks, unified_5hash.cbv_banks,
                "{h:016x} ({label}) must share unified 5-hash cbv_banks"
            );
            assert_eq!(
                plan.pass_layout.link_hash, unified_5hash.link_hash,
                "{h:016x} ({label}) must share unified 5-hash link_hash"
            );
            verify_pc_dxil_bindings(&plan.dxil)
                .unwrap_or_else(|e| panic!("{label} audit {h:016x}: {e}"));
            dxv_validate(&plan.dxil, &format!("rr_5hash_{label}_{h:016x}"));
        }
        assert_ne!(
            stock_plan.dxil, raw_plan.dxil,
            "{h:016x}: rr_raw produced identical DXIL to stock"
        );
    }

    // Compatible siblings (`fd8393c7`, `049459e0`, `11276d0c`) share the exact SAME slot for `(1, 2)`,
    // while incompatible siblings (`03e3e267`, `f0c91b4d`) receive strictly DISJOINT slots!
    if let (Some(&loc_fd), Some(&loc_04), Some(&loc_11), Some(&loc_03), Some(&loc_f0)) = (
        per_hash_slot_1_2.get(&0xfd83_93c7_f4e0_e3da),
        per_hash_slot_1_2.get(&0x0494_59e0_c78e_0d50),
        per_hash_slot_1_2.get(&0x1127_6d0c_8bbe_180a),
        per_hash_slot_1_2.get(&0x03e3_e267_83a5_799b),
        per_hash_slot_1_2.get(&0xf0c9_1b4d_2578_f5bf),
    ) {
        assert_eq!(loc_fd, loc_04, "compatible siblings must share slot");
        assert_eq!(loc_fd, loc_11, "compatible siblings must share slot");
        assert_ne!(loc_fd, loc_03, "incompatible shape sibling 03e3e267 must have disjoint slot");
        assert_ne!(loc_fd, loc_f0, "incompatible shape/UAV sibling f0c91b4d must have disjoint slot");
        assert_ne!(loc_03, loc_f0, "incompatible siblings 03e3e267 vs f0c91b4d must have disjoint slots");
    }
}

#[test]
fn p1_11_rtas_normalized_table_coords_and_p1_12_rect_mesh_stage_and_digests() {
    // P1-12: AUTO_ZERO_GS on real `VS_TiledLighting_*` rect shader (`1d7b30217b395cd8`).
    let rect_vs_hash: u64 = 0x1d7b_3021_7b39_5cd8;
    if let Some(rect_vs_bytes) = corpus_shader(rect_vs_hash) {
        let normal = translate_pc(&rect_vs_bytes).expect("translate_pc normal rect VS");
        assert_eq!(normal.stage, HwStage::Vs);
        assert_eq!(normal.pc_stage, PcStage::Vs);
        assert_eq!(normal.family, PcPipelineFamily::Graphics);
        assert!(!normal.rect_mesh);
        verify_pc_dxil_bindings(&normal.dxil).expect("normal rect VS audit");

        let (exp_plan, rect_plan) =
            translate_pc_rect_expanded(&rect_vs_bytes).expect("translate_pc_rect_expanded");
        assert_eq!(rect_plan, RectVsPlan::TiledVertsPerTile3To6);
        assert_eq!(exp_plan.stage, HwStage::Vs);
        assert_eq!(exp_plan.pc_stage, PcStage::Vs);
        assert_eq!(exp_plan.family, PcPipelineFamily::Graphics);
        verify_pc_dxil_bindings(&exp_plan.dxil).expect("rect_expanded PC audit");
        dxv_validate(&exp_plan.dxil, "auto_zero_gs_rect_expanded");

        // MeshShader mode MUST emit MS / Mesh in plan, program_layout, and pass_layout!
        let rect_ms = translate_pc_rect_list(&rect_vs_bytes, None, RectTransform::MeshShader)
            .expect("translate_pc_rect_list MeshShader");
        assert!(rect_ms.rect_mesh, "MeshShader rect mode must emit ms_6_6");
        assert_eq!(rect_ms.stage, HwStage::Ms);
        assert_eq!(
            rect_ms.pc_stage,
            PcStage::Ms,
            "P1-12: rect mesh plan must report PcStage::Ms"
        );
        assert_eq!(
            rect_ms.family,
            PcPipelineFamily::Mesh,
            "P1-12: rect mesh plan must report PcPipelineFamily::Mesh"
        );
        assert_eq!(rect_ms.program_layout.stage, PcStage::Ms);
        assert_eq!(rect_ms.program_layout.family, PcPipelineFamily::Mesh);
        assert_eq!(rect_ms.pass_layout.family, PcPipelineFamily::Mesh);
        assert_eq!(rect_ms.pass_layout.stages, vec![PcStage::Ms]);
        let rect_audit = verify_pc_dxil_bindings(&rect_ms.dxil).expect("rect_ms PC audit");
        assert!(
            rect_audit.uses_rect_draw_cbv,
            "AUTO_ZERO_GS rect_ms must bind Ordinal 7 (b0 space51)"
        );
        dxv_validate(&rect_ms.dxil, "auto_zero_gs_rect_ms");

        // MeshShader mode with a real PS DXIL having different `PsRectInfo` MUST produce a distinct cache digest!
        let ps_fixture = include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin");
        let ps_pc = translate_pc(ps_fixture).expect("translate ps for rect");
        let rect_ms_with_ps =
            translate_pc_rect_list(&rect_vs_bytes, Some(&ps_pc.dxil), RectTransform::MeshShader)
                .expect("translate_pc_rect_list MeshShader with PS");
        assert_eq!(rect_ms_with_ps.pc_stage, PcStage::Ms);
        assert_eq!(rect_ms_with_ps.family, PcPipelineFamily::Mesh);
        verify_pc_dxil_bindings(&rect_ms_with_ps.dxil).expect("rect_ms_with_ps PC audit");

        // ExpandTriangles mode -> VS / Graphics
        let rect_tri =
            translate_pc_rect_list(&rect_vs_bytes, None, RectTransform::ExpandTriangles)
                .expect("translate_pc_rect_list ExpandTriangles");
        assert!(!rect_tri.rect_mesh);
        assert_eq!(rect_tri.pc_stage, PcStage::Vs);
        assert_eq!(rect_tri.family, PcPipelineFamily::Graphics);
        verify_pc_dxil_bindings(&rect_tri.dxil).expect("rect_tri PC audit");
        dxv_validate(&rect_tri.dxil, "auto_zero_gs_rect_tri");

        // P1-12: ALL 5 cache digests MUST be pairwise distinct!
        let digests: BTreeSet<[u8; 32]> = [
            normal.pc_cache_digest,
            exp_plan.pc_cache_digest,
            rect_ms.pc_cache_digest,
            rect_ms_with_ps.pc_cache_digest,
            rect_tri.pc_cache_digest,
        ]
        .into_iter()
        .collect();
        assert_eq!(
            digests.len(),
            5,
            "P1-12: normal, rect_expanded, rect_expand_vs, rect_ms(None), and rect_ms(PS) must all have distinct pc_cache_digest values"
        );
    }

    // BLACKWELL_REG_OPT coexistence across profiles ("stock", "auto", "i32-ur").
    let cs = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    for profile in ["stock", "auto", "i32-ur"] {
        let plan = with_blackwell_reg_opt(profile, || translate_pc(cs))
            .unwrap_or_else(|e| panic!("translate_pc with blackwell_reg_opt={profile}: {e}"));
        verify_pc_dxil_bindings(&plan.dxil)
            .unwrap_or_else(|e| panic!("blackwell_reg_opt={profile} audit: {e}"));
        dxv_validate(&plan.dxil, &format!("blackwell_{profile}"));
    }

    // P1-11 + SUN_LEAF_ALPHA coexistence on real sun-shadow RayQuery shader (`002e93a6cc2aa355`).
    let sun_hash: u64 = 0x002e_93a6_cc2a_a355;
    if let Some(sun_bytes) = corpus_shader(sun_hash) {
        let sun_plan = translate_pc(&sun_bytes).expect("translate_pc sun shadow shader");
        let sun_audit = verify_pc_dxil_bindings(&sun_plan.dxil).expect("sun shadow PC audit");
        assert!(
            !sun_audit.bindings.iter().any(|b| matches!(b.space, 1..=4)),
            "sun shadow PC DXIL must have zero space1..4 bindings"
        );
        assert_eq!(sun_plan.family, PcPipelineFamily::RayQuery);
        assert!(sun_plan.access_flags.contains(PcAccessFlags::USES_RTAS));
        assert!(sun_plan.access_flags.contains(PcAccessFlags::READS_RAYQUERY));

        // Verify normalized RTAS table coordinates `(table_slot, table_dword)` are
        // preserved in `source_bindings` and match a real `RootType::Table` entry in `native.layout`!
        let c = Container::parse(&sun_bytes).expect("parse sun dxbc");
        let progs = native_programs(c.part(FourCC::DXIL).unwrap().data).expect("native_programs");
        let cs_native = progs.iter().find(|p| p.stage == HwStage::Cs).expect("CS native");
        let rtas_bindings: Vec<(u8, u32)> = sun_plan
            .source_bindings
            .iter()
            .filter_map(|b| match b.source {
                PcSourceKey::RtasView {
                    table_slot,
                    table_dword,
                } => Some((table_slot, table_dword)),
                _ => None,
            })
            .collect();
        assert!(
            !rtas_bindings.is_empty(),
            "P1-11: RayQuery shader must publish normalized RtasView(table_slot, table_dword) bindings"
        );
        for &(slot, dword) in &rtas_bindings {
            assert_eq!(dword % 8, 0, "RTAS table_dword must be 8-dword (32B) aligned");
            assert!(
                cs_native
                    .layout
                    .iter()
                    .any(|rp| rp.root == RootType::Table && rp.slot == slot),
                "P1-11: RTAS table_slot {slot} must correspond to a real RootType::Table param"
            );
        }
        dxv_validate(&sun_plan.dxil, "sun_shadow_pc");
    }
}

#[test]
fn the_current_frame_distant_shadow_programs_pass_dxv_with_a_source_for_every_binding() {
    set_host_max_wave(32);
    for h in [0xa1b2_0bc4_7e3c_9597, 0xe8c9_6235_8d86_2e3f] {
        let Some(bytes) = corpus_shader(h) else { return };
        let layout = distant_shadow::layout(&bytes, 0).unwrap();
        let plan = distant_shadow::translate(&bytes, &layout).unwrap();
        let sources: BTreeSet<u32> = plan.source_bindings.iter().map(|b| b.semantic_id).collect();
        let named: BTreeSet<u32> = layout.bindings.iter().map(|b| b.key.semantic_id).collect();
        assert_eq!(named.difference(&sources).count(), 0, "{h:016x}");
        verify_pc_dxil_bindings(&plan.dxil).unwrap();
        dxv_validate(&plan.dxil, &format!("distant_current_{h:016x}"));
    }
}
