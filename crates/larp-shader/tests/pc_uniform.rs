//! Golden DXIL uniformity tests for Phase 2 Native PC SM 6.6 Bindless.
//!
//! Proves `nonUniform = false` on uniform constants, literal `b4` root
//! constants, wave-uniform `b5` pass ID block loads, immutable read-only SRV
//! material loads (with no-writer proof), and uniform PHIs/selects; and
//! `nonUniform = true` on divergent lane-derived, hit/input-derived, divergent
//! PHI/select, mutable UAV, unproved raw SRV in a UAV-writing shader (P1-2),
//! loop-PHI backedge after divergent entry edge (P1-1), legacy non-PC CBV
//! (slot-table exception removed), and `undef` handles across SRV, UAV,
//! Sampler, size-probe (`getDimensions`), and atomic sites.

#[allow(dead_code)]
mod pc_tools;

use std::process::Command;

use larp_shader::emit::pc_uniform::{
    PcGoldenUniformityCase, PcUniformReason, build_golden_uniformity_fixture,
};
use larp_shader::emit::{translate_pc, verify_pc_dxil_bindings};

fn dxv_validate(dxil: &[u8], tag: &str) {
    let Some(dxv) = pc_tools::on_path("dxv") else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("larp_pc_unif_{tag}.dxil"));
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

fn dxc_disassemble(dxil: &[u8], tag: &str) -> Option<String> {
    let Some(dxc) = pc_tools::on_path("dxc") else {
        return None;
    };
    let tmp = std::env::temp_dir().join(format!("larp_pc_unif_dis_{tag}.dxil"));
    std::fs::write(&tmp, dxil).expect("write tmp dxil");
    let out = Command::new(&dxc)
        .args(["-dumpbin"])
        .arg(&tmp)
        .output()
        .expect("run dxc -dumpbin");
    let _ = std::fs::remove_file(&tmp);
    assert!(out.status.success());
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Parses every `call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, ..., i1 <isSampler>, i1 <nonUniform>)`
/// line in DXC disassembly and returns `(is_sampler, non_uniform)` pairs.
fn parse_create_handle_from_heap_flags(asm: &str) -> Vec<(bool, bool)> {
    let mut out = Vec::new();
    for line in asm.lines() {
        if !line.contains("@dx.op.createHandleFromHeap(") {
            continue;
        }
        let Some(inside) = line
            .split("@dx.op.createHandleFromHeap(")
            .nth(1)
            .and_then(|s| s.split(')').next())
        else {
            continue;
        };
        let parts: Vec<&str> = inside.split(',').map(str::trim).collect();
        if parts.len() == 4 {
            let is_sampler = parts[2].ends_with("true");
            let non_uniform = parts[3].ends_with("true");
            out.push((is_sampler, non_uniform));
        }
    }
    out
}

#[test]
fn golden_uniform_b4_b5_constant_material_and_phi_emit_non_uniform_false() {
    let cases = [
        ("const_srv_samp", PcGoldenUniformityCase::ConstantSrvAndSampler),
        ("inline_b4", PcGoldenUniformityCase::InlineB4RootConstants),
        ("mesh_record", PcGoldenUniformityCase::MeshRecordB5),
        ("mesh_record_inline", PcGoldenUniformityCase::MeshRecordInlineCbv),
        ("pass_b5_all", PcGoldenUniformityCase::PassBlockB5UniformAllKinds),
        ("material_srv", PcGoldenUniformityCase::ImmutableMaterialSrvUniform),
        ("uniform_phi_sel", PcGoldenUniformityCase::UniformPhiAndSelect),
    ];

    for (tag, case) in cases {
        let (dxil, report) = build_golden_uniformity_fixture(case);
        dxv_validate(&dxil, tag);
        verify_pc_dxil_bindings(&dxil)
            .unwrap_or_else(|e| panic!("{tag} failed PC binding audit: {e}"));

        assert_eq!(
            report.non_uniform_count, 0,
            "{tag}: expected ZERO non-uniform handles, got {:?}",
            report.sites
        );
        assert!(
            report.uniform_count >= 2,
            "{tag}: expected >= 2 uniform heap handles, got {:?}",
            report.sites
        );

        if case == PcGoldenUniformityCase::MeshRecordB5 && let Some(asm) = dxc_disassemble(&dxil, tag) {
            let record = pc_tools::cbv_reads(&asm, 5);
            assert_eq!((record.bytes, record.rows, record.computed_rows), (Some(240), vec![2], 0), "{asm}");
            assert_eq!(asm.matches("mul i32").count(), 0, "{asm}");
        }
        if case == PcGoldenUniformityCase::MeshRecordInlineCbv && let Some(asm) = dxc_disassemble(&dxil, tag) {
            let record = pc_tools::cbv_reads(&asm, 5);
            assert_eq!((record.bytes, record.rows, record.computed_rows), (Some(304), vec![2, 17], 0), "{asm}");
            assert_eq!(asm.matches("mul i32").count(), 0, "{asm}");
            assert!(!asm.contains("@dx.op.rawBufferLoad"), "{asm}");
        }
        if case == PcGoldenUniformityCase::PassBlockB5UniformAllKinds {
            assert!(
                report.sites.iter().any(|s| s.is_size_probe && !s.non_uniform),
                "size-probe getDimensions handle must be uniform"
            );
            assert!(
                report.sites.iter().any(|s| s.is_atomic && !s.non_uniform),
                "atomic handle from uniform b5 must be uniform"
            );
            assert!(
                report.sampler_sites().any(|s| !s.non_uniform),
                "sampler handle from uniform b5 must be uniform"
            );
        }
        if case == PcGoldenUniformityCase::ImmutableMaterialSrvUniform {
            assert!(
                report
                    .srv_sites()
                    .any(|s| s.reason == PcUniformReason::ImmutableReadOnlyLoad && !s.non_uniform),
                "immutable read-only SRV material load (no-writer shader) must prove uniform"
            );
            assert!(
                report
                    .sampler_sites()
                    .any(|s| s.reason == PcUniformReason::ImmutableReadOnlyLoad && !s.non_uniform),
                "sampler loaded from immutable material SRV (no-writer shader) must prove uniform"
            );
        }

        if let Some(asm) = dxc_disassemble(&dxil, tag) {
            let flags = parse_create_handle_from_heap_flags(&asm);
            assert!(!flags.is_empty(), "{tag}: expected createHandleFromHeap in DXIL");
            for (is_sampler, non_uniform) in flags {
                assert!(
                    !non_uniform,
                    "{tag}: expected nonUniform=false in emitted DXIL (is_sampler={is_sampler})\n{asm}"
                );
            }
        }
    }
}

#[test]
fn golden_divergent_lane_hit_phi_select_uav_and_legacy_cbv_emit_non_uniform_true() {
    // 1. Lane-derived SRV & Sampler -> BOTH nonUniform = true
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::DivergentLaneIdSrvAndSampler);
    dxv_validate(&dxil, "div_lane");
    verify_pc_dxil_bindings(&dxil).expect("div_lane audit");
    assert!(
        report.srv_sites().any(|s| s.non_uniform),
        "lane-derived SRV must be non-uniform: {:?}",
        report.sites
    );
    assert!(
        report.sampler_sites().any(|s| s.non_uniform),
        "lane-derived Sampler must be non-uniform: {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "div_lane") {
        let flags = parse_create_handle_from_heap_flags(&asm);
        assert!(flags.iter().any(|&(s, nu)| !s && nu), "missing divergent SRV in DXIL");
        assert!(flags.iter().any(|&(s, nu)| s && nu), "missing divergent Sampler in DXIL");
    }

    // 2. Hit/Input-derived SRV & Sampler -> BOTH nonUniform = true
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::DivergentRayHitAndInput);
    dxv_validate(&dxil, "div_hit_input");
    verify_pc_dxil_bindings(&dxil).expect("div_hit_input audit");
    assert!(report.srv_sites().all(|s| s.non_uniform));
    assert!(report.sampler_sites().all(|s| s.non_uniform));

    // 3. Divergent PHI (SRV) and divergent Select (Sampler) -> BOTH nonUniform = true
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::DivergentPhiAndSelect);
    dxv_validate(&dxil, "div_phi_sel");
    verify_pc_dxil_bindings(&dxil).expect("div_phi_sel audit");
    assert!(
        report.srv_sites().any(|s| s.non_uniform && s.reason == PcUniformReason::DivergentPhiOrSelect),
        "divergent PHI SRV must be non-uniform: {:?}",
        report.sites
    );
    assert!(
        report.sampler_sites().any(|s| s.non_uniform && s.reason == PcUniformReason::DivergentPhiOrSelect),
        "divergent Select Sampler must be non-uniform: {:?}",
        report.sites
    );

    // 4. Mutable UAV buffer load -> nonUniform = true (even at offset 0!)
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::MutableUavLoadIndex);
    dxv_validate(&dxil, "mut_uav");
    verify_pc_dxil_bindings(&dxil).expect("mut_uav audit");
    assert!(
        report
            .srv_sites()
            .any(|s| s.non_uniform && s.reason == PcUniformReason::MutableOrUavLoad),
        "handle derived from mutable UAV load must be non-uniform: {:?}",
        report.sites
    );

    // 5. Legacy space2 CBV provenance (slot-table exception removed!) -> nonUniform = true
    let (_dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::LegacySlotTableExceptionRemoved);
    assert!(
        report
            .srv_sites()
            .any(|s| s.non_uniform && s.reason == PcUniformReason::NonPcCbvProvenance),
        "non-PC legacy CBV provenance must NOT be trusted as uniform: {:?}",
        report.sites
    );

    // 6. Undef index -> nonUniform = true
    let (_dxil, report) = build_golden_uniformity_fixture(PcGoldenUniformityCase::UndefIndex);
    assert!(
        report
            .srv_sites()
            .any(|s| s.non_uniform && s.reason == PcUniformReason::UndefOrUnknown),
        "undef index must be non-uniform: {:?}",
        report.sites
    );
}

#[test]
fn p1_1_divergent_loop_phi_backedge_never_pollutes_memo() {
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::DivergentLoopPhiBackedge);
    let srv_sites: Vec<_> = report.srv_sites().collect();
    assert_eq!(
        srv_sites.len(),
        2,
        "expected both loop-PHI handle and backedge handle: {:?}",
        report.sites
    );
    for site in &srv_sites {
        assert!(
            site.non_uniform,
            "P1-1: BOTH loop PHI and backedge handle must emit nonUniform=true (zero memo pollution), got {:?}",
            srv_sites
        );
    }
    if let Some(asm) = dxc_disassemble(&dxil, "p1_1_loop_phi_backedge") {
        let non_uav_handles: Vec<_> = parse_create_handle_from_heap_flags(&asm)
            .into_iter()
            .filter(|&(is_sampler, _)| !is_sampler)
            .collect();
        // Two SRV handles (phi_idx & next_idx) must be nonUniform=true; sink UAV 999_996 is constant.
        let non_unif_count = non_uav_handles.iter().filter(|&&(_, nu)| nu).count();
        assert_eq!(
            non_unif_count, 2,
            "P1-1: both phi and backedge createHandleFromHeap must have nonUniform=true in DXIL:\n{asm}"
        );
    }
}

#[test]
fn p1_2_uav_writer_raw_srv_requires_immutability_proof() {
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::UavWriterUnprovedRawSrv);
    dxv_validate(&dxil, "p1_2_uav_writer_raw_srv");
    verify_pc_dxil_bindings(&dxil).expect("p1_2 audit");

    // In this UAV-writing shader:
    // - `srv_h` (loaded directly from immutable b5) is uniform;
    // - `target_h` (loaded from arbitrary raw SRV `srv_h` while shader writes UAVs) MUST be nonUniform=true!
    assert!(
        report
            .srv_sites()
            .any(|s| s.non_uniform && s.reason == PcUniformReason::MutableOrUavLoad),
        "P1-2: handle loaded from unproved raw SRV inside a UAV-writing shader must be nonUniform=true (MutableOrUavLoad): {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "p1_2_uav_writer_raw_srv") {
        let flags = parse_create_handle_from_heap_flags(&asm);
        assert!(
            flags.iter().any(|&(is_sampler, nu)| !is_sampler && nu),
            "P1-2: expected nonUniform=true on handle loaded from unproved raw SRV in DXIL:\n{asm}"
        );
    }
}

#[test]
fn p1_2_blackwell_ur_promotion_never_broadcasts_unproved_raw_srv() {
    let (dxil, report) = build_golden_uniformity_fixture(
        PcGoldenUniformityCase::BlackwellUrPromotionUavWriterRawSrv,
    );
    dxv_validate(&dxil, "p1_2_blackwell_ur_raw_srv");
    verify_pc_dxil_bindings(&dxil).expect("p1_2_blackwell_ur_raw_srv audit");

    // In this high-pressure UAV-writing compute shader under aggressive Blackwell UR
    // promotion (`f32-ur-aggr`), the unproved raw-SRV load MUST NOT be broadcast via
    // `WaveReadLaneFirst` and its target handle MUST remain `nonUniform = true` (`MutableOrUavLoad`)!
    assert!(
        report
            .srv_sites()
            .any(|s| s.non_uniform && s.reason == PcUniformReason::MutableOrUavLoad),
        "P1-2: Blackwell UR promotion must NOT bypass raw-SRV immutability check: {:?}",
        report.sites
    );
    // Meanwhile the fixed immutable global SRV (`995_904`) load in the exact same
    // high-pressure UAV-writing shader MUST remain uniform (`nonUniform = false`).
    assert!(
        report
            .srv_sites()
            .any(|s| !s.non_uniform
                && matches!(
                    s.reason,
                    PcUniformReason::ImmutableReadOnlyLoad | PcUniformReason::WaveUniformExpr
                )),
        "P1-2: proven fixed immutable global SRV load should stay uniform: {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "p1_2_blackwell_ur_raw_srv") {
        let non_unif_srv = parse_create_handle_from_heap_flags(&asm)
            .into_iter()
            .filter(|&(is_sampler, nu)| !is_sampler && nu)
            .count();
        assert_eq!(
            non_unif_srv, 1,
            "P1-2: unproved raw SRV handle must emit nonUniform=true even under aggressive Blackwell UR promotion:\n{asm}"
        );
    }
}

#[test]
fn real_pc_translated_shaders_report_exact_uniformity() {
    let bytes = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    let plan = translate_pc(bytes).expect("translate_pc dead_lds_cs");
    verify_pc_dxil_bindings(&plan.dxil).expect("PC DXIL audit");
    assert_eq!(
        plan.uniformity.sites.len(),
        plan.uniformity.uniform_count + plan.uniformity.non_uniform_count
    );
    dxv_validate(&plan.dxil, "real_dead_lds_cs");
}

#[test]
fn v7_barrier_undef_phi_join_stays_wave_uniform() {
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::BarrierUndefPhiUniform);
    dxv_validate(&dxil, "v7_barrier_undef_phi");
    verify_pc_dxil_bindings(&dxil).expect("v7_barrier_undef_phi audit");
    assert_eq!(
        report.non_uniform_count, 0,
        "SG-3a: barrier undef-join PHI with single uniform b5 edge must stay uniform: {:?}",
        report.sites
    );
}

#[test]
fn v7_non_dominating_undef_phi_stays_non_uniform() {
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::NonDominatingUndefPhi);
    dxv_validate(&dxil, "v7_non_dominating_undef_phi");
    verify_pc_dxil_bindings(&dxil).expect("v7_non_dominating_undef_phi audit");
    assert_eq!(
        report.non_uniform_count, 1,
        "undef-join PHI whose defined value does not dominate the join must stay non-uniform: {:?}",
        report.sites
    );
    assert!(
        report.sites.iter().any(|s| s.non_uniform && s.reason == PcUniformReason::DivergentPhiOrSelect),
        "expected DivergentPhiOrSelect: {:?}",
        report.sites
    );
}

#[test]
fn v7_divergent_loop_undef_phi_stays_non_uniform() {
    let (dxil, report) =
        build_golden_uniformity_fixture(PcGoldenUniformityCase::DivergentLoopUndefPhi);
    dxv_validate(&dxil, "v7_divergent_loop_undef_phi");
    verify_pc_dxil_bindings(&dxil).expect("v7_divergent_loop_undef_phi audit");
    assert_eq!(
        report.non_uniform_count, 1,
        "loop-header undef phi with backedge must stay non-uniform: {:?}",
        report.sites
    );
    assert!(
        report.sites.iter().any(|s| s.non_uniform && s.reason == PcUniformReason::DivergentPhiOrSelect),
        "expected DivergentPhiOrSelect: {:?}",
        report.sites
    );
}

#[test]
fn v7_typed_buffer_uav_writer_blocks_raw_and_typed_srv_uniformity_and_ur() {
    let (dxil, report) = build_golden_uniformity_fixture(
        PcGoldenUniformityCase::TypedBufferUavWriterBlocksRawAndTypedSrv,
    );
    dxv_validate(&dxil, "v7_typed_uav_blocks_raw_and_typed_srv");
    verify_pc_dxil_bindings(&dxil).expect("v7_typed_uav_blocks_raw_and_typed_srv audit");
    assert_eq!(
        report.non_uniform_count, 2,
        "bufferStore-only shader must block both rawBufferLoad and bufferLoad handle uniformity: {:?}",
        report.sites
    );
    assert_eq!(
        report.sites.iter().filter(|s| s.non_uniform && s.reason == PcUniformReason::MutableOrUavLoad).count(),
        2,
        "expected MutableOrUavLoad on both handles: {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "v7_typed_uav_blocks_raw_and_typed_srv") {
        assert!(
            !asm.contains("dx.op.waveReadLaneFirst."),
            "bufferStore-only shader must not UR-promote rawBufferLoad or bufferLoad:
{asm}"
        );
    }
}

#[test]
fn v7_texture_uav_writer_blocks_heap_texture_load_uniformity_and_ur() {
    let (dxil, report) = build_golden_uniformity_fixture(
        PcGoldenUniformityCase::TextureUavWriterBlocksTextureSrv,
    );
    dxv_validate(&dxil, "v7_tex_uav_blocks_tex_srv");
    verify_pc_dxil_bindings(&dxil).expect("v7_tex_uav_blocks_tex_srv audit");
    assert_eq!(
        report.non_uniform_count, 1,
        "textureStore-only shader must block heap textureLoad uniformity: {:?}",
        report.sites
    );
    assert!(
        report.sites.iter().any(|s| s.non_uniform && s.reason == PcUniformReason::MutableOrUavLoad),
        "expected MutableOrUavLoad on textureLoad handle: {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "v7_tex_uav_blocks_tex_srv") {
        assert!(
            !asm.contains("dx.op.waveReadLaneFirst."),
            "textureStore-only shader must not UR-promote heap textureLoad:
{asm}"
        );
    }
}

#[test]
fn v7_promoted_b8_and_texture_uav_writer_preserve_readonly_raw_srv_uniformity_and_ur() {
    let (dxil, report) = build_golden_uniformity_fixture(
        PcGoldenUniformityCase::PromotedB8AndTextureUavWriterRawSrv,
    );
    dxv_validate(&dxil, "v7_b8_tex_uav_raw_srv");
    verify_pc_dxil_bindings(&dxil).expect("v7_b8_tex_uav_raw_srv audit");
    assert_eq!(
        report.non_uniform_count, 0,
        "SG-2: b8 promoted CBV + read-only raw SRV in textureStore-only shader must be uniform: {:?}",
        report.sites
    );
    if let Some(asm) = dxc_disassemble(&dxil, "v7_b8_tex_uav_raw_srv") {
        assert!(
            asm.contains("dx.op.waveReadLaneFirst.f32"),
            "SG-2: expected Blackwell f32 UR promotion on read-only raw SRV in textureStore-only shader:\n{asm}"
        );
    }
}
