//! Integration tests for Phase 2 Native PC SM 6.6 Bindless universal 48-DWORD
//! root serialization, DXIL lowering, fixed globals, low-domain clamp isolation,
//! and targeted regressions for P1-3, P1-4, P1-5, P1-6, P1-7, P1-8, and P1-10.

#[allow(dead_code)]
mod pc_tools;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use larp_shader::emit::pc_lower::{
    build_pc_diagnostic_uav_flags_fixture, build_pc_fixed_slots_and_clamps_fixture,
};
use larp_shader::emit::{
    ParsedRts0Param, PcCbvBankAssignment, PcCbvSourceKey, PcSourceKey, RTS0_PARAM_CBV,
    RTS0_RANGE_UAV, buffer_op_shape, build_universal_pc_root_blob, extract_pc_program,
    image_dim_shape, is_comparison_sample_op, link_pc_pass_with_cbv_plan,
    link_rr_raw_union_schema, quad_mask_ps_pc, recompute_pass_link_hash, translate, translate_pc,
    RectTransform, RectVsPlan, translate_pc_extracted, translate_pc_linked, translate_pc_linked_rect_expanded,
    translate_pc_linked_rect_list, translate_pc_with_layout, translate_pc_with_linked_plan,
    universal_pc_root_blob, universal_pc_root_blob_blake3, universal_pc_root_blob_sha256,
    validate_universal_pc_root_blob, verify_pc_dxil_bindings,
};
use larp_shader::{HwStage, ResourceType, RootParam, RootType, UsedResource};
use larp_shader_abi::emit::sampler::TITLE_SAMPLERS;
use larp_shader_abi::pc::{
    PC_LEGACY_SAMPLER_CLAMP_SLOT, PC_SLOT_GLOBAL_DIRECTORY_SRV, PC_SLOT_GLOBAL_FAULT_UAV,
    PC_SLOT_GLOBAL_SHIFT_SRV, PC_SLOT_GLOBAL_STRIDE_SRV, PC_SLOT_INVALID_NULL_SRV,
    PC_SLOT_LEGACY_TITLE_CLAMP_NULL, PC_SLOT_LOOP_REPORT_UAV, PC_SLOT_MESH_REPORT_UAV,
    PC_SLOT_NVAPI_OP98_MARKER_UAV, PcAbiError, PcAccessFlags, PcBindingLocation, PcBindingMetadataNeeds,
    PcBindingSpec, PcCbvBank, PcComponentType, PcInlineCbv, PcPassBlockAddr, PcPassLayout, PcPipelineFamily, PcProgramLayout,
    PcResourceAccess, PcResourceShape, PcStage, UNIVERSAL_PC_ROOT_DWORDS, UNIVERSAL_PC_ROOT_FLAGS,
    UNIVERSAL_PC_ROOT_PARAMS, UNIVERSAL_PC_STATIC_SAMPLER_COUNT, empty_cbv_banks,
};

const ROOT_CBV_OVERFLOW_CS_FIXTURE: &[u8] = include_bytes!("pc-fixtures/root-cbv-overflow-cs.dxbc");

fn dxv_validate(dxil: &[u8], tag: &str) {
    let Some(dxv) = pc_tools::on_path("dxv") else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("larp_pc_bindless_{tag}.dxil"));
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
    let tmp = std::env::temp_dir().join(format!("larp_pc_dis_{tag}.dxil"));
    std::fs::write(&tmp, dxil).expect("write tmp dxil");
    let out = Command::new(&dxc)
        .args(["-dumpbin"])
        .arg(&tmp)
        .output()
        .expect("run dxc -dumpbin");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "dxc -dumpbin failed on {tag}: {}",
        String::from_utf8_lossy(&out.stderr),
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}


const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_mov_b32_lit(sdst: u8, lit: u32) -> [u32; 2] {
    [0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | 0xFF, lit]
}

const fn s_lshl_b32(sdst: u8, src0: u8, shift_inline: u8) -> u32 {
    // SOP2 op=0x1e (s_lshl_b32): bits 23..29 = 0x1e, sdst 16..22, ssrc1 8..15, ssrc0 0..7
    0x8000_0000 | (0x1eu32 << 23) | ((sdst as u32) << 16) | ((shift_inline as u32) << 8) | (src0 as u32)
}

const fn s_load_dwordx4_reg(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x02 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (soffset as u32) << 25,
    ]
}

const fn s_load_dwordx8_null(dst: u8, base: u8) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x03 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        125u32 << 25,
    ]
}

const fn s_buffer_load_dword_reg(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x08 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (soffset as u32) << 25,
    ]
}

const fn buffer_load_dword_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        (0x38u32 << 26) | (0x0C << 18) | (1 << 12),
        (0x80u32 << 24) | (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        (0x38u32 << 26) | (0x1C << 18),
        (0x80u32 << 24) | (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8),
    ]
}

const fn v_mov_b32_from_s(vdst: u8, ssrc: u8) -> u32 {
    0x7E00_0000 | ((vdst as u32) << 17) | (0x01 << 9) | (ssrc as u32)
}

const fn v_mov_b32_zero(vdst: u8) -> u32 {
    0x7E00_0000 | ((vdst as u32) << 17) | (0x01 << 9) | 128
}

const fn image_sample_lz_2d(vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    [
        (0x3Cu32 << 26) | (0x27 << 18) | (0xF << 8) | (1 << 3),
        (((ssamp as u32) >> 2) << 21) | (((srsrc as u32) >> 2) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn image_load_2d_r(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // MIMG op=0x00 (`image_load`), dmask=0x1, dim=1 (2D, unorm=0)
    [
        (0x3Cu32 << 26) | (0x1 << 8) | (1 << 3),
        (((srsrc as u32) >> 2) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn v_add_nc_u32_inline(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    // VOP2 op=0x25 (`v_add_nc_u32`): bits 25..30 = 0x25, vdst 17..24, vsrc1 9..16, src0 0..8
    (0x25u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
}

const fn v_add_f32_inline(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    // VOP2 op=0x03 (`v_add_f32`): bits 25..30 = 0x03, vdst 17..24, vsrc1 9..16, src0 0..8
    (0x03u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
}

const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    // SOPC op=0x06 (`s_cmp_eq_u32`): 0xBF00_0000 | op<<16 | src1<<8 | src0
    0xBF00_0000 | (0x06u32 << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cselect_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    // SOP2 op=0x0a (`s_cselect_b32`): 0x8000_0000 | op<<23 | sdst<<16 | src1<<8 | src0
    0x8000_0000 | (0x0au32 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_load_dwordx8_off(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x03 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (125u32 << 25) | (byte_offset & 0x1F_FFFF),
    ]
}

fn write_word(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_qword(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

const NATIVE_RECORD: usize = 0x68;
const NATIVE_STAGE_DATA: usize = NATIVE_RECORD + 0x54;

fn native_payload(
    record_slot: usize,
    stage_data_len: usize,
    code: &[u32],
    layout: &[RootParam],
    used: &[UsedResource],
    vgprs: u16,
) -> Vec<u8> {
    fn root_type_raw(r: RootType) -> u32 {
        match r {
            RootType::Constants => 0,
            RootType::Descriptor => 1,
            RootType::Table => 3,
            RootType::ImmediateSampler => 4,
            RootType::ResourceHeap => 5,
            RootType::SamplerHeap => 6,
            RootType::Other(n) => n,
        }
    }
    fn res_type_raw(k: ResourceType) -> u8 {
        match k {
            ResourceType::Srv => 0,
            ResourceType::Sampler => 1,
            ResourceType::Cbv => 2,
            ResourceType::Uav => 3,
            ResourceType::Other(n) => n,
        }
    }

    let root_layout_off = NATIVE_STAGE_DATA + stage_data_len;
    let used_off = root_layout_off + layout.len() * 20;
    let code_off = used_off + used.len() * 20;

    let mut payload = vec![0u8; code_off];
    write_qword(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        write_qword(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    write_qword(&mut payload, record_slot, NATIVE_RECORD as u64);
    write_qword(&mut payload, NATIVE_RECORD, code_off as u64);
    write_qword(&mut payload, NATIVE_RECORD + 8, (code.len() * 4) as u64);
    write_word(&mut payload, NATIVE_RECORD + 0x14, 1 << 5); // Wave32
    write_qword(&mut payload, NATIVE_RECORD + 0x28, root_layout_off as u64);
    write_qword(&mut payload, NATIVE_RECORD + 0x30, used_off as u64);
    write_word(&mut payload, NATIVE_RECORD + 0x38, layout.len() as u32);
    write_word(&mut payload, NATIVE_RECORD + 0x3c, used.len() as u32);
    write_word(&mut payload, NATIVE_RECORD + 0x50, u32::from(vgprs));
    for (i, rp) in layout.iter().enumerate() {
        let at = root_layout_off + i * 20;
        write_word(&mut payload, at, root_type_raw(rp.root));
        write_word(&mut payload, at + 4, rp.table_offset_dwords);
        write_word(&mut payload, at + 8, rp.sgprs);
        write_word(&mut payload, at + 12, rp.base_register);
        payload[at + 16] = rp.user_data;
        payload[at + 17] = rp.slot;
    }
    for (i, u) in used.iter().enumerate() {
        let at = used_off + i * 20;
        payload[at] = res_type_raw(u.kind);
        payload[at + 1] = root_type_raw(u.root) as u8;
        write_word(&mut payload, at + 4, u.table_offset_dwords);
        write_word(&mut payload, at + 8, u.lower_bound);
        write_word(&mut payload, at + 12, u.stride);
        payload[at + 16] = u.dwords;
        payload[at + 17] = u.user_data;
        payload[at + 18] = u.slot;
    }
    payload.extend(code.iter().flat_map(|w| w.to_le_bytes()));
    payload
}

fn native_container(program: u32, payload: &[u8], parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101_u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut compressed, &fssm, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);

    let mut container = vec![0; 32 + 4 * (parts.len() + 1)];
    for (i, (name, data)) in parts.iter().enumerate() {
        assert!(data.len().is_multiple_of(4));
        let at = container.len() as u32;
        write_word(&mut container, 32 + 4 * i, at);
        container.extend(*name);
        container.extend((data.len() as u32).to_le_bytes());
        container.extend(data);
    }
    let dxil_part = container.len();
    let part_data = dxil_part + 8;
    let xdat = part_data + 24;
    let native_blob = xdat + 24;
    container.resize(native_blob, 0);
    container[..4].copy_from_slice(b"DXBC");
    write_word(&mut container, 20, 1);
    write_word(&mut container, 28, parts.len() as u32 + 1);
    write_word(&mut container, 32 + 4 * parts.len(), dxil_part as u32);
    container[dxil_part..dxil_part + 4].copy_from_slice(b"DXIL");
    write_word(&mut container, part_data, program);
    container[part_data + 8..part_data + 12].copy_from_slice(b"DXIL");
    write_word(&mut container, part_data + 12, 0x106);
    container[xdat..xdat + 4].copy_from_slice(b"XDAT");
    write_word(&mut container, xdat + 4, 1);
    write_word(&mut container, xdat + 8, 0x24);
    write_word(&mut container, xdat + 12, 0x0d);
    write_word(&mut container, xdat + 16, (native_blob - part_data) as u32);
    write_word(&mut container, xdat + 20, (24 + packed.len()) as u32);
    container.extend(b"XBCH");
    container.extend(3_u32.to_le_bytes());
    container.extend((packed.len() as u64).to_le_bytes());
    container.extend((fssm.len() as u64).to_le_bytes());
    container.extend_from_slice(packed);

    let size = container.len().next_multiple_of(4);
    container.resize(size, 0);
    write_word(&mut container, 24, size as u32);
    write_word(&mut container, dxil_part + 4, (size - part_data) as u32);
    write_word(&mut container, part_data + 4, ((size - part_data) / 4) as u32);
    container
}

/// Builds a minimal valid GFX10 compute DXBC container (`XDAT`/`XBCH`/`FSSM`)
/// with custom `RootParam`s, `UsedResource`s, and GFX10 machine code.
fn build_synthetic_cs_dxbc(
    code: &[u32],
    layout: &[RootParam],
    used: &[UsedResource],
    vgprs: u16,
    threads: [u32; 3],
) -> Vec<u8> {
    let mut payload = native_payload(0x60, 0x34, code, layout, used, vgprs);
    // COMPUTE_PGM_RSRC2: user_sgpr_count (bits 1..5) + tgid_x_en (bit 7) + tidig_comp_cnt = 1 (bit 11).
    let user_sgprs = layout
        .iter()
        .map(|rp| u32::from(rp.user_data) + rp.sgprs)
        .max()
        .unwrap_or(0)
        .min(16);
    write_word(
        &mut payload,
        NATIVE_STAGE_DATA + 0x24,
        (user_sgprs << 1) | (1 << 7) | (1 << 11),
    );
    for (axis, size) in threads.into_iter().enumerate() {
        write_word(&mut payload, NATIVE_STAGE_DATA + 0x28 + 4 * axis, size);
    }
    native_container(0x50066, &payload, &[])
}

/// Builds a synthetic GFX10 compute DXBC container that also carries a real
/// `PSV0` resource binding table `(psv_kind, register_space, lower_bound, upper_bound)`.
fn build_synthetic_cs_dxbc_with_psv0(
    code: &[u32],
    layout: &[RootParam],
    used: &[UsedResource],
    vgprs: u16,
    threads: [u32; 3],
    psv0_ranges: &[(u32, u32, u32, u32)],
) -> Vec<u8> {
    let base = build_synthetic_cs_dxbc(code, layout, used, vgprs, threads);
    // Extract the raw `DXIL` part payload from `base` (header 36 + 8-byte part hdr = 44).
    let dxil_len = u32::from_le_bytes(base[40..44].try_into().unwrap()) as usize;
    let dxil_data = &base[44..44 + dxil_len];

    // Construct a minimal valid `PSV0` chunk:
    // `[info_size=48][48 zero bytes][count][stride=24][count * 24 bytes]`.
    let mut psv0 = Vec::new();
    let info_size = 48u32;
    psv0.extend_from_slice(&info_size.to_le_bytes());
    psv0.resize(4 + info_size as usize, 0);
    psv0.extend_from_slice(&(psv0_ranges.len() as u32).to_le_bytes());
    psv0.extend_from_slice(&24u32.to_le_bytes());
    for &(kind, space, lo, hi) in psv0_ranges {
        psv0.extend_from_slice(&kind.to_le_bytes());
        psv0.extend_from_slice(&space.to_le_bytes());
        psv0.extend_from_slice(&lo.to_le_bytes());
        psv0.extend_from_slice(&hi.to_le_bytes());
        psv0.extend_from_slice(&0u32.to_le_bytes());
        psv0.extend_from_slice(&0u32.to_le_bytes());
    }

    // Assemble a standard 2-part DXBC container (`DXIL` + `PSV0`).
    let part_count = 2u32;
    let header_len = 32 + 4 * part_count as usize;
    let dxil_off = header_len;
    let dxil_padded = dxil_data.len().next_multiple_of(4);
    let psv0_off = dxil_off + 8 + dxil_padded;
    let psv0_padded = psv0.len().next_multiple_of(4);
    let total_size = psv0_off + 8 + psv0_padded;

    let mut out = vec![0u8; total_size];
    out[..4].copy_from_slice(b"DXBC");
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[28..32].copy_from_slice(&part_count.to_le_bytes());
    out[32..36].copy_from_slice(&(dxil_off as u32).to_le_bytes());
    out[36..40].copy_from_slice(&(psv0_off as u32).to_le_bytes());

    out[dxil_off..dxil_off + 4].copy_from_slice(b"DXIL");
    out[dxil_off + 4..dxil_off + 8].copy_from_slice(&(dxil_data.len() as u32).to_le_bytes());
    out[dxil_off + 8..dxil_off + 8 + dxil_data.len()].copy_from_slice(dxil_data);

    out[psv0_off..psv0_off + 4].copy_from_slice(b"PSV0");
    out[psv0_off + 4..psv0_off + 8].copy_from_slice(&(psv0.len() as u32).to_le_bytes());
    out[psv0_off + 8..psv0_off + 8 + psv0.len()].copy_from_slice(&psv0);
    out
}

/// Builds a synthetic GFX10 compute DXBC container with BOTH `PSV0` and a minimal
/// v1.1 `RTS0` chunk (whose single descriptor table sits at `rts0_slot` declaring
/// `(range_type, num_descriptors, base_register, register_space, desc_offset)`).
#[allow(clippy::too_many_arguments)]
fn build_synthetic_cs_dxbc_with_psv0_and_rts0(
    code: &[u8],
    psv0_ranges: &[(u32, u32, u32, u32)],
    rts0_table_range: (u32, u32, u32, u32, u32),
) -> Vec<u8> {
    // Re-extract DXIL part from `code` (a container built by `build_synthetic_cs_dxbc`).
    let dxil_len = u32::from_le_bytes(code[40..44].try_into().unwrap()) as usize;
    let dxil_data = &code[44..44 + dxil_len];

    // PSV0 chunk
    let mut psv0 = Vec::new();
    let info_size = 48u32;
    psv0.extend_from_slice(&info_size.to_le_bytes());
    psv0.resize(4 + info_size as usize, 0);
    psv0.extend_from_slice(&(psv0_ranges.len() as u32).to_le_bytes());
    psv0.extend_from_slice(&24u32.to_le_bytes());
    for &(kind, space, lo, hi) in psv0_ranges {
        for w in [kind, space, lo, hi, 0u32, 0u32] {
            psv0.extend_from_slice(&w.to_le_bytes());
        }
    }

    // Minimal RTS0 v1.1 chunk: 1 DescriptorTable param at slot 0 with 1 range (24B).
    let (rtype, num_desc, base_reg, space, desc_off) = rts0_table_range;
    let mut rts0 = Vec::new();
    // Header: version=2, num_params=1, params_off=24, num_samplers=0, samplers_off=68, flags=0
    for w in [2u32, 1, 24, 0, 68, 0] {
        rts0.extend_from_slice(&w.to_le_bytes());
    }
    // Param 0 header (12B @24): type=0 (DescriptorTable), visibility=0, payload_off=36
    for w in [0u32, 0, 36] {
        rts0.extend_from_slice(&w.to_le_bytes());
    }
    // Table payload (8B @36): num_ranges=1, ranges_off=44
    for w in [1u32, 44] {
        rts0.extend_from_slice(&w.to_le_bytes());
    }
    // Range1 (24B @44): rtype, num_desc, base_reg, space, flags=0, desc_off
    for w in [rtype, num_desc, base_reg, space, 0u32, desc_off] {
        rts0.extend_from_slice(&w.to_le_bytes());
    }

    let part_count = 3u32;
    let header_len = 32 + 4 * part_count as usize;
    let dxil_off = header_len;
    let psv0_off = dxil_off + 8 + dxil_data.len().next_multiple_of(4);
    let rts0_off = psv0_off + 8 + psv0.len().next_multiple_of(4);
    let total_size = rts0_off + 8 + rts0.len().next_multiple_of(4);

    let mut out = vec![0u8; total_size];
    out[..4].copy_from_slice(b"DXBC");
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[28..32].copy_from_slice(&part_count.to_le_bytes());
    out[32..36].copy_from_slice(&(dxil_off as u32).to_le_bytes());
    out[36..40].copy_from_slice(&(psv0_off as u32).to_le_bytes());
    out[40..44].copy_from_slice(&(rts0_off as u32).to_le_bytes());

    out[dxil_off..dxil_off + 4].copy_from_slice(b"DXIL");
    out[dxil_off + 4..dxil_off + 8].copy_from_slice(&(dxil_data.len() as u32).to_le_bytes());
    out[dxil_off + 8..dxil_off + 8 + dxil_data.len()].copy_from_slice(dxil_data);

    out[psv0_off..psv0_off + 4].copy_from_slice(b"PSV0");
    out[psv0_off + 4..psv0_off + 8].copy_from_slice(&(psv0.len() as u32).to_le_bytes());
    out[psv0_off + 8..psv0_off + 8 + psv0.len()].copy_from_slice(&psv0);

    out[rts0_off..rts0_off + 4].copy_from_slice(b"RTS0");
    out[rts0_off + 4..rts0_off + 8].copy_from_slice(&(rts0.len() as u32).to_le_bytes());
    out[rts0_off + 8..rts0_off + 8 + rts0.len()].copy_from_slice(&rts0);
    out
}

#[test]
fn universal_48_dword_rts0_root_blob_is_exact_and_deterministic() {
    let blob_a = universal_pc_root_blob();
    let blob_b = build_universal_pc_root_blob();
    assert_eq!(blob_a, blob_b, "universal root blob must be deterministic");
    assert_eq!(
        universal_pc_root_blob_sha256(),
        larp_shader::emit::sha256(&blob_a)
    );
    assert_eq!(
        universal_pc_root_blob_blake3(),
        *blake3::hash(&blob_a).as_bytes()
    );

    let parsed = validate_universal_pc_root_blob(&blob_a).expect("valid universal RTS0 v1.1");
    assert_eq!(parsed.version, 2);
    assert_eq!(parsed.flags, UNIVERSAL_PC_ROOT_FLAGS);
    assert_eq!(parsed.total_dwords, UNIVERSAL_PC_ROOT_DWORDS);
    assert_eq!(parsed.total_dwords, 48);
    assert_eq!(parsed.params.len(), 19);
    assert_eq!(parsed.static_samplers.len(), UNIVERSAL_PC_STATIC_SAMPLER_COUNT);
    assert_eq!(parsed.static_samplers.len(), 27);

    // Check every ordinal explicitly: b0..b3 CBVs, b4 x12, b5 CBV, b13 s50 CBV, b0 s51 x4, u127 s99 UAV table.
    for reg in 0..=3u32 {
        assert_eq!(
            parsed.params[reg as usize],
            ParsedRts0Param::Descriptor {
                param_type: RTS0_PARAM_CBV,
                visibility: 0,
                shader_register: reg,
                register_space: 0,
                flags: 0x4,
            }
        );
    }
    assert_eq!(
        parsed.params[4],
        ParsedRts0Param::Constants {
            visibility: 0,
            shader_register: 4,
            register_space: 0,
            num_32bit_values: 12,
        }
    );
    assert_eq!(
        parsed.params[5],
        ParsedRts0Param::Descriptor {
            param_type: RTS0_PARAM_CBV,
            visibility: 0,
            shader_register: 5,
            register_space: 0,
            flags: 0x4,
        }
    );
    assert_eq!(
        parsed.params[6],
        ParsedRts0Param::Descriptor {
            param_type: RTS0_PARAM_CBV,
            visibility: 0,
            shader_register: 13,
            register_space: 50,
            flags: 0x4,
        }
    );
    assert_eq!(
        parsed.params[7],
        ParsedRts0Param::Constants {
            visibility: 0,
            shader_register: 0,
            register_space: 51,
            num_32bit_values: 4,
        }
    );
    match &parsed.params[8] {
        ParsedRts0Param::DescriptorTable { visibility, ranges } => {
            assert_eq!(*visibility, 0);
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0].range_type, RTS0_RANGE_UAV);
            assert_eq!(ranges[0].num_descriptors, 1);
            assert_eq!(ranges[0].base_shader_register, 127);
            assert_eq!(ranges[0].register_space, 99);
            assert_eq!(ranges[0].flags, 0x2);
        }
        other => panic!("expected DescriptorTable at ordinal 8, got {other:?}"),
    }

    for (idx, (got, expected)) in parsed
        .static_samplers
        .iter()
        .zip(TITLE_SAMPLERS.iter())
        .enumerate()
    {
        assert_eq!(got.shader_register, idx as u32);
        assert_eq!(got.register_space, 0);
        assert_eq!(got.visibility, 0);
        assert_eq!(got.words, *expected);
    }

    assert_eq!(parsed.params[9], ParsedRts0Param::Descriptor {
        param_type: RTS0_PARAM_CBV,
        visibility: 0,
        shader_register: 6,
        register_space: 0,
        flags: 0x4,
    });
    assert_eq!(UNIVERSAL_PC_ROOT_PARAMS.len(), 19);
}

#[test]
fn fixed_globals_markers_b0_to_b5_and_low_domain_clamps_validate() {
    for include_nvapi in [false, true] {
        let tag = if include_nvapi { "with_nvapi" } else { "no_nvapi" };
        let (dxil, report) = build_pc_fixed_slots_and_clamps_fixture(include_nvapi);
        dxv_validate(&dxil, tag);

        let audit = verify_pc_dxil_bindings(&dxil)
            .unwrap_or_else(|e| panic!("PC DXIL audit failed ({tag}): {e}"));
        assert_eq!((audit.shader_model_major, audit.shader_model_minor), (6, 6));
        assert!(audit.uses_resource_heap);
        assert!(audit.uses_sampler_heap);
        assert_eq!(audit.uses_nvapi_op98, include_nvapi);

        for reg in 0..=5u32 {
            assert!(
                audit
                    .bindings
                    .iter()
                    .any(|b| b.kind == 2 && b.space == 0 && b.lower_bound == reg),
                "missing b{reg} space0 CBV in PSV0"
            );
        }
        assert!(
            !audit.bindings.iter().any(|b| matches!(b.space, 1..=4)),
            "forbidden legacy spaces 1..4 found in PSV0: {:?}",
            audit.bindings
        );

        assert!(
            report.uniform_count >= 6,
            "expected >= 6 uniform fixed global/marker handles, got {:?}",
            report.sites
        );
        assert_eq!(
            report.non_uniform_count, 2,
            "expected exactly 2 divergent legacy clamped handles (tex + sampler), got {:?}",
            report.sites
        );
        assert!(report.sampler_sites().all(|s| s.non_uniform));

        if let Some(asm) = dxc_disassemble(&dxil, tag) {
            for fixed_slot in [
                PC_SLOT_GLOBAL_STRIDE_SRV,
                PC_SLOT_GLOBAL_SHIFT_SRV,
                PC_SLOT_GLOBAL_DIRECTORY_SRV,
                PC_SLOT_GLOBAL_FAULT_UAV,
                PC_SLOT_LOOP_REPORT_UAV,
                PC_SLOT_MESH_REPORT_UAV,
            ] {
                assert!(
                    asm.contains(&format!("i32 {fixed_slot},")),
                    "expected fixed global/marker slot {fixed_slot} in DXIL disassembly"
                );
            }
            assert!(
                asm.contains(&format!("i32 {PC_SLOT_LEGACY_TITLE_CLAMP_NULL})")),
                "expected legacy ResourceHeap clamp at {PC_SLOT_LEGACY_TITLE_CLAMP_NULL}"
            );
            assert!(
                asm.contains(&format!("i32 {PC_LEGACY_SAMPLER_CLAMP_SLOT})")),
                "expected legacy SamplerHeap clamp at {PC_LEGACY_SAMPLER_CLAMP_SLOT}"
            );
            assert_eq!(PC_SLOT_NVAPI_OP98_MARKER_UAV, 999_998);
        }
    }
}

#[test]
fn real_fixtures_translate_cleanly_with_zero_legacy_spaces() {
    let fixtures: &[(&str, &[u8])] = &[
        ("vs_fp16_pack2", include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin")),
        ("ps_fp16_pack2", include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin")),
        ("ms_fp16_pack2", include_bytes!("mesh-fp16-io/ms-fp16-pack2.bin")),
        ("ps_flat_mixed16", include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin")),
        ("ms_flat_mixed16", include_bytes!("mesh-fp16-io/ms-flat-mixed16.bin")),
        ("dead_lds_cs", include_bytes!("rayquery-dead-lds/dead_lds_cs.bin")),
        ("sparse_lds_cs", include_bytes!("rayquery-dead-lds/sparse_lds_cs.bin")),
        ("f16_pack_rne", include_bytes!("w6-f16-pack/f16_pack_rne.bin")),
    ];

    for &(name, bytes) in fixtures {
        let plan = translate_pc(bytes)
            .unwrap_or_else(|e| panic!("translate_pc failed on fixture {name}: {e}"));
        let audit = verify_pc_dxil_bindings(&plan.dxil)
            .unwrap_or_else(|e| panic!("PC DXIL audit failed on {name}: {e}"));
        assert!((audit.shader_model_major, audit.shader_model_minor) >= (6, 6));
        assert!(
            !audit.bindings.iter().any(|b| matches!(b.space, 1..=4)),
            "{name}: emitted forbidden space1..4 binding: {:?}",
            audit.bindings
        );
        assert_eq!(plan.root_blob_sha256, universal_pc_root_blob_sha256());
        dxv_validate(&plan.dxil, name);
    }

    // Multi-stage linking: VS + PS share one linked PcPassLayout.
    let vs = include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin");
    let ps = include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin");
    let (gfx_pass, gfx_plans) =
        translate_pc_linked(PcPipelineFamily::Graphics, 0, &[vs, ps]).expect("VS+PS PC link");
    assert_eq!(gfx_plans.len(), 2);
    assert_eq!(gfx_plans[0].pass_layout.link_hash, gfx_pass.link_hash);
    assert_eq!(gfx_plans[1].pass_layout.link_hash, gfx_pass.link_hash);
    dxv_validate(&gfx_plans[0].dxil, "linked_vs");
    dxv_validate(&gfx_plans[1].dxil, "linked_ps");

    // PC quad_mask_ps uses b4 space0 (Ordinal 4), zero legacy b0 UserData.
    let qm = quad_mask_ps_pc(&gfx_plans[0].dxil).expect("quad_mask_ps_pc");
    let qm_audit = verify_pc_dxil_bindings(&qm).expect("quad_mask_ps_pc audit");
    assert!(
        qm_audit
            .bindings
            .iter()
            .any(|b| b.kind == 2 && b.space == 0 && b.lower_bound == 4),
        "quad_mask_ps_pc must bind b4 space0"
    );
    dxv_validate(&qm, "quad_mask_ps_pc");
}

#[test]
fn verify_pc_dxil_bindings_rejects_legacy_space1_to_space4_shaders() {
    let bytes = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    let legacy = translate(bytes).expect("legacy translate");
    let extracted = extract_pc_program(bytes, 0).expect("extract_pc_program");
    let has_legacy_space = !legacy.root_srvs.is_empty()
        || !legacy.root_uavs.is_empty()
        || !legacy.root_cbvs.is_empty()
        || !legacy.flat_tables.is_empty()
        || !legacy.promo_cbvs.is_empty()
        || !legacy.static_views.is_empty();
    if has_legacy_space {
        assert!(
            verify_pc_dxil_bindings(&legacy.dxil).is_err(),
            "verify_pc_dxil_bindings MUST reject legacy shader with space1..4 bindings"
        );
    }
    let pc = translate_pc(bytes).expect("translate_pc");
    assert_eq!(pc.shader_hash, extracted.shader_hash);
    verify_pc_dxil_bindings(&pc.dxil).expect("PC translation must pass audit");
}

#[test]
fn p1_3_dynamic_array_shared_identity_rejects_mixed_and_fails_closed() {
    // 1. Static and dynamic keys for the same table entry MUST share one semantic_id!
    let k_static = PcSourceKey::TableEntry {
        table_slot: 1,
        entry_idx: 4,
        is_sampler: false,
    };
    let k_dyn = PcSourceKey::TableDynamicArray {
        table_slot: 1,
        base_entry: 4,
        is_sampler: false,
    };
    assert_eq!(
        k_static.semantic_id(),
        k_dyn.semantic_id(),
        "P1-3: static and dynamic uses of the same table producer must share one semantic_id"
    );

    // 2. Cross-stage linking rejects mixed static (VS) vs dynamic (PS) on that shared ID!
    let sem = k_static.semantic_id();
    let spec_static = PcBindingSpec {
        semantic_id: sem,
        array_element: 0,
        producer_id: 0x1111,
        access: PcResourceAccess::ReadOnly,
        shape: PcResourceShape::BufferRaw,
        comp_type: PcComponentType::None,
        comp_count: 0,
        stride: 0,
        comparison: false,
        statically_addressed: true,
        metadata: PcBindingMetadataNeeds {
            byte_length: false,
            stride: false,
            raw_bias: true,
            validity_word: false,
        },
    };
    let specs_dyn: Vec<PcBindingSpec> = (0..3)
        .map(|elem| PcBindingSpec {
            array_element: elem,
            statically_addressed: false,
            ..spec_static
        })
        .collect();
    let vs_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        0,
        vec![spec_static],
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("build vs static");
    let ps_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Ps,
        0,
        specs_dyn,
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("build ps dynamic");
    let err = PcPassLayout::link(PcPipelineFamily::Graphics, 0, &[vs_prog, ps_prog])
        .expect_err("P1-3: linking static + dynamic on shared producer must fail");
    assert!(
        matches!(err, PcAbiError::MixedInlineDynamicArray { semantic_id, .. } if semantic_id == sem),
        "expected MixedInlineDynamicArray, got {err:?}"
    );

    // 3. Synthetic compute shader with a dynamic table load (`s_load_dwordx4 s[4:7], s[0:1], s2`
    //    where s0 is Table slot 0, s2 is Constants slot 1 * 32):
    //    - With ONLY 1 UsedResource (no bounded extent), `extract_pc_program` MUST fail closed!
    //    - With 3 contiguous UsedResource entries (actual producer extent = 3), `extract_pc_program`
    //      extracts exact `count == 3` AND `translate_pc_with_layout` fails closed if the linked
    //      layout omits that `PcArrayBindingRange` (zero silent scalar fallback)!
    //    s_mov_b32 s1, 0            (0xBE81_0080)
    //    s_lshl_b32 s3, s2, 5       (0x8E03_8502)
    //    s_load_dwordx4 s[4:7], s[0:1], s3 (SMEM op=2, sbase=0, sdst=4, soffset=3)
    //    s_waitcnt lgkmcnt(0)       (0xBF8C_C07F)
    //    buffer_load_dword v1, v0, s[4:7], 0 offen (MUBUF op=0x14, offen=1)
    //    s_waitcnt vmcnt(0)         (0xBF8C_3F70)
    //    s_endpgm                   (0xBF81_0000)
    let mut code = vec![
        s_mov_b32(1, 128),          // s_mov_b32 s1, 0
        s_mov_b32(5, 128),          // s_mov_b32 s5, 0 (high half of UAV table s[4:5])
        s_lshl_b32(3, 2, 128 + 5),  // s_lshl_b32 s3, s2, 5
    ];
    code.extend_from_slice(&s_load_dwordx4_reg(8, 0, 3));
    code.extend_from_slice(&s_load_dwordx4_reg(12, 4, 125));
    code.push(0xBF8C_C07Fu32); // s_waitcnt lgkmcnt(0)
    code.extend_from_slice(&buffer_load_dword_offen(1, 0, 8));
    code.push(0xBF8C_3F70u32); // s_waitcnt vmcnt(0)
    code.extend_from_slice(&buffer_store_dword(1, 12));
    code.push(0xBF81_0000u32); // s_endpgm
    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        },
    ];
    let uav_used = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 4,
        slot: 2,
    };
    let single_used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        uav_used,
    ];
    let unbounded_dxbc = build_synthetic_cs_dxbc(&code, &layout, &single_used, 4, [32, 1, 1]);
    assert!(
        extract_pc_program(&unbounded_dxbc, 0).is_err(),
        "P1-3: dynamic table array without bounded producer extent must be rejected (no guessed count!)"
    );

    // P1-3 Negative 1: Two unrelated adjacent `UsedResource` records (and a gap) with NO
    // PSV0 array declaration MUST NEVER synthesize a fake array!
    let adjacent_used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 1,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        uav_used,
    ];
    let adjacent_dxbc = build_synthetic_cs_dxbc(&code, &layout, &adjacent_used, 4, [32, 1, 1]);
    assert!(
        extract_pc_program(&adjacent_dxbc, 0).is_err(),
        "P1-3: unrelated adjacent descriptors without a declared PSV0 array range must NEVER merge into a fake array"
    );

    let gap_used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 24,
            lower_bound: 3,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        uav_used,
    ];
    let gap_dxbc = build_synthetic_cs_dxbc(&code, &layout, &gap_used, 4, [32, 1, 1]);
    assert!(
        extract_pc_program(&gap_dxbc, 0).is_err(),
        "P1-3: gap between unrelated table descriptors must NEVER synthesize a fake array extent"
    );

    // P1-3 Negative 2: PSV0 ranges across different register spaces (`space 0` single vs
    // `space 1` array at the same `lower_bound = 0`, or non-zero space alone) MUST be rejected!
    let cross_space_ambiguous = build_synthetic_cs_dxbc_with_psv0(
        &code,
        &layout,
        &single_used,
        4,
        [32, 1, 1],
        &[(4, 0, 0, 0), (4, 1, 0, 3)],
    );
    assert!(
        extract_pc_program(&cross_space_ambiguous, 0).is_err(),
        "P1-3: ambiguous PSV0 register spaces (space 0 single vs space 1 array) must be rejected"
    );

    let wrong_space_only = build_synthetic_cs_dxbc_with_psv0(
        &code,
        &layout,
        &single_used,
        4,
        [32, 1, 1],
        &[(4, 1, 0, 3)],
    );
    assert!(
        extract_pc_program(&wrong_space_only, 0).is_err(),
        "P1-3: non-zero register space PSV0 array without RTS0 proof must not be borrowed"
    );

    // P1-3 Positive: Exact PSV0 bounded array `(kind=4 Raw/Srv, space=0, lo=0, hi=2)` -> count == 3!
    let bounded_dxbc = build_synthetic_cs_dxbc_with_psv0(
        &code,
        &layout,
        &single_used,
        4,
        [32, 1, 1],
        &[(4, 0, 0, 2)],
    );
    let ext = extract_pc_program(&bounded_dxbc, 0).expect("extract bounded dynamic array");
    let array_ref = ext
        .sources
        .get(&PcSourceKey::TableDynamicArray {
            table_slot: 0,
            base_entry: 0,
            is_sampler: false,
        })
        .expect("dynamic array entry present");
    assert_eq!(array_ref.element_count, 3, "exact producer extent must be 3");

    // Full translation succeeds with resolved PcArrayBindingRange!
    let plan = translate_pc(&bounded_dxbc).expect("translate bounded dynamic array");
    verify_pc_dxil_bindings(&plan.dxil).expect("bounded dynamic array PC audit");
    dxv_validate(&plan.dxil, "p1_3_bounded_dyn_array");
    if let Some(asm) = dxc_disassemble(&plan.dxil, "p1_3_bounded_dyn_array") {
        assert!(asm.lines().any(|line| line.contains("@dx.op.binary.i32(i32 40,")
            && line.contains("i32 999999)")), "dynamic table ID lost its view-heap clamp:\n{asm}");
    }

    // Missing PcArrayBindingRange in linked layout MUST fail closed (NO scalar fallback)!
    let empty_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        Vec::new(),
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("empty prog");
    let empty_pass = PcPassLayout::link(PcPipelineFamily::Compute, 0, &[empty_prog]).expect("link");
    assert!(
        translate_pc_with_layout(&bounded_dxbc, &empty_pass).is_err(),
        "P1-3: missing PcArrayBindingRange must fail closed instead of falling back to scalar"
    );

    // P1-3 (Delta 2) Negative A: Present `RTS0` whose table range does NOT match `(slot=0, t0)`
    // (declares `t5` instead) MUST fail closed — NEVER fall through to same-register `PSV0`!
    let rts0_miss_dxbc = build_synthetic_cs_dxbc_with_psv0_and_rts0(
        &unbounded_dxbc,
        &[(4, 0, 0, 2)],
        (0, 3, 5, 0, 0), // base_reg = 5 != UsedResource.lower_bound = 0
    );
    assert!(
        extract_pc_program(&rts0_miss_dxbc, 0).is_err(),
        "P1-3: present RTS0 with no matching table range must fail closed instead of falling through to PSV0"
    );

    // P1-3 (Delta 2) Negative B: Prelinked `PcPassLayout` with same typed contract (`BufferRaw`)
    // but WRONG array extent (`count == 2` instead of extracted `3`) MUST fail closed!
    let mut wrong_extent_specs: Vec<PcBindingSpec> = ext
        .layout
        .bindings
        .iter()
        .map(|b| b.spec)
        .filter(|s| !(s.semantic_id == array_ref.semantic_id && s.array_element >= 2))
        .collect();
    assert_eq!(
        wrong_extent_specs
            .iter()
            .filter(|s| s.semantic_id == array_ref.semantic_id)
            .count(),
        2
    );
    let wrong_ext_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        wrong_extent_specs.clone(),
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build wrong-extent prog");
    let wrong_ext_pass =
        PcPassLayout::link(PcPipelineFamily::Compute, 0, &[wrong_ext_prog]).expect("link wrong-ext");
    assert!(
        translate_pc_with_layout(&bounded_dxbc, &wrong_ext_pass).is_err(),
        "P1-3: prelinked range with wrong extent (2 vs 3) must fail closed"
    );

    // P1-3 (Delta 2) Negative C: Prelinked `PcPassLayout` where the dynamic array is replaced by a
    // statically addressed scalar (`statically_addressed = true`, 1 elem) MUST fail closed!
    wrong_extent_specs.retain(|s| !(s.semantic_id == array_ref.semantic_id && s.array_element >= 1));
    for s in &mut wrong_extent_specs {
        if s.semantic_id == array_ref.semantic_id {
            s.statically_addressed = true;
        }
    }
    let wrong_addr_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        wrong_extent_specs,
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build wrong-addressing prog");
    let wrong_addr_pass =
        PcPassLayout::link(PcPipelineFamily::Compute, 0, &[wrong_addr_prog]).expect("link wrong-addr");
    assert!(
        translate_pc_with_layout(&bounded_dxbc, &wrong_addr_pass).is_err(),
        "P1-3: prelinked static binding for dynamic array must fail closed"
    );
}

#[test]
fn p1_4_indexed_raw_bias_and_demoted_cbv_byte_base_preserved() {
    // 1. Dynamically indexed raw buffer array (extent = 3) MUST allocate per-element
    //    `raw_bias` metadata (`element_metadata(i)`) AND load `raw_bias` dynamically in DXIL!
    let mut code_dyn_raw = vec![
        s_mov_b32(1, 128),          // s_mov_b32 s1, 0
        s_mov_b32(5, 128),          // s_mov_b32 s5, 0
        s_lshl_b32(3, 2, 128 + 5),  // s_lshl_b32 s3, s2, 5
    ];
    code_dyn_raw.extend_from_slice(&s_load_dwordx4_reg(8, 0, 3));
    code_dyn_raw.extend_from_slice(&s_load_dwordx4_reg(12, 4, 125));
    code_dyn_raw.push(0xBF8C_C07Fu32);
    code_dyn_raw.extend_from_slice(&buffer_load_dword_offen(1, 0, 8));
    code_dyn_raw.push(0xBF8C_3F70u32);
    code_dyn_raw.extend_from_slice(&buffer_store_dword(1, 12));
    code_dyn_raw.push(0xBF81_0000u32);
    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        },
    ];
    let uav_used = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 4,
        slot: 2,
    };
    let single_srv_used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        uav_used,
    ];
    let dxbc_dyn = build_synthetic_cs_dxbc_with_psv0(
        &code_dyn_raw,
        &layout,
        &single_srv_used,
        4,
        [32, 1, 1],
        &[(4, 0, 0, 2)],
    );
    let plan_dyn = translate_pc(&dxbc_dyn).expect("translate indexed raw buffer");
    verify_pc_dxil_bindings(&plan_dyn.dxil).expect("indexed raw audit");
    dxv_validate(&plan_dyn.dxil, "p1_4_indexed_raw_bias");

    let range = plan_dyn
        .pass_layout
        .array_ranges
        .first()
        .expect("dynamic array range present");
    assert_eq!(range.count, 3);
    assert!(
        range.metadata.raw_bias.is_some(),
        "P1-4: dynamic raw buffer array must carry per-element raw_bias metadata"
    );
    // Verify distinct per-element metadata addresses for element 0, 1, 2.
    let base = range.raw_bias_base().unwrap().index;
    for element in 0..3 {
        let at = PcPassBlockAddr::from_index(base + element).unwrap();
        let metadata = range.element_metadata(element).unwrap();
        assert_eq!(metadata.raw_bias, Some(PcBindingLocation::PassIdBlock(at)));
    }

    // Verify DXIL actually loads from `b5` for BOTH the heap ID and the per-element raw_bias!
    if let Some(asm) = dxc_disassemble(&plan_dyn.dxil, "p1_4_indexed_raw_bias") {
        let b5_loads = asm
            .lines()
            .filter(|l| l.contains("@dx.op.cbufferLoadLegacy.i32"))
            .count();
        assert!(
            b5_loads >= 2,
            "P1-4: expected >= 2 cbufferLoadLegacy.i32 loads (b5 ID + b5 per-element raw_bias):\n{asm}"
        );
    }

    // 2. Demoted table CBV (4th table CBV overflows b0/b1/b3, OR dynamic offset `soffset != NULL`
    //    disqualifies direct CBV bank promotion) MUST preserve non-zero byte-base arithmetic from `b5` `raw_bias`!
    //    s_mov_b32 s1, 0
    //    s_load_dwordx4 s[4:7], s[0:1], 0x0 (static table entry 0, CBV)
    //    s_waitcnt lgkmcnt(0)
    //    s_buffer_load_dword s8, s[4:7], s2  (dynamic soffset s2 -> demoted to raw CBV!)
    //    s_waitcnt lgkmcnt(0)
    //    s_endpgm
    let mut code_demoted_cbv = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    code_demoted_cbv.extend_from_slice(&s_load_dwordx4_reg(8, 0, 125));
    code_demoted_cbv.extend_from_slice(&s_load_dwordx4_reg(12, 4, 125));
    code_demoted_cbv.push(0xBF8C_C07Fu32);
    code_demoted_cbv.extend_from_slice(&s_buffer_load_dword_reg(16, 8, 2));
    code_demoted_cbv.push(0xBF8C_C07Fu32);
    code_demoted_cbv.push(v_mov_b32_from_s(1, 16));
    code_demoted_cbv.extend_from_slice(&buffer_store_dword(1, 12));
    code_demoted_cbv.push(0xBF81_0000u32);
    let cbv_used = [
        UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        },
        uav_used,
    ];
    let dxbc_cbv = build_synthetic_cs_dxbc(&code_demoted_cbv, &layout, &cbv_used, 2, [32, 1, 1]);
    let plan_cbv = translate_pc(&dxbc_cbv).expect("translate demoted table CBV");
    verify_pc_dxil_bindings(&plan_cbv.dxil).expect("demoted table CBV audit");
    dxv_validate(&plan_cbv.dxil, "p1_4_demoted_cbv");

    let cbv_binding = plan_cbv
        .source_bindings
        .iter()
        .find(|b| {
            b.source
                == PcSourceKey::TableEntry {
                    table_slot: 0,
                    entry_idx: 0,
                    is_sampler: false,
                }
        })
        .expect("demoted table CBV must be in source_bindings");
    assert!(
        cbv_binding.metadata.raw_bias.is_some(),
        "P1-4: demoted table CBV must carry b5 raw_bias byte-base metadata"
    );
    if let Some(asm) = dxc_disassemble(&plan_cbv.dxil, "p1_4_demoted_cbv") {
        // Must clamp `raw_bias` via UMin(..., 2147418112 = 0x7FFF0000) and add to byte address!
        assert!(
            asm.contains("2147418112") || asm.contains("@dx.op.binary.i32(i32 40"),
            "P1-4: demoted table CBV must load and clamp b5 raw_bias byte base (not hardcode 0):\n{asm}"
        );
    }

    // 3. P1-4 (Delta 1): Demoted ROOT CBV (`RootType::Descriptor`, 4th root CBV overflows
    //    `b0`/`b1`/`b3` into a linked `RootDescriptor` raw buffer with `raw_bias: true`) —
    //    verify BOTH scalar (`s_buffer_load_dword`) AND vector (`buffer_load_dword`) loads
    //    apply `raw_bias` strictly ONCE (NEVER double-added via `built_offset` + `at`!).
    let mut code_root_cbv = vec![
        s_mov_b32(16, 0),
        s_mov_b32(17, 1),
        s_mov_b32(20, 2),
        s_mov_b32(21, 3),
        s_mov_b32(24, 4),
        s_mov_b32(25, 5),
        s_mov_b32(28, 6),
        s_mov_b32(29, 7),
        s_mov_b32(11, 128),
    ];
    for base in [16u8, 20, 24, 28] {
        code_root_cbv.extend_from_slice(&s_mov_b32_lit(base + 2, 0x100));
        code_root_cbv.extend_from_slice(&s_mov_b32_lit(base + 3, 0x0002_0000));
    }
    code_root_cbv.extend_from_slice(&s_load_dwordx4_reg(32, 10, 125));
    code_root_cbv.extend_from_slice(&s_buffer_load_dword_reg(12, 16, 125));
    code_root_cbv.extend_from_slice(&s_buffer_load_dword_reg(13, 20, 125));
    code_root_cbv.extend_from_slice(&s_buffer_load_dword_reg(14, 24, 125));
    code_root_cbv.extend_from_slice(&s_buffer_load_dword_reg(15, 28, 8)); // scalar demoted root CBV (dynamic offset s8)
    code_root_cbv.push(0xBF8C_C07Fu32); // s_waitcnt lgkmcnt(0)
    code_root_cbv.extend_from_slice(&buffer_load_dword_offen(1, 0, 28)); // vector demoted root CBV
    code_root_cbv.push(0xBF8C_3F70u32); // s_waitcnt vmcnt(0)
    code_root_cbv.push(v_mov_b32_from_s(2, 12));
    code_root_cbv.push(v_add_nc_u32_inline(1, 1, 256 + 2));
    code_root_cbv.push(v_mov_b32_from_s(2, 13));
    code_root_cbv.push(v_add_nc_u32_inline(1, 1, 256 + 2));
    code_root_cbv.push(v_mov_b32_from_s(2, 14));
    code_root_cbv.push(v_add_nc_u32_inline(1, 1, 256 + 2));
    code_root_cbv.push(v_mov_b32_from_s(2, 15));
    code_root_cbv.push(v_add_nc_u32_inline(1, 1, 256 + 2));
    code_root_cbv.extend_from_slice(&buffer_store_dword(1, 32));
    code_root_cbv.push(0xBF81_0000u32);

    let root_cbv_layout = [
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 1, user_data: 2, slot: 1 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 2, user_data: 4, slot: 2 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 3, user_data: 6, slot: 3 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 4, user_data: 8, slot: 4 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 10, slot: 5 },
    ];
    let root_cbv_used = [
        UsedResource { kind: ResourceType::Cbv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Cbv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 1, stride: 0, dwords: 4, user_data: 2, slot: 1 },
        UsedResource { kind: ResourceType::Cbv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 2, stride: 0, dwords: 4, user_data: 4, slot: 2 },
        UsedResource { kind: ResourceType::Cbv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 3, stride: 0, dwords: 4, user_data: 6, slot: 3 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 10, slot: 5 },
    ];
    let dxbc_root_cbv = build_synthetic_cs_dxbc(&code_root_cbv, &root_cbv_layout, &root_cbv_used, 4, [32, 1, 1]);
    assert_eq!(
        dxbc_root_cbv.as_slice(),
        ROOT_CBV_OVERFLOW_CS_FIXTURE,
        "pinned fixture shared with larp-gpu shader_cache tests must match the synthetic builder"
    );
    let plan_root_cbv = translate_pc(&dxbc_root_cbv).expect("translate demoted root CBV (scalar+vector)");
    verify_pc_dxil_bindings(&plan_root_cbv.dxil).expect("demoted root CBV audit");
    dxv_validate(&plan_root_cbv.dxil, "p1_4_demoted_root_cbv_single_bias");

    let demoted_slot3 = plan_root_cbv
        .source_bindings
        .iter()
        .find(|b| b.source == PcSourceKey::DemotedRootCbv { slot: 3 })
        .expect("P1-4: 4th overflowing root CBV must demote to DemotedRootCbv(slot=3) with raw_bias");
    assert!(demoted_slot3.metadata.raw_bias.is_some());
    assert_eq!(demoted_slot3.semantic_id, PcSourceKey::DemotedRootCbv { slot: 3 }.semantic_id());
    assert!(
        plan_root_cbv
            .source_bindings
            .iter()
            .all(|b| !matches!(b.source, PcSourceKey::RootDescriptor { .. })),
        "P1-3: a demoted root CBV must never surface as a RootDescriptor (SRV/UAV) source"
    );

    if let Some(asm) = dxc_disassemble(&plan_root_cbv.dxil, "p1_4_demoted_root_cbv_single_bias") {
        let mut clamped_var: Option<&str> = None;
        for line in asm.lines() {
            if line.contains("2147418112") && line.contains("@dx.op.binary.i32(i32 40,") {
                clamped_var = line.trim().split('=').next().map(str::trim);
                break;
            }
        }
        let bias_var = clamped_var
            .expect("P1-4: demoted root CBV must load and clamp raw_bias (UMin 2147418112)");
        let double_add_pattern = format!("add i32 {bias_var}, {bias_var}");
        assert!(
            !asm.contains(&double_add_pattern),
            "P1-4: raw_bias was doubled (`{double_add_pattern}`):\n{asm}"
        );
        let bias_adds: Vec<&str> = asm
            .lines()
            .filter(|l| l.contains(" = add i32 ") && l.contains(bias_var))
            .collect();
        assert_eq!(
            bias_adds.len(),
            2,
            "P1-4: expected exactly 1 raw_bias add for scalar load + 1 for vector load (2 total, never double-applied!), got {:?}:\n{asm}",
            bias_adds
        );
    }
}

#[test]
fn p1_5_cross_stage_cbv_banks_disjoint_and_overflow_demotes() {
    // 1. Multi-stage VS + PS linking via `link_pc_pass_with_cbv_plan`:
    //    VS and PS MUST receive strictly disjoint 256B-aligned `b2` slices!
    let vs = include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin");
    let ps = include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin");
    let ext_vs = extract_pc_program(vs, 0).expect("extract vs");
    let ext_ps = extract_pc_program(ps, 0).expect("extract ps");
    let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&ext_vs, &ext_ps])
        .expect("link VS+PS CBV plan");
    let vs_plan = linked.stage_plans.get(&PcStage::Vs).expect("vs cbv plan");
    let ps_plan = linked.stage_plans.get(&PcStage::Ps).expect("ps cbv plan");
    assert_ne!(
        vs_plan.pass_cbv_base_dword, ps_plan.pass_cbv_base_dword,
        "P1-5: VS and PS must have strictly disjoint b2 base offsets"
    );
    assert!(
        vs_plan.pass_cbv_base_dword + vs_plan.pass_cbv_limit_dwords <= ps_plan.pass_cbv_base_dword,
        "P1-5: VS b2 slice [{}..+{}) must not overlap PS b2 base {}",
        vs_plan.pass_cbv_base_dword,
        vs_plan.pass_cbv_limit_dwords,
        ps_plan.pass_cbv_base_dword
    );

    // Prelinked multi-stage entry point MUST require `PcLinkedPassPlan`:
    // - `translate_pc_with_layout` fails closed (never discards stage CBV plan to byte 0!)
    // - `translate_pc_with_linked_plan` preserves exact pass-wide non-zero `b2` offsets!
    assert!(
        translate_pc_with_layout(ps, &linked.pass_layout).is_err(),
        "P1-5: translate_pc_with_layout must reject multi-stage PcPassLayout instead of discarding stage CBV plan"
    );
    let prelinked_vs =
        translate_pc_with_linked_plan(vs, &linked).expect("translate_pc_with_linked_plan VS");
    let prelinked_ps =
        translate_pc_with_linked_plan(ps, &linked).expect("translate_pc_with_linked_plan PS");
    let pre_vs_words: BTreeSet<u32> = prelinked_vs.pass_cbv_words.iter().map(|w| w.index).collect();
    let pre_ps_words: BTreeSet<u32> = prelinked_ps.pass_cbv_words.iter().map(|w| w.index).collect();
    assert!(
        pre_vs_words.is_disjoint(&pre_ps_words),
        "P1-5: prelinked VS b2 words {:?} must be disjoint from PS b2 words {:?}",
        pre_vs_words,
        pre_ps_words
    );
    if let Some(&min_ps_word) = pre_ps_words.iter().next() {
        assert!(
            min_ps_word >= ps_plan.pass_cbv_base_dword && ps_plan.pass_cbv_base_dword > 0,
            "P1-5: prelinked PS must keep non-zero b2 base offset {} (got word {})",
            ps_plan.pass_cbv_base_dword,
            min_ps_word
        );
    }

    // Check `translate_pc_linked` VS + PS pass_cbv_words are strictly disjoint too!
    let (_pass_layout, plans) =
        translate_pc_linked(PcPipelineFamily::Graphics, 0, &[vs, ps]).expect("translate VS+PS");
    let vs_words: BTreeSet<u32> = plans[0].pass_cbv_words.iter().map(|w| w.index).collect();
    let ps_words: BTreeSet<u32> = plans[1].pass_cbv_words.iter().map(|w| w.index).collect();
    assert!(
        vs_words.is_disjoint(&ps_words),
        "P1-5: VS b2 words {:?} must be disjoint from PS b2 words {:?}",
        vs_words,
        ps_words
    );

    // 2a. Unverified same-numbered stage-local CBVs (`shared_producer_id: None`) MUST NOT
    //     share a direct bank across VS and PS!
    let mut unverified_vs = ext_vs.clone();
    let mut unverified_ps = ext_ps.clone();
    unverified_vs.cbv_assignments.clear();
    unverified_ps.cbv_assignments.clear();
    let mk = |source: PcCbvSourceKey, bank: PcCbvBank, shared_producer_id: Option<u32>| {
        PcCbvBankAssignment {
            source,
            bank,
            byte_offset: 0,
            byte_len: 256,
            shared_producer_id,
        }
    };
    let same_slot = PcCbvSourceKey::RootCbv { slot: 0 };
    unverified_vs
        .cbv_assignments
        .insert(same_slot, mk(same_slot, PcCbvBank::FrameB0, None));
    unverified_ps
        .cbv_assignments
        .insert(same_slot, mk(same_slot, PcCbvBank::FrameB0, None));
    let linked_unverified = link_pc_pass_with_cbv_plan(
        PcPipelineFamily::Graphics,
        0,
        &[&unverified_vs, &unverified_ps],
    )
    .expect("link unverified same-slot VS+PS");
    let unv_vs_bank = linked_unverified.stage_plans[&PcStage::Vs].cbv_assignments[&same_slot].bank;
    let unv_ps_bank = linked_unverified.stage_plans[&PcStage::Ps].cbv_assignments[&same_slot].bank;
    assert_ne!(
        unv_vs_bank, unv_ps_bank,
        "P1-5: unverified same-numbered VS & PS RootCbv(slot=0) must get DISTINCT unshared direct banks (got {:?} == {:?})",
        unv_vs_bank, unv_ps_bank
    );

    // 2b. Explicitly verified identical producers (`shared_producer_id: Some(77)`) DO share
    //     a direct bank, distinct producers never alias, and a 4th distinct producer demotes!
    let mut mod_vs = ext_vs.clone();
    let mut mod_ps = ext_ps.clone();
    mod_vs.cbv_assignments.clear();
    mod_ps.cbv_assignments.clear();
    let shared_src = PcCbvSourceKey::RootCbv { slot: 0 };
    let vs_only = PcCbvSourceKey::TableCbv {
        table_slot: 0,
        entry_idx: 1,
    };
    let ps_only_a = PcCbvSourceKey::TableCbv {
        table_slot: 1,
        entry_idx: 2,
    };
    let ps_overflow = PcCbvSourceKey::RootCbv { slot: 5 };

    mod_vs
        .cbv_assignments
        .insert(shared_src, mk(shared_src, PcCbvBank::FrameB0, Some(77)));
    mod_vs
        .cbv_assignments
        .insert(vs_only, mk(vs_only, PcCbvBank::ViewB1, None));
    mod_ps
        .cbv_assignments
        .insert(shared_src, mk(shared_src, PcCbvBank::FrameB0, Some(77)));
    mod_ps
        .cbv_assignments
        .insert(ps_only_a, mk(ps_only_a, PcCbvBank::ViewB1, None));
    mod_ps
        .cbv_assignments
        .insert(ps_overflow, mk(ps_overflow, PcCbvBank::DrawMaterialB3, None));

    let linked2 =
        link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&mod_vs, &mod_ps])
            .expect("link 4-CBV VS+PS");
    let vs_map = &linked2.stage_plans[&PcStage::Vs].cbv_assignments;
    let ps_map = &linked2.stage_plans[&PcStage::Ps].cbv_assignments;

    // Verified shared producer shares the exact same bank across VS and PS.
    assert_eq!(vs_map[&shared_src].bank, ps_map[&shared_src].bank);
    // Distinct producers NEVER alias the same bank!
    let ps_banks: BTreeSet<PcCbvBank> =
        [shared_src, ps_only_a, ps_overflow].map(|src| ps_map[&src].bank).into_iter().collect();
    assert_eq!(ps_banks.len(), 3);
    assert!(!vs_map.contains_key(&vs_only));
    // Out of the 4 distinct non-b2 CBVs, 3 get distinct banks (b0/b1/b3) and the 4th is demoted!
    let direct_non_b2: BTreeSet<(PcCbvSourceKey, PcCbvBank)> = vs_map
        .values()
        .chain(ps_map.values())
        .filter(|a| a.bank != PcCbvBank::PassB2)
        .map(|a| (a.source, a.bank))
        .collect();
    assert_eq!(direct_non_b2.len(), 3, "exactly 3 distinct CBVs fit in b0/b1/b3");
    let unique_banks: BTreeSet<PcCbvBank> = direct_non_b2.iter().map(|&(_, b)| b).collect();
    assert_eq!(unique_banks.len(), 3, "no two distinct CBV producers may alias a bank");

    // The demoted 4th CBV MUST appear as a linked BufferRaw binding in `pass_layout` with `raw_bias`!
    let demoted_sem = [shared_src, vs_only, ps_only_a, ps_overflow]
        .into_iter()
        .find(|src| !direct_non_b2.iter().any(|(s, _)| s == src))
        .map(|src| match src {
            PcCbvSourceKey::RootCbv { slot } => PcSourceKey::DemotedRootCbv { slot }.semantic_id(),
            PcCbvSourceKey::TableCbv {
                table_slot,
                entry_idx,
            } => PcSourceKey::TableEntry {
                table_slot,
                entry_idx,
                is_sampler: false,
            }
            .semantic_id(),
            PcCbvSourceKey::PassUserData => unreachable!(),
        })
        .expect("one CBV must be demoted");
    let demoted_binding = linked2
        .pass_layout
        .bindings
        .iter()
        .find(|b| b.key.semantic_id == demoted_sem)
        .expect("P1-5: overflowing 4th CBV must be demoted into linked pass_layout bindings");
    assert_eq!(demoted_binding.key.shape, PcResourceShape::BufferRaw);
    assert!(demoted_binding.metadata.raw_bias.is_some());
    for plan in linked2.stage_plans.values() {
        for (&src, &key) in &plan.demoted_sources {
            if let PcCbvSourceKey::RootCbv { slot } = src {
                assert_eq!(key, PcSourceKey::DemotedRootCbv { slot }, "P1-3: link-time root CBV demotion");
            }
        }
    }

    // 3. P1-5 (Delta 2): BOTH VS and PS overflow their 3 direct CBV banks AT EXTRACTION TIME
    //    (same console `RootCbv { slot: 3 }` demoted into `extraction_demoted_cbvs` on both!)
    //    -> `link_pc_pass_with_cbv_plan` MUST stage-scope them into strictly DISJOINT raw bindings!
    let shared_demoted_key = PcSourceKey::DemotedRootCbv { slot: 3 };
    let shared_demoted_sem = shared_demoted_key.semantic_id();
    let raw_cbv_spec = PcBindingSpec {
        semantic_id: shared_demoted_sem,
        array_element: 0,
        producer_id: 0x5555_1234, // identical unscoped extraction-time producer_id in both stages!
        access: PcResourceAccess::ReadOnly,
        shape: PcResourceShape::BufferRaw,
        comp_type: PcComponentType::None,
        comp_count: 0,
        stride: 0,
        comparison: false,
        statically_addressed: true,
        metadata: PcBindingMetadataNeeds {
            byte_length: false,
            stride: false,
            raw_bias: true,
            validity_word: false,
        },
    };
    let mut ovf_vs = ext_vs.clone();
    let mut ovf_ps = ext_ps.clone();
    ovf_vs.cbv_assignments.clear();
    ovf_ps.cbv_assignments.clear();
    ovf_vs.extraction_demoted_cbvs.clear();
    ovf_ps.extraction_demoted_cbvs.clear();
    ovf_vs
        .extraction_demoted_cbvs
        .insert(PcCbvSourceKey::RootCbv { slot: 3 }, shared_demoted_key);
    ovf_ps
        .extraction_demoted_cbvs
        .insert(PcCbvSourceKey::RootCbv { slot: 3 }, shared_demoted_key);
    ovf_vs.layout = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Vs,
        0,
        vec![raw_cbv_spec],
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("build ovf_vs");
    ovf_ps.layout = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        PcStage::Ps,
        0,
        vec![raw_cbv_spec],
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("build ovf_ps");

    let linked_ovf =
        link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&ovf_vs, &ovf_ps])
            .expect("link dual-overflow VS+PS");
    let vs_dem = linked_ovf
        .pass_layout
        .bindings
        .iter()
        .find(|b| b.key.semantic_id == shared_demoted_sem && b.stages.contains(&PcStage::Vs))
        .expect("VS extraction-demoted CBV present");
    let ps_dem = linked_ovf
        .pass_layout
        .bindings
        .iter()
        .find(|b| b.key.semantic_id == shared_demoted_sem && b.stages.contains(&PcStage::Ps))
        .expect("PS extraction-demoted CBV present");
    assert_eq!(vs_dem.stages, vec![PcStage::Vs], "VS demoted CBV must stay stage-scoped");
    assert_eq!(ps_dem.stages, vec![PcStage::Ps], "PS demoted CBV must stay stage-scoped");
    assert_ne!(
        vs_dem.key.producer_id, ps_dem.key.producer_id,
        "P1-5: VS & PS extraction-demoted CBVs must receive distinct producer_ids"
    );
    assert_ne!(
        vs_dem.location, ps_dem.location,
        "P1-5: VS & PS extraction-demoted CBVs must occupy strictly disjoint b4/b5 locations!"
    );
}

#[test]
fn p1_6_manifest_matches_dxil_raw_cube_array_and_comparison_sampler() {
    // 1. Indexed structured buffer (`idxen: true`, `stride = 16`) lowers in `lower.rs`
    //    as raw byte offsets on `(11, 0)` -> manifest MUST advertise `BufferRaw`, NOT `BufferStructured`!
    let (shape, _comp, _cnt, stride, meta) =
        buffer_op_shape("buffer_load_dword");
    assert_eq!(
        shape,
        PcResourceShape::BufferRaw,
        "P1-6: indexed structured load lowered as raw must report BufferRaw in manifest"
    );
    assert_eq!(stride, 0);
    assert!(meta.raw_bias);

    // 2. TextureCubeArray shape (`dim == 5` with `cube_arrays == true` on `image_sample*`)
    //    MUST match DXIL resource kind `9` (`TextureCubeArray`)!
    assert_eq!(
        image_dim_shape(5, "image_sample_lz", true),
        (9, PcResourceShape::TextureCubeArray)
    );
    assert_eq!(
        image_dim_shape(5, "image_sample_lz", false),
        (7, PcResourceShape::Texture2DArray)
    );
    assert_eq!(
        image_dim_shape(5, "image_load", true),
        (7, PcResourceShape::Texture2DArray)
    );

    // 3. Exact `image_sample_c` (no trailing `_` or `.`) MUST classify as comparison!
    assert!(is_comparison_sample_op("image_sample_c"));
    assert!(is_comparison_sample_op("image_sample_c_cl"));
    assert!(is_comparison_sample_op("image_sample_c_lz"));
    assert!(is_comparison_sample_op("image_sample_c_d"));
    assert!(is_comparison_sample_op("image_gather4_c_lz"));
    assert!(!is_comparison_sample_op("image_sample"));
    assert!(!is_comparison_sample_op("image_sample_lz"));
    assert!(!is_comparison_sample_op("image_load"));

    // 4. P1-6 (Delta 1): Plain `image_load` (NOT `image_load_u32`) consumed exclusively by
    //    an integer-only instruction (`v_add_nc_u32`) MUST advertise `PcComponentType::U32` in
    //    BOTH the manifest (`PcBindingSpec`) AND emitted DXIL (`annotateHandle` 0x405 + `textureLoad.i32`)!
    let mut code_img_u32 = vec![s_mov_b32(1, 128), s_mov_b32(3, 128)];
    code_img_u32.extend_from_slice(&s_load_dwordx8_null(8, 0));
    code_img_u32.extend_from_slice(&s_load_dwordx4_reg(16, 2, 125));
    code_img_u32.push(0xBF8C_C07Fu32);
    code_img_u32.push(v_mov_b32_zero(0));
    code_img_u32.push(v_mov_b32_zero(1));
    code_img_u32.extend_from_slice(&image_load_2d_r(2, 0, 8));
    code_img_u32.push(0xBF8C_3F70u32);
    code_img_u32.push(v_add_nc_u32_inline(2, 2, 129)); // v2 = v2 + 1 (integer-only consumer!)
    code_img_u32.extend_from_slice(&buffer_store_dword(2, 16));
    code_img_u32.push(0xBF81_0000u32);

    let img_layout = [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
    ];
    let img_used = [
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 2, slot: 1 },
    ];
    let dxbc_img = build_synthetic_cs_dxbc(&code_img_u32, &img_layout, &img_used, 4, [32, 1, 1]);
    let plan_img = translate_pc(&dxbc_img).expect("translate plain image_load consumed as U32");
    verify_pc_dxil_bindings(&plan_img.dxil).expect("plain image_load U32 audit");
    dxv_validate(&plan_img.dxil, "p1_6_image_load_u32_parity");

    let tex_sem = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 0,
        is_sampler: false,
    }
    .semantic_id();
    let tex_binding = plan_img
        .pass_layout
        .bindings
        .iter()
        .find(|b| b.key.semantic_id == tex_sem)
        .expect("Texture2D binding present in manifest");
    assert_eq!(tex_binding.key.shape, PcResourceShape::Texture2D);
    assert_eq!(
        tex_binding.key.comp_type,
        PcComponentType::U32,
        "P1-6: plain image_load consumed as integer must report PcComponentType::U32 in manifest"
    );
    if let Some(asm) = dxc_disassemble(&plan_img.dxil, "p1_6_image_load_u32_parity") {
        assert!(
            asm.contains("@dx.op.textureLoad.i32"),
            "P1-6: DXIL must emit textureLoad.i32 for integer-consumed plain image_load:\n{asm}"
        );
        assert!(
            asm.contains("i32 2, i32 1029"),
            "P1-6: DXIL annotateHandle must declare Texture2D U32 (2, 0x405=1029):\n{asm}"
        );
    }

    // 5. P1-6 (Delta 2): Joined `Select` (`s_cselect_b32` x8 between table entry 0 & entry 1):
    //    (a) When the whole joined `Select` `image_load` is consumed as float (`v_add_f32`),
    //        BOTH manifest entries (0 and 1) AND DXIL (`textureLoad.f32`, 0x409) agree on `F32`!
    //    (b) When entry 0 ALSO has a separate `U32` `image_load` while the joined `Select`
    //        `image_load` is float (`F32`), extraction MUST reject the incompatible dual-type
    //        conflict cleanly with `Err` (NEVER silently take first-type-wins)!
    let build_joined_select_code = |also_int_load_on_entry0: bool| -> Vec<u32> {
        let mut c = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
        c.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));   // entry 0 -> s[8:15]
        c.extend_from_slice(&s_load_dwordx8_off(16, 0, 32)); // entry 1 -> s[16:23]
        c.extend_from_slice(&s_load_dwordx4_reg(32, 4, 125)); // UAV -> s[32:35]
        c.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        c.push(v_mov_b32_zero(0));
        c.push(v_mov_b32_zero(1));
        if also_int_load_on_entry0 {
            // Separate U32-only `image_load` directly on entry 0 (`s[8:15]`) -> makes entry 0 U32!
            c.extend_from_slice(&image_load_2d_r(4, 0, 8));
            c.push(0xBF8C_3F70u32);
            c.push(v_add_nc_u32_inline(4, 4, 129)); // int-only consumer
            c.extend_from_slice(&buffer_store_dword(4, 32));
        }
        // Build a joined `Source::Select` between `s[8:15]` (entry 0) and `s[16:23]` (entry 1)
        // controlled by Constants `s2`: `s_cmp_eq_u32 s2, 0` + 8x `s_cselect_b32` into `s[24:31]`.
        c.push(s_cmp_eq_u32(2, 128));
        for k in 0..8u8 {
            c.push(s_cselect_b32(24 + k, 8 + k, 16 + k));
        }
        // Joined `image_load` consumed as FLOAT (`v_add_f32 v2, 1.0, v2`)!
        c.extend_from_slice(&image_load_2d_r(2, 0, 24));
        c.push(0xBF8C_3F70u32);
        c.push(v_add_f32_inline(2, 2, 0xF2)); // 0xF2 = inline 1.0f -> float consumer!
        c.extend_from_slice(&buffer_store_dword(2, 32));
        c.push(0xBF81_0000u32);
        c
    };
    let sel_layout = [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 2 },
    ];
    let sel_used = [
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 2 },
    ];

    // 5a. Clean float joined Select -> BOTH manifest entries AND DXIL agree on F32!
    let dxbc_sel_f32 = build_synthetic_cs_dxbc(&build_joined_select_code(false), &sel_layout, &sel_used, 6, [32, 1, 1]);
    let plan_sel_f32 = translate_pc(&dxbc_sel_f32).expect("translate joined Select float image_load");
    verify_pc_dxil_bindings(&plan_sel_f32.dxil).expect("joined Select audit");
    dxv_validate(&plan_sel_f32.dxil, "p1_6_joined_select_f32");
    for idx in [0u16, 1] {
        let sem = PcSourceKey::TableEntry { table_slot: 0, entry_idx: idx, is_sampler: false }.semantic_id();
        let b = plan_sel_f32
            .pass_layout
            .bindings
            .iter()
            .find(|b| b.key.semantic_id == sem)
            .unwrap_or_else(|| panic!("entry {idx} missing in joined Select manifest"));
        assert_eq!(b.key.comp_type, PcComponentType::F32);
    }
    if let Some(asm) = dxc_disassemble(&plan_sel_f32.dxil, "p1_6_joined_select_f32") {
        assert!(asm.contains("@dx.op.textureLoad.f32"), "expected textureLoad.f32:\n{asm}");
        assert!(asm.contains("i32 2, i32 1033"), "expected Texture2D F32 (2, 0x409=1033):\n{asm}");
    }

    // 5b. Incompatible dual-type conflict (entry 0 used as U32 by direct load AND as F32 by joined Select)
    //     MUST reject cleanly with Err instead of silently taking first-type-wins!
    let dxbc_sel_conflict = build_synthetic_cs_dxbc(&build_joined_select_code(true), &sel_layout, &sel_used, 6, [32, 1, 1]);
    assert!(
        extract_pc_program(&dxbc_sel_conflict, 0).is_err(),
        "P1-6: incompatible dual-type use (U32 leaf + float joined Select) must reject cleanly, never first-type-wins!"
    );
}

#[test]
fn p1_7_unlisted_immediate_sampler_routes_to_heap_never_aliases_s0_s26() {
    // Build a compute shader that samples a Texture2D from table slot 0 using an
    // IMMEDIATE sampler (`s_mov_b32` x4) whose 4 words do NOT match any canonical
    // `TITLE_SAMPLERS` entry (unlisted border/filter/aniso combination: `0x0003_F001`).
    // Verify PC mode NEVER renumbers it locally into `s0..=s26`, and instead routes it
    // through `SamplerDescriptorHeap[id]` via `PcSourceKey::UnlistedImmediateSampler`!
    let unlisted_words = [0x0003_F001u32, 0x0000_0123u32, 0x0000_0055u32, 0x0000_0000u32];
    assert!(
        larp_shader_abi::emit::sampler::StaticSampler::from_words_for(unlisted_words, false)
            .title_index()
            .is_none(),
        "test sampler must be unlisted in TITLE_SAMPLERS"
    );

    // s_mov_b32 s1, 0
    // s_load_dwordx8 s[8:15], s[0:1], 0x0  (Texture2D SRV from table slot 0 entry 0)
    // s_mov_b32 s16, literal0 ... s19, literal3  (unlisted immediate sampler)
    // s_waitcnt lgkmcnt(0)
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 0
    // image_sample_lz v[2:5], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    // s_waitcnt vmcnt(0)
    // s_endpgm
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128)];
    code.extend_from_slice(&s_load_dwordx8_null(8, 0));
    code.extend_from_slice(&s_load_dwordx4_reg(20, 2, 125));
    code.extend_from_slice(&s_mov_b32_lit(16, unlisted_words[0]));
    code.extend_from_slice(&s_mov_b32_lit(17, unlisted_words[1]));
    code.extend_from_slice(&s_mov_b32_lit(18, unlisted_words[2]));
    code.extend_from_slice(&s_mov_b32_lit(19, unlisted_words[3]));
    code.push(0xBF8C_C07Fu32);
    code.push(v_mov_b32_zero(0));
    code.push(v_mov_b32_zero(1));
    code.extend_from_slice(&image_sample_lz_2d(2, 0, 8, 16));
    code.push(0xBF8C_3F70u32);
    code.extend_from_slice(&buffer_store_dword(2, 20));
    code.push(0xBF81_0000u32);
    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 2,
            slot: 1,
        },
    ];
    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 8, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("translate_pc with unlisted immediate sampler");
    let audit = verify_pc_dxil_bindings(&plan.dxil).expect("unlisted sampler PC audit");
    dxv_validate(&plan.dxil, "p1_7_unlisted_immediate_sampler");

    // Must have ZERO static sampler bindings (never aliased s0..s26!).
    assert!(
        !audit.bindings.iter().any(|b| b.kind == 1),
        "P1-7: unlisted immediate sampler must NEVER alias static s0..=s26: {:?}",
        audit.bindings
    );
    assert!(
        audit.uses_sampler_heap,
        "P1-7: unlisted immediate sampler must route through SamplerDescriptorHeap"
    );
    assert!(
        plan.source_bindings.iter().any(|b| {
            b.source
                == PcSourceKey::UnlistedImmediateSampler {
                    words: unlisted_words,
                    comparison: false,
                }
        }),
        "P1-7: UnlistedImmediateSampler must be published in source_bindings: {:?}",
        plan.source_bindings
    );
}

#[test]
fn p1_8_water_resolve_ray_id_srv_uses_linked_binding_never_999743() {
    let Some(bytes) = pc_tools::corpus_file("9a33a94e28209a2f.dxbc") else {
        eprintln!("NOTICE: skipping P1-8 water resolve corpus test (9a33a94e28209a2f.dxbc absent)");
        return;
    };

    let plan = translate_pc(&bytes).expect("translate_pc water resolve 9a33a94e28209a2f");
    let audit = verify_pc_dxil_bindings(&plan.dxil).expect("water resolve PC audit");
    assert!(
        !audit.bindings.iter().any(|b| matches!(b.space, 1..=4)),
        "water resolve must have zero space1..4 bindings"
    );
    dxv_validate(&plan.dxil, "p1_8_water_resolve_9a33a94e28209a2f");

    // Must contain the linked water ray-ID Texture2D SRV at `(table_slot: 1, entry_idx: 6)`!
    let expected_ray_key = PcSourceKey::TableEntry {
        table_slot: 1,
        entry_idx: 6,
        is_sampler: false,
    };
    assert!(
        plan.source_bindings.iter().any(|b| b.source == expected_ray_key),
        "P1-8: water resolve must link ray-ID SRV (slot 1, entry 6) in source_bindings"
    );

    if let Some(asm) = dxc_disassemble(&plan.dxil, "p1_8_water_resolve") {
        assert!(
            !asm.contains(&format!("i32 {PC_SLOT_INVALID_NULL_SRV}")),
            "P1-8: water resolve must NEVER substitute invalid null slot 999743"
        );
        assert!(
            asm.contains("@dx.op.textureLoad.i32"),
            "P1-8: water resolve must preserve textureLoad.i32 ray-ID validity check"
        );
    }

    // P1-8 (Delta 1) Negative 1: Prelinked water-resolve layout OMITTING ray-ID SRV (slot 1, entry 6)
    // MUST fail closed with Err (NEVER silently strip the validity check!).
    let ray_sem = expected_ray_key.semantic_id();
    let specs_without_ray: Vec<PcBindingSpec> = plan
        .program_layout
        .bindings
        .iter()
        .map(|b| b.spec)
        .filter(|s| s.semantic_id != ray_sem)
        .collect();
    let prog_no_ray = PcProgramLayout::build_with_manifest(
        plan.family,
        plan.pc_stage,
        plan.variant,
        specs_without_ray,
        plan.pass_layout.cbv_banks,
        plan.pass_layout.access_flags,
    )
    .expect("build prog without ray-ID binding");
    let layout_no_ray =
        PcPassLayout::link(plan.family, plan.variant, &[prog_no_ray]).expect("link no-ray layout");
    assert!(
        translate_pc_with_layout(&bytes, &layout_no_ray).is_err(),
        "P1-8: prelinked water-resolve missing ray-ID binding MUST return Err (fail closed!)"
    );

    // P1-8 (Delta 1) Negative 2: Prelinked water-resolve layout with INCOMPATIBLE ray-ID binding
    // (ReadWrite BufferRaw instead of ReadOnly Texture2D SRV) MUST also return Err!
    let specs_wrong_ray: Vec<PcBindingSpec> = plan
        .program_layout
        .bindings
        .iter()
        .map(|b| {
            let mut sp = b.spec;
            if sp.semantic_id == ray_sem {
                sp.access = PcResourceAccess::ReadWrite;
                sp.shape = PcResourceShape::BufferRaw;
                sp.comp_type = PcComponentType::None;
                sp.comp_count = 0;
            }
            sp
        })
        .collect();
    let prog_wrong_ray = PcProgramLayout::build_with_manifest(
        plan.family,
        plan.pc_stage,
        plan.variant,
        specs_wrong_ray,
        plan.pass_layout.cbv_banks,
        plan.pass_layout.access_flags,
    )
    .expect("build prog with wrong ray-ID binding");
    let layout_wrong_ray =
        PcPassLayout::link(plan.family, plan.variant, &[prog_wrong_ray]).expect("link wrong-ray layout");
    assert!(
        translate_pc_with_layout(&bytes, &layout_wrong_ray).is_err(),
        "P1-8: prelinked water-resolve with incompatible ray-ID binding MUST return Err"
    );
}

#[test]
fn p1_10_lowering_only_accesses_and_diagnostic_uavs_publish_in_manifest() {
    // 1. Diagnostic loop_report (999_996) and mesh_report (999_997) MUST emit
    //    `USES_LOOP_REPORT | WRITES_UAV` and `USES_MESH_REPORT | WRITES_UAV`.
    let (dxil_loop, flags_loop) = build_pc_diagnostic_uav_flags_fixture(true, false);
    dxv_validate(&dxil_loop, "p1_10_loop_report");
    verify_pc_dxil_bindings(&dxil_loop).expect("loop_report audit");
    assert!(flags_loop.contains(PcAccessFlags::USES_LOOP_REPORT));
    assert!(flags_loop.contains(PcAccessFlags::WRITES_UAV));
    assert!(!flags_loop.contains(PcAccessFlags::USES_MESH_REPORT));

    let (dxil_mesh, flags_mesh) = build_pc_diagnostic_uav_flags_fixture(false, true);
    dxv_validate(&dxil_mesh, "p1_10_mesh_report");
    verify_pc_dxil_bindings(&dxil_mesh).expect("mesh_report audit");
    assert!(flags_mesh.contains(PcAccessFlags::USES_MESH_REPORT));
    assert!(flags_mesh.contains(PcAccessFlags::WRITES_UAV));
    assert!(!flags_mesh.contains(PcAccessFlags::USES_LOOP_REPORT));

    // 2. Finalized stage + pass manifests and `link_hash` stay 100% in sync with
    //    `plan.access_flags` and `plan.access_summary` on real translated shaders!
    let bytes = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    let plan = translate_pc(bytes).expect("translate_pc dead_lds_cs");
    assert_eq!(plan.access_flags, plan.pass_layout.access_flags);
    assert_eq!(plan.access_summary, plan.pass_layout.access_summary);
    assert_eq!(plan.program_layout.access_flags, plan.pass_layout.access_flags);
    let relinked = PcPassLayout::link(
        plan.family,
        plan.variant,
        std::slice::from_ref(&plan.program_layout),
    )
    .expect("relink finalized program_layout");
    assert_eq!(
        plan.pass_layout.link_hash, relinked.link_hash,
        "P1-10: finalized pass_layout.link_hash must match PcPassLayout::link(finalized_program_layout)"
    );
    assert_eq!(
        recompute_pass_link_hash(&plan.pass_layout),
        plan.pass_layout.link_hash,
        "P1-10: recompute_pass_link_hash must match PcPassLayout::link byte-for-byte"
    );

    // 3. P1-10 (Delta 1): Finalization MUST NEVER rebuild from stage-local specs or drop
    //    union bindings / link-created CBV demotions when access_flags or CBV spans expand!
    //    Build a self-contained compute shader that uses a `RootType::Constants` word (b2)
    //    + a UAV store, clear `PassB2` on the prelinked union containing an extra union-only
    //    slot AND a link-created CBV demotion slot, then verify finalization updates `cbv_banks`
    //    + `link_hash` while preserving every union & demotion binding bit-identically!
    let mut code_p10 = vec![s_mov_b32(1, 128)];
    code_p10.extend_from_slice(&s_load_dwordx4_reg(8, 0, 125));
    code_p10.push(0xBF8C_C07Fu32);
    code_p10.push(v_mov_b32_from_s(0, 2)); // reads Constants user SGPR s2 -> allocates b2 word!
    code_p10.extend_from_slice(&buffer_store_dword(0, 8));
    code_p10.push(0xBF81_0000u32);
    let p10_layout = [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
    ];
    let p10_used = [
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
    ];
    let base_owned = build_synthetic_cs_dxbc(&code_p10, &p10_layout, &p10_used, 2, [32, 1, 1]);
    let base_bytes: &[u8] = &base_owned;
    let ext_a = extract_pc_program(base_bytes, 0).expect("extract a");
    let ext_b = ext_a.clone();
    let extra_union_spec = PcBindingSpec {
        semantic_id: 0x0109_9990,
        array_element: 0,
        producer_id: 0x7777_0001,
        access: PcResourceAccess::ReadOnly,
        shape: PcResourceShape::Texture2D,
        comp_type: PcComponentType::F32,
        comp_count: 4,
        stride: 0,
        comparison: false,
        statically_addressed: true,
        metadata: PcBindingMetadataNeeds::NONE,
    };
    let demoted_cbv_spec = PcBindingSpec {
        semantic_id: PcSourceKey::DemotedRootCbv { slot: 9 }.semantic_id(),
        array_element: 0,
        producer_id: 0x7777_0002,
        access: PcResourceAccess::ReadOnly,
        shape: PcResourceShape::BufferRaw,
        comp_type: PcComponentType::None,
        comp_count: 0,
        stride: 0,
        comparison: false,
        statically_addressed: true,
        metadata: PcBindingMetadataNeeds {
            byte_length: false,
            stride: false,
            raw_bias: true,
            validity_word: false,
        },
    };
    let mut b_specs: Vec<PcBindingSpec> = ext_b.layout.bindings.iter().map(|b| b.spec).collect();
    b_specs.push(extra_union_spec);
    b_specs.push(demoted_cbv_spec);
    // Clear PassB2 + extra flags on pre_union so lowering-added b2 / access_flags trigger
    // in-place finalization and link_hash recomputation!
    let mut ext_b_clean = ext_b.clone();
    ext_b_clean.layout = PcProgramLayout::build_with_manifest(
        ext_b.family,
        ext_b.stage,
        0,
        b_specs,
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("rebuild ext_b clean");
    let mut ext_a_stripped = ext_a.clone();
    ext_a_stripped.layout = PcProgramLayout::build_with_manifest(
        ext_a.family,
        ext_a.stage,
        0,
        ext_a.layout.bindings.iter().map(|b| b.spec).collect(),
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("rebuild ext_a clean");

    let pre_union = link_rr_raw_union_schema(&[&ext_a_stripped, &ext_b_clean], 0)
        .expect("link union with extra slots");
    assert_eq!(recompute_pass_link_hash(&pre_union), pre_union.link_hash);
    assert_eq!(pre_union.cbv_banks[PcCbvBank::PassB2.as_usize()].byte_len, 0);

    let finalized =
        translate_pc_with_layout(base_bytes, &pre_union).expect("translate against union");
    assert!(
        finalized.pass_layout.access_flags != pre_union.access_flags
            || finalized.pass_layout.cbv_banks != pre_union.cbv_banks,
        "P1-10: finalization must publish discovered lowering-time access_flags/cbv_banks"
    );
    assert_ne!(
        finalized.pass_layout.link_hash, pre_union.link_hash,
        "P1-10: finalization must recompute link_hash when manifest updates"
    );
    assert_eq!(
        recompute_pass_link_hash(&finalized.pass_layout),
        finalized.pass_layout.link_hash
    );
    assert_eq!(
        finalized.pass_layout.bindings, pre_union.bindings,
        "P1-10: finalization MUST preserve all union bindings & CBV demotions bit-identically!"
    );
    assert_eq!(
        finalized.pass_layout.array_ranges, pre_union.array_ranges,
        "P1-10: finalization MUST preserve array_ranges bit-identically!"
    );
    assert_eq!(finalized.pass_layout.inline_count, pre_union.inline_count);
    assert_eq!(
        finalized.pass_layout.pass_id_block_dwords,
        pre_union.pass_id_block_dwords
    );
    assert!(
        finalized
            .pass_layout
            .bindings
            .iter()
            .any(|b| b.key.semantic_id == extra_union_spec.semantic_id),
        "P1-10: union-only slot must NOT be dropped during finalization"
    );
    assert!(
        finalized
            .pass_layout
            .bindings
            .iter()
            .any(|b| b.key.semantic_id == demoted_cbv_spec.semantic_id && b.metadata.raw_bias.is_some()),
        "P1-10: link-created CBV demotion slot + raw_bias metadata must NOT be dropped during finalization"
    );

    // 4. P1-10 (Delta 2): Missing OR incompatible linked static binding MUST return Err
    //    instead of allocating a stealth `b5` word past `pass_id_block_dwords`!
    let empty_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        Vec::new(),
        empty_cbv_banks(),
        PcAccessFlags::NONE,
    )
    .expect("build empty prog");
    let empty_pass = PcPassLayout::link(PcPipelineFamily::Compute, 0, &[empty_prog]).expect("link empty");
    assert!(
        translate_pc_with_layout(base_bytes, &empty_pass).is_err(),
        "P1-10: missing linked static binding must return Err instead of allocating stealth b5 fallback"
    );

    let wrong_static_specs: Vec<PcBindingSpec> = ext_a
        .layout
        .bindings
        .iter()
        .map(|b| PcBindingSpec {
            shape: PcResourceShape::Texture2D,
            comp_type: PcComponentType::F32,
            comp_count: 4,
            ..b.spec
        })
        .collect();
    let wrong_static_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        wrong_static_specs,
        ext_a.layout.cbv_banks,
        ext_a.layout.access_flags,
    )
    .expect("build wrong static prog");
    let wrong_static_pass =
        PcPassLayout::link(PcPipelineFamily::Compute, 0, &[wrong_static_prog]).expect("link wrong static");
    assert!(
        translate_pc_with_layout(base_bytes, &wrong_static_pass).is_err(),
        "P1-10: incompatible linked static binding must return Err instead of allocating stealth b5 fallback"
    );
}

const fn s_load_dwordx4_off(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x02 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (125u32 << 25) | (byte_offset & 0x1F_FFFF),
    ]
}

const fn buffer_load_format_x_idxen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // MUBUF op=0x00 (`buffer_load_format_x`), idxen=1 (bit 13), soffset=0x80 (inline 0)
    [
        (0x38u32 << 26) | (1 << 13),
        (0x80u32 << 24)
            | (((srsrc as u32 >> 2) & 0x1F) << 16)
            | ((vdata as u32) << 8)
            | (vaddr as u32),
    ]
}

const fn s_branch(rel_dwords: i16) -> u32 {
    // SOPP op=0x02 (`s_branch`)
    0xBF80_0000 | (0x02u32 << 16) | (rel_dwords as u16 as u32)
}

const fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
    // SOPP op=0x04 (`s_cbranch_scc0`)
    0xBF80_0000 | (0x04u32 << 16) | (rel_dwords as u16 as u32)
}

const fn v_cmp_eq_u32_vcc_zero(vsrc1: u8) -> u32 {
    // VOPC op=0x82 (`v_cmp_eq_u32` into VCC): 0x7C00_0000 | op<<17 | vsrc1<<9 | src0(128=0)
    0x7C00_0000 | (0x82u32 << 17) | ((vsrc1 as u32) << 9) | 128
}

const fn v_cndmask_b32_e64_vcc(vdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    // VOP3 op=0x101 (`v_cndmask_b32`), src2 = VCC_LO (106)
    [
        0xD400_0000 | (0x101u32 << 16) | (vdst as u32),
        (106u32 << 18) | (((src1 as u32) & 0x1FF) << 9) | ((src0 as u32) & 0x1FF),
    ]
}

const fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
    // VOP1 op=0x02 (`v_readfirstlane_b32`): 0x7E00_0000 | sdst<<17 | op<<9 | (256 + vsrc)
    0x7E00_0000 | ((sdst as u32) << 17) | (0x02u32 << 9) | (256 + vsrc as u32)
}

/// Parses DXIL disassembly to find every SSA value name loaded from `b4` (`InlineRoot`)
/// or `b5` (`PassIdBlock`) for a given `PcBindingLocation`, returning the exact LLVM SSA
/// value identifier (e.g. `%42`) when extracted via `extractvalue`.
fn find_location_ssa_names(
    asm: &str,
    loc: larp_shader_abi::pc::PcBindingLocation,
) -> Vec<String> {
    let (cb_handle_marker, row, comp) = match loc {
        PcBindingLocation::InlineRoot { dword } => {
            let idx = u32::from(dword);
            // `b4 space0` is CBV handle for inline root constants (register 4, space 0)
            ("b4", idx >> 2, idx & 3)
        }
        PcBindingLocation::PassIdBlock(addr) => {
            let idx = addr.index;
            // `b5 space0` is CBV handle for pass ID block (register 5, space 0)
            ("b5", idx >> 2, idx & 3)
        }
        PcBindingLocation::MaterialRow { dword } => ("b6", dword >> 2, dword & 3),
    };
    find_cbv_extract_ssa_names(asm, cb_handle_marker, row, comp)
}

/// Finds LLVM SSA names of `extractvalue %dx.types.CBufRet.i32 %load, <comp>` where
/// `%load` came from `@dx.op.cbufferLoadLegacy.i32` on register `reg_name` (`"b4"` or `"b5"`)
/// at constant row `row`.
fn find_cbv_extract_ssa_names(asm: &str, reg_name: &str, row: u32, comp: u32) -> Vec<String> {
    let reg_num: u32 = reg_name
        .strip_prefix('b')
        .expect("cbv reg name")
        .parse()
        .expect("cbv reg num");
    // 1. Find the handle SSA name for `createHandleFromBinding(i32 217, %dx.types.ResBind { i32 <reg_num>, i32 <reg_num>, i32 0, i8 2 }, i32 <reg_num>, ...)`
    //    or `annotateHandle` wrapping it.
    let mut handles: Vec<String> = Vec::new();
    let bind_pat = format!("i32 {reg_num}, i32 {reg_num}, i32 0, i8 2");
    for line in asm.lines() {
        let t = line.trim();
        if t.contains("@dx.op.createHandleFromBinding")
            && t.contains(&bind_pat)
            && let Some(lhs) = t.split('=').next().map(str::trim)
        {
            handles.push(lhs.to_string());
        }
    }
    // Follow `annotateHandle` aliases of those CBV handles.
    let mut changed = true;
    while changed {
        changed = false;
        for line in asm.lines() {
            let t = line.trim();
            if t.contains("@dx.op.annotateHandle")
                && let Some(lhs) = t.split('=').next().map(str::trim)
                && !handles.iter().any(|h| h == lhs)
                && handles
                    .iter()
                    .any(|h| t.contains(&format!("%dx.types.Handle {h},")))
            {
                handles.push(lhs.to_string());
                changed = true;
            }
        }
    }
    // 2. Find `cbufferLoadLegacy.i32(i32 59, %dx.types.Handle <h>, i32 <row>)`
    let mut load_vars: Vec<String> = Vec::new();
    let row_pat = format!(", i32 {row})");
    for line in asm.lines() {
        let t = line.split(';').next().unwrap_or(line).trim();
        if t.contains("@dx.op.cbufferLoadLegacy.i32")
            && t.ends_with(&row_pat)
            && handles
                .iter()
                .any(|h| t.contains(&format!("%dx.types.Handle {h},")))
            && let Some(lhs) = t.split('=').next().map(str::trim)
        {
            load_vars.push(lhs.to_string());
        }
    }
    // 3. Find `extractvalue %dx.types.CBufRet.i32 <load>, <comp>`
    let mut out = Vec::new();
    let comp_suffix = format!(", {comp}");
    for line in asm.lines() {
        let t = line.split(';').next().unwrap_or(line).trim();
        if t.contains("extractvalue %dx.types.CBufRet.i32 ")
            && t.ends_with(&comp_suffix)
            && load_vars
                .iter()
                .any(|lv| t.contains(&format!("CBufRet.i32 {lv},")))
            && let Some(lhs) = t.split('=').next().map(str::trim)
        {
            out.push(lhs.to_string());
        }
    }
    out
}

/// Finds all `createHandleFromHeap` index operands that feed an `annotateHandle` with
/// the given resource-class properties word (`props0`, e.g. `10` = BufferTyped SRV,
/// `11` = BufferRaw SRV).
fn heap_indices_for_annotate_props0(asm: &str, props0: u32) -> Vec<String> {
    let mut heap_idx_by_handle: Vec<(String, String)> = Vec::new();
    for line in asm.lines() {
        let t = line.trim();
        if t.contains("@dx.op.createHandleFromHeap") {
            let Some((lhs, rhs)) = t.split_once('=') else {
                continue;
            };
            // call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 %idx, i1 false, i1 ...)
            if let Some(after) = rhs.split("(i32 218, i32 ").nth(1)
                && let Some(idx_val) = after.split(',').next()
            {
                heap_idx_by_handle.push((lhs.trim().to_string(), idx_val.trim().to_string()));
            }
        }
    }
    let props_pat = format!("%dx.types.ResourceProperties {{ i32 {props0},");
    let mut out = Vec::new();
    for line in asm.lines() {
        let t = line.trim();
        if t.contains("@dx.op.annotateHandle") && t.contains(&props_pat) {
            for (h, idx) in &heap_idx_by_handle {
                if t.contains(&format!("%dx.types.Handle {h},")) {
                    out.push(idx.clone());
                }
            }
        }
    }
    out
}

/// Collects the transitive set of SSA definitions feeding `root` (following `umin`,
/// `select`, `phi`, `add`, `and` lines in DXIL assembly) so tests can assert exact
/// descriptor ID & metadata provenance without fragile SSA numbering.
fn collect_ssa_provenance(asm: &str, root: &str) -> Vec<String> {
    let mut defs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for line in asm.lines() {
        let t = line.trim();
        if t.starts_with('%')
            && let Some((lhs, rhs)) = t.split_once('=')
        {
            defs.insert(lhs.trim().to_string(), rhs.trim().to_string());
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root.to_string()];
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if !seen.insert(v.clone()) {
            continue;
        }
        out.push(v.clone());
        if let Some(rhs) = defs.get(&v) {
            // Stop walking through `cbufferLoadLegacy` handles; only trace dataflow operands.
            if rhs.contains("@dx.op.cbufferLoadLegacy") || rhs.contains("@dx.op.createHandle") {
                continue;
            }
            let bytes = rhs.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'%' {
                    let start = i;
                    i += 1;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
                    {
                        i += 1;
                    }
                    let tok = &rhs[start..i];
                    if !tok.starts_with("%dx.") {
                        stack.push(tok.to_string());
                    }
                } else {
                    i += 1;
                }
            }
        }
    }
    out
}

#[test]
fn p1_6_mixed_typed_raw_joins_carry_raw_view_for_ids_and_metadata() {

    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 1,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 2,
        },
    ];

    // -------------------------------------------------------------------------
    // Case 1: `Source::Select` (`s_cselect_b32` x4) joining entry 0 (accessed
    // directly as `BufferTyped` via `buffer_load_format_x` AND through Select
    // as `BufferRaw` via `buffer_load_dword`) with entry 1 (`BufferRaw` leaf).
    // -------------------------------------------------------------------------
    let mut sel_code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    sel_code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));   // entry 0 -> s[8:11]
    sel_code.extend_from_slice(&s_load_dwordx4_off(12, 0, 32)); // entry 1 -> s[12:15]
    sel_code.extend_from_slice(&s_load_dwordx4_off(20, 4, 0));  // UAV -> s[20:23]
    sel_code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
    sel_code.push(v_mov_b32_zero(0));
    // Direct typed load on entry 0 (`BufferTyped` primary -> TableEntry(0, 0)).
    sel_code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 8));
    // Select between entry 0 and entry 1 controlled by Constants `s2`.
    sel_code.push(s_cmp_eq_u32(2, 128));
    for k in 0..4u8 {
        sel_code.push(s_cselect_b32(16 + k, 8 + k, 12 + k));
    }
    // Raw load through the joined Select (`BufferRaw` -> TableEntryRawAlias(0, 0) vs TableEntry(0, 1)).
    sel_code.extend_from_slice(&buffer_load_dword_offen(3, 0, 16));
    sel_code.push(0xBF8C_3F70u32); // vmcnt(0)
    sel_code.push(v_add_f32_inline(2, 2, 256 + 3)); // v2 = v2 + v3 (keeps both loads live)
    sel_code.extend_from_slice(&buffer_store_dword(2, 20));
    sel_code.push(0xBF81_0000u32); // s_endpgm

    let sel_dxbc = build_synthetic_cs_dxbc(&sel_code, &layout, &used, 6, [32, 1, 1]);
    let sel_plan = translate_pc(&sel_dxbc).expect("translate mixed typed+raw Select");
    verify_pc_dxil_bindings(&sel_plan.dxil).expect("mixed Select audit");
    dxv_validate(&sel_plan.dxil, "p1_6_mixed_typed_raw_select");

    let key_typed0 = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 0,
        is_sampler: false,
    };
    let key_raw0 = PcSourceKey::TableEntryRawAlias {
        table_slot: 0,
        entry_idx: 0,
    };
    let key_raw1 = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 1,
        is_sampler: false,
    };
    let b_typed0 = sel_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_typed0)
        .expect("TableEntry(0,0) typed primary missing");
    let b_raw0 = sel_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw0)
        .expect("TableEntryRawAlias(0,0) raw alias missing");
    let b_raw1 = sel_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw1)
        .expect("TableEntry(0,1) raw leaf missing");
    assert_ne!(
        b_typed0.location, b_raw0.location,
        "P1-6: typed primary and raw alias must occupy distinct binding locations"
    );
    let raw0_bias = b_raw0.metadata.raw_bias.expect("raw0 raw_bias metadata");
    let raw1_bias = b_raw1.metadata.raw_bias.expect("raw1 raw_bias metadata");

    if let Some(asm) = dxc_disassemble(&sel_plan.dxil, "p1_6_mixed_typed_raw_select") {
        let typed0_ssa = find_location_ssa_names(&asm, b_typed0.location);
        let raw0_ssa = find_location_ssa_names(&asm, b_raw0.location);
        let raw1_ssa = find_location_ssa_names(&asm, b_raw1.location);
        let raw0_bias_ssa =
            find_location_ssa_names(&asm, raw0_bias);
        let raw1_bias_ssa =
            find_location_ssa_names(&asm, raw1_bias);
        assert!(!typed0_ssa.is_empty(), "missing typed0 ID load in DXIL:\n{asm}");
        assert!(!raw0_ssa.is_empty(), "missing raw0 alias ID load in DXIL:\n{asm}");
        assert!(!raw1_ssa.is_empty(), "missing raw1 ID load in DXIL:\n{asm}");
        assert!(!raw0_bias_ssa.is_empty(), "missing raw0 raw_bias load in DXIL:\n{asm}");
        assert!(!raw1_bias_ssa.is_empty(), "missing raw1 raw_bias load in DXIL:\n{asm}");

        let typed_indices = heap_indices_for_annotate_props0(&asm, 10);
        let raw_indices = heap_indices_for_annotate_props0(&asm, 11);
        assert_eq!(typed_indices.len(), 1, "expected 1 BufferTyped SRV handle:\n{asm}");
        assert_eq!(raw_indices.len(), 1, "expected 1 BufferRaw SRV handle:\n{asm}");

        let typed_prov = collect_ssa_provenance(&asm, &typed_indices[0]);
        assert!(
            typed0_ssa.iter().any(|s| typed_prov.contains(s)),
            "P1-6: typed handle must resolve to TableEntry(0,0) typed ID ({typed0_ssa:?}), got {typed_prov:?}\n{asm}"
        );
        assert!(
            !raw0_ssa.iter().any(|s| typed_prov.contains(s)),
            "P1-6: typed handle must NOT use TableEntryRawAlias(0,0) raw ID:\n{asm}"
        );

        let raw_prov = collect_ssa_provenance(&asm, &raw_indices[0]);
        assert!(
            raw0_ssa.iter().any(|s| raw_prov.contains(s))
                && raw1_ssa.iter().any(|s| raw_prov.contains(s)),
            "P1-6: Select raw handle MUST resolve strictly to raw alias ID ({raw0_ssa:?}) + raw1 ID ({raw1_ssa:?}), got {raw_prov:?}\n{asm}"
        );
        assert!(
            !typed0_ssa.iter().any(|s| raw_prov.contains(s)),
            "P1-6: Select raw handle MUST NEVER receive typed primary ID ({typed0_ssa:?}), got {raw_prov:?}\n{asm}"
        );

        // Verify the rawBufferLoad offset consumes BOTH raw0_bias and raw1_bias.
        let raw_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.f32"))
            .expect("missing rawBufferLoad.f32");
        let off_arg = raw_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("rawBufferLoad offset operand")
            .trim();
        let off_prov = collect_ssa_provenance(&asm, off_arg);
        assert!(
            raw0_bias_ssa.iter().any(|s| off_prov.contains(s))
                && raw1_bias_ssa.iter().any(|s| off_prov.contains(s)),
            "P1-6: Select rawBufferLoad offset must consume raw0_bias ({raw0_bias_ssa:?}) + raw1_bias ({raw1_bias_ssa:?}), got {off_prov:?}\n{asm}"
        );
    }

    // -------------------------------------------------------------------------
    // Case 2: `Source::Phi` (scalar diamond branch) joining entry 0 and entry 1,
    // with BOTH a typed `buffer_load_format_x` AND a raw `buffer_load_dword`
    // through the SAME joined PHI!
    // -------------------------------------------------------------------------
    let mut phi_code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    phi_code.extend_from_slice(&s_load_dwordx4_off(20, 4, 0)); // UAV -> s[20:23]
    phi_code.push(s_cmp_eq_u32(2, 128));
    // s_cbranch_scc0 +3 dwords (skips 2-dword s_load_dwordx4 + 1-dword s_branch -> lands on else)
    phi_code.push(s_cbranch_scc0(3));
    phi_code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0)); // then: entry 0 -> s[8:11]
    phi_code.push(s_branch(2)); // skip 2-dword else load -> lands on join
    phi_code.extend_from_slice(&s_load_dwordx4_off(8, 0, 32)); // else: entry 1 -> s[8:11]
    // join block:
    phi_code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
    phi_code.push(v_mov_b32_zero(0));
    phi_code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 8)); // typed on PHI
    phi_code.extend_from_slice(&buffer_load_dword_offen(3, 0, 8));    // raw on SAME PHI
    phi_code.push(0xBF8C_3F70u32); // vmcnt(0)
    phi_code.push(v_add_f32_inline(2, 2, 256 + 3));
    phi_code.extend_from_slice(&buffer_store_dword(2, 20));
    phi_code.push(0xBF81_0000u32);

    let phi_dxbc = build_synthetic_cs_dxbc(&phi_code, &layout, &used, 6, [32, 1, 1]);
    let phi_plan = translate_pc(&phi_dxbc).expect("translate mixed typed+raw PHI");
    verify_pc_dxil_bindings(&phi_plan.dxil).expect("mixed PHI audit");
    dxv_validate(&phi_plan.dxil, "p1_6_mixed_typed_raw_phi");

    let key_typed1 = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 1,
        is_sampler: false,
    };
    let key_raw1_alias = PcSourceKey::TableEntryRawAlias {
        table_slot: 0,
        entry_idx: 1,
    };
    let p_typed0 = phi_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_typed0)
        .expect("PHI TableEntry(0,0)");
    let p_typed1 = phi_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_typed1)
        .expect("PHI TableEntry(0,1)");
    let p_raw0 = phi_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw0)
        .expect("PHI TableEntryRawAlias(0,0)");
    let p_raw1 = phi_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw1_alias)
        .expect("PHI TableEntryRawAlias(0,1)");
    assert_ne!(p_typed0.location, p_raw0.location);
    assert_ne!(p_typed1.location, p_raw1.location);
    let p_raw0_bias = p_raw0.metadata.raw_bias.expect("PHI raw0 bias");
    let p_raw1_bias = p_raw1.metadata.raw_bias.expect("PHI raw1 bias");

    if let Some(asm) = dxc_disassemble(&phi_plan.dxil, "p1_6_mixed_typed_raw_phi") {
        let t0 = find_location_ssa_names(&asm, p_typed0.location);
        let t1 = find_location_ssa_names(&asm, p_typed1.location);
        let r0 = find_location_ssa_names(&asm, p_raw0.location);
        let r1 = find_location_ssa_names(&asm, p_raw1.location);
        let b0 = find_location_ssa_names(&asm, p_raw0_bias);
        let b1 = find_location_ssa_names(&asm, p_raw1_bias);

        let typed_indices = heap_indices_for_annotate_props0(&asm, 10);
        let raw_indices = heap_indices_for_annotate_props0(&asm, 11);
        assert_eq!(typed_indices.len(), 1, "expected 1 BufferTyped PHI handle:\n{asm}");
        assert_eq!(raw_indices.len(), 1, "expected 1 BufferRaw PHI handle:\n{asm}");

        let typed_prov = collect_ssa_provenance(&asm, &typed_indices[0]);
        assert!(
            t0.iter().any(|s| typed_prov.contains(s)) && t1.iter().any(|s| typed_prov.contains(s)),
            "P1-6: PHI typed handle must merge typed0 ({t0:?}) + typed1 ({t1:?}), got {typed_prov:?}\n{asm}"
        );
        assert!(
            !r0.iter().any(|s| typed_prov.contains(s)) && !r1.iter().any(|s| typed_prov.contains(s)),
            "P1-6: PHI typed handle must NEVER receive raw alias IDs:\n{asm}"
        );

        let raw_prov = collect_ssa_provenance(&asm, &raw_indices[0]);
        assert!(
            r0.iter().any(|s| raw_prov.contains(s)) && r1.iter().any(|s| raw_prov.contains(s)),
            "P1-6: PHI raw handle must merge raw0 ({r0:?}) + raw1 ({r1:?}), got {raw_prov:?}\n{asm}"
        );
        assert!(
            !t0.iter().any(|s| raw_prov.contains(s)) && !t1.iter().any(|s| raw_prov.contains(s)),
            "P1-6: PHI raw handle MUST NEVER receive typed IDs ({t0:?} / {t1:?}):\n{asm}"
        );

        let raw_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.f32"))
            .expect("missing PHI rawBufferLoad.f32");
        let off_arg = raw_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("PHI rawBufferLoad offset")
            .trim();
        let off_prov = collect_ssa_provenance(&asm, off_arg);
        assert!(
            b0.iter().any(|s| off_prov.contains(s)) && b1.iter().any(|s| off_prov.contains(s)),
            "P1-6: PHI rawBufferLoad offset must merge raw0_bias ({b0:?}) + raw1_bias ({b1:?}), got {off_prov:?}\n{asm}"
        );
    }

    // -------------------------------------------------------------------------
    // Case 3: `Source::Lanes` (per-lane `v_cndmask_b32` x4 inside a genuine
    // wave32 waterfall loop with `v_readfirstlane_b32` + `v_cmp_eq_u32` +
    // `s_and_saveexec_b32` + `s_xor_b32` + `s_cbranch_execnz`) joining entry 0
    // (`BufferTyped` + `BufferRaw`) and entry 1 (`BufferRaw`) into a per-lane
    // raw load -> `lane_heap_index` AND `pc_table_raw_bias` must preserve `raw_view`.
    // -------------------------------------------------------------------------
    let s_and_b32 = |sdst: u8, src0: u8, src1: u8| -> u32 {
        0x8000_0000 | (0x0eu32 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    };
    let s_xor_b32 = |sdst: u8, src0: u8, src1: u8| -> u32 {
        0x8000_0000 | (0x12u32 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    };
    let s_and_saveexec_b32 = |sdst: u8, src0: u8| -> u32 {
        0xBE80_0000 | ((sdst as u32) << 16) | (0x3cu32 << 8) | (src0 as u32)
    };
    let s_cbranch_execnz = |rel: i16| -> u32 {
        0xBF80_0000 | (0x09u32 << 16) | (rel as u16 as u32)
    };
    let v_cmp_eq_u32_e64 = |sdst: u8, src0: u16, src1: u16| -> [u32; 2] {
        [
            0xD400_0000 | (0x0c2u32 << 16) | (sdst as u32),
            (((src1 as u32) & 0x1FF) << 9) | ((src0 as u32) & 0x1FF),
        ]
    };

    let mut lane_code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    lane_code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));   // entry 0 -> s[8:11]
    lane_code.extend_from_slice(&s_load_dwordx4_off(12, 0, 32)); // entry 1 -> s[12:15]
    lane_code.extend_from_slice(&s_load_dwordx4_off(20, 4, 0));  // UAV -> s[20:23]
    lane_code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
    // Direct typed load on entry 0 using thread ID v0
    lane_code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 8));
    // Per-lane select between entry 0 and entry 1 based on lane ID `v0 == 0`
    lane_code.push(v_cmp_eq_u32_vcc_zero(0));
    for k in 0..4u8 {
        lane_code.extend_from_slice(&v_cndmask_b32_e64_vcc(
            4 + k,
            u16::from(12 + k),
            u16::from(8 + k),
        ));
    }
    lane_code.push(s_mov_b32(24, 126)); // save exec_lo
    let loop_start = lane_code.len();
    for k in 0..4u8 {
        lane_code.push(v_readfirstlane_b32(16 + k, 4 + k));
    }
    lane_code.extend_from_slice(&v_cmp_eq_u32_e64(25, 16, 256 + 4));
    for k in 1..4u8 {
        lane_code.extend_from_slice(&v_cmp_eq_u32_e64(26, u16::from(16 + k), 256 + u16::from(4 + k)));
        lane_code.push(s_and_b32(25, 25, 26));
    }
    lane_code.push(s_and_saveexec_b32(26, 25));
    lane_code.extend_from_slice(&buffer_load_dword_offen(3, 0, 16));
    lane_code.push(0xBF8C_3F70u32);
    lane_code.push(s_xor_b32(126, 126, 26));
    let rel = -((lane_code.len() - loop_start + 1) as i16);
    lane_code.push(s_cbranch_execnz(rel));
    lane_code.push(s_mov_b32(126, 24)); // restore exec_lo
    lane_code.push(v_add_f32_inline(2, 2, 256 + 3));
    lane_code.extend_from_slice(&buffer_store_dword(2, 20));
    lane_code.push(0xBF81_0000u32);

    let lane_dxbc = build_synthetic_cs_dxbc(&lane_code, &layout, &used, 10, [32, 1, 1]);
    let lane_plan = translate_pc(&lane_dxbc).expect("translate mixed typed+raw Lanes");
    verify_pc_dxil_bindings(&lane_plan.dxil).expect("mixed Lanes audit");
    dxv_validate(&lane_plan.dxil, "p1_6_mixed_typed_raw_lanes");

    let l_typed0 = lane_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_typed0)
        .expect("Lanes TableEntry(0,0)");
    let l_raw0 = lane_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw0)
        .expect("Lanes TableEntryRawAlias(0,0)");
    let l_raw1 = lane_plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_raw1)
        .expect("Lanes TableEntry(0,1)");
    assert_ne!(l_typed0.location, l_raw0.location);
    let l_raw0_bias = l_raw0.metadata.raw_bias.expect("Lanes raw0 bias");
    let l_raw1_bias = l_raw1.metadata.raw_bias.expect("Lanes raw1 bias");
    if let Some(asm) = dxc_disassemble(&lane_plan.dxil, "p1_6_mixed_typed_raw_lanes") {
        let lt0 = find_location_ssa_names(&asm, l_typed0.location);
        let lr0 = find_location_ssa_names(&asm, l_raw0.location);
        let lr1 = find_location_ssa_names(&asm, l_raw1.location);
        let lb0 = find_location_ssa_names(&asm, l_raw0_bias);
        let lb1 = find_location_ssa_names(&asm, l_raw1_bias);
        let raw_indices = heap_indices_for_annotate_props0(&asm, 11);
        assert_eq!(raw_indices.len(), 1, "expected 1 BufferRaw Lanes handle:\n{asm}");
        let raw_prov = collect_ssa_provenance(&asm, &raw_indices[0]);
        assert!(
            lr0.iter().any(|s| raw_prov.contains(s)) && lr1.iter().any(|s| raw_prov.contains(s)),
            "P1-6: Lanes raw handle must select raw0 ({lr0:?}) + raw1 ({lr1:?}), got {raw_prov:?}\n{asm}"
        );
        assert!(
            !lt0.iter().any(|s| raw_prov.contains(s)),
            "P1-6: Lanes raw handle MUST NEVER receive typed primary ID ({lt0:?}):\n{asm}"
        );
        let raw_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.f32"))
            .expect("missing Lanes rawBufferLoad.f32");
        let off_arg = raw_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("Lanes rawBufferLoad offset")
            .trim();
        let off_prov = collect_ssa_provenance(&asm, off_arg);
        assert!(
            lb0.iter().any(|s| off_prov.contains(s)) && lb1.iter().any(|s| off_prov.contains(s)),
            "P1-6: Lanes rawBufferLoad offset must select raw0_bias ({lb0:?}) + raw1_bias ({lb1:?}), got {off_prov:?}\n{asm}"
        );
    }
}

#[test]
fn p1_10_prelinked_layout_missing_or_mismatched_raw_alias_fails_closed() {
    // Build a compute shader where static table entry (0, 0) is accessed as BOTH
    // `BufferTyped` (`buffer_load_format_x`) and `BufferRaw` (`buffer_load_dword`),
    // so extraction produces BOTH `TableEntry(0, 0)` (`BufferTyped`) AND
    // `TableEntryRawAlias(0, 0)` (`BufferRaw`, `raw_bias: true`).
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));  // entry 0 -> s[8:11]
    code.extend_from_slice(&s_load_dwordx4_off(12, 2, 0)); // UAV -> s[12:15]
    code.push(0xBF8C_C07Fu32);
    code.push(v_mov_b32_zero(0));
    code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 8)); // typed primary
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 8));    // raw alias
    code.push(0xBF8C_3F70u32);
    code.push(v_add_f32_inline(2, 2, 256 + 3));
    code.extend_from_slice(&buffer_store_dword(2, 12));
    code.push(0xBF81_0000u32);

    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 2,
            slot: 1,
        },
    ];
    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 6, [32, 1, 1]);
    let ext = extract_pc_program(&dxbc, 0).expect("extract dual-view shader");

    let raw_alias_key = PcSourceKey::TableEntryRawAlias {
        table_slot: 0,
        entry_idx: 0,
    };
    let raw_alias_sem = raw_alias_key.semantic_id();
    assert!(
        ext.sources.contains_key(&raw_alias_key),
        "test setup must extract TableEntryRawAlias(0, 0)"
    );
    assert!(
        ext.sources.contains_key(&PcSourceKey::TableEntry {
            table_slot: 0,
            entry_idx: 0,
            is_sampler: false,
        }),
        "test setup must extract TableEntry(0, 0) typed primary"
    );

    // 1. Control: intact prelinked layout with BOTH typed primary and raw alias succeeds.
    let valid_pass = PcPassLayout::link(PcPipelineFamily::Compute, 0, std::slice::from_ref(&ext.layout))
        .expect("link valid");
    let ok_plan = translate_pc_with_layout(&dxbc, &valid_pass)
        .expect("intact prelinked layout with raw alias must succeed");
    verify_pc_dxil_bindings(&ok_plan.dxil).expect("valid dual-view audit");
    dxv_validate(&ok_plan.dxil, "p1_10_valid_raw_alias");

    // 2. Missing raw alias (typed primary TableEntry(0,0) IS still valid!) -> MUST fail closed!
    let missing_alias_specs: Vec<PcBindingSpec> = ext
        .layout
        .bindings
        .iter()
        .filter(|b| b.spec.semantic_id != raw_alias_sem)
        .map(|b| b.spec)
        .collect();
    let missing_alias_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        missing_alias_specs,
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build missing-alias prog");
    let missing_alias_pass = PcPassLayout::link(
        PcPipelineFamily::Compute,
        0,
        &[missing_alias_prog],
    )
    .expect("link missing-alias pass");
    assert!(
        translate_pc_with_layout(&dxbc, &missing_alias_pass).is_err(),
        "P1-10: prelinked layout missing required TableEntryRawAlias MUST return Err (never fall through to valid typed primary!)"
    );

    // 3. Mismatched raw alias shape (BufferTyped instead of BufferRaw, while typed primary is valid) -> MUST fail closed!
    let wrong_shape_specs: Vec<PcBindingSpec> = ext
        .layout
        .bindings
        .iter()
        .map(|b| {
            if b.spec.semantic_id == raw_alias_sem {
                PcBindingSpec {
                    shape: PcResourceShape::BufferTyped,
                    comp_type: PcComponentType::F32,
                    comp_count: 4,
                    ..b.spec
                }
            } else {
                b.spec
            }
        })
        .collect();
    let wrong_shape_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        wrong_shape_specs,
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build wrong-shape-alias prog");
    let wrong_shape_pass = PcPassLayout::link(
        PcPipelineFamily::Compute,
        0,
        &[wrong_shape_prog],
    )
    .expect("link wrong-shape-alias pass");
    assert!(
        translate_pc_with_layout(&dxbc, &wrong_shape_pass).is_err(),
        "P1-10: prelinked layout with mismatched TableEntryRawAlias shape MUST return Err (never fall through to valid typed primary!)"
    );

    // 4. Raw alias present as BufferRaw, but missing required `raw_bias` metadata -> MUST fail closed!
    let missing_bias_specs: Vec<PcBindingSpec> = ext
        .layout
        .bindings
        .iter()
        .map(|b| {
            if b.spec.semantic_id == raw_alias_sem {
                PcBindingSpec {
                    metadata: PcBindingMetadataNeeds {
                        raw_bias: false,
                        ..b.spec.metadata
                    },
                    ..b.spec
                }
            } else {
                b.spec
            }
        })
        .collect();
    let missing_bias_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        missing_bias_specs,
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build missing-bias-alias prog");
    let missing_bias_pass = PcPassLayout::link(
        PcPipelineFamily::Compute,
        0,
        &[missing_bias_prog],
    )
    .expect("link missing-bias-alias pass");
    assert!(
        translate_pc_with_layout(&dxbc, &missing_bias_pass).is_err(),
        "P1-10: prelinked layout whose TableEntryRawAlias lacks required raw_bias metadata MUST return Err!"
    );
}


#[test]
fn p1_6_table_and_legacy_heap_raw_view_join_merges_per_leaf_shifts() {

    // Join a PC `RootType::Table` raw buffer view (entry 0 -> s[8:11]) and a
    // legacy `RootType::ResourceHeap` raw buffer view (slot 2 -> s[12:15]) via
    // `Select`, then execute `buffer_load_dword_offen` on the joined descriptor.
    // The table arm must use its linked `b5` `raw_bias` while ONLY the legacy
    // heap arm reads `PC_SLOT_GLOBAL_SHIFT_SRV`, merged through `select i1`.
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128), s_mov_b32(7, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));   // Table(0, 0) -> s[8:11]
    code.extend_from_slice(&s_load_dwordx4_off(12, 2, 64)); // ResourceHeap slot 2 -> s[12:15]
    code.extend_from_slice(&s_load_dwordx4_off(20, 6, 0));  // UAV Table(3, 0) -> s[20:23]
    code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
    code.push(v_mov_b32_zero(0));
    code.push(s_cmp_eq_u32(4, 128)); // Constants s4 == 0 selects table vs legacy heap
    for k in 0..4u8 {
        code.push(s_cselect_b32(16 + k, 8 + k, 12 + k));
    }
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 16));
    code.push(0xBF8C_3F70u32); // vmcnt(0)
    code.extend_from_slice(&buffer_store_dword(3, 20));
    code.push(0xBF81_0000u32); // s_endpgm

    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 6,
            slot: 3,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 6,
            slot: 3,
        },
    ];

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 8, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("translate Table+ResourceHeap raw Select");
    verify_pc_dxil_bindings(&plan.dxil).expect("Table+ResourceHeap Select audit");
    dxv_validate(&plan.dxil, "p1_6_table_legacy_heap_raw_select");

    assert!(
        plan.access_flags
            .contains(PcAccessFlags::USES_LEGACY_MIRROR.union(PcAccessFlags::USES_SIDE_SHIFT)),
        "expected legacy mirror + global shift access flags, got {:?}",
        plan.access_flags
    );

    let key_table = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 0,
        is_sampler: false,
    };
    let b_table = plan
        .source_bindings
        .iter()
        .find(|b| b.source == key_table)
        .expect("TableEntry(0, 0) binding missing");
    let table_bias = b_table
        .metadata
        .raw_bias
        .expect("TableEntry(0, 0) must carry raw_bias metadata");

    if let Some(asm) = dxc_disassemble(&plan.dxil, "p1_6_table_legacy_heap_raw_select") {
        let table_id_ssa = find_location_ssa_names(&asm, b_table.location);
        let table_bias_ssa =
            find_location_ssa_names(&asm, table_bias);
        assert!(!table_id_ssa.is_empty(), "missing table ID load in DXIL:\n{asm}");
        assert!(
            !table_bias_ssa.is_empty(),
            "missing table raw_bias b5 load in DXIL:\n{asm}"
        );

        // Locate the global shift SRV (`PC_SLOT_GLOBAL_SHIFT_SRV`) load and its byte offset.
        let shift_heap_needle = format!(
            "@dx.op.createHandleFromHeap(i32 218, i32 {PC_SLOT_GLOBAL_SHIFT_SRV},"
        );
        let shift_raw_h = asm
            .lines()
            .find(|l| l.contains(&shift_heap_needle))
            .and_then(|l| l.trim().split(" = ").next())
            .expect("missing PC_SLOT_GLOBAL_SHIFT_SRV createHandleFromHeap");
        let shift_ann_h = asm
            .lines()
            .find(|l| l.contains("@dx.op.annotateHandle") && l.contains(shift_raw_h))
            .and_then(|l| l.trim().split(" = ").next())
            .expect("missing PC_SLOT_GLOBAL_SHIFT_SRV annotateHandle");
        let shift_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.i32") && l.contains(shift_ann_h))
            .expect("missing PC_SLOT_GLOBAL_SHIFT_SRV rawBufferLoad.i32");
        let shift_load_res = shift_load_line
            .trim()
            .split(" = ")
            .next()
            .expect("shift load result SSA");
        let shift_off_arg = shift_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("shift load offset arg")
            .trim();
        let shift_off_prov = collect_ssa_provenance(&asm, shift_off_arg);
        assert!(
            !table_id_ssa.iter().any(|s| shift_off_prov.contains(s)),
            "P1-6: PC_SLOT_GLOBAL_SHIFT_SRV MUST NOT be indexed by the table arm ID ({table_id_ssa:?}), got {shift_off_prov:?}:\n{asm}"
        );

        // Locate the joined raw SRV load (`rawBufferLoad.f32`) and verify its byte offset
        // selects between the table arm's linked `b5` `raw_bias` and the global shift load.
        let joined_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.f32"))
            .expect("missing joined rawBufferLoad.f32");
        let joined_off_arg = joined_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("joined rawBufferLoad offset arg")
            .trim();
        let joined_off_prov = collect_ssa_provenance(&asm, joined_off_arg);
        assert!(
            table_bias_ssa.iter().any(|s| joined_off_prov.contains(s)),
            "P1-6: joined rawBufferLoad offset must include table raw_bias ({table_bias_ssa:?}), got {joined_off_prov:?}:\n{asm}"
        );
        assert!(
            joined_off_prov.iter().any(|s| s == shift_load_res),
            "P1-6: joined rawBufferLoad offset must include legacy heap shift load ({shift_load_res}), got {joined_off_prov:?}:\n{asm}"
        );
        let has_shift_select = asm.lines().any(|l| {
            let Some((lhs, rhs)) = l.trim().split_once(" = ") else {
                return false;
            };
            joined_off_prov.iter().any(|s| s == lhs) && rhs.starts_with("select i1 ")
        });
        assert!(
            has_shift_select,
            "P1-6: joined rawBufferLoad offset must merge table raw_bias and legacy heap shift via select i1:\n{asm}"
        );
    }
}

#[test]
fn p1_10_relabeled_raw_alias_semantic_with_same_producer_fails_closed() {
    // Dual-view shader extracting both `TableEntry(0, 0)` (`BufferTyped`) and
    // `TableEntryRawAlias(0, 0)` (`BufferRaw`, `raw_bias: true`).
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));  // entry 0 -> s[8:11]
    code.extend_from_slice(&s_load_dwordx4_off(12, 2, 0)); // UAV -> s[12:15]
    code.push(0xBF8C_C07Fu32);
    code.push(v_mov_b32_zero(0));
    code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 8)); // typed primary
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 8));    // raw alias
    code.push(0xBF8C_3F70u32);
    code.push(v_add_f32_inline(2, 2, 256 + 3));
    code.extend_from_slice(&buffer_store_dword(2, 12));
    code.push(0xBF81_0000u32);

    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 2,
            slot: 1,
        },
    ];
    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 6, [32, 1, 1]);
    let ext = extract_pc_program(&dxbc, 0).expect("extract dual-view shader");

    let raw_alias_key = PcSourceKey::TableEntryRawAlias {
        table_slot: 0,
        entry_idx: 0,
    };
    let raw_alias_sem = raw_alias_key.semantic_id();
    let orig_alias_spec = ext
        .layout
        .bindings
        .iter()
        .find(|b| b.spec.semantic_id == raw_alias_sem)
        .expect("extracted TableEntryRawAlias spec")
        .spec;

    // Relabel ONLY `semantic_id` to an unrelated semantic while preserving the
    // exact same `producer_id`, `shape` (`BufferRaw`), `access`, and `metadata`
    // (`raw_bias: true`).
    let unrelated_sem = 0x55AA_1234u32;
    assert_ne!(unrelated_sem, raw_alias_sem);
    let relabeled_specs: Vec<PcBindingSpec> = ext
        .layout
        .bindings
        .iter()
        .map(|b| {
            if b.spec.semantic_id == raw_alias_sem {
                PcBindingSpec {
                    semantic_id: unrelated_sem,
                    ..b.spec
                }
            } else {
                b.spec
            }
        })
        .collect();
    let relabeled_prog = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Compute,
        PcStage::Cs,
        0,
        relabeled_specs,
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("build relabeled-alias prog");
    let relabeled_pass = PcPassLayout::link(
        PcPipelineFamily::Compute,
        0,
        &[relabeled_prog],
    )
    .expect("link relabeled-alias pass");

    assert!(
        relabeled_pass.bindings.iter().any(|b| {
            b.key.semantic_id == unrelated_sem
                && b.key.producer_id == orig_alias_spec.producer_id
                && b.key.shape == PcResourceShape::BufferRaw
                && b.metadata.raw_bias.is_some()
        }),
        "setup sanity: relabeled binding must keep producer_id, BufferRaw shape, and raw_bias"
    );
    assert!(
        translate_pc_with_layout(&dxbc, &relabeled_pass).is_err(),
        "P1-10: relabeling TableEntryRawAlias semantic_id to an unrelated semantic with the same producer_id MUST fail closed!"
    );
}


#[test]
fn p1_6_max_depth_nested_phi_preserves_table_raw_bias_and_legacy_heap_shift() {

    // Construct an 8-deep nested scalar PHI chain (the `resource::MAX_JOINS = 8`
    // maximum accepted end-to-end by `translate_pc`; the 9th-PHI depth-0 boundary
    // accepted by `descriptor_phi` is covered directly in `emit::lower::pc_nested_phi_tests`):
    //   - Innermost (8th) PHI merges `Table(0, 0)` (b5 raw_bias) and legacy
    //     `ResourceHeap(slot 2)` (`PC_SLOT_GLOBAL_SHIFT_SRV`).
    //   - 7 outer PHIs (`k = 1..=7`) each merge the prior PHI with `Table(0, 1)`.
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128), s_mov_b32(7, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(20, 6, 0)); // UAV Table(3, 0) -> s[20:23]

    // Stage 0 (innermost 8th PHI): Table(0, 0) vs ResourceHeap(slot 2)
    code.push(s_cmp_eq_u32(4, 128));
    code.push(s_cbranch_scc0(3));
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));   // then: Table(0, 0) -> s[8:11]
    code.push(s_branch(2));
    code.extend_from_slice(&s_load_dwordx4_off(8, 2, 64));  // else: ResourceHeap slot 2 -> s[8:11]

    // Stages 1..=7 (7 outer PHIs around stage 0): keep prior PHI or overwrite with Table(0, 1)
    for k in 1..=7u8 {
        code.push(s_cmp_eq_u32(4, 128 + k));
        code.push(s_cbranch_scc0(2)); // if s4 != k, keep prior PHI s[8:11]
        code.extend_from_slice(&s_load_dwordx4_off(8, 0, 32)); // Table(0, 1) -> s[8:11]
    }

    code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
    code.push(v_mov_b32_zero(0));
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 8));
    code.push(0xBF8C_3F70u32); // vmcnt(0)
    code.extend_from_slice(&buffer_store_dword(3, 20));
    code.push(0xBF81_0000u32); // s_endpgm

    let layout = [
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        },
        RootParam {
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 2,
            slot: 1,
        },
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 2,
        },
        RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 6,
            slot: 3,
        },
    ];
    let used = [
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 1,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 6,
            slot: 3,
        },
    ];

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 8, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("translate 9-deep nested PHI raw view");
    verify_pc_dxil_bindings(&plan.dxil).expect("9-deep nested PHI audit");
    dxv_validate(&plan.dxil, "p1_6_ninth_nested_phi_raw_bias");

    assert!(
        plan.access_flags
            .contains(PcAccessFlags::USES_LEGACY_MIRROR.union(PcAccessFlags::USES_SIDE_SHIFT)),
        "expected legacy mirror + global shift access flags from 9th PHI arm, got {:?}",
        plan.access_flags
    );

    let b_t0 = plan
        .source_bindings
        .iter()
        .find(|b| {
            b.source
                == PcSourceKey::TableEntry {
                    table_slot: 0,
                    entry_idx: 0,
                    is_sampler: false,
                }
        })
        .expect("TableEntry(0, 0) binding missing");
    let b_t1 = plan
        .source_bindings
        .iter()
        .find(|b| {
            b.source
                == PcSourceKey::TableEntry {
                    table_slot: 0,
                    entry_idx: 1,
                    is_sampler: false,
                }
        })
        .expect("TableEntry(0, 1) binding missing");
    let t0_bias = b_t0
        .metadata
        .raw_bias
        .expect("TableEntry(0, 0) must carry raw_bias metadata");
    let t1_bias = b_t1
        .metadata
        .raw_bias
        .expect("TableEntry(0, 1) must carry raw_bias metadata");

    if let Some(asm) = dxc_disassemble(&plan.dxil, "p1_6_ninth_nested_phi_raw_bias") {
        let t0_bias_ssa = find_location_ssa_names(&asm, t0_bias);
        let t1_bias_ssa = find_location_ssa_names(&asm, t1_bias);
        let t0_id_ssa = find_location_ssa_names(&asm, b_t0.location);
        let t1_id_ssa = find_location_ssa_names(&asm, b_t1.location);
        assert!(
            !t0_bias_ssa.is_empty(),
            "9th PHI Table(0, 0) raw_bias b5 load must not be discarded:\n{asm}"
        );
        assert!(
            !t1_bias_ssa.is_empty(),
            "outer PHI Table(0, 1) raw_bias b5 load missing:\n{asm}"
        );

        let shift_heap_needle = format!(
            "@dx.op.createHandleFromHeap(i32 218, i32 {PC_SLOT_GLOBAL_SHIFT_SRV},"
        );
        let shift_raw_h = asm
            .lines()
            .find(|l| l.contains(&shift_heap_needle))
            .and_then(|l| l.trim().split(" = ").next())
            .expect("9th PHI legacy heap PC_SLOT_GLOBAL_SHIFT_SRV handle must not be discarded");
        let shift_ann_h = asm
            .lines()
            .find(|l| l.contains("@dx.op.annotateHandle") && l.contains(shift_raw_h))
            .and_then(|l| l.trim().split(" = ").next())
            .expect("missing PC_SLOT_GLOBAL_SHIFT_SRV annotateHandle");
        let shift_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.i32") && l.contains(shift_ann_h))
            .expect("missing PC_SLOT_GLOBAL_SHIFT_SRV rawBufferLoad.i32");
        let shift_load_res = shift_load_line
            .trim()
            .split(" = ")
            .next()
            .expect("shift load result SSA");
        let shift_off_arg = shift_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("shift load offset arg")
            .trim();
        let shift_off_prov = collect_ssa_provenance(&asm, shift_off_arg);
        assert!(
            !t0_id_ssa.iter().any(|s| shift_off_prov.contains(s))
                && !t1_id_ssa.iter().any(|s| shift_off_prov.contains(s)),
            "global shift table MUST NOT be indexed by table IDs:\n{asm}"
        );

        let joined_load_line = asm
            .lines()
            .find(|l| l.contains("@dx.op.rawBufferLoad.f32"))
            .expect("missing joined rawBufferLoad.f32");
        let joined_off_arg = joined_load_line
            .split("i32 ")
            .nth(2)
            .and_then(|s| s.split(',').next())
            .expect("joined rawBufferLoad offset arg")
            .trim();
        let joined_off_prov = collect_ssa_provenance(&asm, joined_off_arg);
        assert!(
            t0_bias_ssa.iter().any(|s| joined_off_prov.contains(s)),
            "P1-6: 9th nested PHI must preserve Table(0, 0) raw_bias ({t0_bias_ssa:?}), got {joined_off_prov:?}:\n{asm}"
        );
        assert!(
            t1_bias_ssa.iter().any(|s| joined_off_prov.contains(s)),
            "P1-6: outer PHIs must preserve Table(0, 1) raw_bias ({t1_bias_ssa:?}), got {joined_off_prov:?}:\n{asm}"
        );
        assert!(
            joined_off_prov.iter().any(|s| s == shift_load_res),
            "P1-6: 9th nested PHI must preserve legacy ResourceHeap global shift ({shift_load_res}), got {joined_off_prov:?}:\n{asm}"
        );
    }
}

#[test]
fn p1_3_demoted_root_cbv_semantic_ids_are_disjoint_from_root_descriptors() {
    for slot in 0..=u8::MAX {
        let demoted = PcSourceKey::DemotedRootCbv { slot }.semantic_id();
        assert_eq!(demoted >> 24, 0x09);
        assert_eq!(demoted & 0x00ff_ffff, u32::from(slot));
        for is_uav in [false, true] {
            assert_ne!(demoted, PcSourceKey::RootDescriptor { slot, is_uav }.semantic_id());
        }
    }
}

#[test]
fn p1_11_linked_rect_passes_share_one_layout_and_bind_rect_draw_constants() {
    let vs: &[u8] = include_bytes!("pc-fixtures/rect-vs.dxbc");
    let ps: &[u8] = include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin");
    let (_, stock) =
        translate_pc_linked(PcPipelineFamily::Graphics, 0, &[vs, ps]).expect("stock VS+PS");
    let mut digests = BTreeSet::from([stock[0].pc_cache_digest]);
    let modes = [
        (RectTransform::MeshShader, HwStage::Ms, PcStage::Ms, PcPipelineFamily::Mesh),
        (RectTransform::ExpandTriangles, HwStage::Vs, PcStage::Vs, PcPipelineFamily::Graphics),
    ];
    for (mode, hw, stage, family) in modes {
        for with_ps in [true, false] {
            let (layout, plans) = translate_pc_linked_rect_list(vs, with_ps.then_some(ps), mode)
                .unwrap_or_else(|e| panic!("{mode:?} ps={with_ps}: {e:?}"));
            let mut stages = vec![stage];
            if with_ps {
                stages.push(PcStage::Ps);
            }
            assert_eq!(layout.family, family, "{mode:?}");
            assert_eq!(layout.stages, stages, "{mode:?}");
            assert_eq!(plans.len(), stages.len(), "{mode:?}");
            for (plan, &pc_stage) in plans.iter().zip(&stages) {
                assert_eq!(plan.pass_layout, layout, "{mode:?} {pc_stage:?} shares the linked layout");
                assert_eq!(plan.pc_stage, pc_stage);
                assert_eq!(plan.family, family);
                verify_pc_dxil_bindings(&plan.dxil)
                    .unwrap_or_else(|e| panic!("{mode:?} {pc_stage:?} audit: {e}"));
                dxv_validate(&plan.dxil, &format!("linked_rect_{mode:?}_{pc_stage:?}_{with_ps}"));
            }
            let first = &plans[0];
            assert_eq!(first.stage, hw);
            assert_eq!(first.rect_mesh, mode == RectTransform::MeshShader);
            if mode == RectTransform::MeshShader {
                let audit = verify_pc_dxil_bindings(&first.dxil).expect("rect mesh audit");
                assert!(audit.uses_rect_draw_cbv, "linked rect MS must bind Ordinal 7 (b0 space51)");
            }
            assert!(digests.insert(first.pc_cache_digest), "{mode:?} ps={with_ps}: digest collides");
        }
    }

    let (layout, plans, rect) =
        translate_pc_linked_rect_expanded(vs, Some(ps)).expect("linked rect expanded VS+PS");
    assert_eq!(rect, RectVsPlan::TiledVertsPerTile3To6);
    assert_eq!(layout.family, PcPipelineFamily::Graphics);
    assert_eq!(layout.stages, vec![PcStage::Vs, PcStage::Ps]);
    assert_eq!(plans.len(), 2);
    assert_eq!(plans[0].stage, HwStage::Vs);
    assert_eq!(plans[1].stage, HwStage::Ps);
    for plan in &plans {
        assert_eq!(plan.pass_layout, layout);
        verify_pc_dxil_bindings(&plan.dxil).expect("linked rect expanded audit");
    }
    assert!(digests.insert(plans[0].pc_cache_digest), "rect expanded digest collides");
    let (_, vs_only, _) = translate_pc_linked_rect_expanded(vs, None).expect("linked rect expanded VS");
    assert_eq!(vs_only.len(), 1);

    assert!(translate_pc_linked_rect_list(vs, Some(vs), RectTransform::MeshShader).is_err());
    assert!(translate_pc_linked_rect_expanded(vs, Some(vs)).is_err());
}

#[test]
fn p1_9_stock_ms_ps_tuple_links_into_one_mesh_pass() {
    let ms: &[u8] = include_bytes!("mesh-fp16-io/ms-flat-mixed16.bin");
    let ps: &[u8] = include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin");
    assert_eq!(extract_pc_program(ps, 0).expect("extract PS").family, PcPipelineFamily::Graphics);
    let (layout, plans) =
        translate_pc_linked(PcPipelineFamily::Mesh, 0, &[ms, ps]).expect("stock MS+PS PC link");
    assert_eq!(layout.family, PcPipelineFamily::Mesh);
    assert_eq!(layout.stages, vec![PcStage::Ms, PcStage::Ps]);
    assert_eq!(plans.len(), 2);
    for (plan, (hw, pc_stage)) in plans.iter().zip([(HwStage::Ms, PcStage::Ms), (HwStage::Ps, PcStage::Ps)]) {
        assert_eq!(plan.stage, hw);
        assert_eq!(plan.pc_stage, pc_stage);
        assert_eq!(plan.family, PcPipelineFamily::Mesh);
        assert_eq!(plan.program_layout.family, PcPipelineFamily::Mesh);
        assert_eq!(plan.pass_layout.link_hash, layout.link_hash);
        verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|e| panic!("MS+PS {pc_stage:?} audit: {e}"));
        dxv_validate(&plan.dxil, &format!("p1_9_linked_mesh_{pc_stage:?}"));
    }

    if larp_shader_abi::pc::pc_hybrid_b4b5() == larp_shader_abi::pc::PcHybridB4B5::NonMat {
        // A UAV-writing PS is excluded from the graphics nonmat heuristic, but can use Mesh b4/b5.
        let ps = material_ps();
        let (layout, plans) = translate_pc_linked(PcPipelineFamily::Mesh, 0, &[ms, &ps])
            .expect("material-using MS+PS pair");
        assert_eq!(layout.material.payload_dwords, 0);
        assert_eq!(layout.draw_record.unwrap().stride_bytes, 16 * layout.pass_id_block_rows);
        assert_eq!(layout.inline_count, 0);
        assert!(plans[1].source_bindings.iter().any(|binding| matches!(binding.location,
            PcBindingLocation::PassIdBlock(addr) if addr.index >= 4)));
        dxv_validate(&plans[1].dxil, "pc_mesh_nonmat");
    }

    let vs: &[u8] = include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin");
    let cs: &[u8] = include_bytes!("rayquery-dead-lds/dead_lds_cs.bin");
    let refused: [(&str, PcPipelineFamily, &[&[u8]]); 4] = [
        ("VS inside a mesh pass", PcPipelineFamily::Mesh, &[vs, ps]),
        ("CS inside a mesh pass", PcPipelineFamily::Mesh, &[cs]),
        ("MS inside a graphics pass", PcPipelineFamily::Graphics, &[ms, ps]),
        ("CS inside a graphics pass", PcPipelineFamily::Graphics, &[cs]),
    ];
    for (what, family, stages) in refused {
        let err = translate_pc_linked(family, 0, stages).expect_err(what);
        assert!(
            format!("{err:?}").contains("stage does not belong to the pipeline family"),
            "{what}: {err:?}"
        );
    }
}

#[test]
fn p1_11_rect_mesh_with_real_pixel_shader_links_both_stages_into_one_mesh_pass() {
    let vs: &[u8] = include_bytes!("pc-fixtures/rect-vs.dxbc");
    let ps: &[u8] = include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin");
    assert_eq!(extract_pc_program(ps, 0).expect("extract PS").family, PcPipelineFamily::Graphics);
    let (layout, plans) = translate_pc_linked_rect_list(vs, Some(ps), RectTransform::MeshShader)
        .expect("RectMesh+PS link");
    assert_eq!(layout.family, PcPipelineFamily::Mesh);
    assert_eq!(layout.stages, vec![PcStage::Ms, PcStage::Ps]);
    assert_eq!(plans.len(), 2);
    let mut rect_draw_cbv = Vec::new();
    for (plan, (hw, pc_stage)) in plans.iter().zip([(HwStage::Ms, PcStage::Ms), (HwStage::Ps, PcStage::Ps)]) {
        assert_eq!(plan.stage, hw);
        assert_eq!(plan.pc_stage, pc_stage);
        assert_eq!(plan.family, PcPipelineFamily::Mesh);
        assert_eq!(plan.program_layout.family, PcPipelineFamily::Mesh);
        assert_eq!(plan.pass_layout.link_hash, layout.link_hash);
        let audit = verify_pc_dxil_bindings(&plan.dxil)
            .unwrap_or_else(|e| panic!("RectMesh+PS {pc_stage:?} audit: {e}"));
        rect_draw_cbv.push(audit.uses_rect_draw_cbv);
        dxv_validate(&plan.dxil, &format!("p1_11_rect_mesh_{pc_stage:?}"));
    }
    assert!(plans[0].rect_mesh);
    assert_eq!(rect_draw_cbv[0], true, "rect MS must bind the Ordinal-7 rect draw constants");

    let (expand, expand_plans) = translate_pc_linked_rect_list(vs, Some(ps), RectTransform::ExpandTriangles)
        .expect("RectListExpand+PS link");
    assert_eq!(expand.family, PcPipelineFamily::Graphics);
    assert!(expand_plans.iter().all(|plan| plan.family == PcPipelineFamily::Graphics));
}

fn sm66_seam_cs(srv1_stride: u32, srv1_offset: u32) -> Vec<u8> {
    let mut code = vec![
        s_mov_b32(16, 0),
        s_mov_b32(17, 1),
        s_mov_b32(20, 2),
        s_mov_b32(21, 3),
        s_mov_b32(24, 4),
        s_mov_b32(25, 5),
        s_mov_b32(28, 6),
        s_mov_b32(29, 7),
    ];
    for base in [16u8, 20, 24, 28] {
        code.extend_from_slice(&s_mov_b32_lit(base + 2, 0x100));
        code.extend_from_slice(&s_mov_b32_lit(base + 3, 0x0002_0000));
    }
    code.extend_from_slice(&s_buffer_load_dword_reg(12, 16, 125));
    code.push(0xBF8C_C07Fu32);
    code.push(v_mov_b32_zero(0));
    let srv1_address = if srv1_offset == 0 {
        0
    } else {
        code.extend_from_slice(&s_mov_b32_lit(32, srv1_offset));
        code.push(v_mov_b32_from_s(4, 32));
        4
    };
    code.extend_from_slice(&buffer_load_dword_offen(1, srv1_address, 20));
    code.extend_from_slice(&buffer_load_dword_offen(2, 0, 28));
    code.push(0xBF8C_3F70u32);
    code.push(v_mov_b32_from_s(3, 12));
    code.push(v_add_nc_u32_inline(1, 1, 256 + 3));
    code.push(v_add_nc_u32_inline(1, 1, 256 + 2));
    code.extend_from_slice(&buffer_store_dword(1, 24));
    code.push(0xBF81_0000u32);

    let layout = [
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 1, user_data: 2, slot: 1 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 4, slot: 0 },
        RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 6, slot: 0 },
    ];
    let used = [
        UsedResource { kind: ResourceType::Cbv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 1, stride: srv1_stride, dwords: 4, user_data: 2, slot: 1 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 0 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 0 },
    ];
    build_synthetic_cs_dxbc(&code, &layout, &used, 4, [1, 1, 1])
}

fn check_sm66_seam_cs(dxbc: &[u8], name: &str) {
    let plan = translate_pc(dxbc).unwrap_or_else(|why| panic!("translate {name}: {why}"));
    verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|why| panic!("verify {name} bindings: {why}"));
    dxv_validate(&plan.dxil, name);
    assert!(plan.cbv_bank_assignments.iter().any(|a| {
        a.source == PcCbvSourceKey::RootCbv { slot: 0 } && a.bank == PcCbvBank::FrameB0
    }), "{:?}", plan.cbv_bank_assignments);
    for expected in [
        PcSourceKey::RootDescriptor { slot: 1, is_uav: false },
        PcSourceKey::RootDescriptor { slot: 0, is_uav: false },
        PcSourceKey::RootDescriptor { slot: 0, is_uav: true },
    ] {
        assert!(plan.source_bindings.iter().any(|b| b.source == expected), "missing {expected:?} in {:?}", plan.source_bindings);
    }
    if let Some(asm) = dxc_disassemble(&plan.dxil, name) {
        assert!(asm.contains("cbufferLoadLegacy"), "{asm}");
        assert!(asm.contains("createHandleFromHeap"), "{asm}");
        assert!(asm.contains("rawBufferLoad"), "{asm}");
        assert!(asm.contains("rawBufferStore"), "{asm}");
        assert!(asm.contains("add "), "{asm}");
        println!("{asm}");
    }
}

#[test]
fn sm66_seam_cs_fixture_translates_and_validates() {
    let dxbc = sm66_seam_cs(16, 0);
    assert_eq!(dxbc.as_slice(), include_bytes!("pc-fixtures/sm66-seam-cs.dxbc").as_slice());
    check_sm66_seam_cs(&dxbc, "sm66_seam_cs");
}

#[test]
fn sm66_seam_stride104_cs_fixture_translates_and_validates() {
    let dxbc = sm66_seam_cs(104, 100);
    assert_eq!(dxbc.as_slice(), include_bytes!("pc-fixtures/sm66-seam-stride104-cs.dxbc").as_slice());
    check_sm66_seam_cs(&dxbc, "sm66_seam_stride104_cs");
}


const fn image_store_2d_rgba(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // MIMG op=0x08 (`image_store`), dmask=0xF, dim=1 (2D)
    [
        (0x3Cu32 << 26) | (0x08 << 18) | (0xF << 8) | (1 << 3),
        (((srsrc as u32) >> 2) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn image_atomic_add_2d(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // MIMG op=0x11 (`image_atomic_add`), dmask=0x1, dim=1 (2D)
    [
        (0x3Cu32 << 26) | (0x11 << 18) | (0x1 << 8) | (1 << 3),
        (((srsrc as u32) >> 2) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn image_gather4_lz_2d_r(vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    // MIMG op=0x47 (`image_gather4_lz`), dmask=0x1, dim=1 (2D)
    [
        (0x3Cu32 << 26) | (0x47 << 18) | (0x1 << 8) | (1 << 3),
        (((ssamp as u32) >> 2) << 21)
            | (((srsrc as u32) >> 2) << 16)
            | ((vdata as u32) << 8)
            | (vaddr as u32),
    ]
}

#[test]
fn cut1_int_rwtexture_load_store_atomic_and_gather_stay_u32() {
    let table_layout = [RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let uav_used = [UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: 0,
    }];

    // Case A: integer `image_load` + non-d16 `image_store` on the same RWTexture2D.
    {
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.extend_from_slice(&image_load_2d_r(4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(v_add_nc_u32_inline(4, 4, 129)); // v4 += 1 (integer-only consumer)
        code.push(v_mov_b32_zero(5));
        code.push(v_mov_b32_zero(6));
        code.push(v_mov_b32_zero(7));
        code.extend_from_slice(&image_store_2d_rgba(4, 0, 8));
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &uav_used, 16, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0).expect("extract int image_load + image_store");
        let tex = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.shape == PcResourceShape::Texture2D)
            .expect("Texture2D binding");
        assert_eq!(tex.spec.comp_type, PcComponentType::U32);
        assert_eq!(tex.spec.access, PcResourceAccess::ReadWrite);

        let plan = translate_pc(&dxbc).expect("translate int image_load + image_store");
        verify_pc_dxil_bindings(&plan.dxil).expect("audit int image_load + image_store");
        dxv_validate(&plan.dxil, "cut1_int_load_store");
        if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_int_load_store") {
            assert!(asm.contains("@dx.op.textureLoad.i32"), "expected textureLoad.i32");
            assert!(asm.contains("@dx.op.textureStore.i32"), "expected textureStore.i32");
        }
    }

    // Case B: `image_atomic_add` + `image_load` + `image_store` on the same RWTexture2D.
    {
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.push(v_mov_b32_zero(3));
        code.push(v_add_nc_u32_inline(3, 3, 129)); // v3 = 1
        code.extend_from_slice(&image_atomic_add_2d(3, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.extend_from_slice(&image_load_2d_r(4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(v_mov_b32_zero(5));
        code.push(v_mov_b32_zero(6));
        code.push(v_mov_b32_zero(7));
        code.extend_from_slice(&image_store_2d_rgba(4, 0, 8));
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &uav_used, 16, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0).expect("extract image_atomic + load + store");
        let tex = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.shape == PcResourceShape::Texture2D)
            .expect("Texture2D binding");
        assert_eq!(tex.spec.comp_type, PcComponentType::U32);
        assert_eq!(tex.spec.access, PcResourceAccess::ReadWrite);

        let plan = translate_pc(&dxbc).expect("translate image_atomic + load + store");
        verify_pc_dxil_bindings(&plan.dxil).expect("audit image_atomic + load + store");
        dxv_validate(&plan.dxil, "cut1_int_atomic_load_store");
        if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_int_atomic_load_store") {
            assert!(asm.contains("@dx.op.atomicBinOp.i32"), "expected atomicBinOp.i32");
            assert!(asm.contains("@dx.op.textureLoad.i32"), "expected textureLoad.i32");
            assert!(asm.contains("@dx.op.textureStore.i32"), "expected textureStore.i32");
        }
    }

    // Case C: integer `image_load` + `image_gather4_lz` on the same Texture2D SRV.
    {
        let used_srv_uav = [
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
        ];
        // Static sampler 0 (`TITLE_SAMPLERS[0]`) materialized as 4 scalar dwords in s[16:19].
        let samp: [u32; 4] = [146, 12_582_912, 335_544_320, 0];
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0)); // SRV Texture2D at entry 0
        code.extend_from_slice(&s_load_dwordx8_off(24, 0, 32)); // UAV RWBuffer at entry 1
        for (k, &w) in samp.iter().enumerate() {
            code.extend_from_slice(&s_mov_b32_lit(16 + k as u8, w));
        }
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.extend_from_slice(&image_load_2d_r(4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(v_add_nc_u32_inline(4, 4, 129)); // integer-only consumer of image_load
        code.extend_from_slice(&image_gather4_lz_2d_r(8, 0, 8, 16));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(v_add_nc_u32_inline(4, 8, 256 + 4)); // v4 = v4 + v8 (keeps both load & gather live)
        code.extend_from_slice(&buffer_store_dword(4, 24));
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &used_srv_uav, 16, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0).expect("extract int image_load + image_gather4_lz");
        let tex = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.shape == PcResourceShape::Texture2D)
            .expect("Texture2D binding");
        assert_eq!(tex.spec.comp_type, PcComponentType::U32);
        assert_eq!(tex.spec.access, PcResourceAccess::ReadOnly);

        let plan = translate_pc(&dxbc).expect("translate int image_load + image_gather4_lz");
        verify_pc_dxil_bindings(&plan.dxil).expect("audit int image_load + image_gather4_lz");
        dxv_validate(&plan.dxil, "cut1_int_load_gather4");
        if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_int_load_gather4") {
            assert!(asm.contains("@dx.op.textureLoad.i32"), "expected textureLoad.i32");
            assert!(asm.contains("@dx.op.textureGather.i32"), "expected textureGather.i32");
        }
    }
}

#[test]
fn cut1_counted_views_scalar_load_without_buffer_use_binds_raw_srv() {
    let Some(bytes) = pc_tools::corpus_file("ceb5eb68cd99cb07.dxbc") else {
        eprintln!(
            "NOTICE: skipping COUNTED_VIEWS corpus test (ceb5eb68cd99cb07.dxbc absent)"
        );
        return;
    };

    let ext = extract_pc_program(&bytes, 0).expect("extract COUNTED_VIEWS ceb5eb68cd99cb07");
    let counted_key = PcSourceKey::TableEntry {
        table_slot: 0,
        entry_idx: 0,
        is_sampler: false,
    };
    let bref = ext
        .sources
        .get(&counted_key)
        .expect("COUNTED_VIEWS must extract TableEntry(slot=0, entry=0)");
    let binding = ext
        .layout
        .bindings
        .iter()
        .find(|b| b.spec.semantic_id == bref.semantic_id)
        .expect("COUNTED_VIEWS binding spec");
    assert_eq!(binding.spec.access, PcResourceAccess::ReadOnly);
    assert_eq!(binding.spec.shape, PcResourceShape::BufferRaw);
    assert_eq!(binding.spec.comp_type, PcComponentType::None);
    assert!(
        binding.metadata.raw_bias.is_some(),
        "COUNTED_VIEWS raw SRV must request raw_bias metadata"
    );

    let plan = translate_pc(&bytes).expect("translate COUNTED_VIEWS ceb5eb68cd99cb07");
    let audit = verify_pc_dxil_bindings(&plan.dxil).expect("audit COUNTED_VIEWS ceb5eb68cd99cb07");
    assert!(
        !audit.bindings.iter().any(|b| matches!(b.space, 1..=4)),
        "COUNTED_VIEWS must have zero legacy space1..4 bindings"
    );
    dxv_validate(&plan.dxil, "cut1_counted_views_ceb5eb68cd99cb07");
    if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_counted_views_ceb5eb68cd99cb07") {
        let binding = plan.source_bindings.iter().find(|binding| binding.source == counted_key).unwrap();
        let length = binding.metadata.byte_length.expect("counted SRV has a byte extent");
        assert!(!find_location_ssa_names(&asm, length).is_empty(), "counted SRV reads its logical extent");
        let raw_handles = asm.lines().filter(|line| {
            line.contains("@dx.op.annotateHandle") && line.contains("ResourceProperties { i32 11, i32 0 }")
        }).filter_map(|line| line.trim_start().split_once(" = ").map(|(handle, _)| handle));
        for handle in raw_handles {
            assert!(!asm.lines().any(|line| line.contains("@dx.op.getDimensions")
                && line.contains(&format!("%dx.types.Handle {handle},"))),
                "COUNTED_VIEWS must not query the raw window at {handle}");
        }
    }
}

const fn image_atomic_2d(op: u32, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // MIMG image_atomic_*, dmask=0x1, dim=1 (2D)
    [
        (0x3Cu32 << 26) | (op << 18) | (0x1 << 8) | (1 << 3),
        (((srsrc as u32) >> 2) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

#[test]
fn cut1_signed_image_atomics_extract_i32_and_annotate_sint() {
    let table_layout = [RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let uav_used = [UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: 0,
    }];

    // Case A & B: standalone `image_atomic_smin` (0x14) and `image_atomic_smax` (0x16)
    // must extract as `PcComponentType::I32`, annotate DXIL `SINT` (`0x104` = 260),
    // and validate cleanly with `dxv`.
    for (label, op) in [("smin", 0x14u32), ("smax", 0x16u32)] {
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.push(v_mov_b32_zero(4));
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &uav_used, 16, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0)
            .unwrap_or_else(|e| panic!("extract image_atomic_{label}: {e:?}"));
        let tex = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.shape == PcResourceShape::Texture2D)
            .expect("Texture2D binding");
        assert_eq!(tex.spec.comp_type, PcComponentType::I32, "image_atomic_{label} must extract I32");
        assert_eq!(tex.spec.access, PcResourceAccess::ReadWrite);

        let plan = translate_pc(&dxbc)
            .unwrap_or_else(|e| panic!("translate image_atomic_{label}: {e:?}"));
        verify_pc_dxil_bindings(&plan.dxil)
            .unwrap_or_else(|e| panic!("audit image_atomic_{label}: {e}"));
        dxv_validate(&plan.dxil, &format!("cut1_signed_image_atomic_{label}"));
        if let Some(asm) = dxc_disassemble(&plan.dxil, &format!("cut1_signed_image_atomic_{label}")) {
            assert!(
                asm.contains("@dx.op.atomicBinOp.i32"),
                "expected atomicBinOp.i32 for {label}:
{asm}"
            );
            assert!(
                asm.contains("%dx.types.ResourceProperties { i32 4098, i32 260 }"),
                "expected SINT (0x104 = 260) ResourceProperties for {label}:
{asm}"
            );
            assert!(
                !asm.contains("%dx.types.ResourceProperties { i32 4098, i32 261 }"),
                "must NOT annotate UINT (0x105 = 261) for signed {label}:
{asm}"
            );
        }
    }

    // Case C: `image_atomic_smin` + sign-agnostic `image_atomic_add` + `image_load`
    // + `image_store` on the SAME RWTexture2D must propagate `I32`/`SINT` (`0x104` / `0x404`)
    // across all uses without component conflicts.
    {
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.extend_from_slice(&image_load_2d_r(4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(v_add_nc_u32_inline(4, 4, 129)); // v4 = v4 + 1
        code.extend_from_slice(&image_atomic_2d(0x14, 4, 0, 8)); // image_atomic_smin
        code.extend_from_slice(&image_atomic_2d(0x11, 4, 0, 8)); // image_atomic_add (sign-agnostic)
        code.push(v_mov_b32_zero(5));
        code.push(v_mov_b32_zero(6));
        code.push(v_mov_b32_zero(7));
        code.extend_from_slice(&image_store_2d_rgba(4, 0, 8));
        code.push(0xBF8C_3F70u32); // vmcnt(0)
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &uav_used, 16, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0).expect("extract mixed signed RWTexture2D");
        let tex = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.shape == PcResourceShape::Texture2D)
            .expect("Texture2D binding");
        assert_eq!(tex.spec.comp_type, PcComponentType::I32);
        assert_eq!(tex.spec.access, PcResourceAccess::ReadWrite);

        let plan = translate_pc(&dxbc).expect("translate mixed signed RWTexture2D");
        verify_pc_dxil_bindings(&plan.dxil).expect("audit mixed signed RWTexture2D");
        dxv_validate(&plan.dxil, "cut1_signed_image_mixed_load_store_atomic");
        if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_signed_image_mixed_load_store_atomic") {
            assert!(
                asm.contains("%dx.types.ResourceProperties { i32 4098, i32 260 }"),
                "expected SINT atomic ResourceProperties (0x104 = 260):
{asm}"
            );
            assert!(
                asm.contains("%dx.types.ResourceProperties { i32 4098, i32 1028 }"),
                "expected SINT load/store ResourceProperties (0x404 = 1028):
{asm}"
            );
            assert!(asm.contains("@dx.op.textureLoad.i32"), "expected textureLoad.i32");
            assert!(asm.contains("@dx.op.textureStore.i32"), "expected textureStore.i32");
            assert!(asm.contains("@dx.op.atomicBinOp.i32"), "expected atomicBinOp.i32");
        }
    }

    // Case D: conflicting `image_atomic_smin` + `image_atomic_umin` on the same
    // RWTexture2D must fail closed during layout extraction.
    {
        let mut code = vec![s_mov_b32(1, 128)];
        code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
        code.push(0xBF8C_C07Fu32); // lgkmcnt(0)
        code.push(v_mov_b32_zero(0));
        code.push(v_mov_b32_zero(1));
        code.push(v_mov_b32_zero(4));
        code.extend_from_slice(&image_atomic_2d(0x14, 4, 0, 8)); // image_atomic_smin (I32)
        code.extend_from_slice(&image_atomic_2d(0x15, 4, 0, 8)); // image_atomic_umin (U32)
        code.push(0xBF81_0000u32); // s_endpgm

        let dxbc = build_synthetic_cs_dxbc(&code, &table_layout, &uav_used, 16, [8, 8, 1]);
        let err = extract_pc_program(&dxbc, 0)
            .expect_err("mixed smin + umin on one image must fail closed");
        assert!(
            format!("{err:?}").contains("incompatible component types"),
            "unexpected error for mixed smin+umin: {err:?}"
        );
    }
}

const IMAGE_ATOMIC_ADD: u32 = 0x11;
const IMAGE_ATOMIC_SMIN: u32 = 0x14;
const IMAGE_ATOMIC_SMAX: u32 = 0x16;
const IMAGE_ATOMIC_UMIN: u32 = 0x15;
const LGKMCNT_0: u32 = 0xBF8C_C07F;
const VMCNT_0: u32 = 0xBF8C_3F70;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_load_dwordx8_reg(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x03 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (soffset as u32) << 25,
    ]
}

fn joined_image_layout() -> [RootParam; 2] {
    [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
    ]
}

fn joined_image_used() -> [UsedResource; 2] {
    [
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 0, slot: 0 },
    ]
}

fn atomic_coords_and_data(code: &mut Vec<u32>) {
    code.push(v_mov_b32_zero(0));
    code.push(v_mov_b32_zero(1));
    code.push(v_mov_b32_zero(4));
}

fn select_joined_atomics(join_ops: &[u32], entry1_ops: &[u32]) -> Vec<u32> {
    let mut code = vec![s_mov_b32(1, 128)];
    code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
    code.extend_from_slice(&s_load_dwordx8_off(16, 0, 32));
    code.push(LGKMCNT_0);
    atomic_coords_and_data(&mut code);
    for &op in entry1_ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 16));
    }
    code.push(s_cmp_eq_u32(2, 128));
    for k in 0..8u8 {
        code.push(s_cselect_b32(24 + k, 8 + k, 16 + k));
    }
    for &op in join_ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 24));
    }
    code.push(VMCNT_0);
    code.push(S_ENDPGM);
    code
}

fn phi_joined_atomics(join_ops: &[u32], entry0_ops: &[u32]) -> Vec<u32> {
    let mut code = vec![s_mov_b32(1, 128)];
    code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
    code.push(LGKMCNT_0);
    atomic_coords_and_data(&mut code);
    for &op in entry0_ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 8));
    }
    code.push(s_cmp_eq_u32(2, 128));
    code.push(s_cbranch_scc0(3));
    code.extend_from_slice(&s_load_dwordx8_off(8, 0, 32));
    code.push(LGKMCNT_0);
    for &op in join_ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 8));
    }
    code.push(VMCNT_0);
    code.push(S_ENDPGM);
    code
}

fn dynamic_array_atomics(ops: &[u32]) -> Vec<u8> {
    let mut code = vec![s_mov_b32(1, 128), s_lshl_b32(3, 2, 128 + 5)];
    code.extend_from_slice(&s_load_dwordx8_reg(8, 0, 3));
    code.push(LGKMCNT_0);
    atomic_coords_and_data(&mut code);
    for &op in ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 8));
    }
    code.push(VMCNT_0);
    code.push(S_ENDPGM);
    let used = [UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: 0,
    }];
    build_synthetic_cs_dxbc_with_psv0(&code, &joined_image_layout(), &used, 6, [8, 8, 1], &[(7, 0, 0, 2)])
}

fn assert_signed_r32_image_translation(dxbc: &[u8], tag: &str) {
    let plan = translate_pc(dxbc).unwrap_or_else(|e| panic!("translate {tag}: {e:?}"));
    verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|e| panic!("audit {tag}: {e}"));
    dxv_validate(&plan.dxil, tag);
    if let Some(asm) = dxc_disassemble(&plan.dxil, tag) {
        assert!(asm.contains("@dx.op.atomicBinOp.i32"), "{tag}: expected atomicBinOp.i32:\n{asm}");
        assert!(
            asm.contains("%dx.types.ResourceProperties { i32 4098, i32 260 }"),
            "{tag}: expected SINT (0x104 = 260) ResourceProperties:\n{asm}"
        );
        assert!(
            !asm.contains("%dx.types.ResourceProperties { i32 4098, i32 261 }"),
            "{tag}: must not annotate UINT (0x105 = 261):\n{asm}"
        );
    }
}

fn assert_incompatible_component_types(dxbc: &[u8], tag: &str) {
    let err = extract_pc_program(dxbc, 0).expect_err(tag);
    assert!(
        format!("{err:?}").contains("incompatible component types"),
        "{tag}: unexpected error {err:?}"
    );
}

#[test]
fn cut1_joined_signed_image_atomics_share_i32_across_leaves() {
    let cases = [
        ("select_join", select_joined_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_ADD], &[IMAGE_ATOMIC_ADD])),
        ("select_join_signed_leaf_via_add", select_joined_atomics(&[IMAGE_ATOMIC_ADD], &[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_ADD])),
        ("phi_join", phi_joined_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_ADD], &[IMAGE_ATOMIC_ADD])),
        ("phi_join_signed_leaf_via_add", phi_joined_atomics(&[IMAGE_ATOMIC_ADD], &[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_ADD])),
    ];
    for (label, code) in cases {
        let dxbc = build_synthetic_cs_dxbc(&code, &joined_image_layout(), &joined_image_used(), 6, [8, 8, 1]);
        let ext = extract_pc_program(&dxbc, 0).unwrap_or_else(|e| panic!("extract {label}: {e:?}"));
        for entry_idx in [0u16, 1] {
            let sem = PcSourceKey::TableEntry { table_slot: 0, entry_idx, is_sampler: false }.semantic_id();
            let b = ext
                .layout
                .bindings
                .iter()
                .find(|b| b.spec.semantic_id == sem)
                .unwrap_or_else(|| panic!("{label}: entry {entry_idx} missing"));
            assert_eq!(b.spec.shape, PcResourceShape::Texture2D, "{label}: entry {entry_idx}");
            assert_eq!(b.spec.comp_type, PcComponentType::I32, "{label}: entry {entry_idx} must extract I32");
            assert_eq!(b.spec.access, PcResourceAccess::ReadWrite, "{label}: entry {entry_idx}");
        }
        assert_signed_r32_image_translation(&dxbc, &format!("cut1_joined_signed_image_{label}"));
    }
}

#[test]
fn cut1_dynamic_array_signed_image_atomics_extract_i32() {
    let dxbc = dynamic_array_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_ADD]);
    let ext = extract_pc_program(&dxbc, 0).expect("extract dynamic signed image array");
    let array = ext
        .sources
        .get(&PcSourceKey::TableDynamicArray { table_slot: 0, base_entry: 0, is_sampler: false })
        .expect("dynamic image array present");
    assert_eq!(array.element_count, 3);
    let elements: Vec<_> = ext
        .layout
        .bindings
        .iter()
        .filter(|b| b.spec.shape == PcResourceShape::Texture2D)
        .collect();
    assert!(!elements.is_empty(), "dynamic image array bindings present");
    for b in elements {
        assert_eq!(b.spec.comp_type, PcComponentType::I32, "dynamic array element {} must extract I32", b.spec.array_element);
        assert_eq!(b.spec.access, PcResourceAccess::ReadWrite);
    }
    assert_signed_r32_image_translation(&dxbc, "cut1_dynamic_array_signed_image");
}

#[test]
fn cut1_joined_and_dynamic_signed_unsigned_image_atomics_fail_closed() {
    let joined = [
        ("select_join_smin_umin", select_joined_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_UMIN], &[])),
        ("select_join_smin_leaf_umin", select_joined_atomics(&[IMAGE_ATOMIC_SMIN], &[IMAGE_ATOMIC_UMIN])),
        ("phi_join_smin_umin", phi_joined_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_UMIN], &[])),
        ("phi_join_smin_leaf_umin", phi_joined_atomics(&[IMAGE_ATOMIC_SMIN], &[IMAGE_ATOMIC_UMIN])),
    ];
    for (label, code) in joined {
        let dxbc = build_synthetic_cs_dxbc(&code, &joined_image_layout(), &joined_image_used(), 6, [8, 8, 1]);
        assert_incompatible_component_types(&dxbc, label);
    }
    assert_incompatible_component_types(
        &dynamic_array_atomics(&[IMAGE_ATOMIC_SMIN, IMAGE_ATOMIC_UMIN]),
        "dynamic_array_smin_umin",
    );
}

#[test]
fn cut1_dynamic_heap_int_load_never_retypes_other_heap_views() {
    let layout = [
        RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 2 },
    ];
    let used = [UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 4,
        slot: 2,
    }];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128), s_lshl_b32(3, 2, 128 + 5), s_lshl_b32(6, 2, 128 + 6)];
    code.extend_from_slice(&s_load_dwordx8_reg(8, 0, 3));
    code.extend_from_slice(&s_load_dwordx8_reg(16, 0, 6));
    code.extend_from_slice(&s_load_dwordx4_reg(32, 4, 125));
    code.push(LGKMCNT_0);
    code.push(v_mov_b32_zero(0));
    code.push(v_mov_b32_zero(1));
    code.extend_from_slice(&image_load_2d_r(2, 0, 8));
    code.push(VMCNT_0);
    code.push(v_add_nc_u32_inline(2, 2, 129));
    code.extend_from_slice(&buffer_store_dword(2, 32));
    code.extend_from_slice(&image_load_2d_r(3, 0, 16));
    code.push(VMCNT_0);
    code.push(v_add_f32_inline(3, 3, 0xF2));
    code.extend_from_slice(&buffer_store_dword(3, 32));
    code.push(S_ENDPGM);

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 6, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("translate dynamic heap int + float image loads");
    verify_pc_dxil_bindings(&plan.dxil).expect("audit dynamic heap int + float image loads");
    dxv_validate(&plan.dxil, "cut1_dynamic_heap_int_and_float_loads");
    if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_dynamic_heap_int_and_float_loads") {
        assert!(asm.contains("@dx.op.textureLoad.i32"), "int-consumed heap load must stay integer:\n{asm}");
        assert!(asm.contains("@dx.op.textureLoad.f32"), "float-consumed heap load must stay F32:\n{asm}");
    }
}

const fn s_and_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x0eu32 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_xor_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x12u32 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_and_saveexec_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | ((sdst as u32) << 16) | (0x3cu32 << 8) | (src0 as u32)
}

const fn s_cbranch_execnz(rel: i16) -> u32 {
    0xBF80_0000 | (0x09u32 << 16) | (rel as u16 as u32)
}

const fn v_cmp_eq_u32_e64(sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    [
        0xD400_0000 | (0x0c2u32 << 16) | (sdst as u32),
        (((src1 as u32) & 0x1FF) << 9) | ((src0 as u32) & 0x1FF),
    ]
}

fn mixed_heap_table_join(join_op: u32, table_ops: &[u32]) -> Vec<u8> {
    let layout = [
        RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 2 },
    ];
    let used = [UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 4,
        slot: 2,
    }];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128), s_lshl_b32(3, 2, 128 + 5)];
    code.extend_from_slice(&s_load_dwordx8_off(8, 4, 0));
    code.extend_from_slice(&s_load_dwordx8_reg(16, 0, 3));
    code.push(LGKMCNT_0);
    atomic_coords_and_data(&mut code);
    for &op in table_ops {
        code.extend_from_slice(&image_atomic_2d(op, 4, 0, 8));
    }
    code.push(s_cmp_eq_u32(2, 128));
    for k in 0..8u8 {
        code.push(s_cselect_b32(24 + k, 8 + k, 16 + k));
    }
    code.extend_from_slice(&image_atomic_2d(join_op, 4, 0, 24));
    code.push(VMCNT_0);
    code.push(S_ENDPGM);
    build_synthetic_cs_dxbc(&code, &layout, &used, 6, [8, 8, 1])
}

#[test]
fn cut1_mixed_table_heap_join_never_leaks_sint_onto_heap_arm() {
    let add_after_smin = mixed_heap_table_join(IMAGE_ATOMIC_ADD, &[IMAGE_ATOMIC_SMIN]);
    assert_incompatible_component_types(&add_after_smin, "mixed_join_add_after_table_smin");
    assert!(
        translate_pc(&add_after_smin).is_err(),
        "a signed table arm must not lend SINT to a joined heap arm"
    );

    let smin_on_join = mixed_heap_table_join(IMAGE_ATOMIC_SMIN, &[]);
    let err = extract_pc_program(&smin_on_join, 0).expect_err("smin on a mixed table/heap join");
    assert!(
        format!("{err:?}").contains("a signed image atomic on a join of tracked and untracked views"),
        "unexpected error {err:?}"
    );
    let err = translate_pc(&smin_on_join).expect_err("lower smin on a mixed table/heap join");
    assert!(
        format!("{err:?}").contains("a signed image atomic on a join of tracked and untracked views"),
        "unexpected lowering error {err:?}"
    );

    let unsigned = mixed_heap_table_join(IMAGE_ATOMIC_ADD, &[IMAGE_ATOMIC_ADD]);
    let ext = extract_pc_program(&unsigned, 0).expect("extract unsigned mixed join");
    let sem = PcSourceKey::TableEntry { table_slot: 2, entry_idx: 0, is_sampler: false }.semantic_id();
    let b = ext.layout.bindings.iter().find(|b| b.spec.semantic_id == sem).expect("table entry bound");
    assert_eq!(b.spec.comp_type, PcComponentType::U32);
    let plan = translate_pc(&unsigned).expect("translate unsigned mixed join");
    verify_pc_dxil_bindings(&plan.dxil).expect("audit unsigned mixed join");
    dxv_validate(&plan.dxil, "cut1_mixed_table_heap_join_unsigned");
    if let Some(asm) = dxc_disassemble(&plan.dxil, "cut1_mixed_table_heap_join_unsigned") {
        assert!(!asm.contains("i32 4098, i32 260 }"), "no SINT annotation on the mixed join:\n{asm}");
        assert!(asm.contains("i32 4098, i32 261 }"), "UINT annotation on the mixed join:\n{asm}");
    }
}

fn waterfall_scalar_join_raw_load(lanes_when_set: bool) -> Vec<u8> {
    let layout = [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 2 },
    ];
    let used = [
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 1, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 2 },
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 0));
    code.extend_from_slice(&s_load_dwordx4_off(12, 0, 32));
    code.extend_from_slice(&s_load_dwordx4_off(20, 4, 0));
    code.push(LGKMCNT_0);
    code.push(v_cmp_eq_u32_vcc_zero(0));
    for k in 0..4u8 {
        code.extend_from_slice(&v_cndmask_b32_e64_vcc(4 + k, u16::from(12 + k), u16::from(8 + k)));
    }
    code.push(s_mov_b32(24, 126));
    let loop_start = code.len();
    for k in 0..4u8 {
        code.push(v_readfirstlane_b32(16 + k, 4 + k));
    }
    code.extend_from_slice(&v_cmp_eq_u32_e64(25, 16, 256 + 4));
    for k in 1..4u8 {
        code.extend_from_slice(&v_cmp_eq_u32_e64(26, u16::from(16 + k), 256 + u16::from(4 + k)));
        code.push(s_and_b32(25, 25, 26));
    }
    code.push(s_and_saveexec_b32(26, 25));
    code.extend_from_slice(&buffer_load_dword_offen(2, 0, 16));
    code.push(s_cmp_eq_u32(2, 128));
    for k in 0..4u8 {
        let (set, clear) = if lanes_when_set { (16 + k, 8 + k) } else { (8 + k, 16 + k) };
        code.push(s_cselect_b32(28 + k, set, clear));
    }
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 28));
    code.push(VMCNT_0);
    code.push(s_xor_b32(126, 126, 26));
    let rel = -((code.len() - loop_start + 1) as i16);
    code.push(s_cbranch_execnz(rel));
    code.push(s_mov_b32(126, 24));
    code.push(v_add_f32_inline(2, 2, 256 + 3));
    code.extend_from_slice(&buffer_store_dword(2, 20));
    code.push(S_ENDPGM);
    build_synthetic_cs_dxbc(&code, &layout, &used, 10, [32, 1, 1])
}

#[test]
fn pc_lane_phi_uses_exact_extent_for_its_heap_arm() {
    let layout = [
        root_param(RootType::Table, 0, 0),
        root_param(RootType::Constants, 2, 1),
        root_param(RootType::Table, 4, 2),
        root_param(RootType::ResourceHeap, 6, 3),
    ];
    let used = [
        table_view(ResourceType::Srv, 0, 0, 0, 8),
        table_view(ResourceType::Uav, 4, 2, 0, 8),
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128), s_mov_b32(7, 128)];
    code.push(s_lshl_b32(3, 2, 128 + 5));
    code.extend(s_load_dwordx4_off(8, 0, 0));
    code.extend(s_load_dwordx4_reg(12, 6, 3));
    code.extend(s_load_dwordx4_off(20, 4, 0));
    code.push(LGKMCNT_0);
    code.push(s_cmp_eq_u32(2, 128));
    code.push(s_cbranch_scc0(5));
    for k in 0..4u8 {
        code.push(v_mov_b32_from_s(4 + k, 8 + k));
    }
    code.push(s_branch(4));
    for k in 0..4u8 {
        code.push(v_mov_b32_from_s(4 + k, 12 + k));
    }
    code.push(s_mov_b32(24, 126));
    let loop_start = code.len();
    for k in 0..4u8 {
        code.push(v_readfirstlane_b32(16 + k, 4 + k));
    }
    code.extend(v_cmp_eq_u32_e64(25, 16, 256 + 4));
    for k in 1..4u8 {
        code.extend(v_cmp_eq_u32_e64(26, u16::from(16 + k), 256 + u16::from(4 + k)));
        code.push(s_and_b32(25, 25, 26));
    }
    code.push(s_and_saveexec_b32(26, 25));
    code.extend(buffer_load_dword_offen(3, 0, 16));
    code.push(VMCNT_0);
    code.push(s_xor_b32(126, 126, 26));
    let rel = -((code.len() - loop_start + 1) as i16);
    code.push(s_cbranch_execnz(rel));
    code.push(s_mov_b32(126, 24));
    code.extend(buffer_store_dword(3, 20));
    code.push(S_ENDPGM);

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 10, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("mixed table and exact heap lane phi");
    dxv_validate(&plan.dxil, "pc_mixed_lane_phi_length");
    let raw = plan.source_bindings.iter().find(|b| b.source == PcSourceKey::TableEntry {
        table_slot: 0, entry_idx: 0, is_sampler: false,
    }).unwrap();
    let extent = raw.metadata.byte_length.unwrap();
    if let Some(asm) = dxc_disassemble(&plan.dxil, "pc_mixed_lane_phi_length") {
        let lengths = find_location_ssa_names(&asm, extent);
        // The bounds predicate must depend on the window extent on one edge
        // and an unsigned all-ones extent on the independently bounded heap edge.
        assert!(asm.lines().any(|line| {
            (line.contains("phi i32") && line.contains("[ -1,")
                || line.contains("select i1") && line.contains("i32 -1"))
                && lengths.iter().any(|length| line.contains(length))
        }), "{asm}");
    }
}

#[test]
fn cut1_scalar_join_over_per_lane_descriptor_lowers_non_uniform() {
    for (label, lanes_when_set) in [("lanes_when_set", true), ("lanes_when_clear", false)] {
        let dxbc = waterfall_scalar_join_raw_load(lanes_when_set);
        let ext = extract_pc_program(&dxbc, 0).unwrap_or_else(|e| panic!("extract {label}: {e:?}"));
        for entry_idx in [0u16, 1] {
            let sem = PcSourceKey::TableEntry { table_slot: 0, entry_idx, is_sampler: false }.semantic_id();
            let b = ext
                .layout
                .bindings
                .iter()
                .find(|b| b.spec.semantic_id == sem)
                .unwrap_or_else(|| panic!("{label}: entry {entry_idx} missing"));
            assert_eq!(b.spec.shape, PcResourceShape::BufferRaw, "{label}: entry {entry_idx}");
        }
        let plan = translate_pc(&dxbc).unwrap_or_else(|e| panic!("translate {label}: {e:?}"));
        verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|e| panic!("audit {label}: {e}"));
        let tag = format!("cut1_scalar_join_per_lane_{label}");
        dxv_validate(&plan.dxil, &tag);
        if let Some(asm) = dxc_disassemble(&plan.dxil, &tag) {
            assert!(asm.contains("@dx.op.rawBufferLoad"), "{label}: expected rawBufferLoad:\n{asm}");
            let raw = heap_indices_for_annotate_props0(&asm, 11);
            assert!(raw.len() >= 2, "{label}: expected the direct and joined raw handles:\n{asm}");
            let non_uniform: Vec<&str> = asm
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .collect();
            assert!(
                raw.iter().all(|idx| non_uniform.iter().any(|l| l.contains(&format!("i32 {idx}, i1 false, i1 true)")))),
                "{label}: every per-lane raw handle must be non-uniform:\n{asm}"
            );
        }
    }
}

fn aliased_root_tables_smin_then_add() -> Vec<u8> {
    let layout = [
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 2, slot: 1 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
    ];
    let used = [
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 0 },
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    code.extend_from_slice(&s_load_dwordx8_off(8, 0, 0));
    code.extend_from_slice(&s_load_dwordx8_off(16, 4, 0));
    code.push(LGKMCNT_0);
    atomic_coords_and_data(&mut code);
    code.extend_from_slice(&image_atomic_2d(IMAGE_ATOMIC_SMIN, 4, 0, 8));
    code.extend_from_slice(&image_atomic_2d(IMAGE_ATOMIC_ADD, 4, 0, 16));
    code.push(VMCNT_0);
    code.push(S_ENDPGM);
    build_synthetic_cs_dxbc(&code, &layout, &used, 6, [8, 8, 1])
}

#[test]
fn cut1_aliased_root_tables_share_one_signed_producer() {
    let dxbc = aliased_root_tables_smin_then_add();
    let ext = extract_pc_program(&dxbc, 0).expect("extract aliased root tables");
    let sem = PcSourceKey::TableEntry { table_slot: 0, entry_idx: 0, is_sampler: false }.semantic_id();
    let bound: Vec<_> = ext.layout.bindings.iter().filter(|b| b.spec.semantic_id == sem).collect();
    assert_eq!(bound.len(), 1, "both aliases must bind one producer");
    assert_eq!(bound[0].spec.comp_type, PcComponentType::I32, "aliased producer must extract I32");
    assert_eq!(bound[0].spec.access, PcResourceAccess::ReadWrite);
    assert_signed_r32_image_translation(&dxbc, "cut1_aliased_root_tables_signed");
}

fn legacy_atomic_annotations(dxbc: &[u8], tag: &str) -> Option<Vec<(&'static str, &'static str)>> {
    let plan = translate(dxbc).unwrap_or_else(|e| panic!("legacy translate {tag}: {e:?}"));
    dxv_validate(&plan.dxil, tag);
    let asm = dxc_disassemble(&plan.dxil, tag)?;
    let annotated = |handle: &str| {
        let def = asm
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("{handle} = ")))
            .unwrap_or_else(|| panic!("{tag}: no definition of {handle}:\n{asm}"));
        if def.contains("%dx.types.ResourceProperties { i32 4098, i32 260 }") {
            "SINT"
        } else if def.contains("%dx.types.ResourceProperties { i32 4098, i32 261 }") {
            "UINT"
        } else {
            panic!("{tag}: unexpected view annotation {def}")
        }
    };
    let atomics = asm
        .lines()
        .filter_map(|l| l.split_once("@dx.op.atomicBinOp.i32(i32 78, %dx.types.Handle "))
        .map(|(_, args)| {
            let mut args = args.split(", ");
            let handle = args.next().expect("atomic handle");
            let op = match args.next().expect("atomic op") {
                "i32 0" => "add",
                "i32 4" => "smin",
                "i32 5" => "smax",
                other => panic!("{tag}: unexpected atomic op {other}"),
            };
            (op, annotated(handle))
        })
        .collect();
    Some(atomics)
}

#[test]
fn legacy_mixed_table_heap_join_atomics_stay_unsigned() {
    let cases: [(&str, Vec<u8>, &[(&str, &str)]); 5] = [
        (
            "legacy_smin_on_join",
            mixed_heap_table_join(IMAGE_ATOMIC_SMIN, &[]),
            &[("smin", "UINT")],
        ),
        (
            "legacy_smax_on_join",
            mixed_heap_table_join(IMAGE_ATOMIC_SMAX, &[]),
            &[("smax", "UINT")],
        ),
        (
            "legacy_add_on_join_after_table_smin",
            mixed_heap_table_join(IMAGE_ATOMIC_ADD, &[IMAGE_ATOMIC_SMIN]),
            &[("smin", "UINT"), ("add", "UINT")],
        ),
        (
            "legacy_smin_on_join_after_table_add",
            mixed_heap_table_join(IMAGE_ATOMIC_SMIN, &[IMAGE_ATOMIC_ADD]),
            &[("add", "UINT"), ("smin", "UINT")],
        ),
        (
            "legacy_add_on_join_after_table_add",
            mixed_heap_table_join(IMAGE_ATOMIC_ADD, &[IMAGE_ATOMIC_ADD]),
            &[("add", "UINT"), ("add", "UINT")],
        ),
    ];
    for (tag, dxbc, expected) in cases {
        if let Some(atomics) = legacy_atomic_annotations(&dxbc, tag) {
            assert_eq!(atomics, expected, "{tag}");
        }
    }
}

#[test]
fn legacy_aliased_root_tables_keep_per_parameter_producers() {
    let tag = "legacy_aliased_root_tables";
    if let Some(atomics) = legacy_atomic_annotations(&aliased_root_tables_smin_then_add(), tag) {
        assert_eq!(atomics, [("smin", "UINT"), ("add", "UINT")], "{tag}");
    }
}

const fn root_param(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

const fn table_view(
    kind: ResourceType,
    user_data: u8,
    slot: u8,
    table_offset_dwords: u32,
    dwords: u8,
) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: table_offset_dwords / 8,
        stride: 0,
        dwords,
        user_data,
        slot,
    }
}

const fn s_buffer_load_dword_off(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [
        (0x3Du32 << 26) | (0x08 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (125u32 << 25) | byte_offset,
    ]
}

const fn buffer_store_format_xyzw_idxen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        (0x38u32 << 26) | (0x07 << 18) | (1 << 13),
        (0x80u32 << 24)
            | (((srsrc as u32 >> 2) & 0x1F) << 16)
            | ((vdata as u32) << 8)
            | (vaddr as u32),
    ]
}

const fn v_lshrrev_b32_inline(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (0x16u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0 as u32
}

const INLINE_ONE: u16 = 129;
const INLINE_ONE_F32: u16 = 0xF2;

fn buffer_annotations(asm: &str, op: &str) -> Vec<(u32, u32)> {
    let definition = |name: &str| {
        asm.lines()
            .find(|l| l.trim_start().starts_with(&format!("{name} = ")))
            .unwrap_or_else(|| panic!("no definition of {name}:\n{asm}"))
    };
    asm.lines()
        .filter(|l| !l.trim_start().starts_with("declare"))
        .filter_map(|l| l.split_once(&format!("@dx.op.{op}(")))
        .map(|(_, args)| {
            let handle = args
                .split_once("%dx.types.Handle ")
                .and_then(|(_, rest)| rest.split(',').next())
                .expect("a handle operand");
            let line = definition(handle);
            let props = line
                .split_once("%dx.types.ResourceProperties { i32 ")
                .unwrap_or_else(|| panic!("{handle} is not annotated: {line}"))
                .1;
            let (kind, rest) = props.split_once(", i32 ").expect("two property words");
            let component = rest.split(' ').next().expect("a component word");
            (kind.parse().expect("kind"), component.parse().expect("component"))
        })
        .collect()
}

const TYPED_SRV: u32 = 10;
const TYPED_UAV: u32 = 0x1000 | 10;
const RAW_SRV: u32 = 11;
const UINT_SCALAR: u32 = 0x105;
const SINT_SCALAR: u32 = 0x104;
const UINT_VECTOR: u32 = 0x405;
const FLOAT_VECTOR: u32 = 0x409;

#[test]
fn r32_uint_table_buffers_are_typed_uint_while_float_and_raw_neighbours_keep_their_types() {
    let layout = [
        root_param(RootType::Table, 0, 0),
        root_param(RootType::Table, 6, 2),
    ];
    let used = [
        table_view(ResourceType::Srv, 0, 0, 0, 8),
        table_view(ResourceType::Srv, 0, 0, 8, 8),
        table_view(ResourceType::Srv, 0, 0, 16, 8),
        table_view(ResourceType::Uav, 6, 2, 0, 8),
        table_view(ResourceType::Uav, 6, 2, 8, 8),
        table_view(ResourceType::Uav, 6, 2, 16, 8),
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(7, 128)];
    for (dst, base, offset) in [(8, 0, 0), (12, 0, 32), (16, 0, 64), (20, 6, 0), (24, 6, 32), (28, 6, 64)] {
        code.extend_from_slice(&s_load_dwordx4_off(dst, base, offset));
    }
    code.push(LGKMCNT_0);
    code.extend_from_slice(&buffer_load_format_x_idxen(1, 0, 8));
    code.extend_from_slice(&buffer_load_format_x_idxen(2, 0, 12));
    code.extend_from_slice(&buffer_load_dword_offen(3, 0, 16));
    code.push(VMCNT_0);
    code.push(v_add_nc_u32_inline(4, 1, INLINE_ONE));
    code.push(v_lshrrev_b32_inline(5, 1, INLINE_ONE));
    code.push(v_mov_b32_zero(6));
    code.push(v_mov_b32_zero(7));
    code.extend_from_slice(&buffer_store_format_xyzw_idxen(4, 0, 20));
    code.push(v_add_f32_inline(8, 2, INLINE_ONE_F32));
    for zero in 9..12 {
        code.push(v_mov_b32_zero(zero));
    }
    code.extend_from_slice(&buffer_store_format_xyzw_idxen(8, 0, 24));
    code.extend_from_slice(&buffer_store_dword(3, 28));
    code.push(S_ENDPGM);

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 12, [32, 1, 1]);
    let ext = extract_pc_program(&dxbc, 0).expect("extract typed and raw buffers");
    let bound = |table_slot: u8, entry_idx: u16| {
        let sem = PcSourceKey::TableEntry { table_slot, entry_idx, is_sampler: false }.semantic_id();
        let spec = ext
            .layout
            .bindings
            .iter()
            .find(|b| b.spec.semantic_id == sem)
            .unwrap_or_else(|| panic!("table {table_slot} entry {entry_idx} is not bound"))
            .spec;
        (spec.shape, spec.comp_type, spec.comp_count)
    };
    assert_eq!(bound(0, 0), (PcResourceShape::BufferTyped, PcComponentType::U32, 1));
    assert_eq!(bound(0, 1), (PcResourceShape::BufferTyped, PcComponentType::F32, 4));
    assert_eq!(bound(0, 2), (PcResourceShape::BufferRaw, PcComponentType::None, 0));
    assert_eq!(bound(2, 0), (PcResourceShape::BufferTyped, PcComponentType::U32, 4));
    assert_eq!(bound(2, 1), (PcResourceShape::BufferTyped, PcComponentType::F32, 4));
    assert_eq!(bound(2, 2), (PcResourceShape::BufferRaw, PcComponentType::None, 0));

    let plan = translate_pc(&dxbc).expect("translate typed and raw buffers");
    verify_pc_dxil_bindings(&plan.dxil).expect("typed and raw buffer audit");
    dxv_validate(&plan.dxil, "r32_uint_table_buffers");
    let Some(asm) = dxc_disassemble(&plan.dxil, "r32_uint_table_buffers") else {
        return;
    };
    assert_eq!(buffer_annotations(&asm, "bufferLoad.i32"), [(TYPED_SRV, UINT_SCALAR)]);
    assert_eq!(buffer_annotations(&asm, "bufferLoad.f32"), [(TYPED_SRV, FLOAT_VECTOR)]);
    assert_eq!(buffer_annotations(&asm, "bufferStore.i32"), [(TYPED_UAV, UINT_VECTOR)]);
    assert_eq!(buffer_annotations(&asm, "bufferStore.f32"), [(TYPED_UAV, FLOAT_VECTOR)]);
    assert_eq!(buffer_annotations(&asm, "rawBufferLoad.f32"), [(RAW_SRV, 0)]);
}

fn heap_picked_typed_load(consumer: &[u32]) -> Vec<u8> {
    let layout = [
        root_param(RootType::ResourceHeap, 0, 0),
        root_param(RootType::Constants, 2, 1),
        root_param(RootType::Table, 4, 2),
    ];
    let used = [table_view(ResourceType::Uav, 4, 2, 0, 8)];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128), s_lshl_b32(3, 2, 128 + 5)];
    code.extend_from_slice(&s_load_dwordx4_reg(8, 0, 3));
    code.extend_from_slice(&s_load_dwordx4_off(12, 4, 0));
    code.push(LGKMCNT_0);
    code.extend_from_slice(&buffer_load_format_x_idxen(1, 0, 8));
    code.push(VMCNT_0);
    code.extend_from_slice(consumer);
    code.extend_from_slice(&buffer_store_dword(1, 12));
    code.push(S_ENDPGM);
    build_synthetic_cs_dxbc(&code, &layout, &used, 4, [32, 1, 1])
}

#[test]
fn heap_picked_typed_loads_follow_the_view_format_when_the_shader_only_copies_bits() {
    let cases: [(&str, &[u32], &[(u32, u32)], &[(u32, u32)]); 3] = [
        (
            "heap_typed_copied",
            &[],
            &[(TYPED_SRV, UINT_SCALAR), (TYPED_SRV, SINT_SCALAR)],
            &[(TYPED_SRV, FLOAT_VECTOR)],
        ),
        (
            "heap_typed_integer",
            &[v_add_nc_u32_inline(1, 1, INLINE_ONE)],
            &[(TYPED_SRV, UINT_SCALAR)],
            &[],
        ),
        (
            "heap_typed_float",
            &[v_add_f32_inline(1, 1, INLINE_ONE_F32)],
            &[],
            &[(TYPED_SRV, FLOAT_VECTOR)],
        ),
    ];
    for (tag, consumer, integer, float) in cases {
        let plan = translate_pc(&heap_picked_typed_load(consumer))
            .unwrap_or_else(|e| panic!("translate {tag}: {e:?}"));
        verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|e| panic!("audit {tag}: {e:?}"));
        dxv_validate(&plan.dxil, tag);
        assert!(plan.access_flags.contains(PcAccessFlags::USES_SIDE_STRIDE), "{tag}");
        if let Some(asm) = dxc_disassemble(&plan.dxil, tag) {
            assert_eq!(buffer_annotations(&asm, "bufferLoad.i32"), integer, "{tag}");
            assert_eq!(buffer_annotations(&asm, "bufferLoad.f32"), float, "{tag}");
        }
    }
}

struct CbvUse {
    table_slot: u8,
    entry_idx: u16,
    loads: u32,
    lane_read: bool,
}

const fn cbv_use(table_slot: u8, entry_idx: u16, loads: u32) -> CbvUse {
    CbvUse { table_slot, entry_idx, loads, lane_read: false }
}

fn cbv_reading_stage(stage: PcStage, uses: &[CbvUse]) -> larp_shader::emit::PcExtractedProgram {
    let layout = [
        root_param(RootType::Table, 0, 0),
        root_param(RootType::Table, 2, 1),
        root_param(RootType::Table, 4, 2),
        root_param(RootType::Table, 6, 3),
    ];
    let mut used = Vec::new();
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128), s_mov_b32(5, 128), s_mov_b32(7, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(8, 6, 0));
    code.push(v_mov_b32_zero(2));
    for cbv in uses {
        let user_data = 2 * cbv.table_slot;
        used.push(table_view(
            ResourceType::Cbv,
            user_data,
            cbv.table_slot,
            u32::from(cbv.entry_idx) * 8,
            4,
        ));
        code.extend_from_slice(&s_load_dwordx4_off(12, user_data, u32::from(cbv.entry_idx) * 32));
        code.push(LGKMCNT_0);
        for k in 0..cbv.loads {
            code.extend_from_slice(&s_buffer_load_dword_off(16, 12, 4 * k));
            code.push(LGKMCNT_0);
            code.push(v_mov_b32_from_s(1, 16));
            code.extend_from_slice(&buffer_store_dword(1, 8));
        }
        if cbv.lane_read {
            code.extend_from_slice(&buffer_load_dword_offen(1, 0, 12));
            code.push(VMCNT_0);
            code.extend_from_slice(&buffer_store_dword(1, 8));
        }
    }
    code.push(S_ENDPGM);
    used.push(table_view(ResourceType::Uav, 6, 3, 0, 8));
    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 4, [32, 1, 1]);
    let mut ext = extract_pc_program(&dxbc, 0).expect("extract CBV reads");
    ext.stage = stage;
    ext.family = PcPipelineFamily::Graphics;
    ext.layout = PcProgramLayout::build_with_manifest(
        PcPipelineFamily::Graphics,
        stage,
        0,
        ext.layout.bindings.iter().map(|b| b.spec).collect(),
        ext.layout.cbv_banks,
        ext.layout.access_flags,
    )
    .expect("restage CBV reads");
    ext
}

fn direct_table_cbvs(
    plan: &larp_shader::emit::PcStageCbvPlan,
) -> std::collections::BTreeMap<(u8, u16), PcCbvBank> {
    plan.cbv_assignments
        .values()
        .filter_map(|a| match a.source {
            PcCbvSourceKey::TableCbv { table_slot, entry_idx } => {
                Some(((table_slot, entry_idx), a.bank))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn pc_promoted_cross_stage_table_read_shares_only_the_same_source_and_merges_reach() {
    let stage = |stage, loads| larp_shader::emit::with_promo_cbv_uldc(true, || {
        cbv_reading_stage(stage, &[cbv_use(0, 0, 9), cbv_use(0, 1, 8), cbv_use(0, 2, 7),
            cbv_use(1, 4, loads), cbv_use(2, 4, 1)])
    });
    let vs = stage(PcStage::Vs, 2);
    let ps = stage(PcStage::Ps, 5);
    let link = |stages| link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, stages).unwrap();
    let ordered = [&vs, &ps];
    let linked = link(&ordered);
    assert_eq!(linked, link(&[&ps, &vs]));
    let pixel = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);
    let geometry = direct_table_cbvs(&linked.stage_plans[&PcStage::Vs]);
    let bank = pixel[&(1, 4)];
    assert_eq!(geometry[&(1, 4)], bank);
    assert_ne!(bank, pixel[&(2, 4)]);
    let p = linked.pass_layout.cbv_bank(bank).promotion.unwrap();
    assert_eq!((p.table_slot, p.entry_idx, p.reach), (1, 4, 20));
    assert_eq!(p.stages, (1 << PcStage::Vs as u8) | (1 << PcStage::Ps as u8));
}

#[test]
fn tiled_lighting_pixel_stage_owns_three_direct_banks_and_shares_one_with_vertex() {
    let vs = cbv_reading_stage(PcStage::Vs, &[cbv_use(0, 89, 9), cbv_use(2, 0, 9)]);
    let ps = cbv_reading_stage(
        PcStage::Ps,
        &[
            cbv_use(0, 88, 3),
            CbvUse { lane_read: true, ..cbv_use(0, 89, 4) },
            cbv_use(0, 90, 1),
            cbv_use(1, 5, 2),
            cbv_use(1, 6, 2),
        ],
    );
    let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&vs, &ps])
        .expect("link tiled lighting");
    let vertex = direct_table_cbvs(&linked.stage_plans[&PcStage::Vs]);
    let pixel = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);

    assert_eq!(pixel.keys().copied().collect::<Vec<_>>(), [(0, 88), (0, 89), (0, 90)]);
    assert_eq!(
        pixel.values().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([PcCbvBank::FrameB0, PcCbvBank::ViewB1, PcCbvBank::DrawMaterialB3]),
    );
    assert_eq!(vertex.keys().copied().collect::<Vec<_>>(), [(0, 89)]);
    assert_eq!(vertex[&(0, 89)], pixel[&(0, 89)]);

    for (stage, table_slot, entry_idx) in [
        (PcStage::Vs, 2, 0),
        (PcStage::Ps, 1, 5),
        (PcStage::Ps, 1, 6),
        (PcStage::Ps, 0, 89),
    ] {
        let sem = PcSourceKey::TableEntry { table_slot, entry_idx, is_sampler: false }.semantic_id();
        let binding = linked
            .pass_layout
            .bindings
            .iter()
            .find(|b| b.key.semantic_id == sem && b.stages.contains(&stage))
            .unwrap_or_else(|| panic!("{stage:?} ({table_slot}, {entry_idx}) has no raw binding"));
        assert_eq!(binding.key.shape, PcResourceShape::BufferRaw);
        assert!(binding.metadata.raw_bias.is_some());
    }
}

#[test]
fn heavier_table_cbvs_win_the_direct_banks_within_a_stage() {
    let ps = cbv_reading_stage(
        PcStage::Ps,
        &[cbv_use(0, 1, 1), cbv_use(0, 2, 5), cbv_use(0, 3, 4), cbv_use(0, 4, 3)],
    );
    let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&ps]).expect("link");
    let direct = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);
    assert_eq!(direct.keys().copied().collect::<Vec<_>>(), [(0, 2), (0, 3), (0, 4)]);
}

#[test]
fn shipped_tiled_lighting_shaders_link_with_shared_direct_banks() {
    let Some(vs) = pc_tools::corpus_file("25ebc92075b62822.dxbc") else {
        eprintln!("NOTICE: skipping tiled lighting corpus test (25ebc92075b62822.dxbc absent)");
        return;
    };
    for name in ["1cd9bc634417a981.dxbc", "48e74d16cbfa45e3.dxbc"] {
        let ps = pc_tools::corpus_file(name).unwrap_or_else(|| panic!("{name} is missing beside its vertex shader"));
        let (vs_ext, ps_ext) = (
            extract_pc_program(&vs, 0).expect("extract VS_TiledLighting"),
            extract_pc_program(&ps, 0).expect("extract TL_PS_PBR"),
        );
        let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&vs_ext, &ps_ext])
            .expect("link tiled lighting");
        let vertex = direct_table_cbvs(&linked.stage_plans[&PcStage::Vs]);
        let pixel = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);
        assert_eq!(pixel.keys().copied().collect::<Vec<_>>(), [(0, 177), (0, 178), (0, 180)]);
        assert_eq!(vertex.keys().copied().collect::<Vec<_>>(), [(0, 178)]);
        assert_eq!(vertex[&(0, 178)], pixel[&(0, 178)]);
        for (stage, bytes) in [("vs", &vs), ("ps", &ps)] {
            let plan = translate_pc_with_linked_plan(bytes, &linked)
                .unwrap_or_else(|e| panic!("translate {name} {stage}: {e:?}"));
            verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|e| panic!("{name} {stage}: {e:?}"));
            dxv_validate(&plan.dxil, &format!("tiled_lighting_{name}_{stage}"));
        }
    }
}

#[test]
fn static_pass_id_block_loads_each_live_row_once() {
    let layout = [
        root_param(RootType::Table, 0, 0),
        root_param(RootType::Constants, 2, 1),
        root_param(RootType::Table, 4, 2),
    ];
    let mut used: Vec<UsedResource> =
        (0..3).map(|k| table_view(ResourceType::Srv, 0, 0, 8 * k, 8)).collect();
    used.push(table_view(ResourceType::Uav, 4, 2, 0, 8));
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(20, 4, 0));
    code.push(LGKMCNT_0);
    code.extend_from_slice(&s_load_dwordx4_off(8, 0, 64));
    code.push(LGKMCNT_0);
    code.extend_from_slice(&buffer_load_dword_offen(1, 0, 8));
    code.push(VMCNT_0);
    code.extend_from_slice(&buffer_store_dword(1, 20));
    code.push(s_cmp_eq_u32(2, 128));
    let arm = |entry: u32| {
        let mut arm = Vec::new();
        arm.extend_from_slice(&s_load_dwordx4_off(8, 0, 32 * entry));
        arm.push(LGKMCNT_0);
        arm.extend_from_slice(&buffer_load_dword_offen(1, 0, 8));
        arm.push(VMCNT_0);
        arm.extend_from_slice(&buffer_store_dword(1, 20));
        arm
    };
    let (mut taken, skipped) = (arm(0), arm(1));
    taken.push(s_branch(skipped.len() as i16));
    code.push(s_cbranch_scc0(taken.len() as i16));
    code.extend(taken);
    code.extend(skipped);
    code.push(S_ENDPGM);

    let dxbc = build_synthetic_cs_dxbc(&code, &layout, &used, 4, [32, 1, 1]);
    let plan = translate_pc(&dxbc).expect("translate branching raw buffers");
    verify_pc_dxil_bindings(&plan.dxil).expect("branching raw buffer audit");
    dxv_validate(&plan.dxil, "static_b5_entry_loads");
    let biases: Vec<_> = plan.source_bindings.iter().filter_map(|b| b.metadata.raw_bias).collect();
    assert_eq!(biases.len(), 4);

    let Some(asm) = dxc_disassemble(&plan.dxil, "static_b5_entry_loads") else {
        return;
    };
    let body: Vec<&str> =
        asm.lines().skip_while(|l| !l.starts_with("define void @")).take_while(|l| *l != "}").collect();
    let block_ids = body
        .iter()
        .find(|l| l.contains("ResBind { i32 5, i32 5, i32 0, i8 2 }"))
        .and_then(|l| l.trim_start().split_once(" = "))
        .expect("a pass ID block handle")
        .0;
    let annotated = body
        .iter()
        .find(|l| l.contains("@dx.op.annotateHandle") && l.contains(&format!("Handle {block_ids},")))
        .and_then(|l| l.trim_start().split_once(" = "))
        .expect("an annotated pass ID block handle")
        .0;
    let loads: Vec<usize> = body
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            l.contains("@dx.op.cbufferLoadLegacy.i32") && l.contains(&format!("Handle {annotated},"))
        })
        .map(|(at, _)| at)
        .collect();
    let biases: Vec<PcPassBlockAddr> = biases
        .into_iter()
        .filter_map(|bias| match bias {
            PcBindingLocation::PassIdBlock(at) => Some(at),
            _ => None,
        })
        .collect();
    let extents = plan.source_bindings.iter().filter_map(|binding| match (&binding.source, binding.metadata.byte_length) {
        (PcSourceKey::TableEntry { table_slot: 0, .. }, Some(PcBindingLocation::PassIdBlock(at))) => Some(at),
        _ => None,
    });
    let fields: Vec<_> = biases.into_iter().chain(extents).collect();
    let rows: BTreeSet<u32> = fields.iter().map(|b| b.index >> 2).collect();
    assert_eq!(loads.len(), rows.len(), "one load per static row:\n{asm}");
    for field in fields {
        assert!(
            !find_cbv_extract_ssa_names(&asm, "b5", field.index >> 2, field.index & 3).is_empty(),
            "metadata word {} is never read:\n{asm}",
            field.index
        );
    }
}

const fn buffer_load_dword_idxen_off(vdata: u8, vaddr: u8, srsrc: u8, byte_offset: u32) -> [u32; 2] {
    [
        (0x38u32 << 26) | (0x0C << 18) | (1 << 13) | byte_offset,
        (0x80u32 << 24) | (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

const fn buffer_store_dword_at(vdata: u8, srsrc: u8, byte_offset: u32) -> [u32; 2] {
    let [op, operands] = buffer_store_dword(vdata, srsrc);
    [op | byte_offset, operands]
}

const fn v_mov_b32_inline(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | ((vdst as u32) << 17) | (0x01 << 9) | (src0 as u32)
}

const fn v_cvt_f32_u32(vdst: u8, vsrc: u8) -> u32 {
    0x7E00_0000 | ((vdst as u32) << 17) | (0x06 << 9) | (256 + vsrc as u32)
}

const fn v_and_b32_inline(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (0x1Bu32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32)
}

const fn v_mul_f32(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (0x08u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32)
}

const fn exp_all(target: u32, vsrcs: [u8; 4]) -> [u32; 2] {
    [(0x3Eu32 << 26) | (1 << 12) | (1 << 11) | (target << 4) | 0xF, u32::from_le_bytes(vsrcs)]
}

fn signature_part(name: &str, system_value: u32, mask: u8) -> Vec<u8> {
    const FLOAT32: u32 = 3;
    let mut part: Vec<u8> =
        [1, 8, 0, 40, 0, system_value, FLOAT32, 0, u32::from(mask), 0].into_iter().flat_map(u32::to_le_bytes).collect();
    part.extend(name.as_bytes());
    part.resize((part.len() + 1).next_multiple_of(4), 0);
    part
}

fn no_signature() -> Vec<u8> {
    [0u32, 8].into_iter().flat_map(u32::to_le_bytes).collect()
}

const IDENTITY_INDEX: u8 = 3;

fn identity_heap_cs() -> Vec<u8> {
    let layout = [
        root_param(RootType::ResourceHeap, 0, 0),
        RootParam { sgprs: 2, ..root_param(RootType::Constants, 2, 1) },
        root_param(RootType::Table, 4, 2),
    ];
    let used = [
        table_view(ResourceType::Cbv, 4, 2, 0, 4),
        table_view(ResourceType::Srv, 4, 2, 8, 8),
        UsedResource { stride: 2044, ..table_view(ResourceType::Srv, 4, 2, 16, 8) },
        table_view(ResourceType::Uav, 4, 2, 24, 8),
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(5, 128), s_lshl_b32(6, 2, 128 + 5), s_lshl_b32(7, 3, 128 + 5)];
    for (dst, offset) in [(8, 0), (12, 32), (16, 64), (20, 96)] {
        code.extend_from_slice(&s_load_dwordx4_off(dst, 4, offset));
    }
    code.extend_from_slice(&s_load_dwordx4_reg(24, 0, 6));
    code.extend_from_slice(&s_load_dwordx4_reg(28, 0, 7));
    code.push(LGKMCNT_0);
    code.extend_from_slice(&s_buffer_load_dword_off(32, 8, 4));
    code.push(LGKMCNT_0);
    code.push(v_mov_b32_inline(0, 128 + u16::from(IDENTITY_INDEX)));
    code.push(v_mov_b32_inline(7, 128 + 12));
    code.extend_from_slice(&buffer_load_format_x_idxen(1, 0, 12));
    code.extend_from_slice(&buffer_load_dword_idxen_off(2, 0, 16, 8));
    code.extend_from_slice(&buffer_load_format_x_idxen(3, 0, 24));
    code.extend_from_slice(&buffer_load_dword_idxen_off(4, 0, 28, 8));
    code.extend_from_slice(&buffer_load_dword_offen(6, 7, 8));
    code.push(VMCNT_0);
    code.push(v_add_nc_u32_inline(1, 1, INLINE_ONE));
    code.push(v_mov_b32_from_s(5, 32));
    for (vdata, offset) in [(1, 0), (2, 4), (3, 8), (4, 12), (5, 16), (6, 20)] {
        code.extend_from_slice(&buffer_store_dword_at(vdata, 20, offset));
    }
    code.push(S_ENDPGM);
    build_synthetic_cs_dxbc(&code, &layout, &used, 8, [1, 1, 1])
}

fn identity_heap_vs() -> Vec<u8> {
    screen_plane_vs(None, v_mov_b32_zero(3))
}

fn screen_plane_vs(position_mask: Option<u8>, clip_depth_instruction: u32) -> Vec<u8> {
    const POS0: u32 = 12;
    let layout = [root_param(RootType::Table, 0, 0)];
    let used = [table_view(ResourceType::Cbv, 0, 0, 0, 4)];
    let mut code = vec![s_mov_b32(1, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(4, 0, 0));
    code.push(LGKMCNT_0);
    code.extend_from_slice(&s_buffer_load_dword_off(8, 4, 0));
    code.extend_from_slice(&s_buffer_load_dword_off(9, 4, 4));
    code.push(LGKMCNT_0);
    code.push(v_and_b32_inline(1, 0, INLINE_ONE));
    code.push(v_lshrrev_b32_inline(2, 0, INLINE_ONE));
    for v in [1, 2] {
        code.push(v_cvt_f32_u32(v, v));
        code.push(v_mul_f32(v, v, 8));
        code.push(v_add_f32_inline(v, v, 9));
    }
    code.push(clip_depth_instruction);
    code.push(v_mov_b32_inline(4, INLINE_ONE_F32));
    code.extend_from_slice(&exp_all(POS0, [1, 2, 3, 4]));
    code.push(S_ENDPGM);
    let mut payload = native_payload(0x28, 0x18c, &code, &layout, &used, 5);
    let signature = if let Some(mask) = position_mask {
        let offset = NATIVE_STAGE_DATA + 0x24;
        payload[offset..offset + 5].copy_from_slice(&[6, 0, mask, 1, 0]);
        payload[NATIVE_STAGE_DATA + 0xc4] = 1;
        signature_part("POSITION", 0, mask)
    } else {
        no_signature()
    };
    native_container(0x1_0066, &payload, &[(b"ISG1", signature), (b"OSG1", signature_part("SV_Position", 1, 0xF))])
}

#[test]
fn pc_screen_plane_requires_xy_or_system_inputs_and_fixed_depth() {
    let candidate = |code: Vec<u8>| larp_shader::emit::extract_pc_program(&code, 0).unwrap().nonmat_stage_candidate;
    assert!(candidate(identity_heap_vs()));
    assert!(candidate(screen_plane_vs(Some(0b0011), v_mov_b32_zero(3))));
    assert!(!candidate(screen_plane_vs(Some(0b0111), v_mov_b32_zero(3))));
    assert!(!candidate(screen_plane_vs(Some(0b0011), v_mov_b32_from_s(3, 8))));
    assert!(!candidate(screen_plane_vs(None, v_mov_b32_from_s(3, 8))));
}

const MRT0: u32 = 0;

fn colour_ps_dxbc(code: &[u32], layout: &[RootParam], used: &[UsedResource], vgprs: u16) -> Vec<u8> {
    const PATCHES: usize = 0x14c;
    const PATCH_BYTES: usize = 4 + 10 * 10 * 4;
    let mut payload = native_payload(0x30, PATCHES + 8 * PATCH_BYTES, code, layout, used, vgprs);
    write_word(&mut payload, NATIVE_STAGE_DATA + 0x134, 1 << 1);
    write_word(&mut payload, NATIVE_STAGE_DATA + 0x13c, 0xF);
    for mrt in 0..8 {
        write_word(&mut payload, NATIVE_STAGE_DATA + PATCHES + mrt * PATCH_BYTES, u32::MAX);
    }
    native_container(0x66, &payload, &[(b"ISG1", no_signature()), (b"OSG1", signature_part("SV_Target", 64, 0xF))])
}

fn identity_heap_ps() -> Vec<u8> {
    let layout = [root_param(RootType::Table, 0, 0)];
    let used = [table_view(ResourceType::Cbv, 0, 0, 0, 4)];
    let mut code = vec![s_mov_b32(1, 128)];
    code.extend_from_slice(&s_load_dwordx4_off(4, 0, 0));
    code.push(LGKMCNT_0);
    for (dst, offset) in [(8, 16), (9, 20), (10, 24)] {
        code.extend_from_slice(&s_buffer_load_dword_off(dst, 4, offset));
    }
    code.push(v_mov_b32_inline(4, 128 + 28));
    code.extend_from_slice(&buffer_load_dword_offen(3, 4, 4));
    code.push(LGKMCNT_0);
    code.push(VMCNT_0);
    for (vdst, ssrc) in [(0, 8), (1, 9), (2, 10)] {
        code.push(v_mov_b32_from_s(vdst, ssrc));
    }
    code.extend_from_slice(&exp_all(MRT0, [0, 1, 2, 3]));
    code.push(S_ENDPGM);
    colour_ps_dxbc(&code, &layout, &used, 5)
}

fn material_ps() -> Vec<u8> {
    material_ps_with_straddle(false)
}

fn material_ps_with_straddle(vector: bool) -> Vec<u8> {
    material_ps_with_index(vector, false)
}

fn material_ps_with_index(vector: bool, dynamic: bool) -> Vec<u8> {
    let layout = [root_param(RootType::Table, 0, 0), root_param(RootType::Table, 2, 1)];
    let used = [
        table_view(ResourceType::Cbv, 0, 0, 0, 4),
        table_view(ResourceType::Srv, 0, 0, 8, 8),
        table_view(ResourceType::Uav, 0, 0, 16, 8),
        table_view(ResourceType::Srv, 2, 1, 0, 8),
        UsedResource { stride: 2044, ..table_view(ResourceType::Srv, 2, 1, 8, 8) },
        table_view(ResourceType::Cbv, 2, 1, 16, 4),
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128)];
    for (dst, base, offset) in [(4, 0, 0), (8, 0, 32), (12, 0, 64), (16, 2, 0), (20, 2, 32), (24, 2, 64)] {
        code.extend_from_slice(&s_load_dwordx4_off(dst, base, offset));
    }
    code.push(LGKMCNT_0);
    code.extend_from_slice(&s_buffer_load_dword_off(28, 4, 16));
    code.push(LGKMCNT_0);
    code.push(if dynamic { v_mov_b32_from_s(0, 28) } else { v_mov_b32_inline(0, 128 + u16::from(IDENTITY_INDEX)) });
    code.push(v_mov_b32_inline(7, 128 + 12));
    code.extend_from_slice(&buffer_load_format_x_idxen(1, 0, 16));
    if vector {
        let [op, operands] = buffer_load_dword_idxen_off(9, 0, 20, 8);
        code.extend([op | 2 << 18, operands]); // BUFFER_LOAD_DWORDX4
    } else {
        code.extend_from_slice(&buffer_load_dword_idxen_off(2, 0, 20, 8));
    }
    code.extend_from_slice(&buffer_load_dword_offen(3, 7, 24));
    code.extend_from_slice(&buffer_load_dword_offen(4, 7, 8));
    code.extend_from_slice(&buffer_load_dword_offen(6, 7, 4));
    code.push(VMCNT_0);
    code.push(v_add_nc_u32_inline(1, 1, INLINE_ONE));
    code.push(v_mov_b32_from_s(5, 28));
    let strided = if vector { 9 } else { 2 };
    for (vdata, offset) in [(1, 0), (strided, 4), (3, 8), (4, 12), (5, 16), (6, 20)] {
        code.extend_from_slice(&buffer_store_dword_at(vdata, 12, offset));
    }
    if vector {
        for (vdata, offset) in [(10, 24), (11, 28), (12, 32)] {
            code.extend_from_slice(&buffer_store_dword_at(vdata, 12, offset));
        }
    }
    code.push(v_mov_b32_inline(8, INLINE_ONE_F32));
    code.extend_from_slice(&exp_all(MRT0, [8, 8, 8, 8]));
    code.push(S_ENDPGM);
    colour_ps_dxbc(&code, &layout, &used, if vector { 13 } else { 9 })
}

fn assert_fixture(dxbc: &[u8], name: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/pc-fixtures").join(name);
    if std::env::var_os("LARP_WRITE_PC_FIXTURES").is_some() {
        std::fs::write(&path, dxbc).unwrap();
    }
    assert_eq!(dxbc, std::fs::read(&path).unwrap(), "{name}");
}

fn direct_banks(plan: &larp_shader::emit::PcTranslatePlan, table_slot: u8, entry_idx: u16) -> Vec<PcCbvBank> {
    let source = PcCbvSourceKey::TableCbv { table_slot, entry_idx };
    plan.cbv_bank_assignments.iter().filter(|a| a.source == source).map(|a| a.bank).collect()
}

#[test]
fn identity_heap_cs_reads_typed_strided_and_constant_views_by_table_and_by_heap_index() {
    let dxbc = identity_heap_cs();
    assert_fixture(&dxbc, "identity-heap-cs.dxbc");
    let plan = translate_pc(&dxbc).expect("translate identity heap CS");
    verify_pc_dxil_bindings(&plan.dxil).expect("identity heap CS bindings");
    dxv_validate(&plan.dxil, "identity_heap_cs");
    assert!(plan.access_flags.contains(PcAccessFlags::USES_SIDE_STRIDE));
    let source = |entry_idx| PcSourceKey::TableEntry { table_slot: 2, entry_idx, is_sampler: false };
    assert_eq!(plan.source_bindings.iter().map(|b| b.source).collect::<Vec<_>>(), [0, 1, 2, 3].map(source));
    assert_eq!(direct_banks(&plan, 2, 0).len(), 1);
}

#[test]
fn identity_heap_graphics_stages_share_one_direct_bank_and_the_pixel_stage_also_reads_it_raw() {
    let (vs, ps) = (identity_heap_vs(), identity_heap_ps());
    assert_fixture(&vs, "identity-heap-vs.dxbc");
    assert_fixture(&ps, "identity-heap-ps.dxbc");
    let (layout, plans) = translate_pc_linked(PcPipelineFamily::Graphics, 0, &[&vs, &ps]).expect("link identity heap VS+PS");
    assert_eq!(layout.family, PcPipelineFamily::Graphics);
    for (plan, tag) in plans.iter().zip(["identity_heap_vs", "identity_heap_ps"]) {
        verify_pc_dxil_bindings(&plan.dxil).unwrap_or_else(|why| panic!("{tag} bindings: {why}"));
        dxv_validate(&plan.dxil, tag);
    }
    let [vs, ps] = &plans[..] else { panic!("two stages") };
    let shared = direct_banks(vs, 0, 0);
    assert_eq!(shared.len(), 1);
    assert_eq!(direct_banks(ps, 0, 0), shared);
    let raw = PcSourceKey::TableEntry { table_slot: 0, entry_idx: 0, is_sampler: false };
    assert_eq!(layout.material, Default::default());
    assert!(matches!(ps.source_bindings[0].location, PcBindingLocation::PassIdBlock(_)));
    assert_eq!(vs.source_bindings, []);
    assert_eq!(ps.source_bindings.iter().map(|b| b.source).collect::<Vec<_>>(), [raw]);
}

#[test]
fn per_shader_tables_use_the_selected_pass_id_placement() {
    let (vs, ps) = (identity_heap_vs(), material_ps());
    assert_fixture(&ps, "material-ps.dxbc");
    let (layout, plans) = translate_pc_linked(PcPipelineFamily::Graphics, 0, &[&vs, &ps]).expect("link material VS+PS");
    let [_, ps] = &plans[..] else { panic!("two stages") };
    let audit = verify_pc_dxil_bindings(&ps.dxil).expect("material PS bindings");
    let b6 = audit.bindings.iter().filter(|b| (b.kind, b.space, b.lower_bound, b.upper_bound) == (2, 0, 6, 6)).count();
    assert_eq!(b6, usize::from(layout.material.payload_dwords != 0));
    dxv_validate(&ps.dxil, "material_ps");
    let hybrid = larp_shader_abi::pc::pc_hybrid_b4b5() == larp_shader_abi::pc::PcHybridB4B5::All;
    assert_eq!(layout.material.payload_dwords == 0, hybrid);

    let mut rows = BTreeSet::new();
    let asm = dxc_disassemble(&ps.dxil, "material_ps");
    if let Some(asm) = &asm {
        assert!(!asm.contains("@dx.op.createHandleFromHeap(i32 218, i32 995907,"));
        let max_view_clamps = asm.lines().filter(|line| line.contains("@dx.op.binary.i32(i32 40,")
            && line.contains("i32 999999)")).count();
        let elide = larp_shader_abi::pc::pc_elide_proven_clamps();
        assert_eq!(max_view_clamps, if elide { 0 } else { ps.source_bindings.len() }, "{asm}");
    }
    for binding in &ps.source_bindings {
        let PcSourceKey::TableEntry { table_slot, .. } = binding.source else { panic!("{binding:?}") };
        for at in [Some(binding.location), binding.metadata.raw_bias, binding.metadata.byte_length].into_iter().flatten() {
            match at {
                PcBindingLocation::MaterialRow { dword } => assert!(rows.insert(dword), "{binding:?}"),
                PcBindingLocation::InlineRoot { dword } => {
                    assert!(u32::from(dword) < larp_shader_abi::pc::PC_INLINE_ID_SLOTS as u32);
                }
                PcBindingLocation::PassIdBlock(_) => {}
            }
            assert_eq!(!hybrid && table_slot > 0, matches!(at, PcBindingLocation::MaterialRow { .. }), "{binding:?}");
            if let Some(asm) = &asm {
                let length_read = !larp_shader_abi::pc::pc_exact_raw_dword_bounds()
                    && matches!(binding.source, PcSourceKey::TableEntry { entry_idx: 1, .. });
                let used = binding.metadata.byte_length != Some(at) || length_read;
                assert_eq!(!find_location_ssa_names(asm, at).is_empty(), used, "wrong metadata access for {binding:?}: {at:?}\n{asm}");
            }
        }
    }
    assert!(rows.into_iter().eq(3..layout.material.total_dwords()));
    assert_eq!(ps.uniformity.non_uniform_count, 0, "{:?}", ps.uniformity);
    assert!(ps.source_bindings.iter().any(|b| b.metadata.raw_bias.is_some_and(|at| matches!(at, PcBindingLocation::PassIdBlock(_)))));
}

#[test]
fn pc_material_vector_straddle_fixture_validates() {
    let (vs, ps) = (identity_heap_vs(), material_ps_with_straddle(true));
    assert_fixture(&ps, "material-vector-ps.dxbc");
    let (_, plans) = translate_pc_linked(PcPipelineFamily::Graphics, 0, &[&vs, &ps]).unwrap();
    let ps = &plans[1];
    let source = PcSourceKey::TableEntry { table_slot: 1, entry_idx: 1, is_sampler: false };
    let raw = ps.source_bindings.iter().find(|binding| binding.source == source).unwrap();
    assert!(raw.metadata.byte_length.is_some());
    let min = ps.raw_srv_min.iter().find(|&&(id, _)| id == raw.semantic_id).copied();
    assert_eq!(min, larp_shader_abi::pc::pc_exact_raw_dword_bounds().then_some((raw.semantic_id, 6156)),
        "the four DWORDs begin at byte 6140");
    dxv_validate(&ps.dxil, "material_vector_straddle");
}

#[test]
fn dynamic_raw_vector_keeps_length_and_uses_the_selected_check() {
    use larp_shader_abi::pc::{PcRawCheck, pc_raw_check};
    let (vs, ps) = (identity_heap_vs(), material_ps_with_index(true, true));
    let (_, plans) = translate_pc_linked(PcPipelineFamily::Graphics, 0, &[&vs, &ps]).unwrap();
    let ps = &plans[1];
    let source = PcSourceKey::TableEntry { table_slot: 1, entry_idx: 1, is_sampler: false };
    let raw = ps.source_bindings.iter().find(|binding| binding.source == source).unwrap();
    assert!(raw.metadata.byte_length.is_some());
    assert!(!ps.raw_srv_min.iter().any(|&(id, _)| id == raw.semantic_id));
    assert_eq!(ps.raw_srv_zero_tail.contains(&raw.semantic_id),
        larp_shader_abi::pc::pc_exact_raw_dword_bounds()
            && pc_raw_check().for_family(PcPipelineFamily::Graphics) == PcRawCheck::Z1);
    dxv_validate(&ps.dxil, "pc_dynamic_raw_vector");
    if let Some(asm) = dxc_disassemble(&ps.dxil, "pc_dynamic_raw_vector") {
        assert!(!find_location_ssa_names(&asm, raw.metadata.byte_length.unwrap()).is_empty());
        let sentinel = asm.lines().any(|line| line.contains("select i1") && line.contains("i32 2147483584"));
        assert_eq!(sentinel, pc_raw_check().for_family(PcPipelineFamily::Graphics)
            .for_site(larp_shader_abi::pc::pc_exact_raw_dword_bounds(), false, 4, true) == PcRawCheck::G2, "{asm}");
    }
}

#[test]
fn raw_dword_check_modes_preserve_partial_prefixes_and_reject_wrapped_starts() {
    const SENTINEL: u32 = 0x7fff_ffc0;
    let physical = [5u32, 7, 11, 13, 17, 19, 23, 29];
    for bias in [0u32, 4, 8, 12] {
        for length in [0u32, 4, 8, 12, 16] {
            let (start_word, end_word) = (bias as usize / 4, (bias + length) as usize / 4);
            let mut tail = [0; 12];
            tail[..physical.len()].copy_from_slice(&physical);
            tail[end_word..end_word + 4].fill(0);
            tail[end_word + 4] = 0xdead_beef;
            let exact = |address: u32| physical[..end_word].get(address as usize / 4).copied().unwrap_or(0);
            for x in [0u32, 1, 2, 3, 4, 7, 8, 12, 16, 0xffff_ffec, 0xffff_fff4, 0xffff_fffc] {
                let first = x.is_multiple_of(4) && x < length;
                let left = length.wrapping_sub(x);
                for k in 0..4u32 {
                    let delta = 4 * k;
                    let live = first && delta < left;
                    let expected = if x.is_multiple_of(4) && u64::from(x) + u64::from(delta) < u64::from(length) {
                        physical[start_word + ((x + delta) / 4) as usize]
                    } else {
                        0
                    };
                    let g1_address = if first { bias + x } else { 0 };
                    let g1 = if live { physical[((g1_address + delta) / 4) as usize] } else { 0 };
                    let g2_address = if live { bias + x + delta } else { SENTINEL };
                    let g2 = physical.get((g2_address / 4) as usize).copied().unwrap_or(0);
                    let z1_address = bias + (if first { x } else { length }) + delta;
                    use larp_shader_abi::pc::PcRawCheck::{G1, G2, LoopG1G2};
                    for in_loop in [true, false] {
                        let mode = LoopG1G2.for_site(true, in_loop, 4, true);
                        assert_eq!(mode, if in_loop { G1 } else { G2 });
                        assert_eq!(if mode == G1 { g1 } else { g2 }, expected);
                        assert_eq!(LoopG1G2.for_site(true, in_loop, 1, true), G2);
                        assert_eq!(LoopG1G2.for_site(true, in_loop, 4, false), G2);
                        assert_eq!(LoopG1G2.for_site(false, in_loop, 4, true), G1);
                    }
                    assert_eq!([g1, g2, exact(z1_address), tail[z1_address as usize / 4]], [expected; 4],
                        "bias={bias} length={length} x={x:#x} lane={k}");
                }
            }
            assert_ne!(tail[end_word + 4], 0, "the fifth word is deliberately poisoned");
        }
    }
}

#[test]
fn pc_buffer_dimensions_use_logical_length_and_texture_dimensions_use_opcode_72() {
    let layout = [root_param(RootType::Table, 0, 0)];
    let used = [
        UsedResource { stride: 1, ..table_view(ResourceType::Srv, 0, 0, 0, 4) },
        UsedResource { stride: 16, ..table_view(ResourceType::Srv, 0, 0, 8, 4) },
        table_view(ResourceType::Srv, 0, 0, 16, 8),
    ];
    let mut code = vec![s_mov_b32(1, 128)];
    code.extend(s_load_dwordx4_off(4, 0, 0));
    code.extend(s_load_dwordx4_off(8, 0, 32));
    let mut image = s_load_dwordx8_null(12, 0);
    image[1] |= 64;
    code.extend(image);
    code.extend([LGKMCNT_0, v_mov_b32_zero(0)]);
    code.extend(buffer_load_dword_offen(1, 0, 4));
    code.extend(buffer_load_dword_idxen_off(2, 0, 8, 0));
    let [op, operands] = image_load_2d_r(3, 0, 12);
    code.extend([op | 0x0e << 18, operands, VMCNT_0]);
    code.push(v_mov_b32_from_s(4, 6));
    code.push(v_mov_b32_from_s(5, 10));
    code.push(v_add_nc_u32_inline(4, 4, 257));
    code.push(v_add_nc_u32_inline(5, 5, 258));
    for v in 3..=5 {
        code.push(v_cvt_f32_u32(v, v));
    }
    code.extend(exp_all(MRT0, [3, 4, 5, 3]));
    code.push(S_ENDPGM);
    let plan = translate_pc(&colour_ps_dxbc(&code, &layout, &used, 6)).expect("mixed buffer and texture query");
    dxv_validate(&plan.dxil, "pc_logical_and_texture_dimensions");
    for entry in 0..=2 {
        let key = PcSourceKey::TableEntry { table_slot: 0, entry_idx: entry, is_sampler: false };
        let binding = plan.source_bindings.iter().find(|binding| binding.source == key).unwrap();
        assert_eq!(binding.metadata.byte_length.is_some(), entry != 2);
    }
    if let Some(asm) = dxc_disassemble(&plan.dxil, "pc_logical_and_texture_dimensions") {
        assert_eq!(asm.lines().filter(|line| line.contains("call") && line.contains("@dx.op.getDimensions")).count(), 1, "{asm}");
        assert!(asm.contains("lshr i32") || asm.contains("udiv i32"), "{asm}");
    }
}

#[test]
#[ignore = "requires LARP_CORPUS_DXBC_DIR with private shader containers"]
fn former_exact_srv_exceptions_translate_with_logical_extents() {
    let dir = PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR").expect("set LARP_CORPUS_DXBC_DIR"));
    for hash in ["fd67a8f1ed9dbd52", "99c77b686a2d332c"] {
        let bytes = std::fs::read(dir.join(format!("{hash}.dxbc"))).expect("corpus shader");
        let plan = translate_pc(&bytes).unwrap_or_else(|error| panic!("{hash}: {error:?}"));
        assert!(plan.source_bindings.iter().any(|binding| binding.metadata.byte_length.is_some()), "{hash}");
        dxv_validate(&plan.dxil, hash);
    }
}

#[test]
#[ignore = "requires LARP_CORPUS_DXBC_DIR with private shader containers"]
fn compute_corpus_uses_contiguous_binding_words() {
    pc_corpus_codegen_profile();
    let dir = PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR").expect("set LARP_CORPUS_DXBC_DIR"));
    for hash in ["e30970f1727063fd", "3cf39f4495b908d0", "a5dcdb5ab74beaeb"] {
        let bytes = std::fs::read(dir.join(format!("{hash}.dxbc"))).expect("corpus shader");
        let plan = translate_pc(&bytes).unwrap_or_else(|error| panic!("{hash}: {error:?}"));
        assert!(plan.pass_layout.inline_count <= 8);
        for binding in &plan.pass_layout.bindings {
            if !binding.key.statically_addressed { continue; }
            let index = |at| match at {
                PcBindingLocation::InlineRoot { dword } => u32::from(dword),
                PcBindingLocation::PassIdBlock(address) => address.index,
                PcBindingLocation::MaterialRow { .. } => panic!("compute has no material record"),
            };
            let id = index(binding.location);
            let mut fields: Vec<_> = [
                binding.metadata.byte_length, binding.metadata.raw_bias,
                binding.metadata.stride.map(PcBindingLocation::PassIdBlock),
                binding.metadata.validity_word.map(PcBindingLocation::PassIdBlock),
            ].into_iter().flatten().map(index).collect();
            fields.sort_unstable();
            assert!(fields.iter().copied().eq(id + 1..=id + fields.len() as u32), "{hash}: {binding:?}");
            if matches!(binding.location, PcBindingLocation::PassIdBlock(_)) && fields.len() <= 3 {
                assert_eq!(id / 4, (id + fields.len() as u32) / 4, "{hash}: {binding:?}");
            }
        }
        dxv_validate(&plan.dxil, hash);
    }
}

#[test]
#[ignore = "requires LARP_CORPUS_DXBC_DIR with private shader containers"]
fn depth_only_mesh_admits_to_nonmaterial_pass() {
    if larp_shader_abi::pc::pc_hybrid_b4b5() != larp_shader_abi::pc::PcHybridB4B5::NonMat { return; }
    let dir = PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR").expect("set LARP_CORPUS_DXBC_DIR"));
    let bytes = std::fs::read(dir.join("db875f50a166bd91.dxbc")).expect("depth-only mesh shader");
    let plan = translate_pc(&bytes).expect("single-stage mesh pass");
    assert_eq!(plan.pass_layout.stages, [PcStage::Ms]);
    assert_eq!(plan.pass_layout.material.payload_dwords, 0);
    assert!(!plan.pass_layout.bindings.is_empty());
    dxv_validate(&plan.dxil, "depth_only_mesh");
}

fn pc_corpus_codegen_profile() {
    use larp_shader::emit;
    // Match the wave32 release validation profile for the disassembly counts.
    emit::hdr_join::set(false, true);
    emit::set_host_max_wave(32);
    emit::set_host_native_16bit(true);
    emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::NvapiOp98, false);
    emit::set_host_nvidia(true);
    emit::set_host_blackwell(true);
    emit::set_host_nvidia_windows(true);
    emit::set_host_amd(false);
    emit::set_cs_bank0(emit::CsBank0::resolve(true, true));
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(1_000_000 - 2 - (1 << 17) - (1 << 18));
}

#[test]
#[ignore = "requires LARP_CORPUS_DXBC_DIR and the DXIL tools; run this profile in isolation"]
fn pc_corpus_preserves_material_placement_and_elides_proven_clamps() {
    use larp_shader::emit;
    use larp_shader_abi::pc::{PcHybridB4B5, pc_elide_proven_clamps, pc_hybrid_b4b5};

    pc_corpus_codegen_profile();
    let dir = PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR").expect("set LARP_CORPUS_DXBC_DIR"));
    let bytes = |tag: &str| std::fs::read(dir.join(format!("{tag}.dxbc"))).unwrap_or_else(|err| panic!("{tag}: {err}"));
    let check = |tag: &str, plan: &emit::PcTranslatePlan, max_loads, clamps| {
        verify_pc_dxil_bindings(&plan.dxil).unwrap();
        dxv_validate(&plan.dxil, tag);
        let asm = dxc_disassemble(&plan.dxil, tag).expect("dxc is required for this corpus test");
        let body = asm.split_once("define void @main(").unwrap().1.split_once("\n}").unwrap().0;
        let raw = body.lines().filter(|line| line.contains("call ") && line.contains("@dx.op.rawBufferLoad.")).count();
        let max_clamps = body.lines().filter(|line| {
            line.contains("@dx.op.binary.i32(i32 40,") && line.contains("i32 999999)")
        }).count();
        assert!(raw <= max_loads, "{tag}: emitted {raw} raw loads, ceiling {max_loads}");
        assert_eq!(max_clamps, clamps, "{tag}: descriptor-ID clamps");
    };
    let direct = matches!(pc_hybrid_b4b5(), PcHybridB4B5::All | PcHybridB4B5::NonMat);
    let elide = pc_elide_proven_clamps();
    let vs_ps = ["7affbd5bbaa830f3", "6318f669e4f17d65"];
    let stages = vs_ps.map(bytes);
    let (layout, plans) = translate_pc_linked(PcPipelineFamily::Graphics, 0, &stages.each_ref().map(Vec::as_slice)).unwrap();
    assert_eq!(layout.material == Default::default(), direct);
    check(vs_ps[0], &plans[0], 0, usize::from(!elide));
    check(vs_ps[1], &plans[1], 14, if elide { if direct { 1 } else { 3 } } else { 24 });

    let mesh_ps = ["adc5c689b0552cc2", "64ea0f3428db6a24"];
    let stages = mesh_ps.map(bytes);
    let (layout, plans) = translate_pc_linked(PcPipelineFamily::Mesh, 0, &stages.each_ref().map(Vec::as_slice)).unwrap();
    assert_eq!(layout.material == Default::default(), direct);
    // Bound-checked vectors can also emit a partial read path. Count raw loads
    // separately from the descriptor-ID clamps controlled by the policy.
    check(mesh_ps[0], &plans[0], 740, if elide { 15 } else { 34 });
    check(mesh_ps[1], &plans[1], 43, if elide { usize::from(!direct) } else { 10 });

    for (tag, loads, before, after) in [
        ("2dc364df5d3278b8", 90, 28, 3),
        ("940c2635dc1312f4", 107, 35, 6),
        ("34fb51b8a0312e82", 25, 36, 7),
    ] {
        let plan = translate_pc(&bytes(tag)).unwrap();
        check(tag, &plan, loads, if elide { after } else { before });
    }
}

#[test]
fn mesh_depth_demotes_per_draw_banks_but_color_preserves_them() {
    let family = PcPipelineFamily::Mesh;
    let mut ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 3), cbv_use(2, 4, 2)]);
    let root = PcCbvSourceKey::RootCbv { slot: 1 };
    ms.cbv_assignments.insert(root, PcCbvBankAssignment {
        source: root, bank: PcCbvBank::ViewB1, byte_offset: 0, byte_len: 256, shared_producer_id: None,
    });
    let ps = mesh_stage(PcStage::Ps, &[]);
    let table = PcCbvSourceKey::TableCbv { table_slot: 2, entry_idx: 4 };
    let depth = link_pc_pass_with_cbv_plan(family, 0, &[&ms]).unwrap();
    let color = link_pc_pass_with_cbv_plan(family, 0, &[&ms, &ps]).unwrap();
    for source in [root, table] {
        assert!(depth.stage_plans[&PcStage::Ms].demoted_sources.contains_key(&source));
        assert!(!color.stage_plans[&PcStage::Ms].demoted_sources.contains_key(&source));
    }
    let color_banks = &color.stage_plans[&PcStage::Ms].cbv_assignments;
    assert!(color_banks.contains_key(&root) && !color_banks.contains_key(&table));
    let first = color.pass_layout.draw_record.unwrap().inline_first_row;
    assert_eq!(color.pass_layout.inline_cbvs, [inline_span((2, 4), 0, 1, first, &[PcStage::Ms])]);
    assert!(depth.pass_layout.inline_cbvs.is_empty());
    assert!(direct_table_cbvs(&depth.stage_plans[&PcStage::Ms]).contains_key(&(0, 0)));
    for link in [depth, color] {
        assert_eq!(link.pass_layout.inline_count, 0);
        assert!(link.pass_layout.bindings.iter().all(|binding|
            matches!(binding.location, PcBindingLocation::PassIdBlock(addr) if addr.index >= 4)));
    }
}

fn inline_span(source: (u8, u16), src_row: u16, rows: u16, dst_row: u16, stages: &[PcStage]) -> PcInlineCbv {
    PcInlineCbv {
        table_slot: source.0, entry_idx: source.1, src_row, rows, dst_row,
        stages: stages.iter().fold(0, |mask, &stage| mask | 1 << stage as u8),
    }
}

fn mesh_stage(stage: PcStage, uses: &[CbvUse]) -> larp_shader::emit::PcExtractedProgram {
    let mut ext = cbv_reading_stage(stage, uses);
    ext.family = PcPipelineFamily::Mesh;
    ext.layout.family = PcPipelineFamily::Mesh;
    ext.shader_hash = inline_hash(stage);
    ext
}

fn inline_hash(stage: PcStage) -> u64 {
    let (mesh, pixel) = larp_shader::emit::PC_INLINE_PAIRS[0];
    if stage == PcStage::Ms { mesh } else { pixel }
}

fn translate_inline_pair(stages: &[&[u8]]) -> (PcPassLayout, Vec<larp_shader::emit::PcTranslatePlan>) {
    let extracted = stages.iter().map(|&bytes| {
        let mut program = extract_pc_program(bytes, 0).expect("extract a mesh pair stage");
        program.shader_hash = inline_hash(program.stage);
        program
    }).collect();
    translate_pc_extracted(PcPipelineFamily::Mesh, 0, stages, extracted).expect("link mesh pair")
}

fn assert_reads_its_record_directly(layout: &PcPassLayout, asm: &str) -> pc_tools::CbvReads {
    let stride = layout.draw_record.unwrap().stride_bytes;
    let record = pc_tools::cbv_reads(asm, 5);
    assert_eq!(record.computed_rows, 0, "{asm}");
    assert!(record.bytes.is_none_or(|bytes| bytes == stride), "{:?} of {stride}\n{asm}", record.bytes);
    assert!(record.rows.iter().all(|&row| 16 * row < stride), "{:?} of {stride}\n{asm}", record.rows);
    let inline = pc_tools::cbv_reads(asm, 4);
    assert_eq!(inline.computed_rows, 0, "{asm}");
    assert!([(2, 0), (2, 3)].iter().all(|reserved| !inline.fields.contains(reserved)), "{asm}");
    record
}

#[test]
fn only_the_listed_pairs_carry_inlined_rows() {
    let ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 3), cbv_use(2, 4, 2)]);
    let ps = mesh_stage(PcStage::Ps, &[cbv_use(1, 7, 9)]);
    let inlines = |mesh: u64, pixel: u64| {
        let (mut ms, mut ps) = (ms.clone(), ps.clone());
        (ms.shader_hash, ps.shader_hash) = (mesh, pixel);
        !link_mesh(&[&ms, &ps]).pass_layout.inline_cbvs.is_empty()
    };
    let listed: BTreeSet<_> = larp_shader::emit::PC_INLINE_PAIRS.into_iter().collect();
    assert_eq!(listed.len(), 48);
    for (mesh, pixel) in [(0xadc5_c689_b055_2cc2, 0x64ea_0f34_28db_6a24), (0x9037_76ba_469c_8bac, 0x47ec_4323_5084_505f)] {
        assert!(!listed.contains(&(mesh, pixel)) && !inlines(mesh, pixel), "{mesh:016x}+{pixel:016x}");
    }
    let (meshes, pixels): (BTreeSet<_>, BTreeSet<_>) = listed.iter().copied().unzip();
    for &mesh in &meshes {
        for &pixel in &pixels {
            assert_eq!(inlines(mesh, pixel), listed.contains(&(mesh, pixel)), "{mesh:016x}+{pixel:016x}");
            assert!(!inlines(pixel, mesh));
        }
    }
    let direct = link_mesh(&[&ms, &larp_shader::emit::PcExtractedProgram { shader_hash: 0, ..ps.clone() }]);
    let pixel = direct_table_cbvs(&direct.stage_plans[&PcStage::Ps]);
    assert_eq!(pixel.into_keys().collect::<Vec<_>>(), [(1, 7)]);
}

fn link_mesh(stages: &[&larp_shader::emit::PcExtractedProgram]) -> larp_shader::emit::PcLinkedPassPlan {
    link_pc_pass_with_cbv_plan(PcPipelineFamily::Mesh, 0, stages).expect("link mesh stages")
}

#[test]
fn mesh_pairs_move_draw_and_material_rows_into_the_record_for_either_stage_order() {
    let ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 3), cbv_use(2, 4, 2)]);
    let ps = mesh_stage(PcStage::Ps, &[cbv_use(1, 7, 9), cbv_use(2, 4, 5)]);
    let linked = link_mesh(&[&ms, &ps]);
    assert_eq!(linked, link_mesh(&[&ps, &ms]));

    let layout = &linked.pass_layout;
    let record = layout.draw_record.unwrap();
    let first = record.inline_first_row;
    assert_eq!(layout.inline_cbvs, [
        inline_span((1, 7), 0, 3, first, &[PcStage::Ps]),
        inline_span((2, 4), 0, 2, first + 3, &[PcStage::Ms, PcStage::Ps]),
    ]);
    assert_eq!(record.inline_rows, 5);
    assert_eq!(record.stride_bytes, 16 * (u32::from(first) + 5));
    let direct: Vec<_> = linked.stage_plans.values().flat_map(direct_table_cbvs).collect();
    assert_eq!(direct, [((0, 0), PcCbvBank::FrameB0)]);
    assert!(linked.stage_plans.values().all(|plan| plan.demoted_sources.is_empty()));
    for bank in [PcCbvBank::ViewB1, PcCbvBank::DrawMaterialB3] {
        assert_eq!(layout.cbv_bank(bank).byte_len, 0);
    }
}

#[test]
fn only_mesh_and_pixel_pairs_carry_inlined_rows() {
    let ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 3), cbv_use(1, 7, 2), cbv_use(2, 4, 2)]);
    let depth = link_mesh(&[&ms]).pass_layout;
    assert!(depth.inline_cbvs.is_empty());
    let record = depth.draw_record.unwrap();
    assert_eq!((record.inline_first_row, record.inline_rows), (0, 0));

    let vs = cbv_reading_stage(PcStage::Vs, &[cbv_use(0, 0, 3), cbv_use(2, 4, 2)]);
    let ps = cbv_reading_stage(PcStage::Ps, &[cbv_use(1, 7, 9), cbv_use(2, 4, 5)]);
    let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &[&vs, &ps]).unwrap();
    assert!(linked.pass_layout.inline_cbvs.is_empty());
    assert_eq!(linked.pass_layout.draw_record, None);
    assert_eq!(direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]).into_keys().collect::<Vec<_>>(), [(1, 7), (2, 4)]);
}

#[test]
fn a_stage_that_reads_a_source_raw_keeps_reading_it_raw() {
    let ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 9), cbv_use(0, 1, 8), cbv_use(0, 2, 7), cbv_use(2, 4, 1)]);
    let ps = mesh_stage(PcStage::Ps, &[cbv_use(2, 4, 6)]);
    let source = PcCbvSourceKey::TableCbv { table_slot: 2, entry_idx: 4 };
    assert!(ms.extraction_demoted_cbvs.contains_key(&source));
    let linked = link_mesh(&[&ms, &ps]);
    let first = linked.pass_layout.draw_record.unwrap().inline_first_row;
    assert_eq!(linked.pass_layout.inline_cbvs, [inline_span((2, 4), 0, 2, first, &[PcStage::Ps])]);
    assert!(linked.stage_plans[&PcStage::Ms].demoted_sources.contains_key(&source));
    let sem = PcSourceKey::TableEntry { table_slot: 2, entry_idx: 4, is_sampler: false }.semantic_id();
    let raw = linked.pass_layout.bindings.iter().find(|binding| binding.key.semantic_id == sem).unwrap();
    assert_eq!(raw.stages, [PcStage::Ms]);
}

#[test]
fn a_mesh_pair_whose_rows_exceed_the_record_stays_direct() {
    let ms = mesh_stage(PcStage::Ms, &[cbv_use(0, 0, 3)]);
    let ps = mesh_stage(PcStage::Ps, &[cbv_use(1, 7, 4 * 64), cbv_use(2, 4, 2)]);
    let linked = link_mesh(&[&ms, &ps]);
    assert!(linked.pass_layout.inline_cbvs.is_empty());
    let pixel = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);
    assert_eq!(pixel.into_keys().collect::<Vec<_>>(), [(1, 7), (2, 4)]);
}

#[test]
fn sources_already_in_promoted_banks_are_not_moved() {
    let stage = |stage, uses: &[CbvUse]| larp_shader::emit::with_promo_cbv_uldc(true, || mesh_stage(stage, uses));
    let ms = stage(PcStage::Ms, &[cbv_use(0, 0, 9), cbv_use(0, 1, 8), cbv_use(0, 2, 7)]);
    let ps = stage(PcStage::Ps, &[
        cbv_use(0, 0, 9), cbv_use(0, 1, 8), cbv_use(0, 2, 7), cbv_use(1, 4, 2), cbv_use(2, 4, 1),
    ]);
    let linked = link_mesh(&[&ms, &ps]);
    assert!(linked.pass_layout.inline_cbvs.is_empty());
    let pixel = direct_table_cbvs(&linked.stage_plans[&PcStage::Ps]);
    for source in [(1, 4), (2, 4)] {
        assert!(pixel[&source].as_usize() >= PcCbvBank::FIRST_PROMO, "{source:?}");
    }
}

fn three_table_ps() -> Vec<u8> {
    let layout = [
        root_param(RootType::Table, 0, 0),
        root_param(RootType::Table, 2, 1),
        root_param(RootType::Table, 4, 2),
    ];
    let used = [
        table_view(ResourceType::Cbv, 0, 0, 0, 4),
        table_view(ResourceType::Cbv, 2, 1, 8, 4),
        table_view(ResourceType::Cbv, 4, 2, 0, 4),
    ];
    let mut code = vec![s_mov_b32(1, 128), s_mov_b32(3, 128), s_mov_b32(5, 128)];
    for (dst, base, offset) in [(8, 0, 0), (12, 2, 32), (16, 4, 0)] {
        code.extend_from_slice(&s_load_dwordx4_off(dst, base, offset));
    }
    code.push(LGKMCNT_0);
    for (dst, base, offset) in [(20, 8, 16), (21, 12, 36), (22, 16, 8), (23, 16, 92)] {
        code.extend_from_slice(&s_buffer_load_dword_off(dst, base, offset));
    }
    code.push(LGKMCNT_0);
    for (vdst, ssrc) in [(0, 20), (1, 21), (2, 22), (3, 23)] {
        code.push(v_mov_b32_from_s(vdst, ssrc));
    }
    code.extend_from_slice(&exp_all(MRT0, [0, 1, 2, 3]));
    code.push(S_ENDPGM);
    colour_ps_dxbc(&code, &layout, &used, 4)
}

#[test]
fn compiled_mesh_pixel_stage_reads_draw_and_material_rows_from_its_record() {
    let ms: &[u8] = include_bytes!("mesh-fp16-io/ms-flat-mixed16.bin");
    let ps = three_table_ps();
    let (layout, plans) = translate_inline_pair(&[ms, &ps]);
    let (reversed, swapped) = translate_inline_pair(&[&ps, ms]);
    assert_eq!(layout, reversed);
    assert_eq!(plans[1].dxil, swapped[0].dxil);
    assert_eq!(plans[1].pc_cache_digest, swapped[0].pc_cache_digest);

    let pixel: Vec<_> = layout.inline_cbvs.iter().filter(|span| span.stages & (1 << PcStage::Ps as u8) != 0).collect();
    let spans: Vec<_> = pixel.iter().map(|span| (span.source(), span.src_row, span.rows)).collect();
    assert_eq!(spans, [((1, 1), 2, 1), ((2, 0), 0, 1), ((2, 0), 5, 1)]);
    for plan in &plans {
        verify_pc_dxil_bindings(&plan.dxil).expect("mesh pair audit");
        assert!(plan.cbv_bank_assignments.iter().all(|assign|
            !matches!(assign.source, PcCbvSourceKey::TableCbv { table_slot: 1.., .. })));
        assert!(plan.cbv_bank_assignments.iter().all(|assign| assign.bank.as_usize() < PcCbvBank::FIRST_PROMO));
        dxv_validate(&plan.dxil, &format!("mesh_inline_{:?}", plan.pc_stage));
    }
    assert_eq!(direct_banks(&plans[1], 0, 0).len(), 1);

    let single = translate_pc(&ps).expect("single pixel stage");
    assert!(single.pass_layout.inline_cbvs.is_empty());
    assert_eq!(direct_banks(&single, 1, 1).len() + direct_banks(&single, 2, 0).len(), 2);

    let Some(asm) = dxc_disassemble(&plans[1].dxil, "mesh_inline_ps") else { return };
    let mut record = assert_reads_its_record_directly(&layout, &asm);
    record.rows.sort_unstable();
    assert_eq!(record.rows, pixel.iter().map(|span| u32::from(span.dst_row)).collect::<Vec<_>>(), "{asm}");
    assert_eq!(record.bytes, Some(layout.draw_record.unwrap().stride_bytes));
    assert_eq!(asm.lines().filter(|line| line.contains("call") && line.contains("@dx.op.cbufferLoadLegacy.")).count(), 4, "{asm}");
    assert!(!asm.contains("@dx.op.rawBufferLoad"), "{asm}");
    let mesh = dxc_disassemble(&plans[0].dxil, "mesh_inline_ms").unwrap();
    assert_reads_its_record_directly(&layout, &mesh);
}

#[test]
#[ignore = "requires LARP_CORPUS_DXBC_DIR and the DXIL tools; LARP_CORPUS_MESH_PASSES adds passes, one line of hashes each"]
fn corpus_mesh_passes_read_every_record_row_directly() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    pc_corpus_codegen_profile();
    let dir = PathBuf::from(std::env::var_os("LARP_CORPUS_DXBC_DIR").expect("set LARP_CORPUS_DXBC_DIR"));
    let pairs = larp_shader::emit::PC_INLINE_PAIRS;
    let mut passes: BTreeSet<Vec<u64>> = pairs.iter().flat_map(|&(ms, ps)| [vec![ms, ps], vec![ms]]).collect();
    if let Some(list) = std::env::var_os("LARP_CORPUS_MESH_PASSES") {
        passes.extend(std::fs::read_to_string(list).unwrap().lines()
            .map(|line| line.split_whitespace().map(|hash| u64::from_str_radix(hash, 16).unwrap()).collect()));
    }
    let passes: Vec<_> = passes.into_iter().collect();
    let (next, rows, engine_ids) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let check = |pass: &[u64]| {
        let name = pass.iter().map(|hash| format!("{hash:016x}")).collect::<Vec<_>>();
        let stages: Vec<_> = name.iter().map(|hash| std::fs::read(dir.join(format!("{hash}.dxbc"))).unwrap()).collect();
        let stages: Vec<&[u8]> = stages.iter().map(Vec::as_slice).collect();
        let (layout, plans) = translate_pc_linked(PcPipelineFamily::Mesh, 0, &stages).unwrap_or_else(|why| panic!("{name:?}: {why:?}"));
        let listed = matches!(*pass, [ms, ps] if pairs.contains(&(ms, ps)));
        assert_eq!(!layout.inline_cbvs.is_empty(), listed, "{name:?}");
        for binding in &layout.bindings {
            let engine = plans.iter().flat_map(|plan| &plan.source_bindings)
                .any(|source| source.location == binding.location && source.source.in_engine_table());
            let inline = matches!(binding.location, PcBindingLocation::InlineRoot { dword } if dword < 8);
            assert!(!inline || engine && binding.key.metadata.scalar_count() == 0, "{name:?} {binding:?}");
            engine_ids.fetch_add(usize::from(inline), Ordering::Relaxed);
        }
        for plan in &plans {
            let tag = format!("mesh_{}_{:?}", name.join("_"), plan.pc_stage);
            dxv_validate(&plan.dxil, &tag);
            let asm = dxc_disassemble(&plan.dxil, &tag).expect("dxc is required for this corpus test");
            rows.fetch_add(assert_reads_its_record_directly(&layout, &asm).rows.len(), Ordering::Relaxed);
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().unwrap().get() {
            scope.spawn(|| {
                while let Some(pass) = passes.get(next.fetch_add(1, Ordering::Relaxed)) {
                    check(pass);
                }
            });
        }
    });
    let (rows, engine_ids) = (rows.into_inner(), engine_ids.into_inner());
    assert!(rows != 0 && engine_ids != 0);
    println!("{} mesh passes, {rows} record rows, {engine_ids} inline ids", passes.len());
}
