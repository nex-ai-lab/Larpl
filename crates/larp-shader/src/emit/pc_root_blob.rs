//! Deterministic D3D12 Version 1.1 (`RTS0`) serializer for the Universal
//! 48-DWORD Phase 2 Native PC SM 6.6 Bindless Root Signature.
//!
//! Produces standard `DXBC`-wrapped `RTS0` bytes matching
//! `D3D12SerializeVersionedRootSignature` (`D3D_ROOT_SIGNATURE_VERSION_1_1`)
//! byte-for-byte on every platform, together with deterministic SHA-256 and
//! BLAKE3 digests so `larp-shader` and `larp-gpu::pipeline::pc_root` always
//! agree on the exact root signature identity.

use larp_shader_abi::dxbc::{Container, FourCC};
use larp_shader_abi::pc::{
    PC_STATIC_VIEW_FLAGS, PC_STATIC_VIEW_SRV_FLAGS, PC_STATIC_VIEW_SPACE, PC_STATIC_VIEW_SRVS, PC_STATIC_VIEW_UAVS,
    PcRegisterKind, PcRootParamKind, PcShaderVisibility, UNIVERSAL_PC_ROOT_DWORDS,
    UNIVERSAL_PC_ROOT_FLAGS, UNIVERSAL_PC_ROOT_PARAMS, UNIVERSAL_PC_STATIC_SAMPLER_COUNT,
    universal_static_sampler, validate_universal_root_spec,
};

use super::container;

/// `D3D_ROOT_SIGNATURE_VERSION_1_1`.
pub const RTS0_VERSION_1_1: u32 = 2;

/// `D3D12_ROOT_PARAMETER_TYPE_*` wire values in `RTS0`.
pub const RTS0_PARAM_DESCRIPTOR_TABLE: u32 = 0;
pub const RTS0_PARAM_32BIT_CONSTANTS: u32 = 1;
pub const RTS0_PARAM_CBV: u32 = 2;
pub const RTS0_PARAM_SRV: u32 = 3;
pub const RTS0_PARAM_UAV: u32 = 4;

/// `D3D12_DESCRIPTOR_RANGE_TYPE_*` wire values in `RTS0`.
pub const RTS0_RANGE_SRV: u32 = 0;
pub const RTS0_RANGE_UAV: u32 = 1;
pub const RTS0_RANGE_CBV: u32 = 2;
pub const RTS0_RANGE_SAMPLER: u32 = 3;

const RTS0_HEADER_BYTES: u32 = 24;
const RTS0_PARAM_HEADER_BYTES: u32 = 12;
const RTS0_ROOT_CBV_BYTES: u32 = 12;
const RTS0_ROOT_CONSTANTS_BYTES: u32 = 12;
const RTS0_DESCRIPTOR_TABLE_HEADER_BYTES: u32 = 8;
const RTS0_DESCRIPTOR_RANGE1_BYTES: u32 = 24;
const RTS0_STATIC_SAMPLER_BYTES: u32 = 52;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("RTS0 truncated at byte offset {offset}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Serializes the raw D3D12 Version 1.1 `RTS0` chunk payload (without the
/// surrounding `DXBC` container header) for [`UNIVERSAL_PC_ROOT_PARAMS`] and
/// the 27 canonical `TITLE_SAMPLERS` (`s0..=s26 space0`).
pub fn universal_pc_root_rts0_payload() -> Vec<u8> {
    validate_universal_root_spec().expect("frozen universal PC root spec must be valid");

    let num_params = UNIVERSAL_PC_ROOT_PARAMS.len() as u32;
    let num_samplers = UNIVERSAL_PC_STATIC_SAMPLER_COUNT as u32;

    let params_offset = RTS0_HEADER_BYTES;
    let first_payload_offset = params_offset + num_params * RTS0_PARAM_HEADER_BYTES;

    let mut payload_offsets = Vec::with_capacity(UNIVERSAL_PC_ROOT_PARAMS.len());
    let mut cursor = first_payload_offset;
    for param in &UNIVERSAL_PC_ROOT_PARAMS {
        payload_offsets.push(cursor);
        cursor += match param.kind {
            PcRootParamKind::RootCbv { .. } => RTS0_ROOT_CBV_BYTES,
            PcRootParamKind::RootConstants { .. } => RTS0_ROOT_CONSTANTS_BYTES,
            PcRootParamKind::DescriptorTableSingleUav { .. } => {
                RTS0_DESCRIPTOR_TABLE_HEADER_BYTES + RTS0_DESCRIPTOR_RANGE1_BYTES
            }
            PcRootParamKind::StaticViewTable => {
                RTS0_DESCRIPTOR_TABLE_HEADER_BYTES + 2 * RTS0_DESCRIPTOR_RANGE1_BYTES
            }
        };
    }
    let static_samplers_offset = cursor;
    let total_bytes =
        (static_samplers_offset + num_samplers * RTS0_STATIC_SAMPLER_BYTES) as usize;

    let mut out = Vec::with_capacity(total_bytes);

    // RTS0 Version 1.1 header (6 u32s = 24 bytes).
    push_u32(&mut out, RTS0_VERSION_1_1);
    push_u32(&mut out, num_params);
    push_u32(&mut out, params_offset);
    push_u32(&mut out, num_samplers);
    push_u32(&mut out, static_samplers_offset);
    push_u32(&mut out, UNIVERSAL_PC_ROOT_FLAGS);

    // Parameter headers (num_params * 12 bytes).
    for (param, &offset) in UNIVERSAL_PC_ROOT_PARAMS.iter().zip(&payload_offsets) {
        let param_type = match (param.kind, param.register_kind) {
            (PcRootParamKind::RootCbv { .. }, PcRegisterKind::Cbv) => RTS0_PARAM_CBV,
            (PcRootParamKind::RootConstants { .. }, PcRegisterKind::Cbv) => {
                RTS0_PARAM_32BIT_CONSTANTS
            }
            (PcRootParamKind::DescriptorTableSingleUav { .. }, PcRegisterKind::Uav)
            | (PcRootParamKind::StaticViewTable, PcRegisterKind::Srv) => {
                RTS0_PARAM_DESCRIPTOR_TABLE
            }
            _ => unreachable!("validated universal PC root parameter kind/register mismatch"),
        };
        push_u32(&mut out, param_type);
        push_u32(&mut out, param.visibility as u32);
        push_u32(&mut out, offset);
    }

    // Parameter payloads.
    for (param, &offset) in UNIVERSAL_PC_ROOT_PARAMS.iter().zip(&payload_offsets) {
        debug_assert_eq!(out.len(), offset as usize);
        match param.kind {
            PcRootParamKind::RootCbv { flags } => {
                push_u32(&mut out, param.shader_register);
                push_u32(&mut out, param.register_space);
                push_u32(&mut out, flags as u32);
            }
            PcRootParamKind::RootConstants { num_32bit_values } => {
                push_u32(&mut out, param.shader_register);
                push_u32(&mut out, param.register_space);
                push_u32(&mut out, num_32bit_values);
            }
            PcRootParamKind::DescriptorTableSingleUav {
                range_offset,
                flags,
                ..
            } => {
                let ranges_offset = offset + RTS0_DESCRIPTOR_TABLE_HEADER_BYTES;
                push_u32(&mut out, 1); // NumDescriptorRanges
                push_u32(&mut out, ranges_offset);
                // D3D12_DESCRIPTOR_RANGE1
                push_u32(&mut out, RTS0_RANGE_UAV);
                push_u32(&mut out, 1); // NumDescriptors
                push_u32(&mut out, param.shader_register);
                push_u32(&mut out, param.register_space);
                push_u32(&mut out, flags as u32);
                push_u32(&mut out, range_offset);
            }
            PcRootParamKind::StaticViewTable => {
                push_u32(&mut out, 2);
                push_u32(&mut out, offset + RTS0_DESCRIPTOR_TABLE_HEADER_BYTES);
                for (kind, count, start, flags) in [
                    (RTS0_RANGE_SRV, PC_STATIC_VIEW_SRVS, 0, PC_STATIC_VIEW_SRV_FLAGS),
                    (RTS0_RANGE_UAV, PC_STATIC_VIEW_UAVS, PC_STATIC_VIEW_SRVS, PC_STATIC_VIEW_FLAGS),
                ] {
                    for word in [kind, count, 0, PC_STATIC_VIEW_SPACE, flags, start] {
                        push_u32(&mut out, word);
                    }
                }
            }
        }
    }

    // Static samplers (27 * 52 bytes = 1,404 bytes) in canonical TITLE_SAMPLERS order.
    debug_assert_eq!(out.len(), static_samplers_offset as usize);
    for idx in 0..UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        let s = universal_static_sampler(idx).expect("static sampler index in bounds");
        for w in s.words {
            push_u32(&mut out, w);
        }
        push_u32(&mut out, s.shader_register);
        push_u32(&mut out, s.register_space);
        push_u32(&mut out, s.visibility as u32);
    }

    debug_assert_eq!(out.len(), total_bytes);
    out
}

/// Serializes the universal 48-DWORD PC root signature into a standard D3D12
/// `DXBC`-wrapped Version 1.1 `RTS0` blob ready for `ID3D12Device::CreateRootSignature`.
pub fn universal_pc_root_blob() -> Vec<u8> {
    let rts0 = universal_pc_root_rts0_payload();
    container::build(&[(b"RTS0", &rts0)])
}

/// Alias for [`universal_pc_root_blob`] matching the Lane 6 handoff naming.
pub fn build_universal_pc_root_blob() -> Vec<u8> {
    universal_pc_root_blob()
}

/// Deterministic SHA-256 digest of [`universal_pc_root_blob`].
pub fn universal_pc_root_blob_sha256() -> [u8; 32] {
    sha256(&universal_pc_root_blob())
}

/// Deterministic BLAKE3 digest of [`universal_pc_root_blob`].
pub fn universal_pc_root_blob_blake3() -> [u8; 32] {
    *blake3::hash(&universal_pc_root_blob()).as_bytes()
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external dependencies).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    };

    let (full_blocks, rem) = data.as_chunks::<64>();
    for block in full_blocks {
        compress(&mut state, block);
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_blocks = if rem.len() < 56 { 1 } else { 2 };
    let len_at = tail_blocks * 64 - 8;
    tail[len_at..len_at + 8].copy_from_slice(&bit_len.to_be_bytes());
    for block in tail[..tail_blocks * 64].as_chunks::<64>().0 {
        compress(&mut state, block);
    }

    let mut out = [0u8; 32];
    for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *dst = word.to_be_bytes();
    }
    out
}

/// Parsed descriptor range inside a Version 1.1 `RTS0` descriptor table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedRts0Range {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors: u32,
}

/// Parsed parameter entry inside a Version 1.1 `RTS0` root signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedRts0Param {
    DescriptorTable {
        visibility: u32,
        ranges: Vec<ParsedRts0Range>,
    },
    Constants {
        visibility: u32,
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Descriptor {
        param_type: u32,
        visibility: u32,
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
}

impl ParsedRts0Param {
    /// D3D12 root signature cost in 32-bit DWORDs.
    pub fn dwords(&self) -> u32 {
        match self {
            Self::DescriptorTable { .. } => 1,
            Self::Constants {
                num_32bit_values, ..
            } => *num_32bit_values,
            Self::Descriptor { .. } => 2,
        }
    }

    pub fn visibility(&self) -> u32 {
        match self {
            Self::DescriptorTable { visibility, .. }
            | Self::Constants { visibility, .. }
            | Self::Descriptor { visibility, .. } => *visibility,
        }
    }
}

/// Parsed static sampler inside a Version 1.1 `RTS0` root signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedRts0StaticSampler {
    pub words: [u32; 10],
    pub shader_register: u32,
    pub register_space: u32,
    pub visibility: u32,
}

/// Parsed D3D12 Version 1.1 `RTS0` root signature blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedRts0 {
    pub version: u32,
    pub flags: u32,
    pub params: Vec<ParsedRts0Param>,
    pub static_samplers: Vec<ParsedRts0StaticSampler>,
    pub total_dwords: u32,
}

/// Parses and validates a `DXBC`-wrapped D3D12 Version 1.1 `RTS0` root signature blob.
pub fn parse_rts0_v1_1(blob: &[u8]) -> Result<ParsedRts0, String> {
    if blob.len() < 32 {
        return Err("root signature blob smaller than DXBC header".to_owned());
    }
    let expected_digest = container::hash(&blob[20..]);
    if blob[4..20] != expected_digest {
        return Err("DXBC container digest mismatch on RTS0 blob".to_owned());
    }
    let parsed_container = Container::parse(blob).map_err(|e| format!("invalid DXBC container: {e}"))?;
    let part = parsed_container
        .part(FourCC::RTS0)
        .ok_or_else(|| "DXBC container missing RTS0 part".to_owned())?;
    let data = part.data;

    let version = read_u32(data, 0)?;
    if version != RTS0_VERSION_1_1 {
        return Err(format!("expected RTS0 version 1.1 (2), got {version}"));
    }
    let num_params = read_u32(data, 4)? as usize;
    let params_offset = read_u32(data, 8)? as usize;
    let num_samplers = read_u32(data, 12)? as usize;
    let samplers_offset = read_u32(data, 16)? as usize;
    let flags = read_u32(data, 20)?;

    let mut params = Vec::with_capacity(num_params);
    let mut total_dwords = 0u32;
    for i in 0..num_params {
        let hdr = params_offset + i * (RTS0_PARAM_HEADER_BYTES as usize);
        let param_type = read_u32(data, hdr)?;
        let visibility = read_u32(data, hdr + 4)?;
        let payload = read_u32(data, hdr + 8)? as usize;
        let param = match param_type {
            RTS0_PARAM_DESCRIPTOR_TABLE => {
                let num_ranges = read_u32(data, payload)? as usize;
                let ranges_off = read_u32(data, payload + 4)? as usize;
                let mut ranges = Vec::with_capacity(num_ranges);
                for r in 0..num_ranges {
                    let ro = ranges_off + r * (RTS0_DESCRIPTOR_RANGE1_BYTES as usize);
                    ranges.push(ParsedRts0Range {
                        range_type: read_u32(data, ro)?,
                        num_descriptors: read_u32(data, ro + 4)?,
                        base_shader_register: read_u32(data, ro + 8)?,
                        register_space: read_u32(data, ro + 12)?,
                        flags: read_u32(data, ro + 16)?,
                        offset_in_descriptors: read_u32(data, ro + 20)?,
                    });
                }
                ParsedRts0Param::DescriptorTable { visibility, ranges }
            }
            RTS0_PARAM_32BIT_CONSTANTS => ParsedRts0Param::Constants {
                visibility,
                shader_register: read_u32(data, payload)?,
                register_space: read_u32(data, payload + 4)?,
                num_32bit_values: read_u32(data, payload + 8)?,
            },
            RTS0_PARAM_CBV | RTS0_PARAM_SRV | RTS0_PARAM_UAV => ParsedRts0Param::Descriptor {
                param_type,
                visibility,
                shader_register: read_u32(data, payload)?,
                register_space: read_u32(data, payload + 4)?,
                flags: read_u32(data, payload + 8)?,
            },
            other => return Err(format!("unknown RTS0 parameter type {other}")),
        };
        total_dwords = total_dwords.saturating_add(param.dwords());
        params.push(param);
    }

    let mut static_samplers = Vec::with_capacity(num_samplers);
    for i in 0..num_samplers {
        let so = samplers_offset + i * (RTS0_STATIC_SAMPLER_BYTES as usize);
        let mut words = [0u32; 10];
        for (k, slot) in words.iter_mut().enumerate() {
            *slot = read_u32(data, so + k * 4)?;
        }
        static_samplers.push(ParsedRts0StaticSampler {
            words,
            shader_register: read_u32(data, so + 40)?,
            register_space: read_u32(data, so + 44)?,
            visibility: read_u32(data, so + 48)?,
        });
    }

    Ok(ParsedRts0 {
        version,
        flags,
        params,
        static_samplers,
        total_dwords,
    })
}

/// Validates that a serialized `RTS0` blob matches the exact frozen 48-DWORD
/// universal PC root signature contract in `larp_shader_abi::pc`.
pub fn validate_universal_pc_root_blob(blob: &[u8]) -> Result<ParsedRts0, String> {
    let parsed = parse_rts0_v1_1(blob)?;
    if parsed.flags != UNIVERSAL_PC_ROOT_FLAGS {
        return Err(format!(
            "unexpected flags {:#x} (expected {:#x})",
            parsed.flags, UNIVERSAL_PC_ROOT_FLAGS
        ));
    }
    if parsed.total_dwords != UNIVERSAL_PC_ROOT_DWORDS {
        return Err(format!(
            "unexpected total DWORDs {} (expected {})",
            parsed.total_dwords, UNIVERSAL_PC_ROOT_DWORDS
        ));
    }
    if parsed.params.len() != UNIVERSAL_PC_ROOT_PARAMS.len() {
        return Err(format!(
            "unexpected parameter count {} (expected {})",
            parsed.params.len(),
            UNIVERSAL_PC_ROOT_PARAMS.len()
        ));
    }
    for (idx, (actual, spec)) in parsed
        .params
        .iter()
        .zip(UNIVERSAL_PC_ROOT_PARAMS.iter())
        .enumerate()
    {
        if actual.visibility() != PcShaderVisibility::All as u32 {
            return Err(format!("ordinal {idx}: visibility must be ALL (0)"));
        }
        match (actual, spec.kind) {
            (
                ParsedRts0Param::Descriptor {
                    param_type,
                    shader_register,
                    register_space,
                    flags,
                    ..
                },
                PcRootParamKind::RootCbv { flags: exp_flags },
            ) => {
                if *param_type != RTS0_PARAM_CBV
                    || *shader_register != spec.shader_register
                    || *register_space != spec.register_space
                    || *flags != exp_flags as u32
                {
                    return Err(format!("ordinal {idx}: RootCbv mismatch"));
                }
            }
            (
                ParsedRts0Param::Constants {
                    shader_register,
                    register_space,
                    num_32bit_values,
                    ..
                },
                PcRootParamKind::RootConstants {
                    num_32bit_values: exp_n,
                },
            ) => {
                if *shader_register != spec.shader_register
                    || *register_space != spec.register_space
                    || *num_32bit_values != exp_n
                {
                    return Err(format!("ordinal {idx}: RootConstants mismatch"));
                }
            }
            (
                ParsedRts0Param::DescriptorTable { ranges, .. },
                PcRootParamKind::DescriptorTableSingleUav {
                    range_offset,
                    flags: exp_flags,
                    ..
                },
            ) => {
                if ranges.len() != 1 {
                    return Err(format!("ordinal {idx}: expected 1 UAV descriptor range"));
                }
                let r = ranges[0];
                if r.range_type != RTS0_RANGE_UAV
                    || r.num_descriptors != 1
                    || r.base_shader_register != spec.shader_register
                    || r.register_space != spec.register_space
                    || r.flags != exp_flags as u32
                    || r.offset_in_descriptors != range_offset
                {
                    return Err(format!("ordinal {idx}: UAV descriptor range mismatch"));
                }
            }
            (ParsedRts0Param::DescriptorTable { ranges, .. }, PcRootParamKind::StaticViewTable) => {
                let expected = [
                    (RTS0_RANGE_SRV, PC_STATIC_VIEW_SRVS, 0, PC_STATIC_VIEW_SRV_FLAGS),
                    (RTS0_RANGE_UAV, PC_STATIC_VIEW_UAVS, PC_STATIC_VIEW_SRVS, PC_STATIC_VIEW_FLAGS),
                ];
                if ranges.len() != expected.len() || ranges.iter().zip(expected).any(|(r, (kind, count, start, flags))| {
                    r.range_type != kind || r.num_descriptors != count || r.base_shader_register != 0
                        || r.register_space != PC_STATIC_VIEW_SPACE || r.flags != flags
                        || r.offset_in_descriptors != start
                }) {
                    return Err(format!("ordinal {idx}: static descriptor ranges mismatch"));
                }
            }
            _ => return Err(format!("ordinal {idx}: parameter kind mismatch")),
        }
    }
    if parsed.static_samplers.len() != UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        return Err(format!(
            "unexpected static sampler count {} (expected {})",
            parsed.static_samplers.len(),
            UNIVERSAL_PC_STATIC_SAMPLER_COUNT
        ));
    }
    for (idx, actual) in parsed.static_samplers.iter().enumerate() {
        let exp = universal_static_sampler(idx).expect("index in bounds");
        if actual.words != exp.words
            || actual.shader_register != exp.shader_register
            || actual.register_space != exp.register_space
            || actual.visibility != exp.visibility as u32
        {
            return Err(format!("static sampler s{idx} mismatch"));
        }
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256(b""),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55,
            ]
        );
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn universal_root_blob_roundtrips_and_is_deterministic() {
        let a = universal_pc_root_blob();
        let b = build_universal_pc_root_blob();
        assert_eq!(a, b);
        assert_eq!(universal_pc_root_blob_sha256(), sha256(&a));
        let parsed = validate_universal_pc_root_blob(&a).expect("valid universal root blob");
        assert_eq!(sha256(&a), larp_shader_abi::pc::UNIVERSAL_PC_ROOT_BLOB_SHA256);
        assert_eq!(parsed.total_dwords, 48);
        assert_eq!(parsed.params.len(), 19);
        assert_eq!(parsed.static_samplers.len(), 27);
    }
}
