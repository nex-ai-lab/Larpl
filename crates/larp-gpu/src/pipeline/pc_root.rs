//! Single canonical 48-DWORD Phase 2 Native PC SM 6.6 Bindless Root Signature,
//! device admission, zero-GS rect command signature, explicit [`PcPassPipelineMeta`],
//! and RR sibling schema parity validation.
//!
//! Zero dependency on `larp-shader` so `larp-gpu --no-default-features` and the
//! `native_vi_runtime` cdylib build cleanly with compile-time canonical SHA-256
//! parity, while `feature = "runtime-shader-compiler"` additionally asserts exact
//! byte-for-byte parity with `larp_shader::emit::universal_pc_root_blob()`.

#![allow(dead_code)] // Cut 1 Lane 6 -> Lane 7 (draw.rs) handoff surface

use std::fmt;
use std::sync::OnceLock;

use larp_shader_abi::dxbc::{Container, FourCC};
use larp_shader_abi::emit::container::hash as dxbc_hash;
use larp_shader_abi::emit::layout::{
    LAYER_CONSTANTS_REGISTER, LAYER_CONSTANTS_SPACE, RECT_DRAW_DWORDS, RECT_DRAW_REGISTER,
    RECT_DRAW_SPACE, SAMPLER_SPACE,
};
use larp_shader_abi::emit::sites::{NVAPI_REGISTER, NVAPI_SPACE};
use larp_shader_abi::pc::{
    PC_STATIC_VIEW_COUNT, PC_STATIC_VIEW_FLAGS, PC_STATIC_VIEW_SRV_FLAGS, PC_STATIC_VIEW_SPACE, PC_STATIC_VIEW_SRVS, PC_STATIC_VIEW_UAVS,
    PcStaticView, pc_static_view_slot, pc_uses_static_views,
    PC_ABI_DIGEST, PC_ABI_VERSION, PC_CBV_ALIGNMENT_BYTES, PC_CBV_MAX_BYTES, PC_INLINE_ID_SLOTS,
    PC_MIN_SHADER_MODEL_MAJOR, PC_MIN_SHADER_MODEL_MINOR, PC_PASS_ID_BLOCK_MAX_ROWS,
    PC_SAMPLER_HEAP_CAPACITY, PC_SLOT_NVAPI_OP98_MARKER_UAV, PC_VIEW_HEAP_CAPACITY,
    PcAccessFlags, PcArrayBindingRange, PcBindingLocation, PcBindingSourceDesc, PcCbvBank, PcCbvBankSource, PcCbvBankSpan,
    PcInlineCbv,
    PcMaterialHeader, PcPassAccessSummary, PcPassBinding, PcResourceAccess, PcPassCbvWordDesc, PcPassCbvWordKind, PcPassLayout, PcPipelineFamily, PcRegisterKind, PcRootOrdinal, PcRootParamKind, PcStage,
    PcSharedProducerKey, UNIVERSAL_PC_ROOT_FLAGS, UNIVERSAL_PC_ROOT_PARAMS,
    UNIVERSAL_PC_STATIC_SAMPLER_COUNT, universal_static_sampler, validate_universal_root_spec,
};
use windows::Win32::Graphics::Direct3D12::*;

/// Exact serialized byte length of the universal 48-DWORD PC root signature (`DXBC` + `RTS0`).
pub const UNIVERSAL_PC_ROOT_BLOB_LEN: usize = 1_992;

/// Frozen canonical SHA-256 digest of the universal 48-DWORD PC root signature blob,
/// bit-for-bit identical to `larp_shader::emit::universal_pc_root_blob_sha256()` and
/// Microsoft `dxc -T rootsig_1_1`.
pub use larp_shader_abi::pc::UNIVERSAL_PC_ROOT_BLOB_SHA256;

/// Universal PC root parameter ordinal for `AUTO_ZERO_GS` rect draw constants (`b0 space51`, 4 DW).
pub const PC_RECT_DRAW_ROOT_ORDINAL: u32 = PcRootOrdinal::RectDrawConstants as u32;

/// Universal PC root parameter ordinal for HDR layer constants (`b13 space50`, 2 DW CBV).
pub const PC_HDR_LAYER_ROOT_ORDINAL: u32 = PcRootOrdinal::HdrLayerCbv as u32;

/// Universal PC root parameter ordinal for the fixed NVAPI op98 marker UAV (`u127 space99`, 1 DW).
pub const PC_NVAPI_OP98_ROOT_ORDINAL: u32 = PcRootOrdinal::NvapiOp98MarkerUav as u32;

pub(crate) const PC_BANK_PARAMS: u64 = {
    let mut params = 0;
    let mut at = 0;
    while at < PcCbvBank::ALL.len() {
        params |= 1 << PcCbvBank::ALL[at].ordinal() as u32;
        at += 1;
    }
    params
};

const RTS0_VERSION_1_1: u32 = 2;
const RTS0_PARAM_DESCRIPTOR_TABLE: u32 = 0;
const RTS0_PARAM_32BIT_CONSTANTS: u32 = 1;
const RTS0_PARAM_CBV: u32 = 2;
const RTS0_RANGE_SRV: u32 = 0;
const RTS0_RANGE_UAV: u32 = 1;

const RTS0_HEADER_BYTES: u32 = 24;
const RTS0_PARAM_HEADER_BYTES: u32 = 12;
const RTS0_ROOT_CBV_BYTES: u32 = 12;
const RTS0_ROOT_CONSTANTS_BYTES: u32 = 12;
const RTS0_DESCRIPTOR_TABLE_HEADER_BYTES: u32 = 8;
const RTS0_DESCRIPTOR_RANGE1_BYTES: u32 = 24;
const RTS0_STATIC_SAMPLER_BYTES: u32 = 52;

/// `D3D_SHADER_MODEL_6_6` wire value (`0x66`).
pub const PC_MIN_D3D_SHADER_MODEL: u32 = 0x66;
/// `D3D12_RESOURCE_BINDING_TIER_3` wire value (`3`).
pub const PC_MIN_RESOURCE_BINDING_TIER: u32 = 3;

/// Errors raised while serializing, verifying, or creating the universal PC root or pipeline metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PcRootError {
    InvalidRootSpec(String),
    BlobLengthMismatch { actual: usize, expected: usize },
    BlobDigestMismatch { actual: [u8; 32], expected: [u8; 32] },
    CompilerBlobParityMismatch,
    AbiVersionMismatch { actual: u32, expected: u32 },
    InvalidCbvSpan { bank: PcCbvBank, byte_offset: u32, byte_len: u32 },
    InlineIdOverflow { actual: u8, max: usize },
    PassBlockRowOverflow { actual: u32, max: u32 },
    D3dCreateRootFailed(String),
    AdmissionFailed(PcAdmissionError),
    CompilerMetadata(String),
}

impl fmt::Display for PcRootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRootSpec(why) => write!(f, "invalid universal PC root spec: {why}"),
            Self::BlobLengthMismatch { actual, expected } => {
                write!(f, "universal PC root blob length {actual} != expected {expected}")
            }
            Self::BlobDigestMismatch { actual, expected } => write!(
                f,
                "universal PC root blob SHA-256 mismatch: got {:02x?}, expected {:02x?}",
                &actual[..8],
                &expected[..8]
            ),
            Self::CompilerBlobParityMismatch => {
                write!(f, "larp-gpu universal PC root blob differs from larp-shader compiler blob")
            }
            Self::AbiVersionMismatch { actual, expected } => {
                write!(f, "PC ABI version {actual} != expected {expected}")
            }
            Self::InvalidCbvSpan { bank, byte_offset, byte_len } => write!(
                f,
                "invalid CBV span for {bank:?}: offset={byte_offset}, len={byte_len} (max {PC_CBV_MAX_BYTES}, align {PC_CBV_ALIGNMENT_BYTES})"
            ),
            Self::InlineIdOverflow { actual, max } => {
                write!(f, "inline ID count {actual} exceeds max {max}")
            }
            Self::CompilerMetadata(why) => write!(f, "invalid PC compiler routing metadata: {why}"),
            Self::PassBlockRowOverflow { actual, max } => {
                write!(f, "b5 pass block rows {actual} exceeds max {max}")
            }
            Self::D3dCreateRootFailed(err) => write!(f, "CreateRootSignature failed: {err}"),
            Self::AdmissionFailed(err) => write!(f, "PC bindless device admission failed: {err}"),
        }
    }
}

impl std::error::Error for PcRootError {}

/// Device capability snapshot checked before enabling Phase 2 Native PC SM 6.6 Bindless mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcDeviceCaps {
    /// Highest supported `D3D_SHADER_MODEL` raw value (`0x66` = SM 6.6).
    pub highest_shader_model: u32,
    /// `D3D12_RESOURCE_BINDING_TIER` raw value (`3` = Tier 3).
    pub resource_binding_tier: u32,
    /// Device supports `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`.
    pub cbv_srv_uav_heap_directly_indexed: bool,
    /// Device supports `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
    pub sampler_heap_directly_indexed: bool,
    /// Maximum CBV/SRV/UAV descriptors in one shader-visible heap (`>= 1_000_000` required).
    pub max_cbv_srv_uav_heap_descriptors: u32,
    /// Maximum sampler descriptors in one shader-visible heap (`>= 2_048` required).
    pub max_sampler_heap_descriptors: u32,
    /// `D3D12_MESH_SHADER_TIER` raw value (`0` = not supported).
    pub mesh_shader_tier: u32,
}

impl PcDeviceCaps {
    /// Canonical device feature policy bitmask folded into PC shader/PSO cache keys so
    /// blobs never alias across incompatible feature sets.
    pub const fn feature_policy_bits(self, nvapi_op98: bool, native_16bit: bool, wave32: bool) -> u64 {
        let sm_bits = (self.highest_shader_model & 0xff) as u64;
        let tier_bits = ((self.resource_binding_tier & 0xf) as u64) << 8;
        let mesh_bits = ((self.mesh_shader_tier & 0xf) as u64) << 12;
        let flags = ((self.cbv_srv_uav_heap_directly_indexed as u64) << 16)
            | ((self.sampler_heap_directly_indexed as u64) << 17)
            | ((nvapi_op98 as u64) << 18)
            | ((native_16bit as u64) << 19)
            | ((wave32 as u64) << 20);
        sm_bits | tier_bits | mesh_bits | flags
    }
}

/// Reason a D3D12 device was refused for Phase 2 Native PC SM 6.6 Bindless admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcAdmissionError {
    ShaderModelTooLow { actual: u32, required: u32 },
    BindingTierTooLow { actual: u32, required: u32 },
    MissingCbvSrvUavDirectIndexing,
    MissingSamplerDirectIndexing,
    ViewHeapTooSmall { actual: u32, required: u32 },
    SamplerHeapTooSmall { actual: u32, required: u32 },
}

impl fmt::Display for PcAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShaderModelTooLow { actual, required } => {
                write!(f, "highest shader model 0x{actual:02x} < required 0x{required:02x} (SM 6.6)")
            }
            Self::BindingTierTooLow { actual, required } => {
                write!(f, "resource binding tier {actual} < required Tier {required}")
            }
            Self::MissingCbvSrvUavDirectIndexing => {
                write!(f, "device lacks CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED support")
            }
            Self::MissingSamplerDirectIndexing => {
                write!(f, "device lacks SAMPLER_HEAP_DIRECTLY_INDEXED support")
            }
            Self::ViewHeapTooSmall { actual, required } => {
                write!(f, "max view descriptor heap capacity {actual} < required {required}")
            }
            Self::SamplerHeapTooSmall { actual, required } => {
                write!(f, "max sampler descriptor heap capacity {actual} < required {required}")
            }
        }
    }
}

impl std::error::Error for PcAdmissionError {}

/// Pure admission gate enforcing all Phase 2 Native PC SM 6.6 Bindless requirements:
/// SM >= 6.6, Resource Binding Tier 3, direct resource + sampler heap indexing,
/// view heap capacity >= 1,000,000, and sampler heap capacity >= 2,048.
pub const fn admit_pc_bindless_device(caps: PcDeviceCaps) -> Result<(), PcAdmissionError> {
    if caps.highest_shader_model < PC_MIN_D3D_SHADER_MODEL {
        return Err(PcAdmissionError::ShaderModelTooLow {
            actual: caps.highest_shader_model,
            required: PC_MIN_D3D_SHADER_MODEL,
        });
    }
    if caps.resource_binding_tier < PC_MIN_RESOURCE_BINDING_TIER {
        return Err(PcAdmissionError::BindingTierTooLow {
            actual: caps.resource_binding_tier,
            required: PC_MIN_RESOURCE_BINDING_TIER,
        });
    }
    if !caps.cbv_srv_uav_heap_directly_indexed {
        return Err(PcAdmissionError::MissingCbvSrvUavDirectIndexing);
    }
    if !caps.sampler_heap_directly_indexed {
        return Err(PcAdmissionError::MissingSamplerDirectIndexing);
    }
    if caps.max_cbv_srv_uav_heap_descriptors < PC_VIEW_HEAP_CAPACITY {
        return Err(PcAdmissionError::ViewHeapTooSmall {
            actual: caps.max_cbv_srv_uav_heap_descriptors,
            required: PC_VIEW_HEAP_CAPACITY,
        });
    }
    if caps.max_sampler_heap_descriptors < PC_SAMPLER_HEAP_CAPACITY {
        return Err(PcAdmissionError::SamplerHeapTooSmall {
            actual: caps.max_sampler_heap_descriptors,
            required: PC_SAMPLER_HEAP_CAPACITY,
        });
    }
    Ok(())
}

fn reported_heap_limits(device: &ID3D12Device) -> Option<D3D12_FEATURE_DATA_D3D12_OPTIONS19> {
    let mut options19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: `options19` is a properly sized D3D12 feature query struct; older runtimes
    // return E_INVALIDARG which we handle gracefully via Tier-3 architectural minimums.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut options19).cast(),
            size_of_val(&options19) as u32,
        )
    }
    .ok()?;
    Some(options19)
}

/// Queries live D3D12 device capabilities for PC bindless admission.
pub(crate) fn query_pc_device_caps(device: &ID3D12Device) -> Result<PcDeviceCaps, PcRootError> {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: `model` is a properly sized D3D12 feature query struct.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
            .map_err(|e| PcRootError::D3dCreateRootFailed(format!("SHADER_MODEL query: {e}")))?;
    }

    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: `options` is a properly sized D3D12 feature query struct.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .map_err(|e| PcRootError::D3dCreateRootFailed(format!("D3D12_OPTIONS query: {e}")))?;
    }

    let mut options7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: `options7` is a properly sized D3D12 feature query struct.
    let mesh_tier = if unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options7).cast(),
                size_of_val(&options7) as u32,
            )
            .is_ok()
    } {
        options7.MeshShaderTier.0 as u32
    } else {
        0
    };

    let highest_shader_model = model.HighestShaderModel.0 as u32;
    let resource_binding_tier = options.ResourceBindingTier.0 as u32;

    // D3D12 spec: SM 6.6 + Resource Binding Tier 3 guarantees both direct-indexed heap flags
    // and >= 1,000,000 view / 2,048 sampler descriptors on a shader-visible heap.
    // Query D3D12_OPTIONS19 when supported by Agility SDK for exact hardware heap ceilings.
    let mut max_view_heap = if resource_binding_tier >= PC_MIN_RESOURCE_BINDING_TIER {
        PC_VIEW_HEAP_CAPACITY
    } else {
        0
    };
    let mut max_sampler_heap = if resource_binding_tier >= PC_MIN_RESOURCE_BINDING_TIER {
        PC_SAMPLER_HEAP_CAPACITY
    } else {
        0
    };
    if let Some(options19) = reported_heap_limits(device) {
        if options19.MaxViewDescriptorHeapSize > 0 {
            max_view_heap = options19.MaxViewDescriptorHeapSize;
        }
        if options19.MaxSamplerDescriptorHeapSize > 0 {
            max_sampler_heap = options19.MaxSamplerDescriptorHeapSize;
        }
    }

    let direct_indexed = highest_shader_model >= PC_MIN_D3D_SHADER_MODEL
        && resource_binding_tier >= PC_MIN_RESOURCE_BINDING_TIER;

    Ok(PcDeviceCaps {
        highest_shader_model,
        resource_binding_tier,
        cbv_srv_uav_heap_directly_indexed: direct_indexed,
        sampler_heap_directly_indexed: direct_indexed,
        max_cbv_srv_uav_heap_descriptors: max_view_heap,
        max_sampler_heap_descriptors: max_sampler_heap,
        mesh_shader_tier: mesh_tier,
    })
}

/// Checks device admission and returns the verified [`PcDeviceCaps`] on success.
pub(crate) fn check_pc_bindless_admission(device: &ID3D12Device) -> Result<PcDeviceCaps, PcRootError> {
    let caps = query_pc_device_caps(device)?;
    admit_pc_bindless_device(caps).map_err(PcRootError::AdmissionFailed)?;
    Ok(caps)
}

#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external dependencies; works in `--no-default-features`).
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
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let rem = data.len() % 64;
    let pad_len = if rem < 56 { 64 - rem } else { 128 - rem };
    let mut padded = Vec::with_capacity(data.len() + pad_len);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(padded.len() + pad_len - 9, 0);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (chunk, word) in out.chunks_exact_mut(4).zip(h) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn build_dxbc_container(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let table = 0x20 + 4;
    let total = table + 8 + payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(table as u32).to_le_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let digest = dxbc_hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

/// Serializes the raw D3D12 Version 1.1 `RTS0` chunk payload for the canonical 48-DWORD
/// universal PC root signature (`UNIVERSAL_PC_ROOT_PARAMS` + 27 `TITLE_SAMPLERS`).
pub fn serialize_universal_pc_root_rts0() -> Result<Vec<u8>, PcRootError> {
    validate_universal_root_spec().map_err(|e| PcRootError::InvalidRootSpec(format!("{e:?}")))?;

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
    let total_bytes = (static_samplers_offset + num_samplers * RTS0_STATIC_SAMPLER_BYTES) as usize;

    let mut out = Vec::with_capacity(total_bytes);
    push_u32(&mut out, RTS0_VERSION_1_1);
    push_u32(&mut out, num_params);
    push_u32(&mut out, params_offset);
    push_u32(&mut out, num_samplers);
    push_u32(&mut out, static_samplers_offset);
    push_u32(&mut out, UNIVERSAL_PC_ROOT_FLAGS);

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
            _ => {
                return Err(PcRootError::InvalidRootSpec(format!(
                    "ordinal {:?}: unsupported kind/register pair",
                    param.ordinal
                )));
            }
        };
        push_u32(&mut out, param_type);
        push_u32(&mut out, param.visibility as u32);
        push_u32(&mut out, offset);
    }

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
                fixed_heap_slot,
            } => {
                if fixed_heap_slot != PC_SLOT_NVAPI_OP98_MARKER_UAV {
                    return Err(PcRootError::InvalidRootSpec(format!(
                        "NVAPI op98 marker slot {fixed_heap_slot} != {PC_SLOT_NVAPI_OP98_MARKER_UAV}"
                    )));
                }
                let ranges_offset = offset + RTS0_DESCRIPTOR_TABLE_HEADER_BYTES;
                push_u32(&mut out, 1);
                push_u32(&mut out, ranges_offset);
                push_u32(&mut out, RTS0_RANGE_UAV);
                push_u32(&mut out, 1);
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

    debug_assert_eq!(out.len(), static_samplers_offset as usize);
    for idx in 0..UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        let s = universal_static_sampler(idx).ok_or_else(|| {
            PcRootError::InvalidRootSpec(format!("missing static sampler at index {idx}"))
        })?;
        for w in s.words {
            push_u32(&mut out, w);
        }
        push_u32(&mut out, s.shader_register);
        push_u32(&mut out, s.register_space);
        push_u32(&mut out, s.visibility as u32);
    }

    debug_assert_eq!(out.len(), total_bytes);
    Ok(out)
}

/// Builds and strictly validates the canonical 1,992-byte `DXBC`-wrapped `RTS0` v1.1 blob
/// for the universal 48-DWORD PC root signature.
pub fn build_universal_pc_root_blob() -> Result<Vec<u8>, PcRootError> {
    let rts0 = serialize_universal_pc_root_rts0()?;
    let blob = build_dxbc_container(b"RTS0", &rts0);
    verify_universal_pc_root_blob(&blob)?;
    Ok(blob)
}

/// Verifies that `bytes` is bit-for-bit identical to the canonical 1,992-byte universal
/// 48-DWORD PC root blob, plus direct parity against
/// `larp_shader::emit::universal_pc_root_blob()` when `runtime-shader-compiler` is active.
pub fn verify_universal_pc_root_blob(bytes: &[u8]) -> Result<[u8; 32], PcRootError> {
    if bytes.len() != UNIVERSAL_PC_ROOT_BLOB_LEN {
        return Err(PcRootError::BlobLengthMismatch {
            actual: bytes.len(),
            expected: UNIVERSAL_PC_ROOT_BLOB_LEN,
        });
    }
    let digest = sha256(bytes);
    if digest != UNIVERSAL_PC_ROOT_BLOB_SHA256 {
        return Err(PcRootError::BlobDigestMismatch {
            actual: digest,
            expected: UNIVERSAL_PC_ROOT_BLOB_SHA256,
        });
    }
    #[cfg(feature = "runtime-shader-compiler")]
    {
        let compiler_blob = larp_shader::emit::universal_pc_root_blob();
        let compiler_sha = larp_shader::emit::universal_pc_root_blob_sha256();
        if bytes != compiler_blob.as_slice() || digest != compiler_sha {
            return Err(PcRootError::CompilerBlobParityMismatch);
        }
    }
    Ok(digest)
}

/// Returns the cached, verified 1,992-byte universal 48-DWORD PC root signature blob.
pub fn universal_pc_root_blob() -> &'static [u8] {
    static BLOB: OnceLock<Vec<u8>> = OnceLock::new();
    BLOB.get_or_init(|| {
        build_universal_pc_root_blob()
            .expect("frozen universal 48-DWORD PC root blob must build and pass SHA-256 parity")
    })
}

/// Returns the verified SHA-256 digest of [`universal_pc_root_blob`].
pub fn universal_pc_root_blob_sha256() -> [u8; 32] {
    let digest = sha256(universal_pc_root_blob());
    debug_assert_eq!(digest, UNIVERSAL_PC_ROOT_BLOB_SHA256);
    digest
}

/// Returns the BLAKE3 digest of [`universal_pc_root_blob`].
pub fn universal_pc_root_blob_blake3() -> [u8; 32] {
    *blake3::hash(universal_pc_root_blob()).as_bytes()
}

/// Interns and returns the single canonical 48-DWORD universal PC `ID3D12RootSignature`
/// for `device` via `pipeline::roots` (zero per-PSO root fallback).
pub(crate) fn universal_pc_root(device: &ID3D12Device) -> Result<ID3D12RootSignature, PcRootError> {
    let blob = universal_pc_root_blob();
    verify_universal_pc_root_blob(blob)?;
    super::roots::get_universal_pc(device, blob)
        .map_err(|e| PcRootError::D3dCreateRootFailed(e.to_string()))
}

/// Builds the indirect argument descriptors for `AUTO_ZERO_GS` `RectMode::MeshShader`
/// targeting universal PC root **ordinal 7 (`b0 space51`)**.
pub(crate) fn pc_rect_mesh_command_signature_args() -> [D3D12_INDIRECT_ARGUMENT_DESC; 2] {
    [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: PC_RECT_DRAW_ROOT_ORDINAL,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: RECT_DRAW_DWORDS,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        },
    ]
}

/// Creates the `AUTO_ZERO_GS` rect mesh `ID3D12CommandSignature` bound to the universal
/// PC root signature at **ordinal 7 (`b0 space51`)**.
pub(crate) fn create_pc_rect_mesh_signature(
    device: &ID3D12Device,
    universal_root: &ID3D12RootSignature,
) -> Option<ID3D12CommandSignature> {
    super::host::create_rect_mesh_signature(device, universal_root, PC_RECT_DRAW_ROOT_ORDINAL)
}

fn binding_kind(key: &PcSharedProducerKey) -> Option<crate::pc_bindless::ViewKind> {
    use crate::pc_bindless::ViewKind;
    use larp_shader_abi::pc::{PcComponentType, PcResourceAccess, PcResourceShape, PcTypedView, PcViewKind};
    let class = match (key.shape, key.access) {
        (PcResourceShape::BufferRaw, PcResourceAccess::ReadOnly) => PcViewKind::RawSrv,
        (PcResourceShape::BufferRaw, PcResourceAccess::ReadWrite) => PcViewKind::RawUav,
        (PcResourceShape::BufferStructured, PcResourceAccess::ReadOnly) => PcViewKind::StructuredSrv,
        (PcResourceShape::BufferStructured, PcResourceAccess::ReadWrite) => PcViewKind::StructuredUav,
        (PcResourceShape::BufferTyped, PcResourceAccess::ReadOnly) => PcViewKind::TypedSrv,
        (PcResourceShape::BufferTyped, PcResourceAccess::ReadWrite) => PcViewKind::TypedUav,
        (PcResourceShape::AccelerationStructure, _) => PcViewKind::Rtas,
        (_, PcResourceAccess::ReadOnly) => PcViewKind::TextureSrv,
        (_, PcResourceAccess::ReadWrite) => PcViewKind::TextureUav,
    };
    let view = PcTypedView::new(class, key.shape);
    ViewKind::from_abi(view, key.comp_type).or_else(|| ViewKind::from_abi(view, PcComponentType::None))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PcTableRead {
    pub(crate) table_slot: u8,
    pub(crate) entry: u32,
}

/// Binding-specific conditions for admitting a raw SRV to a shared window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawReadPolicy {
    pub(crate) cbv_min: u32,
    pub(crate) srv_min: u32,
    pub(crate) zero_tail: bool,
}

impl RawReadPolicy {
    pub(crate) fn min(self) -> u32 {
        self.cbv_min.max(self.srv_min)
    }

    fn satisfies(self, required: Self) -> bool {
        self.cbv_min >= required.cbv_min && self.srv_min >= required.srv_min
            && (self.zero_tail || !required.zero_tail)
    }

    pub(crate) fn window_fits(self, bytes: u64, bias: u32, window_bytes: u64, owned_tail: bool) -> bool {
        let tail = if self.zero_tail { 16 } else { 0 };
        bytes >= u64::from(self.min()) && (!self.zero_tail || owned_tail)
            && (u64::from(bias) + tail).checked_add(bytes).is_some_and(|end| end <= window_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PcStaticTablePlan {
    pub(crate) slots: [Option<(usize, crate::pc_bindless::ViewKind)>; PC_STATIC_VIEW_COUNT],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InlineSource {
    pub(crate) read: u32,
    pub(crate) first: u16,
    pub(crate) count: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InlineCopy {
    pub(crate) src_byte: u32,
    pub(crate) dst_dword: u32,
    pub(crate) dwords: u32,
}

impl InlineCopy {
    pub(crate) fn held(self, bytes: u32) -> u32 {
        bytes.saturating_sub(self.src_byte).min(4 * self.dwords)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PcPackPlan {
    pub(crate) static_table: Option<Box<PcStaticTablePlan>>,
    pub(crate) reads: Box<[PcTableRead]>,
    pub(crate) binding_reads: Box<[u32]>,
    pub(crate) bank_reads: [u32; PcCbvBank::COUNT],
    /// Occupied banks and their table read indices, resolved once at link time.
    pub(crate) table_banks: Box<[(usize, usize)]>,
    pub(crate) occupied_banks: Box<[PcCbvBank]>,
    pub(crate) loose: Box<[u32]>,
    pub(crate) material_reads: Box<[u32]>,
    pub(crate) material_ranks: Box<[u32]>,
    pub(crate) material_rows: usize,
    pub(crate) material_tables: Box<[u32]>,
    pub(crate) material_blocks: Box<[u32]>,
    pub(crate) material_only: Box<[bool]>,
    pub(crate) material_only_nonblock_count: usize,
    pub(crate) constant_reads: Box<[(PcStage, larp_shader_abi::pc::PcConstantRead)]>,
    pub(crate) keyed_constant_reads: Box<[(PcStage, larp_shader_abi::pc::PcKeyedConstantRead)]>,
    pub(crate) bank_min: [u32; PcCbvBank::COUNT],
    pub(crate) bank_exact: [bool; PcCbvBank::COUNT],
    bank_footprints: Box<[(PcStage, [larp_shader_abi::pc::PcBankRead; PcCbvBank::COUNT])]>,
    pub(crate) raw_cbv_min: Box<[u32]>,
    pub(crate) raw_srv_min: Box<[u32]>,
    pub(crate) raw_srv_zero_tail: Box<[bool]>,
    pub(crate) raw_cbv_fixed: Box<[bool]>,
    pub(crate) inline_sources: Box<[InlineSource]>,
    pub(crate) inline_copies: Box<[InlineCopy]>,
}

impl PcPackPlan {
    pub(crate) const NO_READ: u32 = u32::MAX;

    pub(crate) fn copies_of(&self, source: InlineSource) -> &[InlineCopy] {
        let first = usize::from(source.first);
        &self.inline_copies[first..first + usize::from(source.count)]
    }

    /// Root descriptors have no bounds. Promoted reads touch only complete
    /// rows through the fixed exclusive end, even for a partial last row.
    pub(crate) fn bank_reach(&self, span: PcCbvBankSpan) -> u32 {
        if span.promotion.is_some() { self.bank_min[span.bank.as_usize()] } else { span.byte_len }
    }

    fn new(
        bindings: &[PcPassBinding],
        routes: &[(PcBindingSourceDesc, Option<crate::pc_bindless::ViewKind>)],
        banks: &[PcCbvBankSource; PcCbvBank::COUNT],
        inline_cbvs: &[PcInlineCbv],
        direct_material_ids: bool,
    ) -> Self {
        let of_binding = |(binding, (source, _)): (&PcPassBinding, &(PcBindingSourceDesc, _))| match *source {
            PcBindingSourceDesc::TableEntry { table_slot, entry_idx: entry, is_sampler: false }
            | PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx: entry }
            | PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry: entry, is_sampler: false } => {
                Some(PcTableRead { table_slot, entry: u32::from(entry) + binding.key.array_element })
            }
            _ => None,
        };
        let of_bank = |source: PcCbvBankSource| match source {
            PcCbvBankSource::TableCbv { table_slot, entry_idx } => {
                Some(PcTableRead { table_slot, entry: u32::from(entry_idx) })
            }
            _ => None,
        };
        let of_inline = |span: &PcInlineCbv| {
            Some(PcTableRead { table_slot: span.table_slot, entry: u32::from(span.entry_idx) })
        };
        let wanted: Vec<_> = bindings.iter().zip(routes).map(of_binding).collect();
        let mut reads: Vec<_> = wanted.iter().copied().chain(banks.iter().map(|bank| of_bank(*bank)))
            .chain(inline_cbvs.iter().map(of_inline)).flatten().collect();
        reads.sort_unstable();
        reads.dedup();
        let place = |read: Option<PcTableRead>| {
            read.map_or(Self::NO_READ, |read| reads.binary_search(&read).expect("a collected read") as u32)
        };
        let binding_reads: Box<[u32]> = wanted.iter().map(|read| place(*read)).collect();
        let loose = (0..bindings.len() as u32).filter(|&at| binding_reads[at as usize] == Self::NO_READ).collect();
        let material_dword = |binding: &PcPassBinding| match binding.location {
            PcBindingLocation::MaterialRow { dword } => Some(dword),
            _ => None,
        };
        let mut rows: Vec<_> =
            bindings.iter().enumerate().filter_map(|(at, binding)| Some((material_dword(binding)?, at))).collect();
        rows.sort_unstable();
        let mut material_ranks = vec![Self::NO_READ; bindings.len()];
        for (rank, &(_, at)) in rows.iter().enumerate() {
            material_ranks[at] = rank as u32;
        }
        let mut material_reads: Vec<u32> = Vec::new();
        for ((binding, &(source, _)), &read) in bindings.iter().zip(routes).zip(&binding_reads) {
            // The owner still partitions the recorder's row cache when the record's IDs
            // move into pass constants. The exact source words still decide row reuse.
            let direct_owner = direct_material_ids
                && binding.key.statically_addressed
                && binding.key.access == PcResourceAccess::ReadOnly
                && matches!(source,
                    PcBindingSourceDesc::TableEntry { table_slot: 1.., is_sampler: false, .. }
                    | PcBindingSourceDesc::TableEntryRawAlias { table_slot: 1.., .. });
            if (material_dword(binding).is_some() || direct_owner)
                && read != Self::NO_READ
                && !material_reads.contains(&read)
            {
                material_reads.push(read);
            }
        }
        let is_block = |binding: &PcPassBinding| {
            material_dword(binding).is_some()
                && matches!(binding.metadata.raw_bias, Some(PcBindingLocation::MaterialRow { .. }))
        };
        let mut material_blocks: Vec<u32> = Vec::new();
        for (binding, &read) in bindings.iter().zip(&binding_reads) {
            if is_block(binding) && read != Self::NO_READ && !material_blocks.contains(&read) {
                material_blocks.push(read);
            }
        }
        for ((binding, read), &at) in bindings.iter().zip(&wanted).zip(&binding_reads) {
            if is_block(binding) && read.is_some() {
                assert!(material_blocks.contains(&at), "a material block must have a live table read");
            }
        }
        let mut material_tables: Vec<u32> = Vec::new();
        for &read in material_reads.iter().filter(|read| !material_blocks.contains(read)) {
            let slot = |read: u32| reads[read as usize].table_slot;
            if !material_tables.iter().any(|&table| slot(table) == slot(read)) {
                material_tables.push(read);
            }
        }
        let bank_reads = banks.map(|bank| place(of_bank(bank)));
        let mut inline_sources: Vec<InlineSource> = Vec::new();
        for (at, span) in inline_cbvs.iter().enumerate() {
            let read = place(of_inline(span));
            match inline_sources.last_mut() {
                Some(source) if source.read == read => source.count += 1,
                _ => inline_sources.push(InlineSource { read, first: at as u16, count: 1 }),
            }
        }
        let inline_copies = inline_cbvs.iter().map(|span| InlineCopy {
            src_byte: 16 * u32::from(span.src_row),
            dst_dword: 4 * u32::from(span.dst_row),
            dwords: 4 * u32::from(span.rows),
        }).collect::<Box<[_]>>();
        assert!(inline_copies.is_sorted_by(|copy, next| copy.dst_dword + copy.dwords <= next.dst_dword));
        let mut material_only = vec![false; reads.len()];
        for &read in &material_reads {
            material_only[read as usize] = true;
        }
        let others = bindings.iter().zip(&binding_reads).filter(|(binding, _)| material_dword(binding).is_none());
        for &read in others.map(|(_, read)| read).chain(&bank_reads).filter(|read| **read != Self::NO_READ) {
            material_only[read as usize] = false;
        }
        for source in &inline_sources {
            material_only[source.read as usize] = false;
        }
        Self {
            material_tables: material_tables.into(),
            material_only_nonblock_count: material_only.iter().enumerate()
                .filter(|&(read, &only)| only && !material_blocks.contains(&(read as u32))).count(),
            material_blocks: material_blocks.into(),
            material_only: material_only.into(),
            material_ranks: material_ranks.into(),
            material_rows: rows.len(),
            material_reads: material_reads.into(),
            table_banks: bank_reads.iter().enumerate().filter_map(|(bank, &read)|
                (read != Self::NO_READ).then_some((bank, read as usize))).collect(),
            occupied_banks: PcCbvBank::ALL.into_iter()
                .filter(|bank| banks[bank.as_usize()] != PcCbvBankSource::Unused).collect(),
            bank_reads,
            loose,
            binding_reads,
            reads: reads.into(),
            constant_reads: Box::default(),
            keyed_constant_reads: Box::default(),
            bank_min: [0; PcCbvBank::COUNT],
            bank_exact: [false; PcCbvBank::COUNT],
            bank_footprints: Box::default(),
            static_table: None,
            raw_cbv_min: vec![0; bindings.len()].into(),
            raw_srv_min: vec![0; bindings.len()].into(),
            raw_srv_zero_tail: vec![false; bindings.len()].into(),
            raw_cbv_fixed: vec![false; bindings.len()].into(),
            inline_sources: inline_sources.into(),
            inline_copies,
        }
    }
}

/// Explicit, zero-inference pipeline metadata derived directly from a linked [`PcPassLayout`].
///
/// Replaces legacy slot-based `lists` / `memory` / `structures` / `heap_structures` derivation
/// in `pipeline/host.rs:860-874` and carries everything Lane 7 (`draw.rs`) needs to bind
/// `b0..=b14`, `b13 space50`, `b0 space51`, and ordinal 8 (`u127 space99` @ slot `999_998`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcPassPipelineMeta {
    pub abi_version: u32,
    pub abi_digest: [u8; 32],
    pub root_blob_sha256: [u8; 32],
    pub family: PcPipelineFamily,
    pub variant: u32,
    pub link_hash: [u8; 32],
    pub access_flags: PcAccessFlags,
    pub access_summary: PcPassAccessSummary,
    /// Validated 256B-aligned `b0..=b3 space0` CBV spans (Frame, View, Pass, DrawMaterial).
    pub cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
    /// Inline ID count in `b4 space0 D0..D6` (`0..=7`).
    pub inline_id_count: u8,
    /// Total 32-bit words in `b5 space0` pass ID block.
    pub pass_block_dwords: u32,
    /// Number of `uint4` rows in `b5 space0` (`pass_block_dwords.div_ceil(4)`).
    pub pass_block_rows: u32,
    pub draw_record: Option<larp_shader_abi::pc::PcDrawRecord>,
    pub inline_cbvs: Vec<PcInlineCbv>,
    /// Shape of the material record this pass reads through `b6 space0`.
    pub material: PcMaterialHeader,
    /// Linked binding placements (`b4` inline vs `b5` pass block) for Lane 7 packet packing.
    pub bindings: Vec<PcPassBinding>,
    /// Contiguous `b5` dynamic array ranges with per-element metadata stride.
    pub array_ranges: Vec<PcArrayBindingRange>,
    /// Whether this pipeline invokes NVAPI op98 via Root Ordinal 8 (`u127 space99`, slot `999_998`).
    pub uses_nvapi_op98: bool,
    /// Whether this pipeline reads HDR layer constants (`b13 space50`, Ordinal 6).
    pub uses_hdr_layer_cbv: bool,
    /// Whether this pipeline reads zero-GS rect draw constants (`b0 space51`, Ordinal 7).
    pub uses_rect_draw_cbv: bool,
    /// Normalized static sampler policy hash (`pipeline::samplers::pc_sampler_policy_hash`).
    pub sampler_policy_hash: [u8; 32],
    pub stages: Vec<PcStage>,
    /// Compiler-exact source of each `b0..=b3 space0` bank (`Unused` when built without compiler metadata).
    pub cbv_bank_sources: [PcCbvBankSource; PcCbvBank::COUNT],
    /// Every `b2 space0` pass CBV word of every stage, sorted by disjoint `index`.
    pub pass_cbv_words: Vec<PcPassCbvWordDesc>,
    /// Compiler-exact title source of every binding semantic id, sorted and unique by id.
    pub binding_sources: Vec<(u32, PcBindingSourceDesc)>,
    /// One route per linked placement, including repeated array elements. Semantic IDs are sparse.
    pub(crate) routes: Box<[(PcBindingSourceDesc, Option<crate::pc_bindless::ViewKind>)]>,
    pub(crate) plan: PcPackPlan,
    /// Digest of the three compiler routing fields above, all zero for a bare layout.
    pub routing_digest: [u8; 32],
    pub(crate) direct_layout_key: u64,
}

impl PcPassPipelineMeta {
    /// Constructs and validates [`PcPassPipelineMeta`] directly from a linked [`PcPassLayout`].
    pub fn from_pass_layout(
        layout: &PcPassLayout,
        uses_hdr_layer_cbv: bool,
        uses_rect_draw_cbv: bool,
        sampler_policy_hash: [u8; 32],
    ) -> Result<Self, PcRootError> {
        if usize::from(layout.inline_count) > PC_INLINE_ID_SLOTS {
            return Err(PcRootError::InlineIdOverflow {
                actual: layout.inline_count,
                max: PC_INLINE_ID_SLOTS,
            });
        }
        if layout.pass_id_block_rows > PC_PASS_ID_BLOCK_MAX_ROWS {
            return Err(PcRootError::PassBlockRowOverflow {
                actual: layout.pass_id_block_rows,
                max: PC_PASS_ID_BLOCK_MAX_ROWS,
            });
        }
        for span in &layout.cbv_banks {
            if span.validate().is_err() {
                return Err(PcRootError::InvalidCbvSpan {
                    bank: span.bank,
                    byte_offset: span.byte_offset,
                    byte_len: span.byte_len,
                });
            }
        }
        layout.validate_inline_cbvs().map_err(|e| PcRootError::CompilerMetadata(e.to_string()))?;
        let access_flags = layout.access_flags;
        let access_summary = PcPassAccessSummary::from_flags(access_flags);
        Ok(Self {
            abi_version: PC_ABI_VERSION,
            abi_digest: PC_ABI_DIGEST,
            root_blob_sha256: universal_pc_root_blob_sha256(),
            family: layout.family,
            variant: layout.variant,
            link_hash: layout.link_hash,
            access_flags,
            access_summary,
            cbv_banks: layout.cbv_banks,
            inline_id_count: layout.inline_count,
            pass_block_dwords: layout.pass_id_block_dwords,
            pass_block_rows: layout.pass_id_block_rows,
            draw_record: layout.draw_record,
            inline_cbvs: layout.inline_cbvs.clone(),
            material: layout.material,
            bindings: layout.bindings.clone(),
            array_ranges: layout.array_ranges.clone(),
            uses_nvapi_op98: access_summary.uses_nvapi_op98,
            uses_hdr_layer_cbv,
            uses_rect_draw_cbv,
            sampler_policy_hash,
            stages: layout.stages.clone(),
            cbv_bank_sources: [PcCbvBankSource::Unused; PcCbvBank::COUNT],
            pass_cbv_words: Vec::new(),
            binding_sources: Vec::new(),
            routes: Box::default(),
            plan: PcPackPlan::default(),
            routing_digest: [0; 32],
            direct_layout_key: crate::pc_bindless::direct::layout_key(&layout.link_hash, &[0; 32]),
        })
    }

    /// Attaches the compiler's exact CBV bank sources, `b2` words and binding sources, failing closed on any inconsistency with the layout.
    pub(crate) fn with_constant_reads(mut self, shaders: &[crate::shader_cache::pc::PcCachedShader]) -> Result<Self, PcRootError> {
        let stage = |shader: &crate::shader_cache::pc::PcCachedShader| {
            match shader.pass_layout.stages.as_slice() {
                [original] => *original,
                _ => shader.pc_stage,
            }
        };
        use larp_shader_abi::pc::{PcConstantSource, PcResourceAccess, PcResourceShape};
        for (at, (binding, (source, _))) in self.bindings.iter().zip(&self.routes).enumerate() {
            if binding.key.shape != PcResourceShape::BufferRaw || binding.key.access != PcResourceAccess::ReadOnly
                || !matches!(source, PcBindingSourceDesc::TableEntry { is_sampler: false, .. }
                    | PcBindingSourceDesc::TableEntryRawAlias { .. }
                    | PcBindingSourceDesc::TableDynamicArray { is_sampler: false, .. })
            {
                continue;
            }
            self.plan.raw_srv_zero_tail[at] = shaders.iter().any(|shader| binding.stages.contains(&stage(shader))
                && shader.raw_srv_zero_tail.binary_search(&binding.key.semantic_id).is_ok());
            self.plan.raw_srv_min[at] = shaders.iter().filter(|shader| binding.stages.contains(&stage(shader)))
                .filter_map(|shader| shader.raw_srv_min.binary_search_by_key(&binding.key.semantic_id, |&(id, _)| id)
                    .ok().map(|i| shader.raw_srv_min[i].1))
                .max().unwrap_or(0);
        }
        for shader in shaders {
            let contracts = shader.raw_srv_min.iter().map(|&(id, _)| (id, false))
                .chain(shader.raw_srv_zero_tail.iter().map(|&id| (id, true)));
            for (id, zero_tail) in contracts {
                if !self.bindings.iter().enumerate().any(|(at, binding)| binding.key.semantic_id == id
                    && binding.stages.contains(&stage(shader))
                    && if zero_tail { self.plan.raw_srv_zero_tail[at] } else { self.plan.raw_srv_min[at] != 0 })
                {
                    return Err(PcRootError::CompilerMetadata(format!("missing raw SRV binding {id:#x}")));
                }
            }
        }
        let mut fixed: Vec<_> = shaders.iter().flat_map(|shader| {
            let stage = stage(shader);
            shader.constant_reads.iter().map(move |&read| (stage, read))
        }).collect();
        let mut keyed: Vec<_> = shaders.iter().flat_map(|shader| {
            let stage = stage(shader);
            shader.keyed_constant_reads.iter().map(move |&read| (stage, read))
        }).collect();
        fixed.sort_unstable();
        keyed.sort_unstable();
        for &(stage, (source, _, computed)) in &keyed {
            let source = match source {
                PcConstantSource::DemotedRoot { slot } => PcBindingSourceDesc::DemotedRootCbv { slot },
                PcConstantSource::IndexedTable { table_slot, base_entry } =>
                    PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry, is_sampler: false },
            };
            if !self.bindings.iter().zip(&self.routes).any(|(binding, (route, _))|
                *route == source && binding.stages.contains(&stage) && (computed == 0 || binding.metadata.byte_length.is_some()))
            {
                return Err(PcRootError::CompilerMetadata(format!("missing extent for {stage:?} {source:?}")));
            }
        }
        for shader in shaders.iter().filter(|shader| !shader.static_views.is_empty()) {
            if !pc_uses_static_views(shader.shader_hash) {
                return Err(PcRootError::CompilerMetadata("static table outside its allowlist".into()));
            }
            let plan = self.plan.static_table.get_or_insert_with(|| Box::new(PcStaticTablePlan {
                slots: [None; PC_STATIC_VIEW_COUNT],
            }));
            for view in &shader.static_views {
                let Some(dst) = plan.slots.get_mut(view.slot as usize) else {
                    return Err(PcRootError::CompilerMetadata("static descriptor slot outside its range".into()));
                };
                let Some((at, (_, Some(kind)))) = self.bindings.iter().zip(&self.routes).enumerate()
                    .find_map(|(at, (b, route))| {
                        (b.key.semantic_id == view.semantic_id && b.stages.contains(&stage(shader))
                            && b.key.statically_addressed && b.key.array_element == 0
                            && (matches!(route.0, PcBindingSourceDesc::TableEntry { is_sampler: false, .. })
                                || view.raw && matches!(route.0, PcBindingSourceDesc::TableEntryRawAlias { .. })))
                            .then_some((at, route))
                    })
                else { return Err(PcRootError::CompilerMetadata("missing static descriptor binding".into())) };
                let binding = &self.bindings[at];
                if view.raw != (*kind == crate::pc_bindless::ViewKind::RawBuffer)
                    || view.raw && (binding.metadata.raw_bias.is_none() || binding.metadata.byte_length.is_none())
                    || kind.is_uav() != (u32::from(view.slot) >= PC_STATIC_VIEW_SRVS)
                {
                    return Err(PcRootError::CompilerMetadata("wrong static descriptor class".into()));
                }
                if dst.is_some_and(|old| old != (at, *kind)) {
                    return Err(PcRootError::CompilerMetadata("linked stages alias static descriptor slots".into()));
                }
                *dst = Some((at, *kind));
            }
        }
        let mut footprints: Vec<_> = shaders.iter().map(|shader| (stage(shader), shader.bank_reads)).collect();
        footprints.sort_unstable();
        for (bank, &source) in self.cbv_bank_sources.iter().enumerate() {
            if !matches!(source, PcCbvBankSource::RootCbv { .. } | PcCbvBankSource::TableCbv { .. }) {
                continue;
            }
            let span = self.cbv_banks[bank];
            let mut end = 0;
            let mut conservative = false;
            for shader in shaders.iter().filter(|shader| shader.cbv_bank_sources[bank] == source) {
                let read = shader.bank_reads[bank];
                if read.fixed_bank_end > span.end_byte() {
                    return Err(PcRootError::CompilerMetadata(format!("constant bank {bank} reads past its span")));
                }
                end = end.max(read.fixed_bank_end);
                conservative |= read.has_dynamic_bank_load || read.fixed_bank_end == 0;
            }
            // Promotions already carry a separate validated physical reach.
            if span.promotion.is_none() {
                self.plan.bank_exact[bank] = end != 0 && !conservative;
                self.plan.bank_min[bank] = if self.plan.bank_exact[bank] {
                    end.next_multiple_of(16)
                } else {
                    span.end_byte()
                };
            }
        }
        self.plan.bank_footprints = footprints.into();
        for (at, (binding, (route, _))) in self.bindings.iter().zip(&self.routes).enumerate() {
            use larp_shader_abi::pc::{PC_CBV_MAX_BYTES, PcResourceAccess, PcResourceShape};
            if binding.key.shape != PcResourceShape::BufferRaw
                || binding.key.access != PcResourceAccess::ReadOnly
            {
                continue;
            }
            let ends: Vec<(u32, u32)> = match *route {
                PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false }
                | PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx } => fixed.iter()
                    .filter_map(|&(stage, (slot, dword, end, computed))|
                        (slot == table_slot && dword == u32::from(entry_idx) * 8 && binding.stages.contains(&stage))
                            .then_some((end, computed)))
                    .collect(),
                PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry, is_sampler: false } => keyed.iter()
                    .filter_map(|&(_, (source, end, computed))|
                        (source == PcConstantSource::IndexedTable { table_slot, base_entry }).then_some((end, computed)))
                    .collect(),
                PcBindingSourceDesc::DemotedRootCbv { slot } => keyed.iter()
                    .filter_map(|&(_, (source, end, computed))|
                        (source == PcConstantSource::DemotedRoot { slot }).then_some((end, computed)))
                    .collect(),
                _ => Vec::new(),
            };
            if let Some(end) = ends.iter().map(|&(end, _)| end).max() {
                if end > PC_CBV_MAX_BYTES {
                    return Err(PcRootError::CompilerMetadata(format!("constant binding {at} reads past 64 KiB")));
                }
                self.plan.raw_cbv_min[at] = end.next_multiple_of(16);
                self.plan.raw_cbv_fixed[at] = ends.iter().all(|&(end, computed)| end != 0 && computed == 0);
            }
        }
        self.plan.constant_reads = fixed.into();
        self.plan.keyed_constant_reads = keyed.into();
        self.routing_digest = self.compute_routing_digest();
        self.direct_layout_key = crate::pc_bindless::direct::layout_key(&self.link_hash, &self.routing_digest);
        Ok(self)
    }

    pub fn with_compiler_metadata(
        mut self,
        cbv_bank_sources: [PcCbvBankSource; PcCbvBank::COUNT],
        mut pass_cbv_words: Vec<PcPassCbvWordDesc>,
        mut binding_sources: Vec<(u32, PcBindingSourceDesc)>,
    ) -> Result<Self, PcRootError> {
        let bad = |why: String| Err(PcRootError::CompilerMetadata(why));
        for (bank, (source, span)) in PcCbvBank::ALL.into_iter().zip(cbv_bank_sources.iter().zip(&self.cbv_banks)) {
            if let Some(p) = span.promotion
                && *source != (PcCbvBankSource::TableCbv { table_slot: p.table_slot, entry_idx: p.entry_idx })
            {
                return bad(format!("wrong producer for {bank:?}"));
            }
            if (*source == PcCbvBankSource::Unused) != (span.byte_len == 0) {
                return bad(format!("{bank:?} source {source:?} with {} bytes", span.byte_len));
            }
            if (*source == PcCbvBankSource::PassUserData) != (bank == PcCbvBank::PassB2 && span.byte_len > 0) {
                return bad(format!("{bank:?} sourced from {source:?}"));
            }
        }
        pass_cbv_words.sort();
        let b2 = self.cbv_banks[PcCbvBank::PassB2.as_usize()];
        let b2_words = b2.byte_offset / 4..(b2.byte_offset + b2.byte_len) / 4;
        for pair in pass_cbv_words.windows(2) {
            if pair[0].index == pair[1].index {
                return bad(format!("b2 word {} placed twice", pair[0].index));
            }
        }
        if let Some(word) = pass_cbv_words.iter().find(|w| !b2_words.contains(&w.index)) {
            return bad(format!("b2 word {} outside {b2_words:?}", word.index));
        }
        binding_sources.sort();
        binding_sources.dedup();
        for pair in binding_sources.windows(2) {
            if pair[0].0 == pair[1].0 {
                return bad(format!("binding {:#x} has two sources", pair[0].0));
            }
        }
        self.binding_sources = binding_sources;
        let produced = self
            .bindings
            .iter()
            .map(|b| b.key.semantic_id)
            .chain(self.array_ranges.iter().map(|r| r.producer.semantic_id));
        for id in produced {
            if self.binding_source(id).is_none() {
                return bad(format!("binding {id:#x} has no source"));
            }
        }
        self.routes = self.bindings.iter().map(|binding| {
            let source = self.binding_source(binding.key.semantic_id).expect("validated binding");
            (source, binding_kind(&binding.key))
        }).collect();
        let direct_material_ids = matches!(self.family, PcPipelineFamily::Graphics | PcPipelineFamily::Mesh)
            && self.material == PcMaterialHeader::default()
            && matches!(larp_shader_abi::pc::pc_hybrid_b4b5(),
                larp_shader_abi::pc::PcHybridB4B5::All | larp_shader_abi::pc::PcHybridB4B5::NonMat);
        self.plan = PcPackPlan::new(&self.bindings, &self.routes, &cbv_bank_sources, &self.inline_cbvs, direct_material_ids);
        for span in &self.cbv_banks {
            if let Some(p) = span.promotion {
                self.plan.bank_min[span.bank.as_usize()] = p.reach.next_multiple_of(16);
                self.plan.bank_exact[span.bank.as_usize()] = true;
            }
        }
        self.cbv_bank_sources = cbv_bank_sources;
        self.pass_cbv_words = pass_cbv_words;
        self.routing_digest = self.compute_routing_digest();
        self.direct_layout_key = crate::pc_bindless::direct::layout_key(&self.link_hash, &self.routing_digest);
        Ok(self)
    }

    /// The compiler-exact title source of `semantic_id`, if the compiler recorded one.
    pub fn binding_source(&self, semantic_id: u32) -> Option<PcBindingSourceDesc> {
        self.binding_sources
            .binary_search_by_key(&semantic_id, |&(id, _)| id)
            .ok()
            .map(|at| self.binding_sources[at].1)
    }

    /// Whether a packet packed for `other` has every root word where this pass reads it.
    pub fn shares_packet_layout(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        let same_binding = |mut a: PcSharedProducerKey, b: PcSharedProducerKey| {
            let Some(source) = self.binding_source(a.semantic_id) else { return false };
            if other.binding_source(b.semantic_id) != Some(source) {
                return false;
            }
            a.semantic_id = b.semantic_id;
            a.producer_id = b.producer_id;
            a == b
        };
        self.access_flags == other.access_flags
            && self.bindings.len() == other.bindings.len()
            && other.raw_read_policies_satisfy(self)
            && self.uses_hdr_layer_cbv == other.uses_hdr_layer_cbv
            && self.inline_id_count == other.inline_id_count
            && self.pass_block_dwords == other.pass_block_dwords
            && self.draw_record == other.draw_record
            && self.inline_cbvs == other.inline_cbvs
            && self.pass_block_rows == other.pass_block_rows
            && self.material == other.material
            && self.cbv_banks == other.cbv_banks
            && self.cbv_bank_sources == other.cbv_bank_sources
            && self.binding_sources.iter().map(|s| s.1).eq(other.binding_sources.iter().map(|s| s.1))
            && self.bindings.iter().zip(&other.bindings).all(|(a, b)| {
                a.location == b.location && a.metadata == b.metadata && same_binding(a.key, b.key)
            })
            && self.array_ranges.len() == other.array_ranges.len()
            && self.array_ranges.iter().zip(&other.array_ranges).all(|(a, b)| {
                a.base == b.base && a.count == b.count && a.metadata == b.metadata
                    && same_binding(a.producer.with_element(0), b.producer.with_element(0))
            })
            && self
                .pass_cbv_words
                .iter()
                .map(|w| (w.index, w.slot, w.root_kind, w.dword))
                .eq(other.pass_cbv_words.iter().map(|w| (w.index, w.slot, w.root_kind, w.dword)))
    }

    /// Whether this metadata carries compiler routing sources rather than a bare layout.
    pub fn has_compiler_sources(&self) -> bool {
        self.cbv_bank_sources.iter().any(|s| *s != PcCbvBankSource::Unused) || !self.binding_sources.is_empty()
    }

    fn compute_routing_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        for source in &self.cbv_bank_sources {
            match *source {
                PcCbvBankSource::Unused => h.update(&[0]),
                PcCbvBankSource::PassUserData => h.update(&[1]),
                PcCbvBankSource::RootCbv { slot } => h.update(&[2, slot]),
                PcCbvBankSource::TableCbv { table_slot, entry_idx } => {
                    h.update(&[3, table_slot]).update(&entry_idx.to_le_bytes())
                }
            };
        }
        h.update(&(self.pass_cbv_words.len() as u32).to_le_bytes());
        for w in &self.pass_cbv_words {
            h.update(&w.index.to_le_bytes()).update(&[w.stage as u8, w.slot]);
            match w.root_kind {
                PcPassCbvWordKind::Constants => h.update(&[0]),
                PcPassCbvWordKind::Other(code) => h.update(&[1]).update(&code.to_le_bytes()),
            };
            h.update(&w.dword.to_le_bytes());
        }
        h.update(&(self.binding_sources.len() as u32).to_le_bytes());
        for (id, source) in &self.binding_sources {
            h.update(&id.to_le_bytes());
            hash_binding_source(&mut h, source);
        }
        h.update(&(self.plan.constant_reads.len() as u32).to_le_bytes());
        for &(stage, (slot, dword, end, computed)) in &self.plan.constant_reads {
            h.update(&[stage as u8, slot]);
            for word in [dword, end, computed] {
                h.update(&word.to_le_bytes());
            }
        }
        h.update(&(self.plan.keyed_constant_reads.len() as u32).to_le_bytes());
        for &(stage, (source, end, computed)) in &self.plan.keyed_constant_reads {
            use larp_shader_abi::pc::PcConstantSource;
            h.update(&[stage as u8]);
            match source {
                PcConstantSource::DemotedRoot { slot } => { h.update(&[0, slot]); }
                PcConstantSource::IndexedTable { table_slot, base_entry } => {
                    h.update(&[1, table_slot]).update(&base_entry.to_le_bytes());
                }
            }
            for word in [end, computed] {
                h.update(&word.to_le_bytes());
            }
        }
        if let Some(ref table) = self.plan.static_table {
            for (slot, source) in table.slots.iter().enumerate() {
                if let Some((at, kind)) = *source {
                    h.update(&[slot as u8, kind as u8]);
                    h.update(&self.bindings[at].key.semantic_id.to_le_bytes());
                }
            }
        }
        for (stage, reads) in &self.plan.bank_footprints {
            h.update(&[*stage as u8]);
            for read in reads {
                h.update(&read.fixed_bank_end.to_le_bytes()).update(&[u8::from(read.has_dynamic_bank_load)]);
            }
        }
        larp_shader_abi::pc::hash_inline_cbvs(&mut h, &self.inline_cbvs);
        for (&end, &zero_tail) in self.plan.raw_srv_min.iter().zip(&self.plan.raw_srv_zero_tail) {
            h.update(&end.to_le_bytes()).update(&[u8::from(zero_tail)]);
        }
        *h.finalize().as_bytes()
    }

    fn raw_read_policies_satisfy(&self, required: &Self) -> bool {
        let count = self.plan.raw_srv_min.len();
        count == required.plan.raw_srv_min.len()
            && (0..count).all(|at| self.raw_read_policy(at).satisfies(required.raw_read_policy(at)))
    }

    #[inline(always)]
    pub(crate) fn raw_read_policy(&self, at: usize) -> RawReadPolicy {
        RawReadPolicy {
            cbv_min: self.plan.raw_cbv_min[at],
            srv_min: self.plan.raw_srv_min[at],
            zero_tail: self.plan.raw_srv_zero_tail[at],
        }
    }

    /// Rebuilds the linked [`PcPassLayout`] this metadata was derived from.
    pub fn to_pass_layout(&self) -> PcPassLayout {
        PcPassLayout {
            family: self.family,
            variant: self.variant,
            stages: self.stages.clone(),
            bindings: self.bindings.clone(),
            array_ranges: self.array_ranges.clone(),
            cbv_banks: self.cbv_banks,
            access_flags: self.access_flags,
            access_summary: self.access_summary,
            inline_count: self.inline_id_count,
            pass_id_block_dwords: self.pass_block_dwords,
            pass_id_block_rows: self.pass_block_rows,
            draw_record: self.draw_record,
            inline_cbvs: self.inline_cbvs.clone(),
            material: self.material,
            link_hash: self.link_hash,
        }
    }

    /// Universal PC pipelines never bind legacy `t252`/`space2`/`space3`/`space4` table lists.
    #[inline]
    pub const fn needs_lists(&self) -> bool {
        false
    }

    /// Explicit replacement for legacy `host.root_srvs.contains(&SLOT_MEMORY)` (`pipeline/host.rs:867`).
    #[inline]
    pub const fn needs_memory(&self) -> bool {
        self.access_summary.uses_side_directory || self.access_summary.uses_fault_uav
    }

    /// Explicit replacement for legacy `host.root_srvs.iter().any(is_rtas_slot)` (`pipeline/host.rs:868`).
    #[inline]
    pub const fn needs_structures(&self) -> bool {
        self.access_summary.uses_rtas || self.access_summary.reads_rayquery
    }

    /// Explicit replacement for legacy `shader_replace::heap_structures` inference.
    #[inline]
    pub const fn needs_heap_structures(&self) -> bool {
        self.access_summary.reads_rayquery && self.access_summary.uses_legacy_mirror
    }

    /// Fixed heap slot for NVAPI op98 marker UAV (`999_998`) when required by this pipeline.
    #[inline]
    pub const fn nvapi_op98_marker_slot(&self) -> Option<u32> {
        if self.uses_nvapi_op98 {
            Some(PC_SLOT_NVAPI_OP98_MARKER_UAV)
        } else {
            None
        }
    }

    /// CBV bank span for `b0..=b3 space0`.
    #[inline]
    pub const fn cbv_bank(&self, bank: PcCbvBank) -> PcCbvBankSpan {
        self.cbv_banks[bank as usize]
    }

    /// Whether `b5 space0` pass ID block has non-zero payload words.
    #[inline]
    pub const fn needs_pass_id_block(&self) -> bool {
        self.pass_block_dwords > 0
    }
}

fn hash_binding_source(h: &mut blake3::Hasher, source: &PcBindingSourceDesc) {
    match *source {
        PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler } => {
            h.update(&[0, table_slot, u8::from(is_sampler)]).update(&entry_idx.to_le_bytes())
        }
        PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx } => {
            h.update(&[1, table_slot]).update(&entry_idx.to_le_bytes())
        }
        PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry, is_sampler } => {
            h.update(&[2, table_slot, u8::from(is_sampler)]).update(&base_entry.to_le_bytes())
        }
        PcBindingSourceDesc::RootDescriptor { slot, is_uav } => h.update(&[3, slot, u8::from(is_uav)]),
        PcBindingSourceDesc::RtasView { table_slot, table_dword } => {
            h.update(&[4, table_slot]).update(&table_dword.to_le_bytes())
        }
        PcBindingSourceDesc::RtasInstances { table_slot, table_dword } => {
            h.update(&[5, table_slot]).update(&table_dword.to_le_bytes())
        }
        PcBindingSourceDesc::RtasPositionPool => h.update(&[6]),
        PcBindingSourceDesc::RtasDiagCounts => h.update(&[7]),
        PcBindingSourceDesc::UnlistedImmediateSampler { words, comparison } => {
            h.update(&[8, u8::from(comparison)]);
            for word in words {
                h.update(&word.to_le_bytes());
            }
            h
        }
        PcBindingSourceDesc::DemotedRootCbv { slot } => h.update(&[9, slot]),
    };
}

/// Reason a Beer RR sibling (`rr_raw` or `rr_strip`) was rejected against the stock PC pipeline.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcSiblingError {
    AbiVersionMismatch,
    AbiDigestMismatch,
    RootBlobMismatch,
    FamilyMismatch,
    LinkHashMismatch,
    CbvBankLayoutMismatch,
    PassBlockLayoutMismatch,
    RawReadPolicyMismatch,
    NvapiOp98Mismatch,
    SamplerPolicyMismatch,
}

impl fmt::Display for PcSiblingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.field_name())
    }
}

impl std::error::Error for PcSiblingError {}

impl PcSiblingError {
    /// Short static field tag matching `pipeline/host.rs::Refusal::Abi(&'static str)`.
    pub const fn field_name(self) -> &'static str {
        match self {
            Self::AbiVersionMismatch => "pc_abi_version",
            Self::AbiDigestMismatch => "pc_abi_digest",
            Self::RootBlobMismatch => "pc_root_blob",
            Self::FamilyMismatch => "pc_family",
            Self::LinkHashMismatch => "pc_link_hash",
            Self::CbvBankLayoutMismatch => "pc_cbv_banks",
            Self::PassBlockLayoutMismatch => "pc_pass_block",
            Self::RawReadPolicyMismatch => "pc_raw_read_policy",
            Self::NvapiOp98Mismatch => "nvapi_extn",
            Self::SamplerPolicyMismatch => "samplers",
        }
    }
}

/// Validates strict schema and NVAPI op98 parity between a stock PC pipeline and an RR
/// sibling (`rr_raw` or `rr_strip`) before creating or binding the sibling PSO.
pub fn validate_rr_sibling_compat(
    stock: &PcPassPipelineMeta,
    sibling: &PcPassPipelineMeta,
    sibling_dxil_uses_op98: bool,
) -> Result<(), PcSiblingError> {
    if stock.abi_version != PC_ABI_VERSION || sibling.abi_version != PC_ABI_VERSION {
        return Err(PcSiblingError::AbiVersionMismatch);
    }
    if stock.abi_digest != PC_ABI_DIGEST || sibling.abi_digest != PC_ABI_DIGEST {
        return Err(PcSiblingError::AbiDigestMismatch);
    }
    if stock.root_blob_sha256 != UNIVERSAL_PC_ROOT_BLOB_SHA256
        || sibling.root_blob_sha256 != UNIVERSAL_PC_ROOT_BLOB_SHA256
    {
        return Err(PcSiblingError::RootBlobMismatch);
    }
    if stock.family != sibling.family {
        return Err(PcSiblingError::FamilyMismatch);
    }
    if stock.link_hash != sibling.link_hash {
        return Err(PcSiblingError::LinkHashMismatch);
    }
    if stock.cbv_banks != sibling.cbv_banks
        || stock.plan.bank_min.iter().zip(sibling.plan.bank_min).any(|(&bound, needed)| bound < needed)
    {
        return Err(PcSiblingError::CbvBankLayoutMismatch);
    }
    if stock.inline_id_count != sibling.inline_id_count
        || stock.pass_block_dwords != sibling.pass_block_dwords
        || stock.draw_record != sibling.draw_record
        || stock.inline_cbvs != sibling.inline_cbvs
        || stock.pass_block_rows != sibling.pass_block_rows
    {
        return Err(PcSiblingError::PassBlockLayoutMismatch);
    }
    if stock.plan.static_table != sibling.plan.static_table || !stock.raw_read_policies_satisfy(sibling) {
        return Err(PcSiblingError::RawReadPolicyMismatch);
    }
    if stock.uses_nvapi_op98 != sibling.uses_nvapi_op98
        || stock.uses_nvapi_op98 != sibling_dxil_uses_op98
    {
        return Err(PcSiblingError::NvapiOp98Mismatch);
    }
    if stock.sampler_policy_hash != sibling.sampler_policy_hash {
        return Err(PcSiblingError::SamplerPolicyMismatch);
    }
    Ok(())
}

/// One PSV0 resource binding parsed without depending on `larp-shader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcDxilBindingInfo {
    pub kind: u32,
    pub space: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub dxil_kind: u32,
}

/// ABI-level DXIL verification summary (works identically in `--no-default-features`
/// `native_vi_runtime` cdylib builds and full `runtime-shader-compiler` builds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcDxilBindingAudit {
    pub shader_model_major: u8,
    pub shader_model_minor: u8,
    pub sfi0_flags: u64,
    pub bindings: Vec<PcDxilBindingInfo>,
    pub uses_nvapi_op98: bool,
    pub uses_hdr_layer_cbv: bool,
    pub uses_rect_draw_cbv: bool,
}

impl PcDxilBindingAudit {
    pub(crate) fn check_static_views(&self, hash: u64, views: &[PcStaticView]) -> Result<(), String> {
        if !views.is_empty() && !pc_uses_static_views(hash) {
            return Err("static descriptors outside their shader allowlist".into());
        }
        if views.windows(2).any(|p| p[0].slot >= p[1].slot)
            || views.iter().any(|view| view.slot as usize >= PC_STATIC_VIEW_COUNT
                || view.raw && (u32::from(view.slot) >= PC_STATIC_VIEW_SRVS
                    || !larp_shader_abi::pc::pc_uses_static_raw_srvs(hash)))
        {
            return Err("invalid static descriptor slot order or span".into());
        }
        for binding in self.bindings.iter().filter(|b| b.space == PC_STATIC_VIEW_SPACE) {
            if !pc_static_view_slot(binding.kind, binding.lower_bound, binding.upper_bound)
                .is_some_and(|slot| views.binary_search_by_key(&slot, |view| view.slot).ok()
                    .is_some_and(|at| views[at].raw == (binding.kind == 4)))
            {
                return Err("static DXIL descriptor lacks a linked source".into());
            }
        }
        Ok(())
    }

    /// PSV can omit unused declarations after DCE. Every surviving promoted
    /// register must still have an exact producer in this stage's linked plan.
    pub(crate) fn check_promotions(
        &self, layout: &PcPassLayout, stage: PcStage, sources: &[PcCbvBankSource; PcCbvBank::COUNT],
    ) -> Result<(), String> {
        let stages = layout.stages.iter().fold(0u8, |mask, &s| mask | (1 << s as u8));
        for &bank in &PcCbvBank::ALL[PcCbvBank::FIRST_PROMO..] {
            let span = layout.cbv_bank(bank);
            span.validate().map_err(|e| format!("{e:?}"))?;
            let bound = self.bindings.iter().any(|b| b.kind == 2 && b.space == 0 && b.lower_bound == bank.shader_register());
            let expected = match span.promotion {
                Some(p) if p.stages & !stages != 0 => return Err(format!("unknown consumer of {bank:?}")),
                Some(p) if p.stages & (1 << stage as u8) != 0 =>
                    PcCbvBankSource::TableCbv { table_slot: p.table_slot, entry_idx: p.entry_idx },
                _ => PcCbvBankSource::Unused,
            };
            if sources[bank.as_usize()] != expected || (bound && expected == PcCbvBankSource::Unused) {
                return Err(format!("inconsistent {bank:?} binding for {stage:?}"));
            }
        }
        Ok(())
    }
}

/// Strictly validates a DXIL container against the universal 48-DWORD PC root signature
/// without depending on `larp-shader`. Fails closed on:
/// - Invalid DXBC container or MD5 checksum
/// - Shader model `< 6.6`
/// - Any legacy `space1..=4` binding (`t252`/`t253`/`t254`/`t255`/`space2`/`space3`/`space4`)
/// - Any binding outside `b0..=b14 space0`, `b13 space50`, `b0 space51`, `u127 space99`, `s0..=s26 space0`
pub fn verify_pc_dxil_bindings_abi(dxil: &[u8]) -> Result<PcDxilBindingAudit, String> {
    if dxil.len() < 32 {
        return Err("DXIL container smaller than DXBC header".to_owned());
    }
    let digest = dxbc_hash(&dxil[20..]);
    if dxil[4..20] != digest {
        return Err("DXIL container MD5 checksum mismatch".to_owned());
    }
    let parsed = Container::parse(dxil).map_err(|e| format!("invalid DXBC container: {e}"))?;

    let dxil_part = parsed
        .part(FourCC::DXIL)
        .ok_or_else(|| "DXBC container missing DXIL part".to_owned())?;
    if dxil_part.data.len() < 8 {
        return Err("DXIL part header truncated".to_owned());
    }
    let ver_word = u32::from_le_bytes(dxil_part.data[0..4].try_into().unwrap());
    let shader_model_major = ((ver_word >> 4) & 0xf) as u8;
    let shader_model_minor = (ver_word & 0xf) as u8;
    if (shader_model_major, shader_model_minor)
        < (PC_MIN_SHADER_MODEL_MAJOR, PC_MIN_SHADER_MODEL_MINOR)
    {
        return Err(format!(
            "DXIL shader model {shader_model_major}.{shader_model_minor} is below required 6.6"
        ));
    }

    let sfi0_flags = match parsed.part(FourCC::SFI0) {
        Some(part) if part.data.len() >= 8 => {
            u64::from_le_bytes(part.data[0..8].try_into().unwrap())
        }
        _ => 0,
    };

    let psv_part = parsed
        .part(FourCC::PSV0)
        .ok_or_else(|| "DXBC container missing PSV0 part".to_owned())?;
    let psv = psv_part.data;
    if psv.len() < 8 {
        return Err("PSV0 part truncated".to_owned());
    }
    let info_size = u32::from_le_bytes(psv[0..4].try_into().unwrap()) as usize;
    let table_start = 4usize
        .checked_add(info_size)
        .ok_or_else(|| "PSV0 info_size overflow".to_owned())?;
    let table = psv
        .get(table_start..)
        .ok_or_else(|| "PSV0 binding table out of bounds".to_owned())?;
    let count = u32::from_le_bytes(
        table
            .get(0..4)
            .ok_or_else(|| "PSV0 binding count missing".to_owned())?
            .try_into()
            .unwrap(),
    ) as usize;

    let mut bindings = Vec::with_capacity(count);
    let mut uses_nvapi_op98 = false;
    let mut uses_hdr_layer_cbv = false;
    let mut uses_rect_draw_cbv = false;

    if count > 0 {
        let stride = u32::from_le_bytes(
            table
                .get(4..8)
                .ok_or_else(|| "PSV0 binding stride missing".to_owned())?
                .try_into()
                .unwrap(),
        ) as usize;
        if stride < 24 {
            return Err(format!("PSV0 binding stride {stride} < 24"));
        }
        let end = 8usize
            .checked_add(
                count
                    .checked_mul(stride)
                    .ok_or_else(|| "PSV0 binding table overflow".to_owned())?,
            )
            .ok_or_else(|| "PSV0 binding table end overflow".to_owned())?;
        let records = table
            .get(8..end)
            .ok_or_else(|| "PSV0 binding records truncated".to_owned())?;
        for rec in records.chunks_exact(stride) {
            let w = |off: usize| u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
            let b = PcDxilBindingInfo {
                kind: w(0),
                space: w(4),
                lower_bound: w(8),
                upper_bound: w(12),
                dxil_kind: w(16),
            };
            if matches!(b.space, 1..=3) {
                return Err(format!(
                    "forbidden legacy register space {} (kind={}, reg={}..={}) in PC DXIL",
                    b.space, b.kind, b.lower_bound, b.upper_bound
                ));
            }
            let allowed = match (b.kind, b.space) {
                (kind, PC_STATIC_VIEW_SPACE) => pc_static_view_slot(kind, b.lower_bound, b.upper_bound).is_some(),
                (2, 0) => b.lower_bound == b.upper_bound && b.lower_bound <= 14,
                (2, sp) if sp == LAYER_CONSTANTS_SPACE => {
                    if b.lower_bound == LAYER_CONSTANTS_REGISTER
                        && b.upper_bound == LAYER_CONSTANTS_REGISTER
                    {
                        uses_hdr_layer_cbv = true;
                        true
                    } else {
                        false
                    }
                }
                (2, sp) if sp == RECT_DRAW_SPACE => {
                    if b.lower_bound == RECT_DRAW_REGISTER && b.upper_bound == RECT_DRAW_REGISTER {
                        uses_rect_draw_cbv = true;
                        true
                    } else {
                        false
                    }
                }
                (1, sp) if sp == SAMPLER_SPACE => {
                    b.lower_bound == b.upper_bound
                        && (b.lower_bound as usize) < UNIVERSAL_PC_STATIC_SAMPLER_COUNT
                }
                (9, sp)
                    if sp == NVAPI_SPACE
                        && b.lower_bound == NVAPI_REGISTER
                        && b.upper_bound == NVAPI_REGISTER =>
                {
                    uses_nvapi_op98 = true;
                    true
                }
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "PSV0 binding outside universal 48-DWORD PC root: kind={}, space={}, reg={}..={}",
                    b.kind, b.space, b.lower_bound, b.upper_bound
                ));
            }
            bindings.push(b);
        }
    }

    Ok(PcDxilBindingAudit {
        shader_model_major,
        shader_model_minor,
        sfi0_flags,
        bindings,
        uses_nvapi_op98,
        uses_hdr_layer_cbv,
        uses_rect_draw_cbv,
    })
}

#[cfg(test)]
pub(crate) fn synthetic_pc_dxil_for_test(
    sm_major: u8,
    sm_minor: u8,
    bindings: &[(u32, u32, u32, u32)],
) -> Vec<u8> {
    let ver_word: u32 = (u32::from(sm_major) << 4) | u32::from(sm_minor);
    let mut dxil_part = Vec::with_capacity(8);
    dxil_part.extend_from_slice(&ver_word.to_le_bytes());
    dxil_part.extend_from_slice(&0u32.to_le_bytes());

    let mut psv0 = Vec::new();
    let info_size = 48u32;
    psv0.extend_from_slice(&info_size.to_le_bytes());
    psv0.resize(4 + info_size as usize, 0);
    psv0.extend_from_slice(&(bindings.len() as u32).to_le_bytes());
    if !bindings.is_empty() {
        psv0.extend_from_slice(&24u32.to_le_bytes());
        for &(kind, space, lo, hi) in bindings {
            psv0.extend_from_slice(&kind.to_le_bytes());
            psv0.extend_from_slice(&space.to_le_bytes());
            psv0.extend_from_slice(&lo.to_le_bytes());
            psv0.extend_from_slice(&hi.to_le_bytes());
            psv0.extend_from_slice(&0u32.to_le_bytes());
            psv0.extend_from_slice(&0u32.to_le_bytes());
        }
    }

    let parts: [(&[u8; 4], &[u8]); 2] = [(b"DXIL", &dxil_part), (b"PSV0", &psv0)];
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in &parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in &parts {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d);
    }
    let digest = dxbc_hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader_abi::pc::{
        PcBindingMetadataNeeds, PcBindingSpec, PcComponentType, PcProgramLayout, PcResourceAccess,
        PcResourceShape, PcStage, empty_cbv_banks,
    };

    #[test]
    fn universal_pc_root_blob_exact_1992_bytes_and_sha256_parity() {
        let blob = build_universal_pc_root_blob().expect("universal PC root blob builds");
        assert_eq!(blob.len(), UNIVERSAL_PC_ROOT_BLOB_LEN);
        assert_eq!(blob.len(), 1_992);
        assert_eq!(sha256(&blob), UNIVERSAL_PC_ROOT_BLOB_SHA256);
        assert_eq!(universal_pc_root_blob(), blob.as_slice());
        assert_eq!(universal_pc_root_blob_sha256(), UNIVERSAL_PC_ROOT_BLOB_SHA256);
        assert_eq!(larp_shader_abi::pc::UNIVERSAL_PC_ROOT_DWORDS, 48);

        #[cfg(feature = "runtime-shader-compiler")]
        {
            let compiler_blob = larp_shader::emit::universal_pc_root_blob();
            assert_eq!(
                blob, compiler_blob,
                "larp-gpu::pipeline::pc_root blob must match larp-shader::emit::universal_pc_root_blob byte-for-byte"
            );
            assert_eq!(
                universal_pc_root_blob_sha256(),
                larp_shader::emit::universal_pc_root_blob_sha256()
            );
            assert_eq!(
                universal_pc_root_blob_blake3(),
                larp_shader::emit::universal_pc_root_blob_blake3()
            );
        }

        let mut tampered = blob.clone();
        tampered[40] ^= 0x01;
        assert!(matches!(
            verify_universal_pc_root_blob(&tampered),
            Err(PcRootError::BlobDigestMismatch { .. })
        ));
    }

    #[test]
    fn device_admission_enforces_sm66_tier3_direct_indexing_and_heap_capacity() {
        let good = PcDeviceCaps {
            highest_shader_model: 0x66,
            resource_binding_tier: 3,
            cbv_srv_uav_heap_directly_indexed: true,
            sampler_heap_directly_indexed: true,
            max_cbv_srv_uav_heap_descriptors: 1_000_000,
            max_sampler_heap_descriptors: 2_048,
            mesh_shader_tier: 1,
        };
        assert_eq!(admit_pc_bindless_device(good), Ok(()));

        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { highest_shader_model: 0x65, ..good }),
            Err(PcAdmissionError::ShaderModelTooLow { actual: 0x65, required: 0x66 })
        );
        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { resource_binding_tier: 2, ..good }),
            Err(PcAdmissionError::BindingTierTooLow { actual: 2, required: 3 })
        );
        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { cbv_srv_uav_heap_directly_indexed: false, ..good }),
            Err(PcAdmissionError::MissingCbvSrvUavDirectIndexing)
        );
        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { sampler_heap_directly_indexed: false, ..good }),
            Err(PcAdmissionError::MissingSamplerDirectIndexing)
        );
        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { max_cbv_srv_uav_heap_descriptors: 999_999, ..good }),
            Err(PcAdmissionError::ViewHeapTooSmall { actual: 999_999, required: 1_000_000 })
        );
        assert_eq!(
            admit_pc_bindless_device(PcDeviceCaps { max_sampler_heap_descriptors: 2_047, ..good }),
            Err(PcAdmissionError::SamplerHeapTooSmall { actual: 2_047, required: 2_048 })
        );
    }

    #[test]
    fn pc_rect_command_signature_targets_ordinal_7_b0_space51() {
        let args = pc_rect_mesh_command_signature_args();
        assert_eq!(args[0].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        // SAFETY: Type is CONSTANT.
        let c = unsafe { args[0].Anonymous.Constant };
        assert_eq!(c.RootParameterIndex, 7);
        assert_eq!(c.RootParameterIndex, PC_RECT_DRAW_ROOT_ORDINAL);
        assert_eq!(c.DestOffsetIn32BitValues, 0);
        assert_eq!(c.Num32BitValuesToSet, RECT_DRAW_DWORDS);
        assert_eq!(args[1].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH);
    }

    fn sample_pass_layout(flags: PcAccessFlags, variant: u32, extra_binding: bool) -> PcPassLayout {
        let mut specs = vec![PcBindingSpec {
            semantic_id: 0x0100_0001,
            array_element: 0,
            producer_id: 1,
            access: PcResourceAccess::ReadOnly,
            shape: PcResourceShape::Texture2D,
            comp_type: PcComponentType::F32,
            comp_count: 4,
            stride: 0,
            comparison: false,
            statically_addressed: true,
            metadata: PcBindingMetadataNeeds::NONE,
        }];
        if extra_binding {
            specs.push(PcBindingSpec {
                semantic_id: 0x0100_0002,
                array_element: 0,
                producer_id: 2,
                access: PcResourceAccess::ReadWrite,
                shape: PcResourceShape::BufferRaw,
                comp_type: PcComponentType::U32,
                comp_count: 1,
                stride: 0,
                comparison: false,
                statically_addressed: true,
                metadata: PcBindingMetadataNeeds::NONE,
            });
        }
        let mut banks = empty_cbv_banks();
        banks[PcCbvBank::PassB2 as usize] = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, 256).unwrap();
        let prog = PcProgramLayout::build_with_manifest(
            PcPipelineFamily::Compute,
            PcStage::Cs,
            variant,
            specs,
            banks,
            flags,
        )
        .expect("valid program layout");
        PcPassLayout::link(PcPipelineFamily::Compute, variant, &[prog]).expect("valid pass layout")
    }

    #[test]
    fn pc_dense_routes_match_sparse_semantics_and_repeated_array_elements() {
        use PcBindingSourceDesc::*;
        use std::hint::black_box;
        let variants = [
            TableEntry { table_slot: 0, entry_idx: 1, is_sampler: false },
            TableEntryRawAlias { table_slot: 1, entry_idx: 2 },
            TableDynamicArray { table_slot: 2, base_entry: 3, is_sampler: false },
            RootDescriptor { slot: 3, is_uav: true },
            RootDescriptor { slot: 3, is_uav: false },
            RtasView { table_slot: 4, table_dword: 5 },
            RtasInstances { table_slot: 5, table_dword: 6 },
            RtasPositionPool, RtasDiagCounts,
            UnlistedImmediateSampler { words: [7; 4], comparison: true },
            DemotedRootCbv { slot: 8 },
        ];
        let mut layout = sample_pass_layout(PcAccessFlags::default(), 0, true);
        let mut sources = Vec::new();
        for (i, binding) in layout.bindings.iter().enumerate() {
            sources.push((binding.key.semantic_id, variants[i]));
        }
        for (i, source) in variants.into_iter().enumerate() {
            let mut binding = layout.bindings[0].clone();
            binding.key.semantic_id = u32::MAX - 65537 * i as u32;
            sources.push((binding.key.semantic_id, source));
            for element in 0..3 {
                binding.key.array_element = element;
                layout.bindings.push(binding.clone());
            }
        }
        let mut banks = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
        banks[PcCbvBank::PassB2.as_usize()] = PcCbvBankSource::PassUserData;
        let meta = PcPassPipelineMeta::from_pass_layout(&layout, false, false, [0; 32]).unwrap()
            .with_compiler_metadata(banks, Vec::new(), sources).unwrap();
        assert_eq!(meta.routes.len(), meta.bindings.len());
        for (binding, &(source, kind)) in meta.bindings.iter().zip(&meta.routes) {
            assert_eq!(binding_kind(&binding.key), kind);
            assert_eq!(meta.binding_source(binding.key.semantic_id), Some(source));
        }
        let start = std::time::Instant::now();
        for _ in 0..2000 {
            for binding in &meta.bindings {
                black_box(meta.binding_source(black_box(binding.key.semantic_id)).unwrap());
            }
        }
        let before = start.elapsed();
        let start = std::time::Instant::now();
        for _ in 0..2000 {
            for &(route, _) in black_box(&meta.routes) {
                black_box(route);
            }
        }
        println!("pc lookup {} bindings binary={before:?} dense={:?}", meta.routes.len() * 2000, start.elapsed());
    }

    #[test]
    fn pc_pass_pipeline_meta_maps_explicit_access_flags_and_rejects_rr_sibling_mismatches() {
        let flags = PcAccessFlags::USES_RTAS
            .union(PcAccessFlags::USES_NVAPI_OP98)
            .union(PcAccessFlags::USES_SIDE_DIRECTORY)
            .union(PcAccessFlags::READS_RAYQUERY)
            .union(PcAccessFlags::USES_LEGACY_MIRROR);
        let layout = sample_pass_layout(flags, 0, false);
        let sampler_hash = crate::pipeline::samplers::pc_sampler_policy_hash(false);
        let stock = PcPassPipelineMeta::from_pass_layout(&layout, false, false, sampler_hash)
            .expect("stock meta");

        assert!(!stock.needs_lists());
        assert!(stock.needs_memory());
        assert!(stock.needs_structures());
        assert!(stock.needs_heap_structures());
        assert!(stock.uses_nvapi_op98);
        assert_eq!(stock.nvapi_op98_marker_slot(), Some(PC_SLOT_NVAPI_OP98_MARKER_UAV));
        assert_eq!(stock.nvapi_op98_marker_slot(), Some(999_998));
        assert_eq!(stock.cbv_bank(PcCbvBank::PassB2).byte_len, 256);
        assert_eq!(stock.inline_id_count, 1);

        let sibling_ok = PcPassPipelineMeta::from_pass_layout(&layout, false, false, sampler_hash)
            .expect("sibling meta");
        assert_eq!(validate_rr_sibling_compat(&stock, &sibling_ok, true), Ok(()));

        assert_eq!(
            validate_rr_sibling_compat(&stock, &sibling_ok, false),
            Err(PcSiblingError::NvapiOp98Mismatch)
        );

        let layout_no_op98 = sample_pass_layout(
            PcAccessFlags::USES_RTAS.union(PcAccessFlags::USES_SIDE_DIRECTORY),
            0,
            false,
        );
        let sibling_no_op98 =
            PcPassPipelineMeta::from_pass_layout(&layout_no_op98, false, false, sampler_hash)
                .expect("sibling no op98");
        assert!(matches!(
            validate_rr_sibling_compat(&stock, &sibling_no_op98, false),
            Err(PcSiblingError::LinkHashMismatch | PcSiblingError::NvapiOp98Mismatch)
        ));

        let layout_diff = sample_pass_layout(flags, 0, true);
        let sibling_diff =
            PcPassPipelineMeta::from_pass_layout(&layout_diff, false, false, sampler_hash)
                .expect("sibling diff");
        assert_eq!(
            validate_rr_sibling_compat(&stock, &sibling_diff, true),
            Err(PcSiblingError::LinkHashMismatch)
        );

        assert_eq!(stock.to_pass_layout(), layout);
        assert_eq!(sibling_diff.to_pass_layout(), layout_diff);
        assert_eq!(
            PcPassPipelineMeta::from_pass_layout(&stock.to_pass_layout(), false, false, sampler_hash),
            Ok(stock.clone())
        );

        let sampler_hash_aniso = crate::pipeline::samplers::pc_sampler_policy_hash(true);
        let sibling_sampler =
            PcPassPipelineMeta::from_pass_layout(&layout, false, false, sampler_hash_aniso)
                .expect("sibling sampler");
        assert_eq!(
            validate_rr_sibling_compat(&stock, &sibling_sampler, true),
            Err(PcSiblingError::SamplerPolicyMismatch)
        );
    }

    fn mesh_pair_layout(material: bool) -> PcPassLayout {
        let family = PcPipelineFamily::Mesh;
        let raw = |semantic_id, producer_id| PcBindingSpec {
            semantic_id,
            array_element: 0,
            producer_id,
            access: PcResourceAccess::ReadOnly,
            shape: PcResourceShape::BufferRaw,
            comp_type: PcComponentType::None,
            comp_count: 0,
            stride: 0,
            comparison: false,
            statically_addressed: true,
            metadata: PcBindingMetadataNeeds { byte_length: true, raw_bias: true, ..PcBindingMetadataNeeds::NONE },
        };
        let stages = [(PcStage::Ms, raw(0x0200_0001, 1)), (PcStage::Ps, raw(0x0200_0002, 2))]
            .map(|(stage, spec)| PcProgramLayout::build(family, stage, 0, vec![spec]).unwrap());
        if material {
            PcPassLayout::link_with_material(family, 0, &stages, &[0x0200_0001, 0x0200_0002].into()).unwrap()
        } else {
            PcPassLayout::link(family, 0, &stages).unwrap()
        }
    }

    fn inline_test_rows(first_source_rows: &[u16]) -> std::collections::BTreeMap<(u8, u16), (std::collections::BTreeSet<u16>, u8)> {
        let (ms, ps) = (1 << PcStage::Ms as u8, 1 << PcStage::Ps as u8);
        [
            ((1, 7), (first_source_rows.iter().copied().collect(), ps)),
            ((2, 4), ([1, 2, 6].into(), ms | ps)),
        ].into()
    }

    fn mesh_pair_meta(layout: &PcPassLayout) -> PcPassPipelineMeta {
        let sources = vec![
            (0x0200_0001, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 2, entry_idx: 4 }),
            (0x0200_0002, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 1, entry_idx: 9 }),
        ];
        PcPassPipelineMeta::from_pass_layout(layout, false, false, [0; 32]).unwrap()
            .with_compiler_metadata([PcCbvBankSource::Unused; PcCbvBank::COUNT], Vec::new(), sources).unwrap()
    }

    #[test]
    fn pack_plan_resolves_exact_inlined_sources_and_copies() {
        let plain = mesh_pair_layout(false);
        let layout = plain.clone().append_inline_cbvs(&inline_test_rows(&[0, 1, 2])).unwrap();
        let meta = mesh_pair_meta(&layout);
        let first = 4 * u32::from(layout.draw_record.unwrap().inline_first_row);
        let read = |table_slot, entry| PcTableRead { table_slot, entry };
        assert_eq!(*meta.plan.reads, [read(1, 7), read(1, 9), read(2, 4)]);
        assert_eq!(*meta.plan.inline_sources, [
            InlineSource { read: 0, first: 0, count: 1 },
            InlineSource { read: 2, first: 1, count: 2 },
        ]);
        assert_eq!(*meta.plan.inline_copies, [
            InlineCopy { src_byte: 0, dst_dword: first, dwords: 12 },
            InlineCopy { src_byte: 16, dst_dword: first + 12, dwords: 8 },
            InlineCopy { src_byte: 96, dst_dword: first + 20, dwords: 4 },
        ]);
        assert_eq!(first + 24, layout.pass_id_block_dwords);
        assert!(meta.plan.bank_reads.iter().all(|&read| read == PcPackPlan::NO_READ));
        assert_eq!(meta.to_pass_layout(), layout);

        let direct = mesh_pair_meta(&plain);
        assert!(direct.plan.inline_sources.is_empty() && direct.plan.inline_copies.is_empty());
        assert_eq!(*direct.plan.reads, [read(1, 9), read(2, 4)]);
    }

    #[test]
    fn inlined_sources_never_count_as_material_only_reads() {
        let plain = mesh_pair_layout(true);
        assert!(plain.bindings.iter().all(|binding| matches!(binding.location, PcBindingLocation::MaterialRow { .. })));
        assert_eq!(*mesh_pair_meta(&plain).plan.material_only, [true, true]);
        let layout = plain.append_inline_cbvs(&inline_test_rows(&[0])).unwrap();
        assert_eq!(*mesh_pair_meta(&layout).plan.material_only, [false, true, false]);
    }

    #[test]
    fn inlined_rows_separate_packet_layouts_and_reject_malformed_layouts() {
        let link = |rows: &[u16]| mesh_pair_layout(false).append_inline_cbvs(&inline_test_rows(rows)).unwrap();
        let stock = mesh_pair_meta(&link(&[0, 1]));
        let mut other = mesh_pair_meta(&link(&[0, 2]));
        assert_eq!(stock.draw_record, other.draw_record);
        assert_ne!(stock.link_hash, other.link_hash);
        assert_ne!(stock.routing_digest, other.routing_digest);
        assert!(stock.shares_packet_layout(&stock));
        assert!(!stock.shares_packet_layout(&other));
        other.link_hash = stock.link_hash;
        assert_eq!(validate_rr_sibling_compat(&stock, &other, false), Err(PcSiblingError::PassBlockLayoutMismatch));

        let mut malformed = link(&[0, 1]);
        malformed.inline_cbvs[0].table_slot = 0;
        assert!(matches!(
            PcPassPipelineMeta::from_pass_layout(&malformed, false, false, [0; 32]),
            Err(PcRootError::CompilerMetadata(_))
        ));
    }

    #[test]
    fn verify_pc_dxil_bindings_abi_accepts_universal_and_rejects_legacy_spaces() {
        let valid = synthetic_pc_dxil_for_test(
            6,
            6,
            &[
                (2, 0, 0, 0),
                (2, 0, 4, 4),
                (2, 0, 5, 5),
                (2, 0, 6, 6),
                (2, 50, 13, 13),
                (2, 51, 0, 0),
                (1, 0, 0, 0),
                (9, 99, 127, 127),
            ],
        );
        let audit = verify_pc_dxil_bindings_abi(&valid).expect("valid universal PC DXIL");
        assert!(audit.uses_hdr_layer_cbv);
        assert!(audit.uses_rect_draw_cbv);
        assert!(audit.uses_nvapi_op98);

        let legacy_t252 = synthetic_pc_dxil_for_test(6, 6, &[(4, 1, 252, 252)]);
        assert!(verify_pc_dxil_bindings_abi(&legacy_t252).is_err());

        let legacy_space2 = synthetic_pc_dxil_for_test(6, 6, &[(2, 2, 0, 0)]);
        assert!(verify_pc_dxil_bindings_abi(&legacy_space2).is_err());

        for reg in 7..=14 {
            let promoted = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, reg, reg)]);
            assert!(verify_pc_dxil_bindings_abi(&promoted).is_ok());
        }
        let extra_cbv = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 15, 15)]);
        assert!(verify_pc_dxil_bindings_abi(&extra_cbv).is_err());

        let sm65 = synthetic_pc_dxil_for_test(6, 5, &[(2, 0, 0, 0)]);
        assert!(verify_pc_dxil_bindings_abi(&sm65).is_err());
    }
}
