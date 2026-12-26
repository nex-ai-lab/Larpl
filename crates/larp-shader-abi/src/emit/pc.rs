//! Phase 2 Native PC SM 6.6 Bindless ABI contract (v2 — Cut 1 Frozen Contract).
//!
//! Defines:
//! - The single universal 48-DWORD D3D12 root signature (version 1.1) and 27
//!   static samplers (`s0..=s26 space0`).
//! - The zero-collision Top-of-Heap 1,000,000-slot CBV/SRV/UAV view partition
//!   and 2,048-slot sampler partition, stable across Cuts 1–4 (`PC_ABI_VERSION = 4`).
//! - Role-aware slot classification (`PcSlotRole`, `PcSamplerSlotRole`, `PcCutMode`)
//!   and base + extended typed-default catalogs (`999_748..=999_995`).
//! - Checked 64-bit CPU view handles (`PcViewHandle`), widened GPU payload codecs
//!   (fixing the 10-bit `0x325c001` mesh root collision and 16-bit `0x35e4c79`
//!   BEXTR truncation), and deterministic linked `PcProgramLayout` / `PcPassLayout`
//!   plans with contiguous dynamic array ranges (`PcArrayBindingRange`), explicit
//!   metadata offsets (`PcBindingMetadata`), CBV bank spans (`PcCbvBankSpan`),
//!   explicit readiness flags (`PcAccessFlags` / `PcPassAccessSummary`), and
//!   stable `link_hash` digests.
//!
//! Kept in `AUX_SOURCES` and exposed at `larp_shader_abi::pc` via
//! `OUT_DIR/translator_digest.rs` so legacy `TRANSLATOR_DIGEST` and `DATA_DIGEST`
//! stay bit-for-bit unchanged until the shader compiler switches over.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::emit::layout::{
    LAYER_CONSTANTS_REGISTER, LAYER_CONSTANTS_SPACE, RECT_DRAW_DWORDS, RECT_DRAW_REGISTER,
    RECT_DRAW_SPACE, SAMPLER_SPACE,
};
use crate::emit::sampler::{SamplerWords, TITLE_SAMPLERS};
use crate::emit::sites::{NVAPI_REGISTER, NVAPI_SPACE};

/// Versioned producer/consumer contract number for Phase 2 native PC bindless.
///
/// - v1: initial low-slot prototype (`[0..256)` reserved).
/// - v2: Cut 1 frozen Top-of-Heap view/sampler partitions, role-aware slot
///   classification (`Cuts1To2` / `Cut3Final`), contiguous dynamic array ranges
///   (`PcArrayBindingRange`), explicit binding metadata (`PcBindingMetadata`),
///   `b0..=b3` CBV bank spans (`PcCbvBankSpan`), and explicit `PcAccessFlags`.
/// - v5 adds eight direct table CBVs and per-site loop raw checks.
pub const PC_ABI_VERSION: u32 = 9;
/// SHA-256 of the serialized v6 DXBC root, checked by both serializers.
pub const UNIVERSAL_PC_ROOT_BLOB_SHA256: [u8; 32] = [
    0x2e, 0x9d, 0x81, 0x96, 0x05, 0x1d, 0x37, 0xce,
    0xfa, 0xaa, 0x9d, 0xe4, 0x76, 0xa9, 0xf7, 0x40,
    0x0a, 0x05, 0x84, 0x44, 0x15, 0x52, 0xe7, 0xa1,
    0xc4, 0x21, 0x58, 0xb6, 0x19, 0x90, 0x48, 0xf5,
];
/// FourCC-style magic identifying serialized Phase 2 PC ABI plans.
pub const PC_ABI_MAGIC: [u8; 4] = *b"PCAB";
/// Minimum required HLSL Shader Model (SM 6.6 for `ResourceDescriptorHeap` /
/// `SamplerDescriptorHeap` direct indexing).
pub const PC_MIN_SHADER_MODEL_MAJOR: u8 = 6;
pub const PC_MIN_SHADER_MODEL_MINOR: u8 = 6;

/// Digest of the normalized Phase 2 native PC ABI source (`src/emit/pc.rs`),
/// tracked independently from legacy [`crate::TRANSLATOR_DIGEST`].
pub const PC_ABI_DIGEST: [u8; 32] = crate::PC_ABI_DIGEST;

// ---------------------------------------------------------------------------
// Universal 48-DWORD D3D12 Root Signature 1.1 specification
// ---------------------------------------------------------------------------

/// `D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`.
pub const ROOT_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT: u32 = 0x0000_0001;
/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`.
pub const ROOT_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED: u32 = 0x0000_0400;
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
pub const ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED: u32 = 0x0000_0800;

/// Exact root signature flags for the universal Phase 2 PC root signature.
pub const UNIVERSAL_PC_ROOT_FLAGS: u32 = ROOT_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    | ROOT_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
    | ROOT_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;

/// Exact total root signature cost in 32-bit DWORDs across 19 ordinals.
/// The original ten parameters cost 31 DWORDs and the eight promotions cost 16.
pub const UNIVERSAL_PC_ROOT_DWORDS: u32 = 48;

/// Exact number of static samplers (`s0..=s26 space0`) matching
/// [`TITLE_SAMPLERS`].
pub const UNIVERSAL_PC_STATIC_SAMPLER_COUNT: usize = TITLE_SAMPLERS.len();

/// Placement policy for graphics and mesh resource IDs. Each value has its own
/// compiler cache namespace, even when two policies produce identical layouts.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcHybridB4B5 {
    MaterialRecords = 0,
    Selective = 1,
    All = 2,
    NonMat = 3,
}

impl PcHybridB4B5 {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaterialRecords => "0",
            Self::Selective => "selective",
            Self::All => "all",
            Self::NonMat => "nonmat",
        }
    }
}

pub const fn pc_hybrid_b4b5() -> PcHybridB4B5 {
    PcHybridB4B5::NonMat
}

/// Omits the view-heap clamp on IDs from validated static pass bindings.
pub const fn pc_elide_proven_clamps() -> bool {
    true
}

/// Shader and descriptor policy for DWORD reads from PC raw buffers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcRawCheck {
    G1,
    G2,
    Z1,
    Hybrid,
    LoopG1G2,
    Z1C5G2,
}

pub const DEFAULT_PC_RAW_CHECK: PcRawCheck = PcRawCheck::Z1C5G2;

impl PcRawCheck {
    pub fn for_family(self, family: PcPipelineFamily) -> Self {
        match (self, family) {
            (Self::Hybrid, PcPipelineFamily::Graphics | PcPipelineFamily::Mesh) => Self::Z1,
            (Self::Hybrid, _) => Self::G2,
            (Self::Z1C5G2, _) => Self::Z1,
            _ => self,
        }
    }

    pub fn for_shader(self, family: PcPipelineFamily, shader_hash: u64) -> Self {
        if self == Self::Z1C5G2 && shader_hash == 0x2bf9_1065_944b_cff4 {
            return Self::G2;
        }
        self.for_family(family)
    }

    /// G2 relies on exact descriptor bounds. Preserve the conservative Wine path.
    pub fn for_site(self, exact: bool, in_loop: bool, count: u32, raw_srv: bool) -> Self {
        match self {
            Self::LoopG1G2 if !exact || (in_loop && count > 1 && raw_srv) => Self::G1,
            Self::LoopG1G2 => Self::G2,
            other => other,
        }
    }

    fn from_setting(setting: Option<&str>, wine: bool) -> Self {
        match setting {
            Some("g1") => Self::G1,
            Some("g2") => Self::G2,
            Some("z1") => Self::Z1,
            Some("hybrid") => Self::Hybrid,
            Some("loopg1g2" | "loop_g1_g2") => Self::LoopG1G2,
            Some("z1c5g2") => Self::Z1C5G2,
            _ if wine => Self::G1,
            _ => DEFAULT_PC_RAW_CHECK,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcTargetPolicy {
    pub raw_check: PcRawCheck,
    pub exact_raw_bounds: bool,
}

impl PcTargetPolicy {
    pub const NATIVE: Self = Self { raw_check: DEFAULT_PC_RAW_CHECK, exact_raw_bounds: true };

    pub fn at_start(raw_check: Option<&str>, wine: bool) -> Self {
        Self { raw_check: PcRawCheck::from_setting(raw_check, wine), exact_raw_bounds: !wine }
    }
}

static TARGET_POLICY: OnceLock<PcTargetPolicy> = OnceLock::new();

pub fn set_pc_target_policy(policy: PcTargetPolicy) -> Result<(), PcTargetPolicy> {
    TARGET_POLICY.set(policy)
}

pub fn pc_target_policy() -> PcTargetPolicy {
    *TARGET_POLICY
        .get_or_init(|| PcTargetPolicy::at_start(std::env::var("LARP_PC_RAW_CHECK").ok().as_deref(), pc_on_wine()))
}

pub fn pc_raw_check() -> PcRawCheck {
    pc_target_policy().raw_check
}

pub fn pc_exact_raw_dword_bounds() -> bool {
    pc_target_policy().exact_raw_bounds
}

#[cfg(not(windows))]
fn pc_on_wine() -> bool {
    false
}

#[cfg(windows)]
fn pc_on_wine() -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
    }
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && !GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_null()
    }
}

/// Maximum number of resource payload words in b4 (D0 through D7).
pub const PC_INLINE_ID_SLOTS: usize = 8;
pub const PC_INLINE_COMPUTE_ID_SLOTS: usize = PC_INLINE_ID_SLOTS;
/// Total 32-bit values in `b4 space0` (`D0..=D11`).
pub const PC_INLINE_CONST_DWORDS: u32 = 12;
/// `b4 space0` DWORD offset for dispatch/mesh group X base (`D9`).
pub const PC_INLINE_GROUP_X_BASE_DWORD: u32 = 9;
/// `b4 space0` DWORD offset for quad mask (`D10`).
pub const PC_INLINE_QUAD_MASK_DWORD: u32 = 10;
pub const PC_DRAW_RECORD_TITLE_DWORDS: u32 = 4;
pub const PC_DRAW_RECORD_NO_SLOT: u8 = 0xff;
pub const PC_DRAW_RECORD_MAX_BYTES: u32 = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcDrawRecord {
    pub stride_bytes: u32,
    pub title_constant_slot: u8,
    pub inline_first_row: u16,
    pub inline_rows: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcInlineCbv {
    pub table_slot: u8,
    pub entry_idx: u16,
    pub src_row: u16,
    pub rows: u16,
    pub dst_row: u16,
    pub stages: u8,
}

impl PcInlineCbv {
    pub fn source(&self) -> (u8, u16) {
        (self.table_slot, self.entry_idx)
    }

    pub fn src_end(&self) -> u32 {
        u32::from(self.src_row) + u32::from(self.rows)
    }
}

impl PcDrawRecord {
    pub fn contains_constant(self, slot: u8, dword: u32) -> bool {
        slot != PC_DRAW_RECORD_NO_SLOT && slot == self.title_constant_slot && dword < PC_DRAW_RECORD_TITLE_DWORDS
    }
}

/// Maximum `uint4` rows in the immutable `b5 space0` pass ID block (`uint4 rows[<=4096]`).
pub const PC_PASS_ID_BLOCK_MAX_ROWS: u32 = 4_096;
/// Maximum 32-bit scalar slots addressable in `b5 space0` (`4096 * 4 = 16384`).
pub const PC_PASS_ID_BLOCK_MAX_DWORDS: u32 = PC_PASS_ID_BLOCK_MAX_ROWS * 4;
/// Required D3D12 CBV GPU virtual address alignment in bytes.
pub const PC_CBV_ALIGNMENT_BYTES: u32 = 256;
/// Maximum D3D12 CBV addressable size in bytes (`4096 * 16 = 65536`).
pub const PC_CBV_MAX_BYTES: u32 = 65_536;

/// Fixed root parameter ordinals in the universal Phase 2 PC root signature.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcRootOrdinal {
    /// Ordinal 0: `b0 space0` Root CBV (2 DWORDs) — frame/time shared across stages.
    FrameCbv = 0,
    /// Ordinal 1: `b1 space0` Root CBV (2 DWORDs) — view/camera/previous matrices.
    ViewCbv = 1,
    /// Ordinal 2: `b2 space0` Root CBV (2 DWORDs) — pass constants, stage banks, helper constants.
    PassCbv = 2,
    /// Ordinal 3: `b3 space0` Root CBV (2 DWORDs) — draw/material constants, immutable for packet.
    DrawMaterialCbv = 3,
    InlineConstants = 4,
    /// Ordinal 5: `b5 space0` Root CBV (2 DWORDs) — immutable pass ID block (`uint4 rows[<=4096]`).
    PassIdBlockCbv = 5,
    /// Ordinal 6: `b13 space50` Root CBV (2 DWORDs) — 128-byte HDR layer data.
    HdrLayerCbv = 6,
    /// Ordinal 7: `b0 space51` Root 32-bit Constants x4 (4 DWORDs) — rect total,
    /// start vertex, start instance, padding.
    RectDrawConstants = 7,
    /// Ordinal 8: `u127 space99` 1-UAV descriptor table range, offset 0, `DATA_VOLATILE` (1 DWORD)
    /// — fixed native NVAPI op98 marker bound exclusively at heap slot `999_998`.
    NvapiOp98MarkerUav = 8,
    /// Ordinal 9: b6 space0 root CBV for immutable material IDs.
    MaterialIdCbv = 9,
    PromoB7 = 10,
    PromoB8 = 11,
    PromoB9 = 12,
    PromoB10 = 13,
    PromoB11 = 14,
    PromoB12 = 15,
    PromoB13 = 16,
    PromoB14 = 17,
    StaticViews = 18,
}

impl PcRootOrdinal {
    pub const COUNT: usize = 19;

    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn as_usize(self) -> usize {
        self as usize
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::FrameCbv),
            1 => Some(Self::ViewCbv),
            2 => Some(Self::PassCbv),
            3 => Some(Self::DrawMaterialCbv),
            4 => Some(Self::InlineConstants),
            5 => Some(Self::PassIdBlockCbv),
            6 => Some(Self::HdrLayerCbv),
            7 => Some(Self::RectDrawConstants),
            8 => Some(Self::NvapiOp98MarkerUav),
            9 => Some(Self::MaterialIdCbv),
            10 => Some(Self::PromoB7),
            11 => Some(Self::PromoB8),
            12 => Some(Self::PromoB9),
            13 => Some(Self::PromoB10),
            14 => Some(Self::PromoB11),
            15 => Some(Self::PromoB12),
            16 => Some(Self::PromoB13),
            17 => Some(Self::PromoB14),
            18 => Some(Self::StaticViews),
            _ => None,
        }
    }
}

/// D3D12 shader visibility for universal root parameters and static samplers.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcShaderVisibility {
    /// `D3D12_SHADER_VISIBILITY_ALL = 0`.
    All = 0,
}

/// HLSL register namespace kind (`b`, `t`, `u`, `s`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcRegisterKind {
    Cbv = 0,
    Srv = 1,
    Uav = 2,
    Sampler = 3,
}

/// `D3D12_ROOT_DESCRIPTOR_FLAGS` subset used by universal PC root CBVs.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcRootDescriptorFlags {
    /// `D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE = 0x4`.
    DataStaticWhileSetAtExecute = 0x4,
}

/// `D3D12_DESCRIPTOR_RANGE_FLAGS` subset used by the fixed NVAPI marker table.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcDescriptorRangeFlags {
    /// `D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE = 0x2`.
    DataVolatile = 0x2,
}

pub const PC_STATIC_VIEW_SPACE: u32 = 4;
pub const PC_STATIC_VIEW_SRVS: u32 = 46;
pub const PC_STATIC_VIEW_UAVS: u32 = 11;
pub const PC_STATIC_VIEW_COUNT: usize = (PC_STATIC_VIEW_SRVS + PC_STATIC_VIEW_UAVS) as usize;

/// Immutable descriptors, volatile data. A slice is written before use and retired with its list.
pub const PC_STATIC_VIEW_FLAGS: u32 = 2;
pub const PC_STATIC_VIEW_SRV_FLAGS: u32 = PC_STATIC_VIEW_FLAGS | 0x10000;

/// The permanently enabled native recorder supports the static table.
pub const fn pc_static_views_enabled() -> bool {
    true
}

pub const PC_STATIC_VIEW_BUCKETS: usize = 7;

pub fn pc_uses_static_views(hash: u64) -> bool {
    matches!(hash,
        0x6318_f669_e4f1_7d65 | 0x1cd9_bc63_4417_a981 | 0x2dc3_64df_5d32_78b8
        | 0x940c_2635_dc13_12f4 | 0x34fb_51b8_a031_2e82 | 0x8cb2_7ccf_2d50_c606
        | 0x48e7_4d16_cbfa_45e3)
}

pub const fn pc_uses_static_raw_srvs(hash: u64) -> bool {
    matches!(hash, 0x2dc3_64df_5d32_78b8 | 0x940c_2635_dc13_12f4
        | 0x34fb_51b8_a031_2e82 | 0x1cd9_bc63_4417_a981 | 0x48e7_4d16_cbfa_45e3)
}

pub const fn pc_static_views_stage_allowed(stage: PcStage) -> bool {
    matches!(stage, PcStage::Cs | PcStage::Ps)
}

pub const fn pc_static_table_bucket(hash: u64) -> u8 {
    match hash {
        0x6318_f669_e4f1_7d65 => 0,
        0x1cd9_bc63_4417_a981 => 1,
        0x2dc3_64df_5d32_78b8 => 2,
        0x940c_2635_dc13_12f4 => 3,
        0x34fb_51b8_a031_2e82 => 4,
        0x8cb2_7ccf_2d50_c606 => 5,
        _ => 6,
    }
}

/// Structural kind of a root parameter in [`UNIVERSAL_PC_ROOT_PARAMS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PcRootParamKind {
    RootCbv {
        flags: PcRootDescriptorFlags,
    },
    RootConstants {
        num_32bit_values: u32,
    },
    DescriptorTableSingleUav {
        range_offset: u32,
        flags: PcDescriptorRangeFlags,
        fixed_heap_slot: u32,
    },
    StaticViewTable,
}

impl PcRootParamKind {
    /// Exact D3D12 root signature DWORD cost of this parameter kind.
    pub const fn dwords(self) -> u32 {
        match self {
            Self::RootCbv { .. } => 2,
            Self::RootConstants { num_32bit_values } => num_32bit_values,
            Self::DescriptorTableSingleUav { .. } | Self::StaticViewTable => 1,
        }
    }
}

/// One entry in the universal 48-DWORD PC root signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcRootParam {
    pub ordinal: PcRootOrdinal,
    pub register_kind: PcRegisterKind,
    pub shader_register: u32,
    pub register_space: u32,
    pub kind: PcRootParamKind,
    pub visibility: PcShaderVisibility,
    pub dwords: u32,
    pub purpose: &'static str,
}

/// The single universal 48-DWORD root signature shared by all title graphics,
/// mesh, compute, RT-query, and owned RR helper pipelines.
pub const UNIVERSAL_PC_ROOT_PARAMS: [PcRootParam; PcRootOrdinal::COUNT] = [
    PcRootParam {
        ordinal: PcRootOrdinal::FrameCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 0,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "frame/time shared across stages",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::ViewCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 1,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "view, camera, previous matrices",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::PassCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 2,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "pass constants, stage-specific banks, helper constants",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::DrawMaterialCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 3,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "draw/material constants, immutable for packet",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::InlineConstants,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 4,
        register_space: 0,
        kind: PcRootParamKind::RootConstants {
            num_32bit_values: PC_INLINE_CONST_DWORDS,
        },
        visibility: PcShaderVisibility::All,
        dwords: PC_INLINE_CONST_DWORDS,
        purpose: "D0..7 inline IDs, D8 reserved, D9 group X base, D10 quad mask, D11 reserved",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::PassIdBlockCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 5,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "immutable pass ID block (uint4 rows[<=4096])",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::HdrLayerCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: LAYER_CONSTANTS_REGISTER,
        register_space: LAYER_CONSTANTS_SPACE,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "128-byte HDR layer data",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::RectDrawConstants,
        register_kind: PcRegisterKind::Cbv,
        shader_register: RECT_DRAW_REGISTER,
        register_space: RECT_DRAW_SPACE,
        kind: PcRootParamKind::RootConstants {
            num_32bit_values: RECT_DRAW_DWORDS,
        },
        visibility: PcShaderVisibility::All,
        dwords: RECT_DRAW_DWORDS,
        purpose: "rect total, start_vertex, start_instance, padding",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::NvapiOp98MarkerUav,
        register_kind: PcRegisterKind::Uav,
        shader_register: NVAPI_REGISTER,
        register_space: NVAPI_SPACE,
        kind: PcRootParamKind::DescriptorTableSingleUav {
            range_offset: 0,
            flags: PcDescriptorRangeFlags::DataVolatile,
            fixed_heap_slot: PC_SLOT_NVAPI_OP98_MARKER_UAV,
        },
        visibility: PcShaderVisibility::All,
        dwords: 1,
        purpose: "fixed NVAPI op98 marker at heap slot 999,998 only",
    },
    PcRootParam {
        ordinal: PcRootOrdinal::MaterialIdCbv,
        register_kind: PcRegisterKind::Cbv,
        shader_register: 6,
        register_space: 0,
        kind: PcRootParamKind::RootCbv {
            flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute,
        },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "immutable material IDs and metadata",
    },
    promoted_cbv(PcRootOrdinal::PromoB7, 7),
    promoted_cbv(PcRootOrdinal::PromoB8, 8),
    promoted_cbv(PcRootOrdinal::PromoB9, 9),
    promoted_cbv(PcRootOrdinal::PromoB10, 10),
    promoted_cbv(PcRootOrdinal::PromoB11, 11),
    promoted_cbv(PcRootOrdinal::PromoB12, 12),
    promoted_cbv(PcRootOrdinal::PromoB13, 13),
    promoted_cbv(PcRootOrdinal::PromoB14, 14),
    PcRootParam {
        ordinal: PcRootOrdinal::StaticViews,
        register_kind: PcRegisterKind::Srv,
        shader_register: 0,
        register_space: PC_STATIC_VIEW_SPACE,
        kind: PcRootParamKind::StaticViewTable,
        visibility: PcShaderVisibility::All,
        dwords: 1,
        purpose: "static descriptors for selected passes",
    },
];

const fn promoted_cbv(ordinal: PcRootOrdinal, shader_register: u32) -> PcRootParam {
    PcRootParam {
        ordinal,
        register_kind: PcRegisterKind::Cbv,
        shader_register,
        register_space: 0,
        kind: PcRootParamKind::RootCbv { flags: PcRootDescriptorFlags::DataStaticWhileSetAtExecute },
        visibility: PcShaderVisibility::All,
        dwords: 2,
        purpose: "fixed table constant reads",
    }
}

/// Static sampler binding entry (`s0..=s26 space0`) in canonical
/// [`TITLE_SAMPLERS`] order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcStaticSamplerSpec {
    pub shader_register: u32,
    pub register_space: u32,
    pub visibility: PcShaderVisibility,
    pub words: SamplerWords,
}

/// Returns the static sampler binding at `index` (`0..27`) in canonical
/// [`TITLE_SAMPLERS`] order (`s<index> space0`, visibility `ALL`).
pub const fn universal_static_sampler(index: usize) -> Option<PcStaticSamplerSpec> {
    if index >= UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        return None;
    }
    Some(PcStaticSamplerSpec {
        shader_register: index as u32,
        register_space: SAMPLER_SPACE,
        visibility: PcShaderVisibility::All,
        words: TITLE_SAMPLERS[index],
    })
}

/// Computes the sum of DWORDs across [`UNIVERSAL_PC_ROOT_PARAMS`].
pub const fn universal_root_dword_sum() -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < UNIVERSAL_PC_ROOT_PARAMS.len() {
        sum += UNIVERSAL_PC_ROOT_PARAMS[i].dwords;
        i += 1;
    }
    sum
}

// Compile-time invariants on the universal root spec.
const _: () = assert!(universal_root_dword_sum() == UNIVERSAL_PC_ROOT_DWORDS);
const _: () = assert!(UNIVERSAL_PC_STATIC_SAMPLER_COUNT == 27);
const _: () = assert!(UNIVERSAL_PC_ROOT_DWORDS == 48);

// ---------------------------------------------------------------------------
// Zero-Collision Top-of-Heap 1,000,000-Slot CBV/SRV/UAV View Partition
// ---------------------------------------------------------------------------

/// Total capacity of the single shader-visible CBV/SRV/UAV descriptor heap.
pub const PC_VIEW_HEAP_CAPACITY: u32 = 1_000_000;
/// Maximum legal absolute descriptor index (`999_999 == 0xF423F`).
pub const PC_MAX_VIEW_ID: u32 = PC_VIEW_HEAP_CAPACITY - 1;
/// Number of low bits reserved for the absolute descriptor index in handles and
/// 20-bit packed payloads (`2^20 = 1_048_576 > 1_000_000`).
pub const PC_VIEW_ID_BITS: u32 = 20;
/// Bitmask covering the 20-bit descriptor index field (`0xFFFFF`).
pub const PC_VIEW_ID_MASK: u32 = (1 << PC_VIEW_ID_BITS) - 1;

// -- Cuts 1–2 legacy embedded isolation region `[0, 607_808)` --

/// Start of the Cuts 1–2 legacy embedded title descriptor mirror (`[0, 606_782)`).
pub const PC_LEGACY_MIRROR_START: u32 = 0;
/// One past the end of the Cuts 1–2 legacy embedded title descriptor mirror (`606_782`).
pub const PC_LEGACY_MIRROR_END: u32 = 606_782;
/// Slot count of the Cuts 1–2 legacy embedded title descriptor mirror (`606_782`).
pub const PC_LEGACY_MIRROR_COUNT: u32 = PC_LEGACY_MIRROR_END - PC_LEGACY_MIRROR_START;

/// Slot `606_782`: legacy title-domain clamp null (Cuts 1–2 only).
pub const PC_SLOT_LEGACY_TITLE_CLAMP_NULL: u32 = 606_782;
/// Slot `606_783`: legacy `heap_view_slot` for surviving readers (never allocated).
pub const PC_SLOT_LEGACY_HEAP_VIEW: u32 = 606_783;

/// Start of the Cuts 1–2 contiguous `COPIES + 1` numbered memory-copy run (`[606_784, 607_808)`).
pub const PC_LEGACY_MEMORY_COPIES_START: u32 = 606_784;
/// Slot `606_784`: null raw UAV base of the numbered memory-copy run (`COPIES = 1,023` follow).
pub const PC_SLOT_LEGACY_MEMORY_NULL_UAV: u32 = PC_LEGACY_MEMORY_COPIES_START;
/// Slot count of the numbered memory-copy run (`1_024 = 1 null raw UAV + 1_023 copies`).
pub const PC_LEGACY_MEMORY_COPIES_COUNT: u32 = 1_024;
/// One past the end of the numbered memory-copy run (`607_808`).
pub const PC_LEGACY_MEMORY_COPIES_END: u32 =
    PC_LEGACY_MEMORY_COPIES_START + PC_LEGACY_MEMORY_COPIES_COUNT;

// -- PC Persistent Pool `[607_808, 799_039)` in Cuts 1–2; `[1, 799_039)` in Cut 3+ --

/// First PC persistent view slot in Cuts 1–2 (`607_808`).
pub const PC_PERSISTENT_POOL_START: u32 = 607_808;
/// One past the end of the PC persistent view pool (`799_039`, invariant across Cuts 1–3).
pub const PC_PERSISTENT_POOL_END: u32 = 799_039;
/// PC persistent view capacity in Cuts 1–2 (`191_231`).
pub const PC_PERSISTENT_POOL_COUNT: u32 = PC_PERSISTENT_POOL_END - PC_PERSISTENT_POOL_START;

/// Reserved invalid zero slot in Cut 3+ (`0`).
pub const PC_CUT3_RESERVED_INVALID_SLOT: u32 = 0;
/// First PC persistent view slot in Cut 3+ after legacy retirement (`1`).
pub const PC_CUT3_PERSISTENT_POOL_START: u32 = 1;
/// One past the end of the Cut 3+ persistent pool (`799_039`).
pub const PC_CUT3_PERSISTENT_POOL_END: u32 = PC_PERSISTENT_POOL_END;
/// PC persistent view capacity in Cut 3+ (`799_038`).
pub const PC_CUT3_PERSISTENT_POOL_COUNT: u32 =
    PC_CUT3_PERSISTENT_POOL_END - PC_CUT3_PERSISTENT_POOL_START;

// -- PC Transient Ring `[799_039, 995_647)` (3 x 65,536 slices) --

/// Entries per frame slice in the PC transient ring (`65_536`).
pub const PC_TRANSIENT_SLICE_SIZE: u32 = 65_536;
/// Number of in-flight frame slices in the PC transient ring (`3`).
pub const PC_TRANSIENT_SLICE_COUNT: u32 = 3;
/// Start of the PC transient ring (`799_039`, invariant across Cuts 1–3).
pub const PC_TRANSIENT_POOL_START: u32 = 799_039;
/// Total slots in the PC transient ring (`196_608 = 3 * 65_536`).
pub const PC_TRANSIENT_POOL_COUNT: u32 = PC_TRANSIENT_SLICE_SIZE * PC_TRANSIENT_SLICE_COUNT;
/// One past the end of the PC transient ring (`995_647`, invariant across Cuts 1–3).
pub const PC_TRANSIENT_POOL_END: u32 = PC_TRANSIENT_POOL_START + PC_TRANSIENT_POOL_COUNT;
/// Exact half-open slice boundaries `[slice0_start, slice1_start, slice2_start, ring_end]`.
pub const PC_TRANSIENT_SLICE_BOUNDS: [u32; 4] = [
    PC_TRANSIENT_POOL_START,
    PC_TRANSIENT_POOL_START + PC_TRANSIENT_SLICE_SIZE,
    PC_TRANSIENT_POOL_START + 2 * PC_TRANSIENT_SLICE_SIZE,
    PC_TRANSIENT_POOL_END,
];

// -- PC Globals `[995_647, 999_743)` (4,096 slots) --

/// Start of the 4,096-slot PC globals region (`995_647`, invariant across Cuts 1–3).
pub const PC_GLOBALS_START: u32 = 995_647;
/// Total capacity of the PC globals region (`4_096`).
pub const PC_GLOBALS_COUNT: u32 = 4_096;
/// One past the end of the PC globals region (`999_743`, invariant across Cuts 1–3).
pub const PC_GLOBALS_END: u32 = PC_GLOBALS_START + PC_GLOBALS_COUNT;

/// Start of the 256-slot `PlaneRing` global views (`[995_647, 995_903)`).
pub const PC_GLOBAL_PLANES_START: u32 = PC_GLOBALS_START;
/// Number of dedicated `PlaneRing` global views (`256`).
pub const PC_GLOBAL_PLANES_COUNT: u32 = 256;
/// One past the end of the `PlaneRing` global views (`995_903`).
pub const PC_GLOBAL_PLANES_END: u32 = PC_GLOBAL_PLANES_START + PC_GLOBAL_PLANES_COUNT;

/// Slot `995_903`: residual `t255` stride SRV as ordinary typed shader resource (Cuts 1–2).
pub const PC_SLOT_GLOBAL_STRIDE_SRV: u32 = 995_903;
/// Slot `995_904`: residual `t253` shift SRV as ordinary typed shader resource (Cuts 1–2).
pub const PC_SLOT_GLOBAL_SHIFT_SRV: u32 = 995_904;
/// Slot `995_905`: residual `t254` memory directory SRV as ordinary typed shader resource (Cuts 1–2).
pub const PC_SLOT_GLOBAL_DIRECTORY_SRV: u32 = 995_905;
/// Slot `995_906`: residual `u253` memory fault UAV as ordinary typed shader resource (Cuts 1–2).
pub const PC_SLOT_GLOBAL_FAULT_UAV: u32 = 995_906;
/// First general slot after the fixed global views.
pub const PC_GLOBALS_GENERAL_START: u32 = PC_SLOT_GLOBAL_FAULT_UAV + 1;
/// One past the end of the general PC globals balance (`999_743`).
pub const PC_GLOBALS_GENERAL_END: u32 = PC_GLOBALS_END;

// -- Permanent Top Default Block `[999_743, 999_999)` (256 slots) + End Clamp `999_999` --

/// Start of the permanent 256-slot top default/marker block (`[999_743, 999_999)`).
pub const PC_DEFAULT_BLOCK_START: u32 = 999_743;
/// Number of permanent top default/marker slots (`256`).
pub const PC_DEFAULT_BLOCK_COUNT: u32 = 256;
/// One past the end of the permanent top default block (`999_999`).
pub const PC_DEFAULT_BLOCK_END: u32 = PC_DEFAULT_BLOCK_START + PC_DEFAULT_BLOCK_COUNT;

/// Backward-compatible alias for the permanent 256-slot reserved default block count.
pub const PC_RESERVED_SLOT_COUNT: u32 = PC_DEFAULT_BLOCK_COUNT;
/// First Cuts 1–2 PC persistent pool slot (`607_808`).
pub const PC_POOL_SLOT_START: u32 = PC_PERSISTENT_POOL_START;
/// Total Cuts 1–2 dynamic + persistent PC pool capacity (`387_839 = persistent + transient`).
pub const PC_POOL_SLOT_COUNT: u32 = PC_PERSISTENT_POOL_COUNT + PC_TRANSIENT_POOL_COUNT;

/// Permanent slot `999_743`: invalid token backed by a real null SRV.
pub const PC_SLOT_INVALID_NULL_SRV: u32 = 999_743;
/// Permanent slots `999_744..=999_747`: four explicit typed fallback classes
/// (corresponding to retail selector bytes `0..=3` at `0x75de4a0/+4/+8/+c`).
pub const PC_SLOT_FALLBACK_CLASS_0: u32 = 999_744;
pub const PC_SLOT_FALLBACK_CLASS_1: u32 = 999_745;
pub const PC_SLOT_FALLBACK_CLASS_2: u32 = 999_746;
pub const PC_SLOT_FALLBACK_CLASS_3: u32 = 999_747;
/// Permanent slot `999_996`: loop report diagnostic UAV.
pub const PC_SLOT_LOOP_REPORT_UAV: u32 = 999_996;
/// Permanent slot `999_997`: mesh report diagnostic UAV.
pub const PC_SLOT_MESH_REPORT_UAV: u32 = 999_997;
/// Permanent slot `999_998`: fixed NVAPI op98 extension marker UAV (Root Ordinal 8 only).
pub const PC_SLOT_NVAPI_OP98_MARKER_UAV: u32 = 999_998;
/// Permanent slot `999_999`: physical end-of-heap clamp null only.
pub const PC_SLOT_PHYSICAL_END_CLAMP_NULL: u32 = 999_999;

// ---------------------------------------------------------------------------
// Zero-Collision Top-of-Heap 2,048-Slot Sampler Heap Partition
// ---------------------------------------------------------------------------

/// Total capacity of the shader-visible dynamic sampler heap (`2,048` entries).
pub const PC_SAMPLER_HEAP_CAPACITY: u32 = 2_048;
/// Maximum legal dynamic sampler heap index (`2,047`).
pub const PC_MAX_SAMPLER_ID: u32 = PC_SAMPLER_HEAP_CAPACITY - 1;

/// Start of the Cuts 1–2 legacy title sampler mirror (`[0, 128)`).
pub const PC_LEGACY_SAMPLER_MIRROR_START: u32 = 0;
/// One past the end of the Cuts 1–2 legacy title sampler mirror (`128`).
pub const PC_LEGACY_SAMPLER_MIRROR_END: u32 = 128;
/// Count of legacy title sampler mirror slots (`128`).
pub const PC_LEGACY_SAMPLER_MIRROR_COUNT: u32 =
    PC_LEGACY_SAMPLER_MIRROR_END - PC_LEGACY_SAMPLER_MIRROR_START;
/// Plain linear-clamp pad between retail title samplers and clamp slot (`[128, 255)`).
pub const PC_LEGACY_SAMPLER_PAD_START: u32 = PC_LEGACY_SAMPLER_MIRROR_END;
pub const PC_LEGACY_SAMPLER_PAD_END: u32 = PC_LEGACY_SAMPLER_CLAMP_SLOT;
/// Slot `255`: clamp target for unconverted `SamplerHeap` computed reads in Cuts 1–2.
pub const PC_LEGACY_SAMPLER_CLAMP_SLOT: u32 = 255;

/// First deduplicated dynamic PC sampler slot in Cuts 1–2 (`[256, 2045)`).
pub const PC_SAMPLER_POOL_START: u32 = 256;
/// One past the end of the deduplicated dynamic PC sampler pool (`2,045`).
pub const PC_SAMPLER_POOL_END: u32 = 2_045;
/// Capacity of the dynamic PC sampler pool in Cuts 1–2 (`1,789`).
pub const PC_SAMPLER_POOL_COUNT: u32 = PC_SAMPLER_POOL_END - PC_SAMPLER_POOL_START;
/// First deduplicated dynamic PC sampler slot in Cut 3+ (`[1, 2045)`).
pub const PC_CUT3_SAMPLER_POOL_START: u32 = 1;
/// Capacity of the dynamic PC sampler pool in Cut 3+ (`2,044`).
pub const PC_CUT3_SAMPLER_POOL_COUNT: u32 = PC_SAMPLER_POOL_END - PC_CUT3_SAMPLER_POOL_START;

/// Permanent sampler slot `2,045`: default sampler (stable across Cuts 1–3).
pub const PC_SAMPLER_SLOT_DEFAULT: u32 = 2_045;
/// Permanent sampler slot `2,046`: comparison sampler (stable across Cuts 1–3).
pub const PC_SAMPLER_SLOT_COMPARISON: u32 = 2_046;
/// Permanent sampler slot `2,047`: physical end-of-heap clamp fallback sampler.
pub const PC_SAMPLER_SLOT_END_CLAMP: u32 = 2_047;

// Compile-time contiguity & disjointness proofs for the 1,000,000-slot view partition.
const _: () = assert!(PC_MAX_VIEW_ID == 0xF_423F);
const _: () = assert!(PC_MAX_VIEW_ID < (1 << PC_VIEW_ID_BITS));
const _: () = assert!(PC_LEGACY_MIRROR_START == 0);
const _: () = assert!(PC_LEGACY_MIRROR_END == PC_SLOT_LEGACY_TITLE_CLAMP_NULL);
const _: () = assert!(PC_SLOT_LEGACY_TITLE_CLAMP_NULL + 1 == PC_SLOT_LEGACY_HEAP_VIEW);
const _: () = assert!(PC_SLOT_LEGACY_HEAP_VIEW + 1 == PC_LEGACY_MEMORY_COPIES_START);
const _: () = assert!(PC_LEGACY_MEMORY_COPIES_COUNT == 1_024);
const _: () = assert!(PC_LEGACY_MEMORY_COPIES_END == PC_PERSISTENT_POOL_START);
const _: () = assert!(PC_PERSISTENT_POOL_COUNT == 191_231);
const _: () = assert!(PC_PERSISTENT_POOL_END == PC_TRANSIENT_POOL_START);
const _: () = assert!(PC_TRANSIENT_POOL_COUNT == 196_608);
const _: () = assert!(PC_TRANSIENT_SLICE_BOUNDS[0] == 799_039);
const _: () = assert!(PC_TRANSIENT_SLICE_BOUNDS[1] == 864_575);
const _: () = assert!(PC_TRANSIENT_SLICE_BOUNDS[2] == 930_111);
const _: () = assert!(PC_TRANSIENT_SLICE_BOUNDS[3] == 995_647);
const _: () = assert!(PC_TRANSIENT_POOL_END == PC_GLOBALS_START);
const _: () = assert!(PC_GLOBAL_PLANES_START == PC_GLOBALS_START);
const _: () = assert!(PC_GLOBAL_PLANES_END == PC_SLOT_GLOBAL_STRIDE_SRV);
const _: () = assert!(PC_SLOT_GLOBAL_STRIDE_SRV + 1 == PC_SLOT_GLOBAL_SHIFT_SRV);
const _: () = assert!(PC_SLOT_GLOBAL_SHIFT_SRV + 1 == PC_SLOT_GLOBAL_DIRECTORY_SRV);
const _: () = assert!(PC_SLOT_GLOBAL_DIRECTORY_SRV + 1 == PC_SLOT_GLOBAL_FAULT_UAV);
const _: () = assert!(PC_INLINE_ID_SLOTS as u32 + 1 == PC_INLINE_GROUP_X_BASE_DWORD);
const _: () = assert!(PC_INLINE_QUAD_MASK_DWORD + 2 == PC_INLINE_CONST_DWORDS);
const _: () = assert!(PC_GLOBALS_GENERAL_START < PC_GLOBALS_GENERAL_END);
const _: () = assert!(PC_GLOBALS_END == PC_DEFAULT_BLOCK_START);
const _: () = assert!(PC_DEFAULT_BLOCK_COUNT == 256);
const _: () = assert!(PC_SLOT_INVALID_NULL_SRV == PC_DEFAULT_BLOCK_START);
const _: () = assert!(PC_SLOT_FALLBACK_CLASS_0 == PC_SLOT_INVALID_NULL_SRV + 1);
const _: () = assert!(PC_SLOT_FALLBACK_CLASS_3 == PC_SLOT_FALLBACK_CLASS_0 + 3);
const _: () = assert!(PC_SLOT_LOOP_REPORT_UAV + 1 == PC_SLOT_MESH_REPORT_UAV);
const _: () = assert!(PC_SLOT_MESH_REPORT_UAV + 1 == PC_SLOT_NVAPI_OP98_MARKER_UAV);
const _: () = assert!(PC_SLOT_NVAPI_OP98_MARKER_UAV + 1 == PC_DEFAULT_BLOCK_END);
const _: () = assert!(PC_DEFAULT_BLOCK_END == PC_SLOT_PHYSICAL_END_CLAMP_NULL);
const _: () = assert!(PC_SLOT_PHYSICAL_END_CLAMP_NULL + 1 == PC_VIEW_HEAP_CAPACITY);
const _: () = assert!(
    PC_LEGACY_MIRROR_COUNT
        + 1
        + 1
        + PC_LEGACY_MEMORY_COPIES_COUNT
        + PC_PERSISTENT_POOL_COUNT
        + PC_TRANSIENT_POOL_COUNT
        + PC_GLOBALS_COUNT
        + PC_DEFAULT_BLOCK_COUNT
        + 1
        == PC_VIEW_HEAP_CAPACITY
);
const _: () = assert!(
    1 + PC_CUT3_PERSISTENT_POOL_COUNT
        + PC_TRANSIENT_POOL_COUNT
        + PC_GLOBALS_COUNT
        + PC_DEFAULT_BLOCK_COUNT
        + 1
        == PC_VIEW_HEAP_CAPACITY
);

// Compile-time contiguity & disjointness proofs for the 2,048-slot sampler partition.
const _: () = assert!(PC_LEGACY_SAMPLER_MIRROR_START == 0);
const _: () = assert!(PC_LEGACY_SAMPLER_MIRROR_END == 128);
const _: () = assert!(PC_LEGACY_SAMPLER_PAD_START == PC_LEGACY_SAMPLER_MIRROR_END);
const _: () = assert!(PC_LEGACY_SAMPLER_PAD_END == PC_LEGACY_SAMPLER_CLAMP_SLOT);
const _: () = assert!(PC_LEGACY_SAMPLER_CLAMP_SLOT + 1 == PC_SAMPLER_POOL_START);
const _: () = assert!(PC_SAMPLER_POOL_COUNT == 1_789);
const _: () = assert!(PC_SAMPLER_POOL_END == PC_SAMPLER_SLOT_DEFAULT);
const _: () = assert!(PC_SAMPLER_SLOT_DEFAULT + 1 == PC_SAMPLER_SLOT_COMPARISON);
const _: () = assert!(PC_SAMPLER_SLOT_COMPARISON + 1 == PC_SAMPLER_SLOT_END_CLAMP);
const _: () = assert!(PC_SAMPLER_SLOT_END_CLAMP + 1 == PC_SAMPLER_HEAP_CAPACITY);

/// Heap partition cut mode governing legacy isolation vs Cut 3 reclaimed space.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcCutMode {
    /// Cuts 1–2: legacy embedded title mirror `[0, 606_782)`, title clamp `606_782`,
    /// heap view `606_783`, and memory copies `[606_784, 607_808)` stay isolated
    /// from the PC persistent pool `[607_808, 799_039)`.
    Cuts1To2 = 1,
    /// Cut 3+: legacy embedded domain retired; slot `0` is reserved invalid and
    /// PC persistent views expand down to `[1, 799_039)` with zero shift to any
    /// transient, global, or top default fixed slot.
    Cut3Final = 3,
    /// Slot `i < title_records` is the title's own view record `i`, slot `0` included. A `title_records` of `0`
    /// is a heap whose title region is not sized yet and holds no title slot.
    Identity { title_records: u32 } = 4,
}

/// The most title view records an identity heap holds below the fixed transient ring, one guard slot included.
pub const PC_IDENTITY_MAX_TITLE_RECORDS: u32 = PC_PERSISTENT_POOL_END - 1;

impl PcCutMode {
    /// An identity heap of `title_records` title view slots; refuses a count that would reach the transient ring.
    pub const fn identity(title_records: u32) -> Result<Self, PcAbiError> {
        if title_records > PC_IDENTITY_MAX_TITLE_RECORDS {
            return Err(PcAbiError::TitleRecordsOutOfRange { title_records });
        }
        Ok(Self::Identity { title_records })
    }

    /// The slots `[0, n)` that only the title record mirror writes; empty outside identity mode.
    pub const fn title_records(self) -> u32 {
        match self {
            Self::Identity { title_records } => title_records,
            Self::Cuts1To2 | Self::Cut3Final => 0,
        }
    }

    /// The first slot of the persistent pool, which always ends at [`PC_PERSISTENT_POOL_END`].
    pub const fn persistent_pool_start(self) -> u32 {
        match self {
            Self::Cuts1To2 => PC_PERSISTENT_POOL_START,
            Self::Cut3Final => PC_CUT3_PERSISTENT_POOL_START,
            Self::Identity { title_records } => {
                if title_records <= PC_LEGACY_MIRROR_END {
                    PC_PERSISTENT_POOL_START
                } else if title_records <= PC_IDENTITY_MAX_TITLE_RECORDS {
                    title_records + 1
                } else {
                    PC_PERSISTENT_POOL_END
                }
            }
        }
    }
}

/// Exact ownership role of every slot in the 1,000,000-slot CBV/SRV/UAV view heap.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcSlotRole {
    /// `[0, 606_782)` in Cuts 1–2: legacy embedded title mirror only.
    LegacyMirror = 0,
    /// `606_782` in Cuts 1–2: legacy title-domain clamp null.
    LegacyClampNull = 1,
    /// `606_783` in Cuts 1–2: legacy `heap_view_slot` (never allocated).
    LegacyHeapView = 2,
    /// `[606_784, 607_808)` in Cuts 1–2: contiguous `COPIES + 1` numbered memory-copy run.
    LegacyMemoryCopy = 3,
    /// `0` in Cut 3+: reserved invalid zero slot.
    Cut3ReservedZero = 4,
    /// `[607_808, 799_039)` in Cuts 1–2, or `[1, 799_039)` in Cut 3+: PC persistent pool.
    PersistentPool = 5,
    /// `[799_039, 995_647)`: 3 x 65,536 frame-ring transient view slices.
    TransientPool = 6,
    /// `[995_647, 995_903)`: 256 `PlaneRing` global views.
    GlobalPlane = 7,
    /// `995_903..=995_906`: stride SRV, shift SRV, directory SRV, fault UAV.
    GlobalSideResource = 8,
    /// `[995_907, 999_743)`: kind-reserved PC global views balance.
    GlobalReserved = 9,
    /// `999_743`: permanent invalid-token null SRV.
    InvalidNull = 10,
    /// `999_744..=999_747`: four permanent retail fallback classes (selectors `0..=3`).
    RetailFallback = 11,
    /// Typed null descriptor in `[999_748, 999_996)` (base or extended catalog).
    TypedNull = 12,
    /// Writable UAV sink descriptor in `[999_748, 999_996)` (base or extended catalog).
    TypedUavSink = 13,
    /// Unused reserved room inside `[PC_TYPED_DEFAULT_EXT_END, 999_996)` for future typed defaults.
    DefaultBlockSpare = 14,
    /// `999_996..=999_997`: loop report and mesh report diagnostic UAV markers.
    DiagnosticMarker = 15,
    /// `999_998`: fixed NVAPI op98 extension marker UAV (Root Ordinal 8 only).
    NvapiOp98Marker = 16,
    /// `999_999`: physical end-of-heap clamp null only.
    PhysicalEndClamp = 17,
    /// `[0, title_records)` in identity mode: the title's own view records, written only by their mirror.
    TitleIdentity = 18,
    /// The null slots between the title records and the persistent pool in identity mode.
    TitleIdentityGuard = 19,
}

impl PcSlotRole {
    pub const COUNT: usize = 20;

    /// True if this slot belongs to the PC persistent or transient allocator pools.
    pub const fn is_pc_pool(self) -> bool {
        matches!(self, Self::PersistentPool | Self::TransientPool)
    }

    /// True if this slot belongs to the 4,096-slot PC globals region.
    pub const fn is_pc_global(self) -> bool {
        matches!(
            self,
            Self::GlobalPlane
                | Self::GlobalSideResource
                | Self::GlobalReserved
        )
    }

    /// True if this slot belongs to the Cuts 1–2 isolated legacy embedded domain.
    pub const fn is_legacy(self) -> bool {
        matches!(
            self,
            Self::LegacyMirror
                | Self::LegacyClampNull
                | Self::LegacyHeapView
                | Self::LegacyMemoryCopy
        )
    }
}

/// Exact ownership role of every slot in the 2,048-slot shader-visible sampler heap.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcSamplerSlotRole {
    /// `[0, 128)` in Cuts 1–2: legacy title sampler mirror.
    LegacyMirror = 0,
    /// `[128, 255)` in Cuts 1–2: plain linear-clamp pad above retail title samplers.
    LegacyPad = 1,
    /// `255` in Cuts 1–2: clamp fallback for unconverted `SamplerHeap` computed reads.
    LegacyClamp = 2,
    /// `0` in Cut 3+: reserved invalid/default-plain slot.
    Cut3ReservedZero = 3,
    /// `[256, 2045)` in Cuts 1–2, or `[1, 2045)` in Cut 3+: deduplicated dynamic PC samplers.
    DynamicPool = 4,
    /// `2,045`: permanent default PC sampler.
    DefaultSampler = 5,
    /// `2,046`: permanent comparison PC sampler.
    ComparisonSampler = 6,
    /// `2,047`: physical end-of-heap clamp sampler.
    PhysicalEndClamp = 7,
}

/// Classifies any CBV/SRV/UAV view heap slot `id` under `cut_mode`.
///
/// Returns `None` strictly for out-of-range IDs (`id > PC_MAX_VIEW_ID`).
pub const fn classify_view_slot(id: u32, cut_mode: PcCutMode) -> Option<PcSlotRole> {
    if id > PC_MAX_VIEW_ID {
        return None;
    }
    if id == PC_SLOT_PHYSICAL_END_CLAMP_NULL {
        return Some(PcSlotRole::PhysicalEndClamp);
    }
    if id == PC_SLOT_NVAPI_OP98_MARKER_UAV {
        return Some(PcSlotRole::NvapiOp98Marker);
    }
    if id == PC_SLOT_LOOP_REPORT_UAV || id == PC_SLOT_MESH_REPORT_UAV {
        return Some(PcSlotRole::DiagnosticMarker);
    }
    if id >= PC_TYPED_DEFAULT_START && id < PC_SLOT_LOOP_REPORT_UAV {
        return match extended_typed_default_at(id) {
            Some(entry) => match entry.role {
                PcTypedDefaultRole::Null => Some(PcSlotRole::TypedNull),
                PcTypedDefaultRole::WritableSink => Some(PcSlotRole::TypedUavSink),
            },
            None => Some(PcSlotRole::DefaultBlockSpare),
        };
    }
    if id >= PC_SLOT_FALLBACK_CLASS_0 && id <= PC_SLOT_FALLBACK_CLASS_3 {
        return Some(PcSlotRole::RetailFallback);
    }
    if id == PC_SLOT_INVALID_NULL_SRV {
        return Some(PcSlotRole::InvalidNull);
    }
    if id >= PC_GLOBALS_START && id < PC_GLOBALS_END {
        if id < PC_GLOBAL_PLANES_END {
            return Some(PcSlotRole::GlobalPlane);
        }
        if id >= PC_SLOT_GLOBAL_STRIDE_SRV && id <= PC_SLOT_GLOBAL_FAULT_UAV {
            return Some(PcSlotRole::GlobalSideResource);
        }
        return Some(PcSlotRole::GlobalReserved);
    }
    if id >= PC_TRANSIENT_POOL_START && id < PC_TRANSIENT_POOL_END {
        return Some(PcSlotRole::TransientPool);
    }
    match cut_mode {
        PcCutMode::Cuts1To2 => {
            if id >= PC_PERSISTENT_POOL_START && id < PC_PERSISTENT_POOL_END {
                Some(PcSlotRole::PersistentPool)
            } else if id >= PC_LEGACY_MEMORY_COPIES_START && id < PC_LEGACY_MEMORY_COPIES_END {
                Some(PcSlotRole::LegacyMemoryCopy)
            } else if id == PC_SLOT_LEGACY_HEAP_VIEW {
                Some(PcSlotRole::LegacyHeapView)
            } else if id == PC_SLOT_LEGACY_TITLE_CLAMP_NULL {
                Some(PcSlotRole::LegacyClampNull)
            } else {
                Some(PcSlotRole::LegacyMirror)
            }
        }
        PcCutMode::Cut3Final => {
            if id == PC_CUT3_RESERVED_INVALID_SLOT {
                Some(PcSlotRole::Cut3ReservedZero)
            } else {
                Some(PcSlotRole::PersistentPool)
            }
        }
        PcCutMode::Identity { title_records } => {
            if id < title_records {
                Some(PcSlotRole::TitleIdentity)
            } else if id < cut_mode.persistent_pool_start() {
                Some(PcSlotRole::TitleIdentityGuard)
            } else {
                Some(PcSlotRole::PersistentPool)
            }
        }
    }
}

/// Returns the transient ring slice index (`0`, `1`, or `2`) if `id` lies in
/// `[PC_TRANSIENT_POOL_START, PC_TRANSIENT_POOL_END)`.
pub const fn transient_slice_index(id: u32) -> Option<u32> {
    if id < PC_TRANSIENT_POOL_START || id >= PC_TRANSIENT_POOL_END {
        return None;
    }
    Some((id - PC_TRANSIENT_POOL_START) / PC_TRANSIENT_SLICE_SIZE)
}

/// Classifies any sampler heap slot `id` under `cut_mode`.
///
/// Returns `None` strictly for out-of-range IDs (`id > PC_MAX_SAMPLER_ID`).
pub const fn classify_sampler_slot(id: u32, cut_mode: PcCutMode) -> Option<PcSamplerSlotRole> {
    if id > PC_MAX_SAMPLER_ID {
        return None;
    }
    if id == PC_SAMPLER_SLOT_END_CLAMP {
        return Some(PcSamplerSlotRole::PhysicalEndClamp);
    }
    if id == PC_SAMPLER_SLOT_COMPARISON {
        return Some(PcSamplerSlotRole::ComparisonSampler);
    }
    if id == PC_SAMPLER_SLOT_DEFAULT {
        return Some(PcSamplerSlotRole::DefaultSampler);
    }
    match cut_mode {
        PcCutMode::Cuts1To2 | PcCutMode::Identity { .. } => {
            if id >= PC_SAMPLER_POOL_START {
                Some(PcSamplerSlotRole::DynamicPool)
            } else if id == PC_LEGACY_SAMPLER_CLAMP_SLOT {
                Some(PcSamplerSlotRole::LegacyClamp)
            } else if id >= PC_LEGACY_SAMPLER_MIRROR_END {
                Some(PcSamplerSlotRole::LegacyPad)
            } else {
                Some(PcSamplerSlotRole::LegacyMirror)
            }
        }
        PcCutMode::Cut3Final => {
            if id == 0 {
                Some(PcSamplerSlotRole::Cut3ReservedZero)
            } else {
                Some(PcSamplerSlotRole::DynamicPool)
            }
        }
    }
}

/// Error type for all Phase 2 PC ABI validation, handle decoding, payload
/// encoding, and layout linking checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PcAbiError {
    #[error("view id {id} exceeds max legal heap id {PC_MAX_VIEW_ID}")]
    ViewIdOutOfRange { id: u32 },
    #[error("{title_records} title view records exceed the {PC_IDENTITY_MAX_TITLE_RECORDS} an identity heap holds")]
    TitleRecordsOutOfRange { title_records: u32 },
    #[error("view id {id} is not permitted by slot policy (reserved or wrong partition)")]
    ReservedViewSlot { id: u32 },
    #[error("view id {id} has role {actual:?}, expected {expected:?}")]
    WrongSlotRole {
        id: u32,
        expected: PcSlotRole,
        actual: PcSlotRole,
    },
    #[error("sampler id {id} exceeds max legal sampler id {PC_MAX_SAMPLER_ID}")]
    SamplerIdOutOfRange { id: u32 },
    #[error("sampler id {id} falls outside dynamic sampler pool")]
    ReservedSamplerSlot { id: u32 },
    #[error("fallback class selector {selector} out of range (expected 0..=3)")]
    InvalidFallbackSelector { selector: u8 },
    #[error("handle is absent (all-zero)")]
    AbsentHandle,
    #[error("handle has non-zero reserved bits {bits:#x}")]
    NonZeroReservedBits { bits: u32 },
    #[error("handle has zero generation")]
    ZeroGeneration,
    #[error("handle generation mismatch: handle={handle_gen}, live={live_gen}")]
    StaleGeneration { handle_gen: u32, live_gen: u32 },
    #[error("unknown view kind tag {tag}")]
    InvalidViewKind { tag: u8 },
    #[error("view kind mismatch: expected {expected:?}, got {actual:?}")]
    WrongViewKind {
        expected: PcViewKind,
        actual: PcViewKind,
    },
    #[error("CPU CBV slice handle cannot be converted to a GPU descriptor heap ID")]
    CpuSliceNotHeapView,
    #[error("non-zero raw DWORD prefix {prefix} is only valid for raw buffer views, not {kind:?}")]
    InvalidRawPrefix { prefix: u8, kind: PcViewKind },
    #[error("raw DWORD prefix {prefix} exceeds 2-bit limit (0..=3)")]
    RawPrefixOutOfRange { prefix: u8 },
    #[error("packed field tag {tag:#x} exceeds {bits}-bit limit")]
    TagOutOfRange { tag: u32, bits: u32 },
    #[error("widened record has non-zero padding {pad:#x}")]
    NonZeroPadding { pad: u16 },
    #[error("CBV slice offset {byte_offset} is not {PC_CBV_ALIGNMENT_BYTES}-byte aligned")]
    CbSliceUnaligned { byte_offset: u32 },
    #[error("CBV bank {bank:?} byte length {byte_len} is not {PC_CBV_ALIGNMENT_BYTES}-byte aligned")]
    CbBankSpanUnaligned { bank: PcCbvBank, byte_len: u32 },
    #[error("CBV bank mismatch: expected {expected:?}, got {actual:?}")]
    CbBankMismatch { expected: PcCbvBank, actual: PcCbvBank },
    #[error("CBV slice [{byte_offset}..+{byte_len}] exceeds {PC_CBV_MAX_BYTES}-byte CBV limit")]
    CbSliceOutOfBounds { byte_offset: u32, byte_len: u32 },
    #[error("unknown PcAccessFlags bits {bits:#x}")]
    UnknownAccessFlags { bits: u32 },
    #[error("pass ID block index {index} exceeds max {PC_PASS_ID_BLOCK_MAX_DWORDS} DWORDs")]
    PassIdBlockOverflow { index: u32 },
    #[error("duplicate binding key in stage {stage:?} for semantic {semantic_id}[{array_element}]")]
    DuplicateStageBinding {
        stage: PcStage,
        semantic_id: u32,
        array_element: u32,
    },
    #[error("hole in array binding for semantic {semantic_id} (stage {stage:?}): expected element {expected_element}, found {found_element}")]
    ArrayBindingHole {
        stage: Option<PcStage>,
        semantic_id: u32,
        expected_element: u32,
        found_element: u32,
    },
    #[error("mixed inline (b4) and dynamic (b5) addressing in array binding for semantic {semantic_id} (stage {stage:?})")]
    MixedInlineDynamicArray {
        stage: Option<PcStage>,
        semantic_id: u32,
    },
    #[error("inconsistent producer descriptor across elements of array semantic {semantic_id}[{array_element}] in stage {stage:?}")]
    InconsistentArrayProducer {
        stage: PcStage,
        semantic_id: u32,
        array_element: u32,
    },
    #[error("pipeline family mismatch: expected {expected:?}, got {actual:?}")]
    PipelineFamilyMismatch {
        expected: PcPipelineFamily,
        actual: PcPipelineFamily,
    },
    #[error("pipeline variant mismatch: expected {expected}, got {actual}")]
    PipelineVariantMismatch { expected: u32, actual: u32 },
    #[error("duplicate stage {stage:?} in pass link")]
    DuplicateStageInPass { stage: PcStage },
    #[error("universal root signature validation failed: {reason}")]
    InvalidRootSpec { reason: &'static str },
    #[error("invalid inlined constant rows: {reason}")]
    InvalidInlineCbv { reason: &'static str },
    #[error("reserved slot {id} holds the typed default of {actual:?}, not {expected:?}")]
    WrongTypedDefault {
        id: u32,
        expected: PcTypedView,
        actual: PcTypedView,
    },
    #[error("fixed global slot {id} holds {actual:?}, not {expected:?}")]
    WrongGlobalView {
        id: u32,
        expected: PcTypedView,
        actual: PcTypedView,
    },
    #[error("global slot {id} is an undeclared GlobalReserved slot")]
    UndeclaredGlobalSlot { id: u32 },
    #[error("reserved slot {id} holds component class {actual:?}, not {expected:?}")]
    WrongTypedDefaultComponent {
        id: u32,
        expected: PcComponentType,
        actual: PcComponentType,
    },
    #[error("{view:?} has no typed default in the reserved catalog")]
    UnknownTypedView { view: PcTypedView },
}

/// Role-aware slot admission policy when encoding or validating a heap view ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PcSlotPolicy {
    /// PC persistent + transient allocator pool slots only
    /// (`[607_808, 995_647)` in Cuts 1–2; `[1, 995_647)` in Cut 3+).
    PoolOnly,
    /// PC persistent + transient + declared fixed PC globals
    /// (`[607_808, 995_907)` in Cuts 1–2; `[1, 995_907)` in Cut 3+).
    PoolOrGlobal,
    /// PC persistent + transient + declared fixed PC globals OR permanent
    /// retail fallback classes (`999_744..=999_747`).
    PoolOrFallback,
    /// PC persistent pool only (`[607_808, 799_039)` in Cuts 1–2; `[1, 799_039)` in Cut 3+).
    PersistentOnly,
    /// PC transient ring only (`[799_039, 995_647)`).
    TransientOnly,
    /// Declared fixed PC globals only (`[995_647, 995_907)`).
    GlobalOnly,
    /// Cuts 1–2 isolated legacy embedded title mirror only (`[0, 606_782)`).
    LegacyMirrorOnly,
    /// Exact single [`PcSlotRole`] match.
    ExactRole(PcSlotRole),
}

/// Returns the exact declared [`PcTypedView`] of a fixed PC global slot in
/// `[995_647, 995_907)`, or `None` for any undeclared `GlobalReserved` slot
/// (`[995_907, 999_743)`) or non-global slot.
///
/// Fixed global assignments:
/// - `[995_647, 995_903)`: `PlaneRing` (`Texture2DArray` SRV)
/// - `995_903`: `PC_SLOT_GLOBAL_STRIDE_SRV` (`t255` raw buffer SRV)
/// - `995_904`: `PC_SLOT_GLOBAL_SHIFT_SRV` (`t253` raw buffer SRV)
/// - `995_905`: `PC_SLOT_GLOBAL_DIRECTORY_SRV` (`t254` raw buffer SRV)
/// - `995_906`: `PC_SLOT_GLOBAL_FAULT_UAV` (`u253` raw buffer UAV)
pub const fn fixed_global_view(slot: u32) -> Option<PcTypedView> {
    if slot >= PC_GLOBAL_PLANES_START && slot < PC_GLOBAL_PLANES_END {
        return Some(PcTypedView::new(
            PcViewKind::TextureSrv,
            PcResourceShape::Texture2DArray,
        ));
    }
    match slot {
        PC_SLOT_GLOBAL_STRIDE_SRV
        | PC_SLOT_GLOBAL_SHIFT_SRV
        | PC_SLOT_GLOBAL_DIRECTORY_SRV => {
            Some(PcTypedView::new(
                PcViewKind::RawSrv,
                PcResourceShape::BufferRaw,
            ))
        }
        PC_SLOT_GLOBAL_FAULT_UAV => Some(PcTypedView::new(
            PcViewKind::RawUav,
            PcResourceShape::BufferRaw,
        )),
        _ => None,
    }
}

/// Validates a GPU descriptor heap ID under `policy` and `cut_mode`.
///
/// Always rejects out-of-range IDs (`>= 1_000_000`), undeclared `GlobalReserved`
/// slots (`[995_907, 999_743)`), invalid null `999_743`, diagnostic markers
/// `999_996..=999_997`, NVAPI op98 marker `999_998`, and physical end clamp
/// `999_999` unless explicitly requested via `ExactRole`.
pub const fn validate_view_id_in_mode(
    id: u32,
    policy: PcSlotPolicy,
    cut_mode: PcCutMode,
) -> Result<u32, PcAbiError> {
    let Some(role) = classify_view_slot(id, cut_mode) else {
        return Err(PcAbiError::ViewIdOutOfRange { id });
    };
    let ok = match policy {
        PcSlotPolicy::PoolOnly => role.is_pc_pool(),
        PcSlotPolicy::PoolOrGlobal => {
            if matches!(role, PcSlotRole::GlobalReserved) {
                return Err(PcAbiError::UndeclaredGlobalSlot { id });
            }
            role.is_pc_pool() || fixed_global_view(id).is_some()
        }
        PcSlotPolicy::PoolOrFallback => {
            if matches!(role, PcSlotRole::GlobalReserved) {
                return Err(PcAbiError::UndeclaredGlobalSlot { id });
            }
            role.is_pc_pool()
                || fixed_global_view(id).is_some()
                || matches!(role, PcSlotRole::RetailFallback)
        }
        PcSlotPolicy::PersistentOnly => matches!(role, PcSlotRole::PersistentPool),
        PcSlotPolicy::TransientOnly => matches!(role, PcSlotRole::TransientPool),
        PcSlotPolicy::GlobalOnly => {
            if matches!(role, PcSlotRole::GlobalReserved) {
                return Err(PcAbiError::UndeclaredGlobalSlot { id });
            }
            fixed_global_view(id).is_some()
        }
        PcSlotPolicy::LegacyMirrorOnly => matches!(role, PcSlotRole::LegacyMirror),
        PcSlotPolicy::ExactRole(expected) => {
            if role as u8 == expected as u8 {
                return Ok(id);
            } else {
                return Err(PcAbiError::WrongSlotRole {
                    id,
                    expected,
                    actual: role,
                });
            }
        }
    };
    if ok {
        Ok(id)
    } else {
        Err(PcAbiError::ReservedViewSlot { id })
    }
}

/// Validates a GPU descriptor heap ID under `policy` in [`PcCutMode::Cuts1To2`].
pub const fn validate_view_id(id: u32, policy: PcSlotPolicy) -> Result<u32, PcAbiError> {
    validate_view_id_in_mode(id, policy, PcCutMode::Cuts1To2)
}

/// Validates that `id` has exact role `expected_role` in `cut_mode`.
pub const fn validate_view_slot_role(
    id: u32,
    expected_role: PcSlotRole,
    cut_mode: PcCutMode,
) -> Result<u32, PcAbiError> {
    validate_view_id_in_mode(id, PcSlotPolicy::ExactRole(expected_role), cut_mode)
}

/// Four typed fallback descriptor classes (`slots 999_744..=999_747`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcFallbackClass {
    Class0 = 0,
    Class1 = 1,
    Class2 = 2,
    Class3 = 3,
}

impl PcFallbackClass {
    pub const fn from_selector(selector: u8) -> Result<Self, PcAbiError> {
        match selector {
            0 => Ok(Self::Class0),
            1 => Ok(Self::Class1),
            2 => Ok(Self::Class2),
            3 => Ok(Self::Class3),
            _ => Err(PcAbiError::InvalidFallbackSelector { selector }),
        }
    }

    pub const fn slot(self) -> u32 {
        PC_SLOT_FALLBACK_CLASS_0 + (self as u32)
    }
}

/// Dynamic/reserved sampler ID in the 2,048-entry shader-visible sampler heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcSamplerId(u32);

impl PcSamplerId {
    pub const DEFAULT: Self = Self(PC_SAMPLER_SLOT_DEFAULT);
    pub const COMPARISON: Self = Self(PC_SAMPLER_SLOT_COMPARISON);
    pub const END_CLAMP: Self = Self(PC_SAMPLER_SLOT_END_CLAMP);

    /// Constructs a dynamic deduplicated sampler ID in `[256, 2045)` (Cuts 1–2)
    /// or `[1, 2045)` (Cut 3+).
    pub const fn new_dynamic_in_mode(id: u32, cut_mode: PcCutMode) -> Result<Self, PcAbiError> {
        match classify_sampler_slot(id, cut_mode) {
            None => Err(PcAbiError::SamplerIdOutOfRange { id }),
            Some(PcSamplerSlotRole::DynamicPool) => Ok(Self(id)),
            Some(_) => Err(PcAbiError::ReservedSamplerSlot { id }),
        }
    }

    /// Constructs a dynamic deduplicated sampler ID in `[256, 2045)` (Cuts 1–2).
    pub const fn new_dynamic(id: u32) -> Result<Self, PcAbiError> {
        Self::new_dynamic_in_mode(id, PcCutMode::Cuts1To2)
    }

    /// Constructs any legal sampler heap ID in `[0..=2047]`.
    pub const fn from_slot(id: u32) -> Result<Self, PcAbiError> {
        if id > PC_MAX_SAMPLER_ID {
            return Err(PcAbiError::SamplerIdOutOfRange { id });
        }
        Ok(Self(id))
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// PcViewHandle (64-bit atomic CPU handle) & PcCbSlice
// ---------------------------------------------------------------------------

/// Resource view kind encoded in bits `22..=25` of [`PcViewHandle`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcViewKind {
    Invalid = 0,
    TextureSrv = 1,
    TextureUav = 2,
    RawSrv = 3,
    RawUav = 4,
    StructuredSrv = 5,
    StructuredUav = 6,
    TypedSrv = 7,
    TypedUav = 8,
    Rtas = 9,
    CpuCbSlice = 10,
}

impl PcViewKind {
    pub const fn from_u8(tag: u8) -> Result<Self, PcAbiError> {
        match tag {
            0 => Ok(Self::Invalid),
            1 => Ok(Self::TextureSrv),
            2 => Ok(Self::TextureUav),
            3 => Ok(Self::RawSrv),
            4 => Ok(Self::RawUav),
            5 => Ok(Self::StructuredSrv),
            6 => Ok(Self::StructuredUav),
            7 => Ok(Self::TypedSrv),
            8 => Ok(Self::TypedUav),
            9 => Ok(Self::Rtas),
            10 => Ok(Self::CpuCbSlice),
            _ => Err(PcAbiError::InvalidViewKind { tag }),
        }
    }

    pub const fn is_raw(self) -> bool {
        matches!(self, Self::RawSrv | Self::RawUav)
    }

    pub const fn is_heap_view(self) -> bool {
        matches!(
            self,
            Self::TextureSrv
                | Self::TextureUav
                | Self::RawSrv
                | Self::RawUav
                | Self::StructuredSrv
                | Self::StructuredUav
                | Self::TypedSrv
                | Self::TypedUav
                | Self::Rtas
        )
    }
}

/// Strongly typed CPU constant-buffer slice token, kept distinct from GPU
/// descriptor heap IDs at the Rust type level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcCbSlice {
    pub token: u32,
    pub generation: u32,
    pub byte_offset: u32,
    pub byte_len: u32,
}

impl PcCbSlice {
    /// Constructs a validated CBV slice (256-byte aligned, within 64 KiB,
    /// nonzero generation, 20-bit arena token).
    pub const fn new(
        token: u32,
        generation: u32,
        byte_offset: u32,
        byte_len: u32,
    ) -> Result<Self, PcAbiError> {
        if generation == 0 {
            return Err(PcAbiError::ZeroGeneration);
        }
        if token > PC_VIEW_ID_MASK {
            return Err(PcAbiError::ViewIdOutOfRange { id: token });
        }
        if !byte_offset.is_multiple_of(PC_CBV_ALIGNMENT_BYTES) {
            return Err(PcAbiError::CbSliceUnaligned { byte_offset });
        }
        if byte_len == 0 || byte_len > PC_CBV_MAX_BYTES {
            return Err(PcAbiError::CbSliceOutOfBounds {
                byte_offset,
                byte_len,
            });
        }
        Ok(Self {
            token,
            generation,
            byte_offset,
            byte_len,
        })
    }

    /// Encodes this slice into a kind-10 [`PcViewHandle`] for uniform CPU-side
    /// table storage. That handle can NEVER pass [`PcViewHandle::checked_id`].
    pub const fn to_handle(self) -> Result<PcViewHandle, PcAbiError> {
        PcViewHandle::new_cb_slice(self.token, self.generation)
    }
}

/// Aligned 64-bit CPU view handle:
///
/// - bits `0..=19`: absolute heap index (`0..=999_999`) or CPU CBV slice token
/// - bits `20..=21`: raw DWORD prefix (`0..=3`, raw views only)
/// - bits `22..=25`: [`PcViewKind`] (`1..=10`; `0` invalid)
/// - bits `26..=31`: reserved zero (any nonzero bit rejected)
/// - bits `32..=63`: nonzero generation
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcViewHandle(u64);

impl PcViewHandle {
    /// All-zero sentinel representing an absent view handle.
    pub const ABSENT: Self = Self(0);

    const RAW_PREFIX_SHIFT: u32 = 20;
    const RAW_PREFIX_MASK: u64 = 0x3;
    const KIND_SHIFT: u32 = 22;
    const KIND_MASK: u64 = 0xF;
    const RESERVED_SHIFT: u32 = 26;
    const RESERVED_MASK: u64 = 0x3F;
    const GENERATION_SHIFT: u32 = 32;

    /// Constructs a validated GPU heap view handle under `policy` and `cut_mode`.
    pub const fn new_heap_in_mode(
        id: u32,
        raw_prefix_dwords: u8,
        kind: PcViewKind,
        generation: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<Self, PcAbiError> {
        if generation == 0 {
            return Err(PcAbiError::ZeroGeneration);
        }
        if !kind.is_heap_view() {
            return Err(match kind {
                PcViewKind::CpuCbSlice => PcAbiError::CpuSliceNotHeapView,
                _ => PcAbiError::InvalidViewKind { tag: kind as u8 },
            });
        }
        if raw_prefix_dwords > 3 {
            return Err(PcAbiError::RawPrefixOutOfRange {
                prefix: raw_prefix_dwords,
            });
        }
        if raw_prefix_dwords != 0 && !kind.is_raw() {
            return Err(PcAbiError::InvalidRawPrefix {
                prefix: raw_prefix_dwords,
                kind,
            });
        }
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if let Some(global_view) = fixed_global_view(valid_id)
            && global_view.class as u8 != kind as u8
        {
            return Err(PcAbiError::WrongViewKind {
                expected: global_view.class,
                actual: kind,
            });
        }
        let raw = (valid_id as u64)
            | ((raw_prefix_dwords as u64) << Self::RAW_PREFIX_SHIFT)
            | ((kind as u64) << Self::KIND_SHIFT)
            | ((generation as u64) << Self::GENERATION_SHIFT);
        Ok(Self(raw))
    }

    /// Constructs a validated GPU heap view handle in [`PcCutMode::Cuts1To2`].
    pub const fn new_heap(
        id: u32,
        raw_prefix_dwords: u8,
        kind: PcViewKind,
        generation: u32,
        policy: PcSlotPolicy,
    ) -> Result<Self, PcAbiError> {
        Self::new_heap_in_mode(
            id,
            raw_prefix_dwords,
            kind,
            generation,
            policy,
            PcCutMode::Cuts1To2,
        )
    }

    /// Constructs a validated CPU CBV slice handle (kind 10).
    pub const fn new_cb_slice(token: u32, generation: u32) -> Result<Self, PcAbiError> {
        if generation == 0 {
            return Err(PcAbiError::ZeroGeneration);
        }
        if token > PC_VIEW_ID_MASK {
            return Err(PcAbiError::ViewIdOutOfRange { id: token });
        }
        let raw = (token as u64)
            | ((PcViewKind::CpuCbSlice as u64) << Self::KIND_SHIFT)
            | ((generation as u64) << Self::GENERATION_SHIFT);
        Ok(Self(raw))
    }

    /// Decodes a raw `u64` into a validated [`PcViewHandle`] under `cut_mode`.
    pub const fn from_raw_in_mode(raw: u64, cut_mode: PcCutMode) -> Result<Self, PcAbiError> {
        if raw == 0 {
            return Err(PcAbiError::AbsentHandle);
        }
        let reserved = ((raw >> Self::RESERVED_SHIFT) & Self::RESERVED_MASK) as u32;
        if reserved != 0 {
            return Err(PcAbiError::NonZeroReservedBits { bits: reserved });
        }
        let generation = (raw >> Self::GENERATION_SHIFT) as u32;
        if generation == 0 {
            return Err(PcAbiError::ZeroGeneration);
        }
        let kind_tag = ((raw >> Self::KIND_SHIFT) & Self::KIND_MASK) as u8;
        let kind = match PcViewKind::from_u8(kind_tag) {
            Ok(k) => k,
            Err(e) => return Err(e),
        };
        if matches!(kind, PcViewKind::Invalid) {
            return Err(PcAbiError::InvalidViewKind { tag: 0 });
        }
        let raw_prefix = ((raw >> Self::RAW_PREFIX_SHIFT) & Self::RAW_PREFIX_MASK) as u8;
        if raw_prefix != 0 && !kind.is_raw() {
            return Err(PcAbiError::InvalidRawPrefix {
                prefix: raw_prefix,
                kind,
            });
        }
        let id = (raw & (PC_VIEW_ID_MASK as u64)) as u32;
        if kind.is_heap_view() {
            if let Err(e) = validate_view_id_in_mode(id, PcSlotPolicy::PoolOrFallback, cut_mode) {
                return Err(e);
            }
            if let Some(global_view) = fixed_global_view(id)
                && global_view.class as u8 != kind as u8
            {
                return Err(PcAbiError::WrongViewKind {
                    expected: global_view.class,
                    actual: kind,
                });
            }
        }
        Ok(Self(raw))
    }

    /// Decodes a raw `u64` into a validated [`PcViewHandle`] in [`PcCutMode::Cuts1To2`].
    pub const fn from_raw(raw: u64) -> Result<Self, PcAbiError> {
        Self::from_raw_in_mode(raw, PcCutMode::Cuts1To2)
    }

    pub const fn is_absent(self) -> bool {
        self.0 == 0
    }

    pub const fn raw(self) -> u64 {
        self.0
    }

    pub const fn generation(self) -> u32 {
        (self.0 >> Self::GENERATION_SHIFT) as u32
    }

    pub const fn raw_prefix_dwords(self) -> u8 {
        ((self.0 >> Self::RAW_PREFIX_SHIFT) & Self::RAW_PREFIX_MASK) as u8
    }

    pub const fn kind(self) -> Result<PcViewKind, PcAbiError> {
        PcViewKind::from_u8(((self.0 >> Self::KIND_SHIFT) & Self::KIND_MASK) as u8)
    }

    /// Role-aware authorized producer of a GPU descriptor heap DWORD.
    pub const fn checked_id_for_policy(
        self,
        expected_kind: PcViewKind,
        policy: PcSlotPolicy,
        live_generation: u32,
        cut_mode: PcCutMode,
    ) -> Result<u32, PcAbiError> {
        if !expected_kind.is_heap_view() {
            return Err(match expected_kind {
                PcViewKind::CpuCbSlice => PcAbiError::CpuSliceNotHeapView,
                _ => PcAbiError::InvalidViewKind {
                    tag: expected_kind as u8,
                },
            });
        }
        let validated = match Self::from_raw_in_mode(self.0, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let actual_kind = match validated.kind() {
            Ok(k) => k,
            Err(e) => return Err(e),
        };
        if matches!(actual_kind, PcViewKind::CpuCbSlice) {
            return Err(PcAbiError::CpuSliceNotHeapView);
        }
        if actual_kind as u8 != expected_kind as u8 {
            return Err(PcAbiError::WrongViewKind {
                expected: expected_kind,
                actual: actual_kind,
            });
        }
        let handle_gen = validated.generation();
        if live_generation == 0 || handle_gen != live_generation {
            return Err(PcAbiError::StaleGeneration {
                handle_gen,
                live_gen: live_generation,
            });
        }
        let id = (validated.0 & (PC_VIEW_ID_MASK as u64)) as u32;
        validate_view_id_in_mode(id, policy, cut_mode)
    }

    /// Authorized producer of a GPU descriptor heap DWORD in [`PcCutMode::Cuts1To2`]
    /// (`PcSlotPolicy::PoolOrFallback`).
    pub const fn checked_id(
        self,
        expected_kind: PcViewKind,
        live_generation: u32,
    ) -> Result<u32, PcAbiError> {
        self.checked_id_for_policy(
            expected_kind,
            PcSlotPolicy::PoolOrFallback,
            live_generation,
            PcCutMode::Cuts1To2,
        )
    }

    /// Extracts the CPU CBV slice token after validating kind == `CpuCbSlice`
    /// and matching live generation.
    pub const fn checked_cb_slice_token(self, live_generation: u32) -> Result<u32, PcAbiError> {
        let validated = match Self::from_raw(self.0) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let actual_kind = match validated.kind() {
            Ok(k) => k,
            Err(e) => return Err(e),
        };
        if !matches!(actual_kind, PcViewKind::CpuCbSlice) {
            return Err(PcAbiError::WrongViewKind {
                expected: PcViewKind::CpuCbSlice,
                actual: actual_kind,
            });
        }
        let handle_gen = validated.generation();
        if live_generation == 0 || handle_gen != live_generation {
            return Err(PcAbiError::StaleGeneration {
                handle_gen,
                live_gen: live_generation,
            });
        }
        Ok((validated.0 & (PC_VIEW_ID_MASK as u64)) as u32)
    }
}

// ---------------------------------------------------------------------------
// Widened GPU payload encoders/decoders (§1.3 bit proofs)
// ---------------------------------------------------------------------------

/// Checked 24-bit mesh/RT packed word: `(tag8 << 24) | id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcPacked24;

impl PcPacked24 {
    pub const ID_MASK: u32 = 0x00FF_FFFF;

    pub const fn encode(tag8: u8, id: u32, policy: PcSlotPolicy) -> Result<u32, PcAbiError> {
        Self::encode_in_mode(tag8, id, policy, PcCutMode::Cuts1To2)
    }

    pub const fn encode_in_mode(
        tag8: u8,
        id: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<u32, PcAbiError> {
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(((tag8 as u32) << 24) | valid_id)
    }

    pub const fn decode(word: u32, policy: PcSlotPolicy) -> Result<(u8, u32), PcAbiError> {
        Self::decode_in_mode(word, policy, PcCutMode::Cuts1To2)
    }

    pub const fn decode_in_mode(
        word: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<(u8, u32), PcAbiError> {
        let tag8 = (word >> 24) as u8;
        let id = word & Self::ID_MASK;
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok((tag8, valid_id))
    }
}

/// Checked 20-bit packed word: `(tag12 << 20) | id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcPacked20;

impl PcPacked20 {
    pub const MAX_TAG12: u16 = 0x0FFF;

    pub const fn encode(tag12: u16, id: u32, policy: PcSlotPolicy) -> Result<u32, PcAbiError> {
        Self::encode_in_mode(tag12, id, policy, PcCutMode::Cuts1To2)
    }

    pub const fn encode_in_mode(
        tag12: u16,
        id: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<u32, PcAbiError> {
        if tag12 > Self::MAX_TAG12 {
            return Err(PcAbiError::TagOutOfRange {
                tag: tag12 as u32,
                bits: 12,
            });
        }
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(((tag12 as u32) << PC_VIEW_ID_BITS) | valid_id)
    }

    pub const fn decode(word: u32, policy: PcSlotPolicy) -> Result<(u16, u32), PcAbiError> {
        Self::decode_in_mode(word, policy, PcCutMode::Cuts1To2)
    }

    pub const fn decode_in_mode(
        word: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<(u16, u32), PcAbiError> {
        let tag12 = (word >> PC_VIEW_ID_BITS) as u16;
        let id = word & PC_VIEW_ID_MASK;
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok((tag12, valid_id))
    }
}

/// Widened `0x325c001` mesh root record (12 bytes / 3 DWORDs), replacing the
/// broken 10-bit `((offset & !0xF) << 6) | id` collision.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcMeshRootRecord {
    pub mesh_id: u32,
    pub offset: u32,
    pub flags: u32,
}

impl PcMeshRootRecord {
    /// Flag bit corresponding to `4da1140` (`bit 28`).
    pub const FLAG_4DA1140: u32 = 1 << 28;
    /// Flag bits corresponding to `4da1150` (`edx << 29`).
    pub const FLAG_4DA1150_SHIFT: u32 = 29;

    pub const fn new(
        mesh_id: u32,
        offset: u32,
        flags: u32,
        policy: PcSlotPolicy,
    ) -> Result<Self, PcAbiError> {
        Self::new_in_mode(mesh_id, offset, flags, policy, PcCutMode::Cuts1To2)
    }

    pub const fn new_in_mode(
        mesh_id: u32,
        offset: u32,
        flags: u32,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<Self, PcAbiError> {
        let valid_id = match validate_view_id_in_mode(mesh_id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(Self {
            mesh_id: valid_id,
            offset,
            flags,
        })
    }

    pub const fn to_words(self) -> [u32; 3] {
        [self.mesh_id, self.offset, self.flags]
    }

    pub const fn from_words(words: [u32; 3], policy: PcSlotPolicy) -> Result<Self, PcAbiError> {
        Self::new(words[0], words[1], words[2], policy)
    }

    /// Reference helper reproducing the retired 10-bit retail collision at
    /// `0x325bfae..0x325c004` (`((offset & !0xF) << 6) | id`). Used strictly
    /// for negative proof tests — NEVER emit in PC payloads.
    pub const fn legacy_10bit_collision_word(id: u32, offset: u32) -> u32 {
        ((offset & !0xFu32) << 6) | id
    }
}

/// Widened `0x35e4c79` record (8 bytes / 2 DWORDs), replacing the broken 16-bit
/// BEXTR `(aux16 << 16) | (id & 0xFFFF)` packing that truncates every ID >= 65,536.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcAuxIdRecord {
    pub id: u32,
    pub aux: u16,
    pub pad: u16,
}

impl PcAuxIdRecord {
    pub const fn new(id: u32, aux: u16, policy: PcSlotPolicy) -> Result<Self, PcAbiError> {
        Self::new_in_mode(id, aux, policy, PcCutMode::Cuts1To2)
    }

    pub const fn new_in_mode(
        id: u32,
        aux: u16,
        policy: PcSlotPolicy,
        cut_mode: PcCutMode,
    ) -> Result<Self, PcAbiError> {
        let valid_id = match validate_view_id_in_mode(id, policy, cut_mode) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(Self {
            id: valid_id,
            aux,
            pad: 0,
        })
    }

    pub const fn to_words(self) -> [u32; 2] {
        [self.id, (self.aux as u32) | ((self.pad as u32) << 16)]
    }

    pub const fn from_words(words: [u32; 2], policy: PcSlotPolicy) -> Result<Self, PcAbiError> {
        let pad = (words[1] >> 16) as u16;
        if pad != 0 {
            return Err(PcAbiError::NonZeroPadding { pad });
        }
        let aux = (words[1] & 0xFFFF) as u16;
        Self::new(words[0], aux, policy)
    }

    /// Reference helper reproducing the retired 16-bit BEXTR collision at
    /// `0x35e4c79` (`(aux << 16) | (id & 0xFFFF)`). Used strictly for negative
    /// proof tests — NEVER emit in PC payloads.
    pub const fn legacy_16bit_bextr_word(id: u32, aux: u16) -> u32 {
        ((aux as u32) << 16) | (id & 0xFFFF)
    }
}

/// Checked `0x35d8df6` `(id_hi, id_lo)` 64-bit pair: `((id_hi as u64) << 32) | id_lo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcIdPair64;

impl PcIdPair64 {
    pub const fn encode(
        id_hi: u32,
        id_lo: u32,
        policy: PcSlotPolicy,
    ) -> Result<u64, PcAbiError> {
        let hi = match validate_view_id(id_hi, policy) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let lo = match validate_view_id(id_lo, policy) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(((hi as u64) << 32) | (lo as u64))
    }

    pub const fn decode(packed: u64, policy: PcSlotPolicy) -> Result<(u32, u32), PcAbiError> {
        let hi = match validate_view_id((packed >> 32) as u32, policy) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let lo = match validate_view_id(packed as u32, policy) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok((hi, lo))
    }
}

/// Canonical representation keeping bit 31 (`0x8000_0000`) explicitly separate
/// from the absolute heap ID (`3a0d6`, `4e4b371`, `4f8049e..4f804b0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcBit31FlaggedId {
    pub id: u32,
    pub high_flag: bool,
}

impl PcBit31FlaggedId {
    pub const FLAG_BIT: u32 = 1 << 31;

    pub const fn new(id: u32, high_flag: bool, policy: PcSlotPolicy) -> Result<Self, PcAbiError> {
        let valid_id = match validate_view_id(id, policy) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(Self {
            id: valid_id,
            high_flag,
        })
    }

    pub const fn encode(self) -> u32 {
        self.id | if self.high_flag { Self::FLAG_BIT } else { 0 }
    }

    pub const fn decode(word: u32, policy: PcSlotPolicy) -> Result<Self, PcAbiError> {
        let high_flag = (word & Self::FLAG_BIT) != 0;
        let id = word & !Self::FLAG_BIT;
        Self::new(id, high_flag, policy)
    }
}

// ---------------------------------------------------------------------------
// Typed Default Catalog (Base `[999_748, 999_768)` + Extended `[999_768, 999_803)`)
// ---------------------------------------------------------------------------

/// Pipeline family included in the deterministic layout key.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcPipelineFamily {
    Graphics = 0,
    Mesh = 1,
    Compute = 2,
    RayQuery = 3,
    RrHelper = 4,
}

/// Shader stage included in the deterministic layout key.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcStage {
    Vs = 0,
    As = 1,
    Ms = 2,
    Ps = 3,
    Cs = 4,
}

/// Access qualifier for a logical binding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcResourceAccess {
    ReadOnly = 0,
    ReadWrite = 1,
}

/// Resource dimensionality/shape included in the binding identity.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcResourceShape {
    BufferRaw = 0,
    BufferStructured = 1,
    BufferTyped = 2,
    Texture1D = 3,
    Texture1DArray = 4,
    Texture2D = 5,
    Texture2DArray = 6,
    Texture2DMS = 7,
    Texture3D = 8,
    TextureCube = 9,
    TextureCubeArray = 10,
    AccelerationStructure = 11,
    Sampler = 12,
    Texture2DMSArray = 13,
}

/// Typed component class included in binding identity and extended typed defaults.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcComponentType {
    None = 0,
    F32 = 1,
    F16 = 2,
    U32 = 3,
    I32 = 4,
    Unorm = 5,
    Snorm = 6,
}

impl PcComponentType {
    /// Normalizes a component type into the three D3D12 typed-default format
    /// classes: `None` (float/unorm/snorm), `U32` (unsigned int), `I32` (signed int).
    pub const fn default_class(self) -> Self {
        match self {
            Self::U32 => Self::U32,
            Self::I32 => Self::I32,
            Self::None | Self::F32 | Self::F16 | Self::Unorm | Self::Snorm => Self::None,
        }
    }
}

/// A heap view's class plus the resource shape it reads; together they select its reserved
/// typed default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcTypedView {
    pub class: PcViewKind,
    pub shape: PcResourceShape,
}

impl PcTypedView {
    pub const fn new(class: PcViewKind, shape: PcResourceShape) -> Self {
        Self { class, shape }
    }

    pub const fn same(self, other: Self) -> bool {
        self.class as u8 == other.class as u8 && self.shape as u8 == other.shape as u8
    }

    pub const fn is_uav(self) -> bool {
        matches!(
            self.class,
            PcViewKind::TextureUav
                | PcViewKind::RawUav
                | PcViewKind::StructuredUav
                | PcViewKind::TypedUav
        )
    }
}

/// What a reserved typed-default slot holds.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcTypedDefaultRole {
    Null = 0,
    WritableSink = 1,
}

/// One reserved base typed-default descriptor the device writes once before shaders run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcTypedDefault {
    pub slot: u32,
    pub view: PcTypedView,
    pub role: PcTypedDefaultRole,
}

/// One reserved typed-default descriptor including explicit integer/float component class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcTypedDefaultEx {
    pub slot: u32,
    pub view: PcTypedView,
    pub component_class: PcComponentType,
    pub role: PcTypedDefaultRole,
}

/// First reserved slot of the permanent typed-default catalog (`999_748`).
pub const PC_TYPED_DEFAULT_START: u32 = 999_748;
/// Number of base typed default slots (`15` typed nulls + `5` writable UAV sinks = `20`).
pub const PC_TYPED_DEFAULT_COUNT: u32 = 20;
/// One past the last base typed default slot (`999_768`).
pub const PC_TYPED_DEFAULT_END: u32 = PC_TYPED_DEFAULT_START + PC_TYPED_DEFAULT_COUNT;

/// First slot of the extended typed-default catalog (`999_768`, covering
/// `Tex1DArray`, `Tex2DMS`, `Tex2DMSArray`, integer SRV/UAV classes, and
/// `Tex1D`/`Tex1DArray`/`Tex2DArray` UAV nulls + sinks).
pub const PC_TYPED_DEFAULT_EXT_START: u32 = PC_TYPED_DEFAULT_END;
/// Number of extended typed-default slots (`35`).
pub const PC_TYPED_DEFAULT_EXT_COUNT: u32 = 35;
/// One past the last extended typed-default slot (`999_803`).
pub const PC_TYPED_DEFAULT_EXT_END: u32 = PC_TYPED_DEFAULT_EXT_START + PC_TYPED_DEFAULT_EXT_COUNT;
/// Exclusive upper bound of the typed-default reserve before diagnostic markers (`999_996`).
pub const PC_TYPED_DEFAULT_RESERVE_END: u32 = PC_SLOT_LOOP_REPORT_UAV;

const fn typed_default(
    slot: u32,
    class: PcViewKind,
    shape: PcResourceShape,
    role: PcTypedDefaultRole,
) -> PcTypedDefault {
    PcTypedDefault {
        slot,
        view: PcTypedView::new(class, shape),
        role,
    }
}

const fn typed_default_ex(
    slot: u32,
    class: PcViewKind,
    shape: PcResourceShape,
    component_class: PcComponentType,
    role: PcTypedDefaultRole,
) -> PcTypedDefaultEx {
    PcTypedDefaultEx {
        slot,
        view: PcTypedView::new(class, shape),
        component_class,
        role,
    }
}

/// The canonical base typed-default catalog shared by the CPU heap and the shader ABI,
/// slots `999_748..=999_767` in order (`15` nulls `999_748..=999_762` + `5` UAV sinks
/// `999_763..=999_767`).
pub const PC_TYPED_DEFAULTS: [PcTypedDefault; PC_TYPED_DEFAULT_COUNT as usize] = {
    use PcResourceShape as S;
    use PcTypedDefaultRole::{Null, WritableSink};
    use PcViewKind as K;
    [
        typed_default(999_748, K::TextureSrv, S::Texture1D, Null),
        typed_default(999_749, K::TextureSrv, S::Texture2D, Null),
        typed_default(999_750, K::TextureSrv, S::Texture2DArray, Null),
        typed_default(999_751, K::TextureSrv, S::Texture3D, Null),
        typed_default(999_752, K::TextureSrv, S::TextureCube, Null),
        typed_default(999_753, K::TextureSrv, S::TextureCubeArray, Null),
        typed_default(999_754, K::RawSrv, S::BufferRaw, Null),
        typed_default(999_755, K::StructuredSrv, S::BufferStructured, Null),
        typed_default(999_756, K::TypedSrv, S::BufferTyped, Null),
        typed_default(999_757, K::TextureUav, S::Texture2D, Null),
        typed_default(999_758, K::TextureUav, S::Texture3D, Null),
        typed_default(999_759, K::RawUav, S::BufferRaw, Null),
        typed_default(999_760, K::StructuredUav, S::BufferStructured, Null),
        typed_default(999_761, K::TypedUav, S::BufferTyped, Null),
        typed_default(999_762, K::Rtas, S::AccelerationStructure, Null),
        typed_default(999_763, K::TextureUav, S::Texture2D, WritableSink),
        typed_default(999_764, K::TextureUav, S::Texture3D, WritableSink),
        typed_default(999_765, K::RawUav, S::BufferRaw, WritableSink),
        typed_default(999_766, K::StructuredUav, S::BufferStructured, WritableSink),
        typed_default(999_767, K::TypedUav, S::BufferTyped, WritableSink),
    ]
};

/// Extended typed-default catalog (`999_768..=999_802`) covering missing
/// texture shapes (`Texture1DArray`, `Texture2DMS`, `Texture2DMSArray`),
/// integer typed buffers and textures (`U32`/`I32`), and array/1D UAV sinks.
pub const PC_TYPED_DEFAULTS_EXTENDED: [PcTypedDefaultEx; PC_TYPED_DEFAULT_EXT_COUNT as usize] = {
    use PcComponentType::{I32, None as F, U32};
    use PcResourceShape as S;
    use PcTypedDefaultRole::{Null, WritableSink};
    use PcViewKind as K;
    [
        // Missing float/unorm texture SRV shapes
        typed_default_ex(999_768, K::TextureSrv, S::Texture1DArray, F, Null),
        typed_default_ex(999_769, K::TextureSrv, S::Texture2DMS, F, Null),
        typed_default_ex(999_770, K::TextureSrv, S::Texture2DMSArray, F, Null),
        // Integer typed buffer & texture SRVs
        typed_default_ex(999_771, K::TypedSrv, S::BufferTyped, U32, Null),
        typed_default_ex(999_772, K::TypedSrv, S::BufferTyped, I32, Null),
        typed_default_ex(999_773, K::TextureSrv, S::Texture2D, U32, Null),
        typed_default_ex(999_774, K::TextureSrv, S::Texture2D, I32, Null),
        typed_default_ex(999_775, K::TextureSrv, S::Texture2DArray, U32, Null),
        typed_default_ex(999_776, K::TextureSrv, S::Texture2DArray, I32, Null),
        typed_default_ex(999_777, K::TextureSrv, S::Texture3D, U32, Null),
        typed_default_ex(999_778, K::TextureSrv, S::Texture3D, I32, Null),
        typed_default_ex(999_779, K::TextureSrv, S::Texture2DMS, U32, Null),
        typed_default_ex(999_780, K::TextureSrv, S::Texture2DMS, I32, Null),
        // Missing float/unorm texture UAV shapes (nulls + sinks)
        typed_default_ex(999_781, K::TextureUav, S::Texture1D, F, Null),
        typed_default_ex(999_782, K::TextureUav, S::Texture1DArray, F, Null),
        typed_default_ex(999_783, K::TextureUav, S::Texture2DArray, F, Null),
        typed_default_ex(999_784, K::TextureUav, S::Texture1D, F, WritableSink),
        typed_default_ex(999_785, K::TextureUav, S::Texture1DArray, F, WritableSink),
        typed_default_ex(999_786, K::TextureUav, S::Texture2DArray, F, WritableSink),
        // Integer typed buffer & texture UAVs (nulls + sinks)
        typed_default_ex(999_787, K::TypedUav, S::BufferTyped, U32, Null),
        typed_default_ex(999_788, K::TypedUav, S::BufferTyped, I32, Null),
        typed_default_ex(999_789, K::TypedUav, S::BufferTyped, U32, WritableSink),
        typed_default_ex(999_790, K::TypedUav, S::BufferTyped, I32, WritableSink),
        typed_default_ex(999_791, K::TextureUav, S::Texture2D, U32, Null),
        typed_default_ex(999_792, K::TextureUav, S::Texture2D, I32, Null),
        typed_default_ex(999_793, K::TextureUav, S::Texture2D, U32, WritableSink),
        typed_default_ex(999_794, K::TextureUav, S::Texture2D, I32, WritableSink),
        typed_default_ex(999_795, K::TextureUav, S::Texture2DArray, U32, Null),
        typed_default_ex(999_796, K::TextureUav, S::Texture2DArray, I32, Null),
        typed_default_ex(999_797, K::TextureUav, S::Texture2DArray, U32, WritableSink),
        typed_default_ex(999_798, K::TextureUav, S::Texture2DArray, I32, WritableSink),
        typed_default_ex(999_799, K::TextureUav, S::Texture3D, U32, Null),
        typed_default_ex(999_800, K::TextureUav, S::Texture3D, I32, Null),
        typed_default_ex(999_801, K::TextureUav, S::Texture3D, U32, WritableSink),
        typed_default_ex(999_802, K::TextureUav, S::Texture3D, I32, WritableSink),
    ]
};

const fn typed_catalog_is_well_formed() -> bool {
    let mut at = 0;
    while at < PC_TYPED_DEFAULTS.len() {
        let entry = PC_TYPED_DEFAULTS[at];
        if entry.slot != PC_TYPED_DEFAULT_START + at as u32 || !entry.view.class.is_heap_view() {
            return false;
        }
        let sink = matches!(entry.role, PcTypedDefaultRole::WritableSink);
        if sink && !entry.view.is_uav() {
            return false;
        }
        let mut other = at + 1;
        while other < PC_TYPED_DEFAULTS.len() {
            let next = PC_TYPED_DEFAULTS[other];
            if next.view.same(entry.view) && next.role as u8 == entry.role as u8 {
                return false;
            }
            other += 1;
        }
        at += 1;
    }
    true
}

const fn extended_typed_catalog_is_well_formed() -> bool {
    let mut at = 0;
    while at < PC_TYPED_DEFAULTS_EXTENDED.len() {
        let entry = PC_TYPED_DEFAULTS_EXTENDED[at];
        if entry.slot != PC_TYPED_DEFAULT_EXT_START + at as u32 || !entry.view.class.is_heap_view()
        {
            return false;
        }
        if entry.component_class as u8 != entry.component_class.default_class() as u8 {
            return false;
        }
        let sink = matches!(entry.role, PcTypedDefaultRole::WritableSink);
        if sink && !entry.view.is_uav() {
            return false;
        }
        // Must not duplicate any base catalog entry.
        let mut base = 0;
        while base < PC_TYPED_DEFAULTS.len() {
            let b = PC_TYPED_DEFAULTS[base];
            if b.view.same(entry.view)
                && matches!(entry.component_class, PcComponentType::None)
                && b.role as u8 == entry.role as u8
            {
                return false;
            }
            base += 1;
        }
        // Must not duplicate any other extended entry.
        let mut other = at + 1;
        while other < PC_TYPED_DEFAULTS_EXTENDED.len() {
            let next = PC_TYPED_DEFAULTS_EXTENDED[other];
            if next.view.same(entry.view)
                && next.component_class as u8 == entry.component_class as u8
                && next.role as u8 == entry.role as u8
            {
                return false;
            }
            other += 1;
        }
        at += 1;
    }
    true
}

const _: () = assert!(typed_catalog_is_well_formed());
const _: () = assert!(extended_typed_catalog_is_well_formed());
const _: () = assert!(PC_TYPED_DEFAULT_START == PC_SLOT_FALLBACK_CLASS_3 + 1);
const _: () = assert!(PC_TYPED_DEFAULT_END == PC_TYPED_DEFAULT_EXT_START);
const _: () = assert!(PC_TYPED_DEFAULT_EXT_END <= PC_TYPED_DEFAULT_RESERVE_END);

/// The base typed default at reserved `slot`, if the base catalog defines one.
pub const fn typed_default_at(slot: u32) -> Option<PcTypedDefault> {
    if slot < PC_TYPED_DEFAULT_START || slot >= PC_TYPED_DEFAULT_END {
        return None;
    }
    Some(PC_TYPED_DEFAULTS[(slot - PC_TYPED_DEFAULT_START) as usize])
}

/// The base or extended typed default at reserved `slot`, if either catalog defines one.
pub const fn extended_typed_default_at(slot: u32) -> Option<PcTypedDefaultEx> {
    if slot >= PC_TYPED_DEFAULT_START && slot < PC_TYPED_DEFAULT_END {
        let base = PC_TYPED_DEFAULTS[(slot - PC_TYPED_DEFAULT_START) as usize];
        return Some(PcTypedDefaultEx {
            slot: base.slot,
            view: base.view,
            component_class: PcComponentType::None,
            role: base.role,
        });
    }
    if slot >= PC_TYPED_DEFAULT_EXT_START && slot < PC_TYPED_DEFAULT_EXT_END {
        return Some(PC_TYPED_DEFAULTS_EXTENDED[(slot - PC_TYPED_DEFAULT_EXT_START) as usize]);
    }
    None
}

/// The reserved slot holding `role` for exactly `view` in the base catalog.
pub const fn typed_default_slot(view: PcTypedView, role: PcTypedDefaultRole) -> Option<u32> {
    let mut at = 0;
    while at < PC_TYPED_DEFAULTS.len() {
        let entry = PC_TYPED_DEFAULTS[at];
        if entry.view.same(view) && entry.role as u8 == role as u8 {
            return Some(entry.slot);
        }
        at += 1;
    }
    None
}

/// The reserved slot holding `(view, component_class, role)` across both base
/// and extended typed-default catalogs.
pub const fn extended_typed_default_slot(
    view: PcTypedView,
    component_class: PcComponentType,
    role: PcTypedDefaultRole,
) -> Option<u32> {
    let norm = component_class.default_class();
    if matches!(norm, PcComponentType::None)
        && let Some(slot) = typed_default_slot(view, role)
    {
        return Some(slot);
    }
    let mut at = 0;
    while at < PC_TYPED_DEFAULTS_EXTENDED.len() {
        let entry = PC_TYPED_DEFAULTS_EXTENDED[at];
        if entry.view.same(view)
            && entry.component_class as u8 == norm as u8
            && entry.role as u8 == role as u8
        {
            return Some(entry.slot);
        }
        at += 1;
    }
    None
}

/// Whether `word` is the reserved null or writable sink of exactly `expected`
/// (base float/unorm component class).
pub const fn is_valid_typed_default_for_kind(word: u32, expected: PcTypedView) -> bool {
    match extended_typed_default_at(word) {
        Some(entry) => {
            entry.view.same(expected) && matches!(entry.component_class, PcComponentType::None)
        }
        None => false,
    }
}

/// Role-aware typed GPU view word validation across both base and extended
/// catalogs under `cut_mode`.
///
/// Accepts:
/// - PC persistent or transient pool slots (`[607_808, 995_647)` in Cuts 1–2;
///   `[1, 995_647)` in Cut 3+), OR
/// - Title view records in identity mode, OR
/// - Declared fixed PC global slots (`[995_647, 995_907)`) ONLY when `expected`
///   matches [`fixed_global_view`] identically, OR
/// - The matching typed null or writable UAV sink for `(expected, component_class)`.
///
/// Rejects legacy mirror/clamp/memory slots (in Cuts 1–2), Cut 3 zero slot,
/// undeclared `GlobalReserved` slots (`[995_907, 999_743)`), fixed globals with
/// mismatched view kind/shape, `InvalidNull` (`999_743`), retail fallback slots
/// (`999_744..=999_747`), wrong typed defaults, spare default slots,
/// diagnostic/NVAPI markers (`999_996..=999_998`), physical end clamp
/// (`999_999`), and `>= 1_000_000`.
pub const fn validate_typed_gpu_view_word_in_mode(
    word: u32,
    expected: PcTypedView,
    component_class: PcComponentType,
    cut_mode: PcCutMode,
) -> Result<u32, PcAbiError> {
    let norm = component_class.default_class();
    if extended_typed_default_slot(expected, norm, PcTypedDefaultRole::Null).is_none() {
        return Err(PcAbiError::UnknownTypedView { view: expected });
    }
    let Some(role) = classify_view_slot(word, cut_mode) else {
        return Err(PcAbiError::ViewIdOutOfRange { id: word });
    };
    if role.is_pc_pool() || matches!(role, PcSlotRole::TitleIdentity) {
        return Ok(word);
    }
    if role.is_pc_global() {
        return match fixed_global_view(word) {
            Some(actual) if actual.same(expected) => Ok(word),
            Some(actual) => Err(PcAbiError::WrongGlobalView {
                id: word,
                expected,
                actual,
            }),
            None => Err(PcAbiError::UndeclaredGlobalSlot { id: word }),
        };
    }
    match extended_typed_default_at(word) {
        Some(entry) if entry.view.same(expected) && entry.component_class as u8 == norm as u8 => {
            Ok(word)
        }
        Some(entry) if entry.view.same(expected) => Err(PcAbiError::WrongTypedDefaultComponent {
            id: word,
            expected: norm,
            actual: entry.component_class,
        }),
        Some(entry) => Err(PcAbiError::WrongTypedDefault {
            id: word,
            expected,
            actual: entry.view,
        }),
        None => Err(PcAbiError::ReservedViewSlot { id: word }),
    }
}

/// Validates a GPU view word read as `expected` (default component class,
/// [`PcCutMode::Cuts1To2`]).
pub const fn validate_typed_gpu_view_word(
    word: u32,
    expected: PcTypedView,
) -> Result<u32, PcAbiError> {
    validate_typed_gpu_view_word_in_mode(
        word,
        expected,
        PcComponentType::None,
        PcCutMode::Cuts1To2,
    )
}

// ---------------------------------------------------------------------------
// Explicit Binding Metadata, CBV Bank Spans & Pass Access Flags
// ---------------------------------------------------------------------------

/// Explicit optional auxiliary metadata scalars required by a binding in `b5 space0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcBindingMetadataNeeds {
    pub byte_length: bool,
    pub stride: bool,
    pub raw_bias: bool,
    pub validity_word: bool,
}

impl PcBindingMetadataNeeds {
    pub const NONE: Self = Self {
        byte_length: false,
        stride: false,
        raw_bias: false,
        validity_word: false,
    };

    pub const fn scalar_count(self) -> u32 {
        (self.byte_length as u32)
            + (self.stride as u32)
            + (self.raw_bias as u32)
            + (self.validity_word as u32)
    }

    pub const fn is_empty(self) -> bool {
        self.scalar_count() == 0
    }
}

/// Resolved `b5 space0` (`PassIdBlock`) scalar offsets for a binding's dynamic
/// metadata (`byte_length`, `stride`, `raw_bias`, `validity_word`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcBindingMetadata {
    pub byte_length: Option<PcBindingLocation>,
    pub stride: Option<PcPassBlockAddr>,
    pub raw_bias: Option<PcBindingLocation>,
    pub validity_word: Option<PcPassBlockAddr>,
}

impl PcBindingMetadata {
    pub const EMPTY: Self = Self {
        byte_length: None,
        stride: None,
        raw_bias: None,
        validity_word: None,
    };

    pub const fn is_empty(self) -> bool {
        self.byte_length.is_none()
            && self.stride.is_none()
            && self.raw_bias.is_none()
            && self.validity_word.is_none()
    }
}

/// Root CBV constant bank (`b0..=b3 space0`, corresponding to Universal Root
/// Ordinals 0..=3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcCbvBank {
    /// `b0 space0` — FrameCbv (Ordinal 0).
    FrameB0 = 0,
    /// `b1 space0` — ViewCbv (Ordinal 1).
    ViewB1 = 1,
    /// `b2 space0` — PassCbv (Ordinal 2).
    PassB2 = 2,
    /// `b3 space0` — DrawMaterialCbv (Ordinal 3).
    DrawMaterialB3 = 3,
    PromoB7 = 4,
    PromoB8 = 5,
    PromoB9 = 6,
    PromoB10 = 7,
    PromoB11 = 8,
    PromoB12 = 9,
    PromoB13 = 10,
    PromoB14 = 11,
}

impl PcCbvBank {
    pub const COUNT: usize = 12;
    pub const FIRST_PROMO: usize = Self::PromoB7 as usize;
    pub const ALL: [Self; Self::COUNT] = [
        Self::FrameB0,
        Self::ViewB1,
        Self::PassB2,
        Self::DrawMaterialB3,
        Self::PromoB7,
        Self::PromoB8,
        Self::PromoB9,
        Self::PromoB10,
        Self::PromoB11,
        Self::PromoB12,
        Self::PromoB13,
        Self::PromoB14,
    ];

    pub const fn ordinal(self) -> PcRootOrdinal {
        match self {
            Self::FrameB0 => PcRootOrdinal::FrameCbv,
            Self::ViewB1 => PcRootOrdinal::ViewCbv,
            Self::PassB2 => PcRootOrdinal::PassCbv,
            Self::DrawMaterialB3 => PcRootOrdinal::DrawMaterialCbv,
            Self::PromoB7 => PcRootOrdinal::PromoB7,
            Self::PromoB8 => PcRootOrdinal::PromoB8,
            Self::PromoB9 => PcRootOrdinal::PromoB9,
            Self::PromoB10 => PcRootOrdinal::PromoB10,
            Self::PromoB11 => PcRootOrdinal::PromoB11,
            Self::PromoB12 => PcRootOrdinal::PromoB12,
            Self::PromoB13 => PcRootOrdinal::PromoB13,
            Self::PromoB14 => PcRootOrdinal::PromoB14,
        }
    }

    pub const fn shader_register(self) -> u32 {
        UNIVERSAL_PC_ROOT_PARAMS[self.ordinal().as_usize()].shader_register
    }

    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Producer and fixed exclusive byte reach of a promoted table CBV.
/// The stage mask records consumers. Root visibility remains ALL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcPromotion {
    pub table_slot: u8,
    pub entry_idx: u16,
    pub reach: u32,
    pub stages: u8,
}

/// Validated byte span for one root constant bank.
///
/// Invariants:
/// - `byte_offset` is 256-byte aligned (`PC_CBV_ALIGNMENT_BYTES`).
/// - `byte_len` is 256-byte aligned (`0` marks an unused bank).
/// - `byte_offset + byte_len <= PC_CBV_MAX_BYTES` (`65_536`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcCbvBankSpan {
    pub promotion: Option<PcPromotion>,
    pub bank: PcCbvBank,
    pub byte_offset: u32,
    pub byte_len: u32,
}

impl PcCbvBankSpan {
    pub const fn unused(bank: PcCbvBank) -> Self {
        Self {
            promotion: None,
            bank,
            byte_offset: 0,
            byte_len: 0,
        }
    }

    pub const fn new(bank: PcCbvBank, byte_offset: u32, byte_len: u32) -> Result<Self, PcAbiError> {
        if !byte_offset.is_multiple_of(PC_CBV_ALIGNMENT_BYTES) {
            return Err(PcAbiError::CbSliceUnaligned { byte_offset });
        }
        if !byte_len.is_multiple_of(PC_CBV_ALIGNMENT_BYTES) {
            return Err(PcAbiError::CbBankSpanUnaligned { bank, byte_len });
        }
        let Some(end) = byte_offset.checked_add(byte_len) else {
            return Err(PcAbiError::CbSliceOutOfBounds {
                byte_offset,
                byte_len,
            });
        };
        if end > PC_CBV_MAX_BYTES {
            return Err(PcAbiError::CbSliceOutOfBounds {
                byte_offset,
                byte_len,
            });
        }
        Ok(Self {
            promotion: None,
            bank,
            byte_offset,
            byte_len,
        })
    }

    pub const fn validate(self) -> Result<Self, PcAbiError> {
        if let Err(e) = Self::new(self.bank, self.byte_offset, self.byte_len) {
            return Err(e);
        }
        let promoted = self.bank.as_usize() >= PcCbvBank::FIRST_PROMO && self.is_used();
        if promoted != self.promotion.is_some() {
            return Err(PcAbiError::InvalidRootSpec { reason: "missing or unexpected promotion" });
        }
        if let Some(p) = self.promotion
            && (self.byte_offset != 0 || p.reach == 0 || p.reach > self.byte_len
                || !p.reach.is_multiple_of(4) || p.stages == 0 || p.stages & !0x1f != 0)
        {
            return Err(PcAbiError::InvalidRootSpec { reason: "invalid fixed CBV promotion" });
        }
        Ok(self)
    }

    pub const fn is_used(self) -> bool {
        self.byte_len > 0
    }

    pub const fn end_byte(self) -> u32 {
        self.byte_offset + self.byte_len
    }

    /// Merges two validated spans for the same bank across linked stages into
    /// their covering 256B-aligned union (`min(offset)..max(end)`).
    pub const fn union(self, other: Self) -> Result<Self, PcAbiError> {
        if self.bank as u8 != other.bank as u8 {
            return Err(PcAbiError::CbBankMismatch {
                expected: self.bank,
                actual: other.bank,
            });
        }
        let a = match self.validate() {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let b = match other.validate() {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if !a.is_used() {
            return Ok(b);
        }
        if !b.is_used() {
            return Ok(a);
        }
        let start = if a.byte_offset < b.byte_offset {
            a.byte_offset
        } else {
            b.byte_offset
        };
        let end_a = a.end_byte();
        let end_b = b.end_byte();
        let end = if end_a > end_b { end_a } else { end_b };
        let mut span = match Self::new(a.bank, start, end - start) {
            Ok(span) => span,
            Err(e) => return Err(e),
        };
        if let (Some(p), Some(q)) = (a.promotion, b.promotion) {
            if p.table_slot != q.table_slot || p.entry_idx != q.entry_idx {
                return Err(PcAbiError::InvalidRootSpec { reason: "conflicting promoted producers" });
            }
            span.promotion = Some(PcPromotion {
                reach: if p.reach > q.reach { p.reach } else { q.reach },
                stages: p.stages | q.stages,
                ..p
            });
        }
        Ok(span)
    }
}

/// Default empty `[b0, b1, b2, b3]` CBV bank span table.
pub const fn empty_cbv_banks() -> [PcCbvBankSpan; PcCbvBank::COUNT] {
    [
        PcCbvBankSpan::unused(PcCbvBank::FrameB0),
        PcCbvBankSpan::unused(PcCbvBank::ViewB1),
        PcCbvBankSpan::unused(PcCbvBank::PassB2),
        PcCbvBankSpan::unused(PcCbvBank::DrawMaterialB3),
        PcCbvBankSpan::unused(PcCbvBank::PromoB7),
        PcCbvBankSpan::unused(PcCbvBank::PromoB8),
        PcCbvBankSpan::unused(PcCbvBank::PromoB9),
        PcCbvBankSpan::unused(PcCbvBank::PromoB10),
        PcCbvBankSpan::unused(PcCbvBank::PromoB11),
        PcCbvBankSpan::unused(PcCbvBank::PromoB12),
        PcCbvBankSpan::unused(PcCbvBank::PromoB13),
        PcCbvBankSpan::unused(PcCbvBank::PromoB14),
    ]
}

/// Explicit pass-level resource & readiness requirements carried in
/// [`PcProgramLayout`] and linked [`PcPassLayout`].
///
/// Replaces legacy `pipeline/host.rs:860-874` slot-based readiness inference
/// (`lists`, `memory`, `structures`, `heap_structures`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcAccessFlags(u32);

impl PcAccessFlags {
    pub const NONE: Self = Self(0);
    /// Shader binds or traverses a typed RTAS (`ViewKind::Rtas` / `AccelerationStructure`).
    pub const USES_RTAS: Self = Self(1 << 0);
    /// Shader invokes NVAPI op98 extension via Root Ordinal 8 (`u127 space99`, slot `999_998`).
    pub const USES_NVAPI_OP98: Self = Self(1 << 1);
    /// Shader reads global stride side SRV (`PC_SLOT_GLOBAL_STRIDE_SRV = 995_903`, residual `t255`).
    pub const USES_SIDE_STRIDE: Self = Self(1 << 2);
    /// Shader reads global shift side SRV (`PC_SLOT_GLOBAL_SHIFT_SRV = 995_904`, residual `t253`).
    pub const USES_SIDE_SHIFT: Self = Self(1 << 3);
    /// Shader reads global memory directory SRV (`PC_SLOT_GLOBAL_DIRECTORY_SRV = 995_905`, residual `t254`).
    pub const USES_SIDE_DIRECTORY: Self = Self(1 << 4);
    /// Shader writes global memory fault UAV (`PC_SLOT_GLOBAL_FAULT_UAV = 995_906`, residual `u253`).
    pub const USES_FAULT_UAV: Self = Self(1 << 5);
    /// Shader reads unconverted legacy embedded mirror IDs (`[0, 606_782)`, Cuts 1–2 only).
    pub const USES_LEGACY_MIRROR: Self = Self(1 << 6);
    /// Shader writes diagnostic loop report UAV (`PC_SLOT_LOOP_REPORT_UAV = 999_996`).
    pub const USES_LOOP_REPORT: Self = Self(1 << 7);
    /// Shader writes diagnostic mesh report UAV (`PC_SLOT_MESH_REPORT_UAV = 999_997`).
    pub const USES_MESH_REPORT: Self = Self(1 << 8);
    /// Shader writes to one or more UAV bindings.
    pub const WRITES_UAV: Self = Self(1 << 9);
    /// Shader executes inline RayQuery (`TraceRayInline` / heap RTAS lookup).
    pub const READS_RAYQUERY: Self = Self(1 << 10);

    pub const ALL_MASK: u32 = (1 << 11) - 1;

    pub const fn from_bits(bits: u32) -> Result<Self, PcAbiError> {
        if bits & !Self::ALL_MASK != 0 {
            return Err(PcAbiError::UnknownAccessFlags {
                bits: bits & !Self::ALL_MASK,
            });
        }
        Ok(Self(bits))
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Explicit readiness and pass-usage manifest materialized on [`PcProgramLayout`]
/// and linked [`PcPassLayout`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcPassAccessSummary {
    pub uses_rtas: bool,
    pub uses_nvapi_op98: bool,
    pub uses_side_stride: bool,
    pub uses_side_shift: bool,
    pub uses_side_directory: bool,
    pub uses_fault_uav: bool,
    pub uses_legacy_mirror: bool,
    pub uses_loop_report: bool,
    pub uses_mesh_report: bool,
    pub writes_uav: bool,
    pub reads_rayquery: bool,
}

impl PcPassAccessSummary {
    pub const fn from_flags(flags: PcAccessFlags) -> Self {
        Self {
            uses_rtas: flags.contains(PcAccessFlags::USES_RTAS),
            uses_nvapi_op98: flags.contains(PcAccessFlags::USES_NVAPI_OP98),
            uses_side_stride: flags.contains(PcAccessFlags::USES_SIDE_STRIDE),
            uses_side_shift: flags.contains(PcAccessFlags::USES_SIDE_SHIFT),
            uses_side_directory: flags.contains(PcAccessFlags::USES_SIDE_DIRECTORY),
            uses_fault_uav: flags.contains(PcAccessFlags::USES_FAULT_UAV),
            uses_legacy_mirror: flags.contains(PcAccessFlags::USES_LEGACY_MIRROR),
            uses_loop_report: flags.contains(PcAccessFlags::USES_LOOP_REPORT),
            uses_mesh_report: flags.contains(PcAccessFlags::USES_MESH_REPORT),
            writes_uav: flags.contains(PcAccessFlags::WRITES_UAV),
            reads_rayquery: flags.contains(PcAccessFlags::READS_RAYQUERY),
        }
    }

    pub const fn to_flags(self) -> PcAccessFlags {
        let mut bits = 0u32;
        if self.uses_rtas {
            bits |= PcAccessFlags::USES_RTAS.0;
        }
        if self.uses_nvapi_op98 {
            bits |= PcAccessFlags::USES_NVAPI_OP98.0;
        }
        if self.uses_side_stride {
            bits |= PcAccessFlags::USES_SIDE_STRIDE.0;
        }
        if self.uses_side_shift {
            bits |= PcAccessFlags::USES_SIDE_SHIFT.0;
        }
        if self.uses_side_directory {
            bits |= PcAccessFlags::USES_SIDE_DIRECTORY.0;
        }
        if self.uses_fault_uav {
            bits |= PcAccessFlags::USES_FAULT_UAV.0;
        }
        if self.uses_legacy_mirror {
            bits |= PcAccessFlags::USES_LEGACY_MIRROR.0;
        }
        if self.uses_loop_report {
            bits |= PcAccessFlags::USES_LOOP_REPORT.0;
        }
        if self.uses_mesh_report {
            bits |= PcAccessFlags::USES_MESH_REPORT.0;
        }
        if self.writes_uav {
            bits |= PcAccessFlags::WRITES_UAV.0;
        }
        if self.reads_rayquery {
            bits |= PcAccessFlags::READS_RAYQUERY.0;
        }
        PcAccessFlags(bits)
    }

    pub const fn needs_title_memory(self) -> bool {
        self.uses_side_directory || self.uses_fault_uav
    }

    pub const fn needs_rtas_readiness(self) -> bool {
        self.uses_rtas || self.reads_rayquery
    }

    pub const fn needs_side_tables(self) -> bool {
        self.uses_side_stride || self.uses_side_shift
    }

    pub const fn needs_diagnostics(self) -> bool {
        self.uses_loop_report || self.uses_mesh_report
    }
}

// ---------------------------------------------------------------------------
// Deterministic PcProgramLayout & Linked PcPassLayout (v2)
// ---------------------------------------------------------------------------

/// Logical producer-level binding descriptor used to build [`PcProgramLayout`]
/// and link [`PcPassLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcBindingSpec {
    pub semantic_id: u32,
    pub array_element: u32,
    pub producer_id: u32,
    pub access: PcResourceAccess,
    pub shape: PcResourceShape,
    pub comp_type: PcComponentType,
    pub comp_count: u8,
    pub stride: u32,
    pub comparison: bool,
    pub statically_addressed: bool,
    pub metadata: PcBindingMetadataNeeds,
}

/// Producer identity key for a single binding element when linking stages in
/// [`PcPassLayout`].
///
/// Field ordering places `producer_id` and producer descriptor fields BEFORE
/// `array_element` so elements of one producer's array sort contiguously and
/// never interleave with a conflicting stage producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcSharedProducerKey {
    pub semantic_id: u32,
    pub producer_id: u32,
    pub access: PcResourceAccess,
    pub shape: PcResourceShape,
    pub comp_type: PcComponentType,
    pub comp_count: u8,
    pub stride: u32,
    pub comparison: bool,
    pub statically_addressed: bool,
    pub metadata: PcBindingMetadataNeeds,
    pub array_element: u32,
}

/// Producer identity key for a whole binding or contiguous array group
/// (everything in [`PcSharedProducerKey`] except `array_element`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcArrayProducerKey {
    pub semantic_id: u32,
    pub producer_id: u32,
    pub access: PcResourceAccess,
    pub shape: PcResourceShape,
    pub comp_type: PcComponentType,
    pub comp_count: u8,
    pub stride: u32,
    pub comparison: bool,
    pub statically_addressed: bool,
    pub metadata: PcBindingMetadataNeeds,
}

impl PcArrayProducerKey {
    pub const fn with_element(self, array_element: u32) -> PcSharedProducerKey {
        PcSharedProducerKey {
            semantic_id: self.semantic_id,
            producer_id: self.producer_id,
            access: self.access,
            shape: self.shape,
            comp_type: self.comp_type,
            comp_count: self.comp_count,
            stride: self.stride,
            comparison: self.comparison,
            statically_addressed: self.statically_addressed,
            metadata: self.metadata,
            array_element,
        }
    }

    /// Whether a single element of this producer can live in a material record: a static read-only view that
    /// needs at most a byte bias.
    pub const fn fits_material_record(&self) -> bool {
        self.statically_addressed
            && matches!(self.access, PcResourceAccess::ReadOnly)
            && !matches!(
                self.shape,
                PcResourceShape::AccelerationStructure | PcResourceShape::Sampler
            )
            && !self.metadata.stride
            && !self.metadata.validity_word
    }

    const fn same_ignoring_addressing(self, other: Self) -> bool {
        self.semantic_id == other.semantic_id
            && self.producer_id == other.producer_id
            && self.access as u8 == other.access as u8
            && self.shape as u8 == other.shape as u8
            && self.comp_type as u8 == other.comp_type as u8
            && self.comp_count == other.comp_count
            && self.stride == other.stride
            && self.comparison == other.comparison
            && self.metadata.byte_length == other.metadata.byte_length
            && self.metadata.stride == other.metadata.stride
            && self.metadata.raw_bias == other.metadata.raw_bias
            && self.metadata.validity_word == other.metadata.validity_word
    }
}

impl PcBindingSpec {
    pub const fn producer_key(self) -> PcArrayProducerKey {
        PcArrayProducerKey {
            semantic_id: self.semantic_id,
            producer_id: self.producer_id,
            access: self.access,
            shape: self.shape,
            comp_type: self.comp_type,
            comp_count: self.comp_count,
            stride: self.stride,
            comparison: self.comparison,
            statically_addressed: self.statically_addressed,
            metadata: self.metadata,
        }
    }

    pub const fn shared_key(self) -> PcSharedProducerKey {
        self.producer_key().with_element(self.array_element)
    }
}

/// Vector row/component address inside the immutable `b5 space0` pass ID block
/// (`uint4 rows[<=4096]`): `row = k >> 2`, `component = k & 3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcPassBlockAddr {
    pub index: u32,
    pub row: u32,
    pub component: u8,
}

impl PcPassBlockAddr {
    pub const fn from_index(index: u32) -> Result<Self, PcAbiError> {
        let row = index >> 2;
        if row >= PC_PASS_ID_BLOCK_MAX_ROWS {
            return Err(PcAbiError::PassIdBlockOverflow { index });
        }
        Ok(Self {
            index,
            row,
            component: (index & 3) as u8,
        })
    }
}

/// Assigned shader-visible location for a resolved binding ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcBindingLocation {
    /// Inline scalar root constant `D<dword>` (`0..7`) in `b4 space0`.
    InlineRoot { dword: u8 },
    /// Scalar element inside `b5 space0` (`uint4 rows[row][component]`).
    PassIdBlock(PcPassBlockAddr),
    /// DWORD of the draw's record in the b6 root CBV.
    MaterialRow { dword: u32 },
}

/// Wire header for the linked b6 record, followed by explicitly placed binding fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PcMaterialHeader {
    pub version: u32,
    pub payload_dwords: u16,
    pub reserved: u32,
}

impl PcMaterialHeader {
    pub const DWORDS: u32 = 3;

    pub const fn to_dwords(self) -> [u32; Self::DWORDS as usize] {
        [self.version, self.payload_dwords as u32, self.reserved]
    }

    pub const fn total_dwords(self) -> u32 {
        Self::DWORDS + self.payload_dwords as u32
    }
}

const _: () = assert!(size_of::<PcMaterialHeader>() == PcMaterialHeader::DWORDS as usize * 4);

/// A contiguous range of `count` scalar slots reserved in `b5 space0`
/// (`PassIdBlock`) for a multi-element array binding (`base + i` lowering).
///
/// Guarantees:
/// - `count > 1` and all elements `0..count` occupy `base.index .. base.index + count`.
/// - Zero holes, zero mixed inline/dynamic splits, zero cross-producer interleaving.
/// - For each enabled metadata field (`byte_length`, `stride`, `raw_bias`,
///   `validity_word`), reserves a contiguous `count`-DWORD indexed block after
///   the IDs so element `i` has independent metadata at `metadata_base + i`
///   while IDs maintain strict stride-1 `base + i` indexing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PcArrayBindingRange {
    pub producer: PcArrayProducerKey,
    pub stages: Vec<PcStage>,
    pub base: PcPassBlockAddr,
    pub count: u32,
    /// Base `b5 space0` address of each active `count`-element metadata block
    /// (`element i` uses `base_addr + i`).
    pub metadata: PcBindingMetadata,
}

impl PcArrayBindingRange {
    /// Returns the exact `b5 space0` ID address for `element` (`0..self.count`).
    pub const fn element_addr(&self, element: u32) -> Option<PcPassBlockAddr> {
        if element >= self.count {
            return None;
        }
        let Some(index) = self.base.index.checked_add(element) else {
            return None;
        };
        match PcPassBlockAddr::from_index(index) {
            Ok(addr) => Some(addr),
            Err(_) => None,
        }
    }

    /// Returns the exact per-element `b5 space0` metadata addresses for `element`
    /// (`0..self.count`): each enabled metadata field is indexed at `base + element`.
    pub const fn element_metadata(&self, element: u32) -> Option<PcBindingMetadata> {
        if element >= self.count {
            return None;
        }
        Some(PcBindingMetadata {
            byte_length: offset_pass_location(self.metadata.byte_length, element),
            stride: offset_pass_addr(self.metadata.stride, element),
            raw_bias: offset_pass_location(self.metadata.raw_bias, element),
            validity_word: offset_pass_addr(self.metadata.validity_word, element),
        })
    }

    /// The `b5 space0` address of element `0`'s byte bias, when the array carries biases.
    pub const fn raw_bias_base(&self) -> Option<PcPassBlockAddr> {
        match self.metadata.raw_bias {
            Some(PcBindingLocation::PassIdBlock(base)) => Some(base),
            _ => None,
        }
    }

    /// Total `b5 space0` DWORDs occupied by this array range (`count` IDs plus
    /// `count * active_metadata_fields` indexed metadata scalars).
    pub const fn total_dwords(&self) -> u32 {
        self.count * (1 + self.producer.metadata.scalar_count())
    }
}

const fn offset_pass_addr(base: Option<PcPassBlockAddr>, element: u32) -> Option<PcPassBlockAddr> {
    let Some(b) = base else {
        return None;
    };
    let Some(idx) = b.index.checked_add(element) else {
        return None;
    };
    match PcPassBlockAddr::from_index(idx) {
        Ok(addr) => Some(addr),
        Err(_) => None,
    }
}

const fn offset_pass_location(base: Option<PcBindingLocation>, element: u32) -> Option<PcBindingLocation> {
    match base {
        Some(PcBindingLocation::PassIdBlock(base)) => match offset_pass_addr(Some(base), element) {
            Some(addr) => Some(PcBindingLocation::PassIdBlock(addr)),
            None => None,
        },
        _ => None,
    }
}

fn reserve_b5_span(count: u32, pass_index: &mut u32) -> Result<PcPassBlockAddr, PcAbiError> {
    let base = PcPassBlockAddr::from_index(*pass_index)?;
    let last_idx = pass_index
        .checked_add(count - 1)
        .ok_or(PcAbiError::PassIdBlockOverflow { index: u32::MAX })?;
    PcPassBlockAddr::from_index(last_idx)?;
    *pass_index += count;
    Ok(base)
}

fn alloc_compute_binding(
    needs: PcBindingMetadataNeeds,
    inline: bool,
    inline_count: &mut u8,
    pass_index: &mut u32,
) -> Result<(PcBindingLocation, PcBindingMetadata), PcAbiError> {
    let words = 1 + needs.scalar_count();
    if inline && !needs.stride && !needs.validity_word
        && u32::from(*inline_count) + words <= PC_INLINE_COMPUTE_ID_SLOTS as u32
    {
        let dword = *inline_count;
        *inline_count += words as u8;
        let location = PcBindingLocation::InlineRoot { dword };
        let raw_bias = needs.raw_bias.then_some(PcBindingLocation::InlineRoot { dword: dword + 1 });
        let byte_length = needs.byte_length.then_some(PcBindingLocation::InlineRoot {
            dword: dword + 1 + u8::from(needs.raw_bias),
        });
        return Ok((location, PcBindingMetadata { raw_bias, byte_length, ..PcBindingMetadata::EMPTY }));
    }
    if *pass_index % 4 + words > 4 {
        *pass_index = pass_index.next_multiple_of(4);
    }
    let location = PcBindingLocation::PassIdBlock(reserve_b5_span(1, pass_index)?);
    let metadata = alloc_indexed_metadata_blocks(needs, 1, pass_index)?;
    Ok((location, metadata))
}

fn alloc_indexed_metadata_blocks(
    needs: PcBindingMetadataNeeds,
    count: u32,
    pass_index: &mut u32,
) -> Result<PcBindingMetadata, PcAbiError> {
    let mut meta = PcBindingMetadata::EMPTY;
    if needs.byte_length {
        meta.byte_length = Some(PcBindingLocation::PassIdBlock(reserve_b5_span(count, pass_index)?));
    }
    if needs.stride {
        meta.stride = Some(reserve_b5_span(count, pass_index)?);
    }
    if needs.raw_bias {
        meta.raw_bias = Some(PcBindingLocation::PassIdBlock(reserve_b5_span(count, pass_index)?));
    }
    if needs.validity_word {
        meta.validity_word = Some(reserve_b5_span(count, pass_index)?);
    }
    Ok(meta)
}

fn derive_binding_access_flags(spec: &PcArrayProducerKey) -> PcAccessFlags {
    let mut flags = PcAccessFlags::NONE;
    if matches!(spec.shape, PcResourceShape::AccelerationStructure) {
        flags = flags.union(PcAccessFlags::USES_RTAS);
    }
    if matches!(spec.access, PcResourceAccess::ReadWrite) {
        flags = flags.union(PcAccessFlags::WRITES_UAV);
    }
    flags
}

fn validate_cbv_banks(
    cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
) -> Result<[PcCbvBankSpan; PcCbvBank::COUNT], PcAbiError> {
    for (idx, expected_bank) in PcCbvBank::ALL.into_iter().enumerate() {
        if cbv_banks[idx].bank != expected_bank {
            return Err(PcAbiError::CbBankMismatch {
                expected: expected_bank,
                actual: cbv_banks[idx].bank,
            });
        }
        cbv_banks[idx].validate()?;
    }
    Ok(cbv_banks)
}

/// One resolved binding entry inside a single-stage [`PcProgramLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcProgramBinding {
    pub spec: PcBindingSpec,
    pub location: PcBindingLocation,
    pub metadata: PcBindingMetadata,
}

/// Deterministic single-stage offline binding plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcProgramLayout {
    pub family: PcPipelineFamily,
    pub stage: PcStage,
    pub variant: u32,
    pub bindings: Vec<PcProgramBinding>,
    pub array_ranges: Vec<PcArrayBindingRange>,
    pub cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
    pub access_flags: PcAccessFlags,
    pub access_summary: PcPassAccessSummary,
    pub inline_count: u8,
    pub pass_id_block_dwords: u32,
    pub pass_id_block_rows: u32,
    pub title_constant_slot: Option<u8>,
    pub schema_hash: [u8; 32],
}

impl PcProgramLayout {
    /// Builds a canonically sorted, order-independent stage layout with empty
    /// CBV bank spans and binding-derived access flags.
    pub fn build(
        family: PcPipelineFamily,
        stage: PcStage,
        variant: u32,
        specs: Vec<PcBindingSpec>,
    ) -> Result<Self, PcAbiError> {
        Self::build_with_manifest(
            family,
            stage,
            variant,
            specs,
            empty_cbv_banks(),
            PcAccessFlags::NONE,
        )
    }

    /// Builds a canonically sorted, order-independent stage layout with
    /// explicit `b0..=b3` CBV bank spans and explicit [`PcAccessFlags`].
    ///
    /// Enforces:
    /// - No duplicate `(semantic_id, array_element)` within the stage.
    /// - Multi-element arrays (`count > 1` or `array_element > 0`) have zero
    ///   holes (`0..count`), homogeneous producer metadata, no mixed
    ///   inline/dynamic addressing, and contiguous `b5 space0` range reservation.
    /// - Single statically addressed bindings (`count == 1`, `array_element == 0`)
    ///   inline into `b4 space0` (`D0..=D6`) up to [`PC_INLINE_ID_SLOTS`].
    /// - `b0..=b3` CBV bank spans are 256B-aligned and within `65_536` bytes.
    pub fn build_with_manifest(
        family: PcPipelineFamily,
        stage: PcStage,
        variant: u32,
        specs: Vec<PcBindingSpec>,
        cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
        declared_access_flags: PcAccessFlags,
    ) -> Result<Self, PcAbiError> {
        let cbv_banks = validate_cbv_banks(cbv_banks)?;
        let declared_access_flags = PcAccessFlags::from_bits(declared_access_flags.bits())?;

        // Group by semantic_id first to validate duplicate slots, holes,
        // mixed inline/dynamic arrays, and producer consistency within the stage.
        let mut by_semantic: BTreeMap<u32, Vec<PcBindingSpec>> = BTreeMap::new();
        for spec in specs {
            by_semantic.entry(spec.semantic_id).or_default().push(spec);
        }

        let mut grouped: BTreeMap<PcArrayProducerKey, Vec<PcBindingSpec>> = BTreeMap::new();
        let mut access_flags = declared_access_flags;

        for (semantic_id, mut elems) in by_semantic {
            elems.sort_by_key(|s| s.array_element);
            let mut seen = BTreeSet::new();
            for s in &elems {
                if !seen.insert(s.array_element) {
                    return Err(PcAbiError::DuplicateStageBinding {
                        stage,
                        semantic_id,
                        array_element: s.array_element,
                    });
                }
            }

            let first = elems[0];
            let first_key = first.producer_key();
            let is_array = elems.len() > 1 || first.array_element != 0;
            if is_array {
                for (expected, s) in elems.iter().enumerate() {
                    if s.array_element != expected as u32 {
                        return Err(PcAbiError::ArrayBindingHole {
                            stage: Some(stage),
                            semantic_id,
                            expected_element: expected as u32,
                            found_element: s.array_element,
                        });
                    }
                    if s.statically_addressed != first.statically_addressed {
                        return Err(PcAbiError::MixedInlineDynamicArray {
                            stage: Some(stage),
                            semantic_id,
                        });
                    }
                    if s.producer_key() != first_key {
                        return Err(PcAbiError::InconsistentArrayProducer {
                            stage,
                            semantic_id,
                            array_element: s.array_element,
                        });
                    }
                }
            }

            access_flags = access_flags.union(derive_binding_access_flags(&first_key));
            grouped.insert(first_key, elems);
        }

        let mut bindings = Vec::new();
        let mut array_ranges = Vec::new();
        let compute = family == PcPipelineFamily::Compute;
        let inline_limit = if compute {
            PC_INLINE_COMPUTE_ID_SLOTS
        } else {
            PC_INLINE_ID_SLOTS
        };
        let mut inline_count = 0u8;
        let mut pass_index = 0u32;

        for (producer, elems) in grouped {
            if elems.len() > 1 {
                let count = elems.len() as u32;
                let base = reserve_b5_span(count, &mut pass_index)?;
                let metadata_bases =
                    alloc_indexed_metadata_blocks(producer.metadata, count, &mut pass_index)?;
                let range = PcArrayBindingRange {
                    producer,
                    stages: vec![stage],
                    base,
                    count,
                    metadata: metadata_bases,
                };

                for (i, spec) in elems.into_iter().enumerate() {
                    let elem_idx = i as u32;
                    let addr = range
                        .element_addr(elem_idx)
                        .expect("element index validated within range");
                    let elem_meta = range
                        .element_metadata(elem_idx)
                        .expect("element metadata validated within range");
                    bindings.push(PcProgramBinding {
                        spec,
                        location: PcBindingLocation::PassIdBlock(addr),
                        metadata: elem_meta,
                    });
                }
                array_ranges.push(range);
            } else {
                let spec = elems[0];
                let (location, metadata) = if compute && spec.statically_addressed {
                    alloc_compute_binding(producer.metadata, true, &mut inline_count, &mut pass_index)?
                } else {
                    let location = if spec.statically_addressed && spec.metadata.scalar_count() == 0
                        && (inline_count as usize) < inline_limit
                    {
                        let dword = inline_count;
                        inline_count += 1;
                        PcBindingLocation::InlineRoot { dword }
                    } else {
                        PcBindingLocation::PassIdBlock(reserve_b5_span(1, &mut pass_index)?)
                    };
                    (location, alloc_indexed_metadata_blocks(producer.metadata, 1, &mut pass_index)?)
                };
                bindings.push(PcProgramBinding {
                    spec,
                    location,
                    metadata,
                });
            }
        }

        let pass_id_block_dwords = pass_index;
        let pass_id_block_rows = pass_id_block_dwords.div_ceil(4);
        let access_summary = PcPassAccessSummary::from_flags(access_flags);
        let schema_hash = hash_program_layout(
            family,
            stage,
            variant,
            inline_count,
            pass_id_block_dwords,
            &cbv_banks,
            access_flags,
            &bindings,
            &array_ranges,
        );

        Ok(Self {
            family,
            stage,
            variant,
            bindings,
            array_ranges,
            cbv_banks,
            access_flags,
            access_summary,
            inline_count,
            pass_id_block_dwords,
            pass_id_block_rows,
            title_constant_slot: None,
            schema_hash,
        })
    }

    pub fn lookup(&self, semantic_id: u32, array_element: u32) -> Option<PcBindingLocation> {
        self.bindings
            .iter()
            .find(|b| b.spec.semantic_id == semantic_id && b.spec.array_element == array_element)
            .map(|b| b.location)
    }

    pub fn metadata_for(&self, semantic_id: u32, array_element: u32) -> Option<PcBindingMetadata> {
        self.bindings
            .iter()
            .find(|b| b.spec.semantic_id == semantic_id && b.spec.array_element == array_element)
            .map(|b| b.metadata)
    }
}

/// Location of a selected literal SRV or UAV in the universal static table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcStaticView {
    /// SRVs occupy 0..46 and UAVs occupy 46..57.
    pub slot: u8,
    pub raw: bool,
    /// Linked table binding supplying the view type and title table coordinates.
    pub semantic_id: u32,
}

pub fn pc_static_view_slot(kind: u32, register: u32, last: u32) -> Option<u8> {
    if register != last {
        return None;
    }
    match kind {
        3 | 4 if register < PC_STATIC_VIEW_SRVS => Some(register as u8),
        6 if register < PC_STATIC_VIEW_UAVS => Some((PC_STATIC_VIEW_SRVS + register) as u8), // Typed UAV
        _ => None,
    }
}

/// Where the compiler sourced one `b0..=b3 space0` CBV bank from; the runtime routes the bank exactly from this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcCbvBankSource {
    Unused,
    PassUserData,
    RootCbv { slot: u8 },
    TableCbv { table_slot: u8, entry_idx: u16 },
}

/// Constant accesses through a raw binding whose footprint cannot be keyed by a fixed table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcConstantSource {
    DemotedRoot { slot: u8 },
    IndexedTable { table_slot: u8, base_entry: u16 },
}

/// Per-stage evidence from lowering a direct title root/table CBV load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcBankRead {
    /// Exclusive end relative to the root CBV address, including the assignment offset.
    pub fixed_bank_end: u32,
    pub has_dynamic_bank_load: bool,
}

pub type PcConstantRead = (u8, u32, u32, u32);
pub type PcKeyedConstantRead = (PcConstantSource, u32, u32);

/// The title root word a `b2 space0` pass CBV word carries: a root constant or a host-computed `Other` code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcPassCbvWordKind {
    Constants,
    Other(u32),
}

/// One 32-bit word the compiler placed at dword `index` of the linked `b2 space0` pass CBV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PcPassCbvWordDesc {
    pub index: u32,
    pub stage: PcStage,
    pub slot: u8,
    pub root_kind: PcPassCbvWordKind,
    pub dword: u32,
}

/// The exact title source the compiler resolved for one binding semantic id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcBindingSourceDesc {
    TableEntry { table_slot: u8, entry_idx: u16, is_sampler: bool },
    TableEntryRawAlias { table_slot: u8, entry_idx: u16 },
    TableDynamicArray { table_slot: u8, base_entry: u16, is_sampler: bool },
    RootDescriptor { slot: u8, is_uav: bool },
    RtasView { table_slot: u8, table_dword: u32 },
    RtasInstances { table_slot: u8, table_dword: u32 },
    RtasPositionPool,
    RtasDiagCounts,
    UnlistedImmediateSampler { words: [u32; 4], comparison: bool },
    DemotedRootCbv { slot: u8 },
}

/// One resolved binding entry inside a linked multi-stage [`PcPassLayout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcPassBinding {
    pub key: PcSharedProducerKey,
    pub stages: Vec<PcStage>,
    pub location: PcBindingLocation,
    pub metadata: PcBindingMetadata,
}

/// Deterministic linked multi-stage pass layout (e.g. VS+PS, AS+MS+PS, or CS).
///
/// Merges identical producer bindings across stages, reserves strictly
/// contiguous per-producer `b5 space0` ranges for multi-element arrays (zero
/// interleaving, zero holes, zero inline/dynamic splits), merges `b0..=b3`
/// CBV bank spans and explicit [`PcAccessFlags`], and computes a stable
/// [`PcPassLayout::link_hash`] for PSO and shader-variant cache keying.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcPassLayout {
    pub family: PcPipelineFamily,
    pub variant: u32,
    pub stages: Vec<PcStage>,
    pub bindings: Vec<PcPassBinding>,
    pub array_ranges: Vec<PcArrayBindingRange>,
    pub cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
    pub access_flags: PcAccessFlags,
    pub access_summary: PcPassAccessSummary,
    pub inline_count: u8,
    pub pass_id_block_dwords: u32,
    pub pass_id_block_rows: u32,
    pub draw_record: Option<PcDrawRecord>,
    pub inline_cbvs: Vec<PcInlineCbv>,
    /// Linked wire header. The compatibility emitter can fill in the record version.
    pub material: PcMaterialHeader,
    pub link_hash: [u8; 32],
}

impl PcPassLayout {
    pub fn recompute_link_hash(&self) -> [u8; 32] {
        hash_pass_layout(
            self.family, self.variant, &self.stages, self.inline_count, self.pass_id_block_dwords,
            self.draw_record, &self.inline_cbvs, self.material, &self.cbv_banks, self.access_flags, &self.bindings, &self.array_ranges,
        )
    }

    pub fn append_inline_cbvs(
        mut self,
        rows: &BTreeMap<(u8, u16), (BTreeSet<u16>, u8)>,
    ) -> Result<Self, PcAbiError> {
        if rows.is_empty() {
            return Ok(self);
        }
        let bad = |reason| PcAbiError::InvalidInlineCbv { reason };
        let record = self.draw_record.ok_or(bad("the pass has no draw record"))?;
        if !self.inline_cbvs.is_empty() {
            return Err(bad("the pass already carries inlined rows"));
        }
        if rows.values().any(|(source_rows, _)| source_rows.is_empty()) {
            return Err(bad("a source without rows"));
        }
        let first = self.pass_id_block_rows;
        let count = rows.values().map(|(source_rows, _)| source_rows.len()).sum::<usize>();
        let limit = (PC_DRAW_RECORD_MAX_BYTES / 16) as usize;
        if first as usize + count > limit {
            return Ok(self);
        }
        let mut dst_row = first as u16;
        for (&(table_slot, entry_idx), (source_rows, stages)) in rows {
            let opened = self.inline_cbvs.len();
            for &src_row in source_rows {
                match self.inline_cbvs[opened..].last_mut() {
                    Some(span) if span.src_end() == u32::from(src_row) => span.rows += 1,
                    _ => self.inline_cbvs.push(PcInlineCbv {
                        table_slot, entry_idx, src_row, rows: 1, dst_row, stages: *stages,
                    }),
                }
                dst_row += 1;
            }
        }
        self.pass_id_block_rows = u32::from(dst_row);
        self.pass_id_block_dwords = 4 * self.pass_id_block_rows;
        self.draw_record = Some(PcDrawRecord {
            stride_bytes: 16 * self.pass_id_block_rows,
            inline_first_row: first as u16,
            inline_rows: count as u16,
            ..record
        });
        self.validate_inline_cbvs()?;
        self.link_hash = self.recompute_link_hash();
        Ok(self)
    }

    pub fn validate_inline_cbvs(&self) -> Result<(), PcAbiError> {
        let bad = |reason| Err(PcAbiError::InvalidInlineCbv { reason });
        let Some(record) = self.draw_record else {
            return if self.inline_cbvs.is_empty() { Ok(()) } else { bad("the pass has no draw record") };
        };
        let first = u32::from(record.inline_first_row);
        let end = first + u32::from(record.inline_rows);
        if self.inline_cbvs.is_empty() {
            return if end == 0 { Ok(()) } else { bad("inlined rows without a source") };
        }
        if self.family != PcPipelineFamily::Mesh || self.stages != [PcStage::Ms, PcStage::Ps] {
            return bad("the pass is not a mesh and pixel pair");
        }
        if first == 0 || end != self.pass_id_block_rows || self.pass_id_block_dwords != 4 * end
            || record.stride_bytes != 16 * end || record.stride_bytes > PC_DRAW_RECORD_MAX_BYTES
        {
            return bad("inlined rows outside the record stride");
        }
        let known_stages = (1u8 << PcStage::Ms as u8) | (1u8 << PcStage::Ps as u8);
        let mut dst_row = first;
        let mut previous: Option<&PcInlineCbv> = None;
        for span in &self.inline_cbvs {
            if span.table_slot == 0 {
                return bad("an engine table source");
            }
            if span.stages == 0 || span.stages & !known_stages != 0 {
                return bad("invalid stage mask");
            }
            if span.rows == 0 || span.src_end() * 16 > PC_CBV_MAX_BYTES {
                return bad("source rows outside a constant buffer");
            }
            if let Some(last) = previous {
                if (last.source(), last.src_row) >= (span.source(), span.src_row) {
                    return bad("sources out of order");
                }
                if last.source() == span.source() && last.src_end() > u32::from(span.src_row) {
                    return bad("overlapping source rows");
                }
            }
            if u32::from(span.dst_row) != dst_row {
                return bad("record rows do not tile the inlined range");
            }
            dst_row += u32::from(span.rows);
            previous = Some(span);
        }
        if dst_row != end {
            return bad("record rows do not tile the inlined range");
        }
        let block = |location: Option<PcBindingLocation>| match location {
            Some(PcBindingLocation::PassIdBlock(addr)) => Some(addr),
            _ => None,
        };
        let shared = self.bindings.iter().flat_map(|binding| {
            let words = binding.metadata;
            [block(Some(binding.location)), block(words.byte_length), block(words.raw_bias), words.stride, words.validity_word]
        }).flatten().any(|addr| (first..end).contains(&addr.row));
        if shared {
            return bad("a binding word inside the inlined rows");
        }
        Ok(())
    }

    /// Links stage layouts into a single order-independent pass plan that reads no material record.
    pub fn link(
        family: PcPipelineFamily,
        variant: u32,
        programs: &[PcProgramLayout],
    ) -> Result<Self, PcAbiError> {
        Self::link_with_material(family, variant, programs, &BTreeSet::new())
    }

    /// [`Self::link`], placing every single static read-only binding whose `semantic_id` is in `material` in the
    /// draw's material record instead of `b4`/`b5`.
    pub fn link_with_material(
        family: PcPipelineFamily,
        variant: u32,
        programs: &[PcProgramLayout],
        material: &BTreeSet<u32>,
    ) -> Result<Self, PcAbiError> {
        Self::link_with_tables(family, variant, programs, material, &BTreeSet::new())
    }

    pub fn link_with_tables(
        family: PcPipelineFamily,
        variant: u32,
        programs: &[PcProgramLayout],
        material: &BTreeSet<u32>,
        engine_table: &BTreeSet<u32>,
    ) -> Result<Self, PcAbiError> {
        let mut stage_set = BTreeSet::new();
        let mut merged_cbv_banks = empty_cbv_banks();
        let mut merged_access_flags = PcAccessFlags::NONE;

        for prog in programs {
            if prog.family != family {
                return Err(PcAbiError::PipelineFamilyMismatch {
                    expected: family,
                    actual: prog.family,
                });
            }
            if prog.variant != variant {
                return Err(PcAbiError::PipelineVariantMismatch {
                    expected: variant,
                    actual: prog.variant,
                });
            }
            if !stage_set.insert(prog.stage) {
                return Err(PcAbiError::DuplicateStageInPass { stage: prog.stage });
            }
            let validated_banks = validate_cbv_banks(prog.cbv_banks)?;
            for (idx, span) in validated_banks.into_iter().enumerate() {
                merged_cbv_banks[idx] = merged_cbv_banks[idx].union(span)?;
            }
            let prog_flags = PcAccessFlags::from_bits(prog.access_flags.bits())?;
            merged_access_flags = merged_access_flags.union(prog_flags);
        }

        // Validate each stage's bindings (catching holes, duplicates, or mixed
        // arrays even on manually constructed PcProgramLayouts), and group by
        // (PcArrayProducerKey, stage_extent) so:
        // - elements of one producer's array NEVER interleave with another's, AND
        // - two stages share a merged array range ONLY when their producer AND
        //   declared element extent (`count`) are identical (e.g., VS[2] vs PS[4]
        //   receive disjoint stage-scoped ranges so VS cannot index 2..4).
        let mut requirements = BTreeMap::<(PcArrayProducerKey, u32), PcBindingMetadataNeeds>::new();
        for prog in programs {
            let mut counts = BTreeMap::<u32, u32>::new();
            for binding in &prog.bindings {
                *counts.entry(binding.spec.semantic_id).or_default() += 1;
            }
            for binding in &prog.bindings {
                let mut key = binding.spec.producer_key();
                let need = std::mem::replace(&mut key.metadata, PcBindingMetadataNeeds::NONE);
                let shared = requirements.entry((key, counts[&key.semantic_id])).or_default();
                shared.byte_length |= need.byte_length;
                shared.stride |= need.stride;
                shared.raw_bias |= need.raw_bias;
                shared.validity_word |= need.validity_word;
            }
        }
        let mut semantic_producers: BTreeMap<u32, BTreeSet<(PcArrayProducerKey, u32)>> =
            BTreeMap::new();
        let mut grouped: BTreeMap<(PcArrayProducerKey, u32), BTreeMap<u32, BTreeSet<PcStage>>> =
            BTreeMap::new();

        for prog in programs {
            let mut stage_by_semantic: BTreeMap<u32, Vec<PcBindingSpec>> = BTreeMap::new();
            for b in &prog.bindings {
                stage_by_semantic
                    .entry(b.spec.semantic_id)
                    .or_default()
                    .push(b.spec);
            }
            for (semantic_id, mut elems) in stage_by_semantic {
                elems.sort_by_key(|s| s.array_element);
                let mut seen = BTreeSet::new();
                for s in &elems {
                    if !seen.insert(s.array_element) {
                        return Err(PcAbiError::DuplicateStageBinding {
                            stage: prog.stage,
                            semantic_id,
                            array_element: s.array_element,
                        });
                    }
                }
                let first = elems[0];
                let first_key = first.producer_key();
                let extent = elems.len() as u32;
                if elems.len() > 1 || first.array_element != 0 {
                    for (expected, s) in elems.iter().enumerate() {
                        if s.array_element != expected as u32 {
                            return Err(PcAbiError::ArrayBindingHole {
                                stage: Some(prog.stage),
                                semantic_id,
                                expected_element: expected as u32,
                                found_element: s.array_element,
                            });
                        }
                        if s.statically_addressed != first.statically_addressed {
                            return Err(PcAbiError::MixedInlineDynamicArray {
                                stage: Some(prog.stage),
                                semantic_id,
                            });
                        }
                        if s.producer_key() != first_key {
                            return Err(PcAbiError::InconsistentArrayProducer {
                                stage: prog.stage,
                                semantic_id,
                                array_element: s.array_element,
                            });
                        }
                    }
                }
                let mut first_key = first_key;
                first_key.metadata = PcBindingMetadataNeeds::NONE;
                first_key.metadata = requirements[&(first_key, extent)];
                merged_access_flags =
                    merged_access_flags.union(derive_binding_access_flags(&first_key));
                semantic_producers
                    .entry(semantic_id)
                    .or_default()
                    .insert((first_key, extent));
                let elem_map = grouped.entry((first_key, extent)).or_default();
                for s in elems {
                    elem_map
                        .entry(s.array_element)
                        .or_default()
                        .insert(prog.stage);
                }
            }
        }

        // Cross-stage mixed inline/dynamic array rejection: if two stages share
        // the exact same producer descriptor (ignoring statically_addressed) and
        // either side uses an array (>1 elements), reject split addressing.
        for (&semantic_id, producers) in &semantic_producers {
            let list: Vec<(PcArrayProducerKey, u32)> = producers.iter().copied().collect();
            for i in 0..list.len() {
                for j in (i + 1)..list.len() {
                    let (key_i, len_i) = list[i];
                    let (key_j, len_j) = list[j];
                    if key_i.same_ignoring_addressing(key_j)
                        && key_i.statically_addressed != key_j.statically_addressed
                        && (len_i > 1 || len_j > 1)
                    {
                        return Err(PcAbiError::MixedInlineDynamicArray {
                            stage: None,
                            semantic_id,
                        });
                    }
                }
            }
        }

        let mut bindings = Vec::new();
        let mut array_ranges = Vec::new();
        let mut inline_count = 0u8;
        let mesh = family == PcPipelineFamily::Mesh;
        let mut pass_index = if mesh { PC_DRAW_RECORD_TITLE_DWORDS } else { 0 };
        let compute = family == PcPipelineFamily::Compute;
        let inline_limit = if compute { PC_INLINE_COMPUTE_ID_SLOTS } else { PC_INLINE_ID_SLOTS };

        let in_record = |producer: &PcArrayProducerKey, count: u32| {
            count == 1
                && material.contains(&producer.semantic_id)
                && producer.fits_material_record()
        };
        let mut record = PcMaterialHeader::default();
        for ((producer, declared_extent), elem_map) in grouped {
            let count = elem_map.len() as u32;
            debug_assert_eq!(count, declared_extent);
            // Verify zero holes across the merged producer group (0..count).
            for (expected, (&found, _)) in elem_map.iter().enumerate() {
                if found != expected as u32 {
                    return Err(PcAbiError::ArrayBindingHole {
                        stage: None,
                        semantic_id: producer.semantic_id,
                        expected_element: expected as u32,
                        found_element: found,
                    });
                }
            }

            if count > 1 {
                // Contiguous range reservation in b5 space0 per (producer, extent):
                // NEVER interleaved with conflicting producers, NEVER split across
                // b4/b5, NEVER widened past a stage's declared extent, and indexed
                // per-element metadata blocks allocated contiguously after IDs.
                let base = reserve_b5_span(count, &mut pass_index)?;
                let metadata_bases =
                    alloc_indexed_metadata_blocks(producer.metadata, count, &mut pass_index)?;

                let mut range_stages = BTreeSet::new();
                for stages_set in elem_map.values() {
                    for &st in stages_set {
                        range_stages.insert(st);
                    }
                }
                let range = PcArrayBindingRange {
                    producer,
                    stages: range_stages.into_iter().collect(),
                    base,
                    count,
                    metadata: metadata_bases,
                };
                for (elem_idx, stages_set) in elem_map {
                    let addr = range
                        .element_addr(elem_idx)
                        .expect("element index validated within range");
                    let elem_meta = range
                        .element_metadata(elem_idx)
                        .expect("element metadata validated within range");
                    bindings.push(PcPassBinding {
                        key: producer.with_element(elem_idx),
                        stages: stages_set.into_iter().collect(),
                        location: PcBindingLocation::PassIdBlock(addr),
                        metadata: elem_meta,
                    });
                }
                array_ranges.push(range);
            } else {
                let (elem_idx, stages_set) = elem_map.into_iter().next().expect("non-empty group");
                if in_record(&producer, count) {
                    let dword = record.total_dwords();
                    let fields = 1 + producer.metadata.scalar_count();
                    let end = dword + fields;
                    if end > PC_CBV_MAX_BYTES / 4 {
                        return Err(PcAbiError::PassIdBlockOverflow { index: end });
                    }
                    record.payload_dwords += fields as u16;
                    let raw_bias = producer.metadata.raw_bias
                        .then_some(PcBindingLocation::MaterialRow { dword: dword + 1 });
                    let byte_length = producer.metadata.byte_length.then_some(PcBindingLocation::MaterialRow {
                        dword: dword + 1 + u32::from(producer.metadata.raw_bias),
                    });
                    let metadata = PcBindingMetadata { raw_bias, byte_length, ..PcBindingMetadata::EMPTY };
                    bindings.push(PcPassBinding {
                        key: producer.with_element(elem_idx),
                        stages: stages_set.into_iter().collect(),
                        location: PcBindingLocation::MaterialRow { dword },
                        metadata,
                    });
                    continue;
                }
                let variant_agrees = semantic_producers
                    .get(&producer.semantic_id)
                    .is_some_and(|keys| keys.len() == 1);
                let (location, metadata) = if compute && producer.statically_addressed {
                    alloc_compute_binding(producer.metadata, variant_agrees, &mut inline_count, &mut pass_index)?
                } else {
                    let location = if producer.statically_addressed && variant_agrees
                        && (!mesh || engine_table.contains(&producer.semantic_id))
                        && producer.metadata.scalar_count() == 0 && (inline_count as usize) < inline_limit
                    {
                        let dword = inline_count;
                        inline_count += 1;
                        PcBindingLocation::InlineRoot { dword }
                    } else {
                        PcBindingLocation::PassIdBlock(reserve_b5_span(1, &mut pass_index)?)
                    };
                    (location, alloc_indexed_metadata_blocks(producer.metadata, 1, &mut pass_index)?)
                };
                bindings.push(PcPassBinding {
                    key: producer.with_element(elem_idx),
                    stages: stages_set.into_iter().collect(),
                    location,
                    metadata,
                });
            }
        }

        let stages: Vec<PcStage> = stage_set.into_iter().collect();
        let pass_id_block_dwords = pass_index;
        let pass_id_block_rows = pass_id_block_dwords.div_ceil(4);
        let access_summary = PcPassAccessSummary::from_flags(merged_access_flags);
        let draw_record = mesh.then(|| PcDrawRecord {
            stride_bytes: 16 * pass_id_block_rows,
            title_constant_slot: programs.iter().filter_map(|program| program.title_constant_slot)
                .reduce(|a, b| if a == b { a } else { PC_DRAW_RECORD_NO_SLOT })
                .unwrap_or(PC_DRAW_RECORD_NO_SLOT),
            inline_first_row: 0,
            inline_rows: 0,
        });
        let link_hash = hash_pass_layout(
            family,
            variant,
            &stages,
            inline_count,
            pass_id_block_dwords,
            draw_record,
            &[],
            record,
            &merged_cbv_banks,
            merged_access_flags,
            &bindings,
            &array_ranges,
        );

        Ok(Self {
            family,
            variant,
            stages,
            bindings,
            array_ranges,
            cbv_banks: merged_cbv_banks,
            access_flags: merged_access_flags,
            access_summary,
            inline_count,
            pass_id_block_dwords,
            pass_id_block_rows,
            draw_record,
            inline_cbvs: Vec::new(),
            material: record,
            link_hash,
        })
    }

    /// Finds the assigned location for a specific `(stage, semantic_id, array_element)`.
    pub fn location_for(
        &self,
        stage: PcStage,
        semantic_id: u32,
        array_element: u32,
    ) -> Option<PcBindingLocation> {
        self.bindings
            .iter()
            .find(|b| {
                b.key.semantic_id == semantic_id
                    && b.key.array_element == array_element
                    && b.stages.contains(&stage)
            })
            .map(|b| b.location)
    }

    /// Finds the resolved `b5 space0` metadata locations for `(stage, semantic_id, array_element)`.
    pub fn metadata_for(
        &self,
        stage: PcStage,
        semantic_id: u32,
        array_element: u32,
    ) -> Option<PcBindingMetadata> {
        self.bindings
            .iter()
            .find(|b| {
                b.key.semantic_id == semantic_id
                    && b.key.array_element == array_element
                    && b.stages.contains(&stage)
            })
            .map(|b| b.metadata)
    }

    /// Finds the contiguous `b5 space0` array range for `(stage, semantic_id)`.
    pub fn array_range_for(
        &self,
        stage: PcStage,
        semantic_id: u32,
    ) -> Option<&PcArrayBindingRange> {
        self.array_ranges
            .iter()
            .find(|r| r.producer.semantic_id == semantic_id && r.stages.contains(&stage))
    }

    /// Returns the merged constant bank span for `bank` (`b0..=b3 space0`).
    pub const fn cbv_bank(&self, bank: PcCbvBank) -> PcCbvBankSpan {
        self.cbv_banks[bank.as_usize()]
    }
}

// ---------------------------------------------------------------------------
// Universal root spec validation & deterministic BLAKE3 hashing
// ---------------------------------------------------------------------------

/// Self-validates [`UNIVERSAL_PC_ROOT_PARAMS`] and the 27 static samplers
/// (`s0..=s26 space0`) for unique ordinals, zero register/space overlap,
/// visibility `ALL`, and exact 48-DWORD total cost.
pub fn validate_universal_root_spec() -> Result<(), PcAbiError> {
    if UNIVERSAL_PC_ROOT_PARAMS.len() != PcRootOrdinal::COUNT {
        return Err(PcAbiError::InvalidRootSpec {
            reason: "unexpected root parameter count",
        });
    }

    let mut seen_registers = BTreeSet::new();
    let mut total_dwords = 0u32;

    for (idx, param) in UNIVERSAL_PC_ROOT_PARAMS.iter().enumerate() {
        if param.ordinal.as_usize() != idx {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "root parameter ordinal mismatch",
            });
        }
        if !seen_registers.insert((
            param.register_kind,
            param.register_space,
            param.shader_register,
        )) {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "overlapping register/space assignment",
            });
        }
        if param.visibility != PcShaderVisibility::All {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "all root parameters must use visibility ALL",
            });
        }
        if param.dwords != param.kind.dwords() {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "declared DWORD cost does not match root parameter kind",
            });
        }
        if let PcRootParamKind::DescriptorTableSingleUav {
            range_offset,
            flags,
            fixed_heap_slot,
        } = param.kind
            && (range_offset != 0
                || flags != PcDescriptorRangeFlags::DataVolatile
                || fixed_heap_slot != PC_SLOT_NVAPI_OP98_MARKER_UAV)
        {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "NVAPI marker descriptor table must be offset 0, DATA_VOLATILE, slot 999998",
            });
        }
        total_dwords += param.dwords;
    }

    if total_dwords != UNIVERSAL_PC_ROOT_DWORDS {
        return Err(PcAbiError::InvalidRootSpec {
            reason: "root signature DWORD sum must equal 48",
        });
    }

    for i in 0..UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        let Some(s) = universal_static_sampler(i) else {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "missing static sampler",
            });
        };
        if !seen_registers.insert((PcRegisterKind::Sampler, s.register_space, s.shader_register)) {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "duplicate static sampler register",
            });
        }
    }

    Ok(())
}

/// Deterministic BLAKE3 digest of the universal 48-DWORD PC root signature
/// specification (version, flags, all 9 parameters, all 27 static samplers).
pub fn universal_root_spec_hash() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-universal-root-v2");
    h.update(&PC_ABI_MAGIC);
    h.update(&PC_ABI_VERSION.to_le_bytes());
    h.update(&UNIVERSAL_PC_ROOT_FLAGS.to_le_bytes());
    h.update(&UNIVERSAL_PC_ROOT_DWORDS.to_le_bytes());
    for p in &UNIVERSAL_PC_ROOT_PARAMS {
        h.update(&[p.ordinal as u8, p.register_kind as u8]);
        h.update(&p.shader_register.to_le_bytes());
        h.update(&p.register_space.to_le_bytes());
        h.update(&(p.visibility as u32).to_le_bytes());
        h.update(&p.dwords.to_le_bytes());
        match p.kind {
            PcRootParamKind::RootCbv { flags } => {
                h.update(&[1]);
                h.update(&(flags as u32).to_le_bytes());
            }
            PcRootParamKind::RootConstants { num_32bit_values } => {
                h.update(&[2]);
                h.update(&num_32bit_values.to_le_bytes());
            }
            PcRootParamKind::DescriptorTableSingleUav {
                range_offset,
                flags,
                fixed_heap_slot,
            } => {
                h.update(&[3]);
                h.update(&range_offset.to_le_bytes());
                h.update(&(flags as u32).to_le_bytes());
                h.update(&fixed_heap_slot.to_le_bytes());
            }
            PcRootParamKind::StaticViewTable => {
                h.update(&[4]);
                for word in [PC_STATIC_VIEW_SRVS, PC_STATIC_VIEW_UAVS, PC_STATIC_VIEW_SRV_FLAGS, PC_STATIC_VIEW_FLAGS] {
                    h.update(&word.to_le_bytes());
                }
            }
        }
    }
    h.update(&(UNIVERSAL_PC_STATIC_SAMPLER_COUNT as u32).to_le_bytes());
    for i in 0..UNIVERSAL_PC_STATIC_SAMPLER_COUNT {
        let s = universal_static_sampler(i).expect("index in bounds");
        h.update(&s.shader_register.to_le_bytes());
        h.update(&s.register_space.to_le_bytes());
        h.update(&(s.visibility as u32).to_le_bytes());
        for w in s.words {
            h.update(&w.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

fn hash_metadata_needs(h: &mut blake3::Hasher, needs: PcBindingMetadataNeeds) {
    h.update(&[
        u8::from(needs.byte_length),
        u8::from(needs.stride),
        u8::from(needs.raw_bias),
        u8::from(needs.validity_word),
    ]);
}

fn hash_opt_addr(h: &mut blake3::Hasher, addr: Option<PcPassBlockAddr>) {
    match addr {
        None => {
            h.update(&[0]);
        }
        Some(a) => {
            h.update(&[1, a.component]);
            h.update(&a.index.to_le_bytes());
            h.update(&a.row.to_le_bytes());
        }
    }
}

fn hash_metadata(h: &mut blake3::Hasher, meta: PcBindingMetadata) {
    for field in [meta.byte_length, meta.raw_bias] {
        h.update(&[u8::from(field.is_some())]);
        if let Some(location) = field {
            hash_location(h, location);
        }
    }
    hash_opt_addr(h, meta.stride);
    hash_opt_addr(h, meta.validity_word);
}

fn hash_producer_key(h: &mut blake3::Hasher, key: &PcArrayProducerKey) {
    h.update(&key.semantic_id.to_le_bytes());
    h.update(&key.producer_id.to_le_bytes());
    h.update(&[
        key.access as u8,
        key.shape as u8,
        key.comp_type as u8,
        key.comp_count,
        u8::from(key.comparison),
        u8::from(key.statically_addressed),
    ]);
    h.update(&key.stride.to_le_bytes());
    hash_metadata_needs(h, key.metadata);
}

fn hash_binding_key(h: &mut blake3::Hasher, key: &PcSharedProducerKey) {
    h.update(&key.semantic_id.to_le_bytes());
    h.update(&key.array_element.to_le_bytes());
    h.update(&key.producer_id.to_le_bytes());
    h.update(&[
        key.access as u8,
        key.shape as u8,
        key.comp_type as u8,
        key.comp_count,
        u8::from(key.comparison),
        u8::from(key.statically_addressed),
    ]);
    h.update(&key.stride.to_le_bytes());
    hash_metadata_needs(h, key.metadata);
}

fn hash_location(h: &mut blake3::Hasher, loc: PcBindingLocation) {
    match loc {
        PcBindingLocation::InlineRoot { dword } => {
            h.update(&[1, dword]);
        }
        PcBindingLocation::PassIdBlock(addr) => {
            h.update(&[2, addr.component]);
            h.update(&addr.index.to_le_bytes());
            h.update(&addr.row.to_le_bytes());
        }
        PcBindingLocation::MaterialRow { dword } => {
            h.update(&[3]);
            h.update(&dword.to_le_bytes());
        }
    }
}

fn hash_cbv_banks(h: &mut blake3::Hasher, cbv_banks: &[PcCbvBankSpan; PcCbvBank::COUNT]) {
    for span in cbv_banks {
        h.update(&[span.bank as u8]);
        h.update(&span.byte_offset.to_le_bytes());
        h.update(&span.byte_len.to_le_bytes());
        if let Some(p) = span.promotion {
            h.update(&[p.table_slot, p.stages, PcShaderVisibility::All as u8]);
            h.update(&p.entry_idx.to_le_bytes());
            h.update(&p.reach.to_le_bytes());
        }
    }
}

fn hash_array_ranges(h: &mut blake3::Hasher, ranges: &[PcArrayBindingRange]) {
    h.update(&(ranges.len() as u32).to_le_bytes());
    for r in ranges {
        hash_producer_key(h, &r.producer);
        h.update(&(r.stages.len() as u32).to_le_bytes());
        for &st in &r.stages {
            h.update(&[st as u8]);
        }
        h.update(&[r.base.component]);
        h.update(&r.base.index.to_le_bytes());
        h.update(&r.base.row.to_le_bytes());
        h.update(&r.count.to_le_bytes());
        hash_metadata(h, r.metadata);
    }
}

#[allow(clippy::too_many_arguments)]
fn hash_program_layout(
    family: PcPipelineFamily,
    stage: PcStage,
    variant: u32,
    inline_count: u8,
    pass_id_block_dwords: u32,
    cbv_banks: &[PcCbvBankSpan; PcCbvBank::COUNT],
    access_flags: PcAccessFlags,
    bindings: &[PcProgramBinding],
    array_ranges: &[PcArrayBindingRange],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-program-layout-v3");
    h.update(&PC_ABI_VERSION.to_le_bytes());
    h.update(&[family as u8, stage as u8, inline_count]);
    h.update(&variant.to_le_bytes());
    h.update(&pass_id_block_dwords.to_le_bytes());
    hash_cbv_banks(&mut h, cbv_banks);
    h.update(&access_flags.bits().to_le_bytes());
    h.update(&(bindings.len() as u32).to_le_bytes());
    for b in bindings {
        hash_binding_key(&mut h, &b.spec.shared_key());
        hash_location(&mut h, b.location);
        hash_metadata(&mut h, b.metadata);
    }
    hash_array_ranges(&mut h, array_ranges);
    *h.finalize().as_bytes()
}

pub fn hash_inline_cbvs(h: &mut blake3::Hasher, spans: &[PcInlineCbv]) {
    h.update(&(spans.len() as u32).to_le_bytes());
    for span in spans {
        h.update(&[span.table_slot, span.stages]);
        for word in [span.entry_idx, span.src_row, span.rows, span.dst_row] {
            h.update(&word.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hash_pass_layout(
    family: PcPipelineFamily,
    variant: u32,
    stages: &[PcStage],
    inline_count: u8,
    pass_id_block_dwords: u32,
    draw_record: Option<PcDrawRecord>,
    inline_cbvs: &[PcInlineCbv],
    material: PcMaterialHeader,
    cbv_banks: &[PcCbvBankSpan; PcCbvBank::COUNT],
    access_flags: PcAccessFlags,
    bindings: &[PcPassBinding],
    array_ranges: &[PcArrayBindingRange],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-pass-layout-v7");
    h.update(&[u8::from(draw_record.is_some())]);
    if let Some(record) = draw_record {
        h.update(&record.stride_bytes.to_le_bytes());
        h.update(&[record.title_constant_slot]);
        h.update(&record.inline_first_row.to_le_bytes());
        h.update(&record.inline_rows.to_le_bytes());
    }
    hash_inline_cbvs(&mut h, inline_cbvs);
    h.update(&UNIVERSAL_PC_ROOT_BLOB_SHA256);
    h.update(&[pc_raw_check() as u8, u8::from(pc_exact_raw_dword_bounds()), u8::from(pc_static_views_enabled())]);
    h.update(&PC_ABI_VERSION.to_le_bytes());
    h.update(&[family as u8, inline_count]);
    h.update(&variant.to_le_bytes());
    h.update(&pass_id_block_dwords.to_le_bytes());
    for word in material.to_dwords() {
        h.update(&word.to_le_bytes());
    }
    h.update(&(stages.len() as u32).to_le_bytes());
    for &st in stages {
        h.update(&[st as u8]);
    }
    hash_cbv_banks(&mut h, cbv_banks);
    h.update(&access_flags.bits().to_le_bytes());
    h.update(&(bindings.len() as u32).to_le_bytes());
    for b in bindings {
        hash_binding_key(&mut h, &b.key);
        h.update(&(b.stages.len() as u32).to_le_bytes());
        for &st in &b.stages {
            h.update(&[st as u8]);
        }
        hash_location(&mut h, b.location);
        hash_metadata(&mut h, b.metadata);
    }
    hash_array_ranges(&mut h, array_ranges);
    *h.finalize().as_bytes()
}

#[cfg(test)]
#[path = "pc_tests.rs"]
mod pc_abi;
