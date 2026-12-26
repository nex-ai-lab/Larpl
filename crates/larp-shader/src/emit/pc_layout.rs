//! Semantic binding extraction and deterministic linked [`PcPassLayout`] builder
//! for Phase 2 Native PC SM 6.6 Bindless shaders.
//!
//! Analyses decoded RDNA2 shader IR (`NativeProgram`, `ir::Program`,
//! `resource::Resources`) and produces:
//! - Semantic [`PcBindingSpec`] entries (SRV, UAV, Sampler, RTAS) with explicit
//!   [`PcBindingMetadataNeeds`] and contiguous dynamic array ranges derived from
//!   actual producer extents;
//! - Pass-wide validated 256B-aligned `b0..=b3` [`PcCbvBankSpan`] assignments
//!   (disjoint stage `b2` slices, pass-wide non-aliasing `b0`/`b1`/`b3` sharing
//!   & overflow demotion to linked `BufferRaw` bindings);
//! - Explicit [`PcAccessFlags`] replacing legacy `pipeline/host.rs` slot
//!   readiness inference;
//! - Multi-stage linking (`VS`/`MS` + `PS`, or `CS`) via [`PcPassLayout::link`];
//! - Strict union-schema linking for the 5 Beer RR `rr_raw` sibling hashes so
//!   stock, stripped, and raw variants share identical binding offsets and
//!   reject incompatible shape/format/array collisions.

use std::collections::{BTreeMap, BTreeSet};

use larp_shader_abi::dxbc::{Container, FourCC};
use larp_shader_abi::emit::rr::RR_RAW;
use larp_shader_abi::emit::sampler::StaticSampler;
use larp_shader_abi::native::{HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo};
use larp_shader_abi::pc::{
    PC_CBV_ALIGNMENT_BYTES, PC_CBV_MAX_BYTES, PC_PASS_ID_BLOCK_MAX_DWORDS, PcAbiError,
    PcAccessFlags, PcBindingMetadataNeeds, PcBindingSpec, PcCbvBank, PcCbvBankSpan,
    PcComponentType, PcPassAccessSummary, PcPassLayout, PcPipelineFamily, PcProgramLayout,
    PcHybridB4B5, PcResourceAccess, PcResourceShape, PcStage, empty_cbv_banks, pc_hybrid_b4b5,
};

use crate::gfx10::{Encoding, Fields, Operand};
use crate::ir::{Exit, Program};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::{ShaderError, io, resource, spill, structure};

use super::pc_buffer_class::{BufferClass, BufferSource, classify_typed_buffers};
use super::pc_inline_pairs::is_inline_pair;
use super::sites::{self, RTAS_VIEWS};

/// The 5 Beer RR raw-reflection sibling shader hashes requiring union-schema
/// layout parity across stock, stripped, and raw variants.
pub const RR_RAW_SIBLING_HASHES: [u64; 5] = RR_RAW;

/// Root table slot whose entries mean the same resource in every shader.
pub const ENGINE_TABLE_SLOT: u8 = 0;

/// Console-side source key mapped into the universal PC bindless layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcSourceKey {
    /// Static descriptor-table entry `(table_slot, entry_idx, is_sampler)`.
    TableEntry {
        table_slot: u8,
        entry_idx: u16,
        is_sampler: bool,
    },
    /// Split raw-buffer view alias for a static table entry accessed as BOTH
    /// `BufferTyped` (`buffer_load_format_*`) and `BufferRaw` (`buffer_atomic_*`
    /// / `buffer_load_dword`) so D3D12 binds two disjoint heap views instead of
    /// silently collapsing incompatible view shapes (P1-6).
    TableEntryRawAlias {
        table_slot: u8,
        entry_idx: u16,
    },
    /// Dynamically indexed descriptor-table range `(table_slot, base_entry, is_sampler)`.
    ///
    /// Shares the exact same producer `semantic_id` namespace as [`Self::TableEntry`]
    /// so mixed static + dynamic declarations on the same producer are caught both
    /// at extraction time and during multi-stage linking (`PcAbiError::MixedArrayAddressing`).
    TableDynamicArray {
        table_slot: u8,
        base_entry: u16,
        is_sampler: bool,
    },
    /// Console root descriptor (`RootType::Descriptor`) promoted to a typed heap ID.
    RootDescriptor { slot: u8, is_uav: bool },
    /// Console root CBV that overflowed the direct `b0`/`b1`/`b3` banks and was
    /// demoted to a linked `BufferRaw` binding fed from the title's root CBV.
    DemotedRootCbv { slot: u8 },
    /// Static RayQuery top-level acceleration structure view identified by its
    /// normalized console table coordinates `(table_slot, table_dword)`.
    RtasView { table_slot: u8, table_dword: u32 },
    /// RayQuery fallback instance-offset array for the RTAS at `(table_slot, table_dword)`.
    RtasInstances { table_slot: u8, table_dword: u32 },
    /// RayQuery fallback bottom-level triangle-position pool.
    RtasPositionPool,
    /// RayQuery diagnostic counters/samples buffer.
    RtasDiagCounts,
    /// Unlisted immediate console sampler (not in canonical 27 `TITLE_SAMPLERS`),
    /// routed through a linked dynamic `PcSamplerId` in `SamplerDescriptorHeap`
    /// instead of aliasing canonical `s0..=s26`.
    UnlistedImmediateSampler { words: [u32; 4], comparison: bool },
}

impl PcSourceKey {
    /// Whether this is one static resource of a per-shader descriptor table. Table [`ENGINE_TABLE_SLOT`] has one
    /// fixed layout for the whole engine; the tables after it are laid out per shader and carry what a material
    /// or a draw binds.
    pub const fn in_per_shader_table(&self) -> bool {
        match *self {
            Self::TableEntry {
                table_slot,
                is_sampler,
                ..
            } => !is_sampler && table_slot > ENGINE_TABLE_SLOT,
            Self::TableEntryRawAlias { table_slot, .. } => table_slot > ENGINE_TABLE_SLOT,
            _ => false,
        }
    }

    pub const fn in_engine_table(&self) -> bool {
        matches!(*self, Self::TableEntry { table_slot: ENGINE_TABLE_SLOT, .. }
            | Self::TableEntryRawAlias { table_slot: ENGINE_TABLE_SLOT, .. })
    }

    /// Deterministic, collision-free `semantic_id` used in [`PcBindingSpec`].
    ///
    /// [`Self::TableEntry`] and [`Self::TableDynamicArray`] intentionally map
    /// to the same `semantic_id` for `(table_slot, entry_idx, is_sampler)` so
    /// mixed static/dynamic declarations cannot hide behind distinct IDs.
    pub fn semantic_id(self) -> u32 {
        match self {
            Self::TableEntry {
                table_slot,
                entry_idx,
                is_sampler,
            }
            | Self::TableDynamicArray {
                table_slot,
                base_entry: entry_idx,
                is_sampler,
            } => {
                (0x01u32 << 24)
                    | ((is_sampler as u32) << 23)
                    | ((table_slot as u32) << 15)
                    | (entry_idx as u32 & 0x7fff)
            }
            Self::TableEntryRawAlias {
                table_slot,
                entry_idx,
            } => (0x02u32 << 24) | ((table_slot as u32) << 15) | (entry_idx as u32 & 0x7fff),
            Self::RootDescriptor { slot, is_uav } => {
                (0x03u32 << 24) | ((is_uav as u32) << 8) | (slot as u32)
            }
            Self::DemotedRootCbv { slot } => (0x09u32 << 24) | (slot as u32),
            Self::RtasView {
                table_slot,
                table_dword,
            } => {
                let entry_idx = (table_dword / 8) & 0xffff;
                (0x04u32 << 24) | ((table_slot as u32) << 16) | entry_idx
            }
            Self::RtasInstances {
                table_slot,
                table_dword,
            } => {
                let entry_idx = (table_dword / 8) & 0xffff;
                (0x05u32 << 24) | ((table_slot as u32) << 16) | entry_idx
            }
            Self::RtasPositionPool => 0x0600_0000,
            Self::RtasDiagCounts => 0x0700_0000,
            Self::UnlistedImmediateSampler { words, comparison } => {
                let mut h = blake3::Hasher::new();
                h.update(b"larp-pc-unlisted-sampler-v2");
                for w in words {
                    h.update(&w.to_le_bytes());
                }
                h.update(&[u8::from(comparison)]);
                let digest = h.finalize();
                let low24 = u32::from_le_bytes(digest.as_bytes()[..4].try_into().unwrap())
                    & 0x00ff_ffff;
                (0x08u32 << 24) | low24
            }
        }
    }
}

/// Console-side constant-buffer source assigned directly to one of the four
/// universal root CBV banks (`b0..=b3 space0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PcCbvSourceKey {
    /// Stage pass/user-data constants packed into `b2 space0` (`PassB2`).
    PassUserData,
    /// Console root CBV (`RootType::Descriptor`, `ResourceType::Cbv`).
    RootCbv { slot: u8 },
    /// Hot static table CBV promoted directly to `b0`, `b1`, or `b3`.
    TableCbv { table_slot: u8, entry_idx: u16 },
}

/// Assignment of a console constant-buffer source to a direct root CBV bank
/// (`b0..=b3 space0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcCbvBankAssignment {
    pub source: PcCbvSourceKey,
    pub bank: PcCbvBank,
    pub byte_offset: u32,
    pub byte_len: u32,
    /// Optional verified cross-stage producer identity (P1-5). Two stages in a
    /// multi-stage pass may share a direct `b0`/`b1`/`b3` bank ONLY when both
    /// carry the same `Some(id)`; unverified (`None`) stage-local CBVs receive
    /// distinct banks or demote cleanly to linked `BufferRaw` bindings.
    pub shared_producer_id: Option<u32>,
}

/// Pass-wide resolved CBV plan for one stage in a linked multi-stage pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcStageCbvPlan {
    pub stage: PcStage,
    /// Starting 32-bit dword offset inside `b2 space0` (`PassB2`) reserved
    /// exclusively for this stage (disjoint across stages in multi-stage passes).
    pub pass_cbv_base_dword: u32,
    /// Maximum 32-bit dwords this stage may allocate in `b2 space0`.
    pub pass_cbv_limit_dwords: u32,
    /// Direct `b0..=b3` CBV assignments for this stage after pass-wide linking
    /// (overflowing 4th+ distinct CBVs are demoted to linked `BufferRaw` bindings).
    pub cbv_assignments: BTreeMap<PcCbvSourceKey, PcCbvBankAssignment>,
    /// Stage CBVs that were demoted to linked `BufferRaw` bindings during
    /// pass-wide linking, mapped to their demoted [`PcSourceKey`].
    pub demoted_sources: BTreeMap<PcCbvSourceKey, PcSourceKey>,
}

/// Combined result of pass-wide linking: frozen [`PcPassLayout`] plus per-stage
/// disjoint `b2` offsets and non-aliasing `b0`/`b1`/`b3` CBV assignments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcLinkedPassPlan {
    pub pass_layout: PcPassLayout,
    pub stage_plans: BTreeMap<PcStage, PcStageCbvPlan>,
}

/// Reference into a [`PcProgramLayout`] / [`PcPassLayout`] for one console source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcBindingRef {
    pub semantic_id: u32,
    pub element_count: u32,
    pub statically_addressed: bool,
    pub is_sampler: bool,
    pub shape: PcResourceShape,
    pub access: PcResourceAccess,
}

/// Result of semantic extraction for one console shader stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcExtractedProgram {
    pub shader_hash: u64,
    pub hw_stage: HwStage,
    /// Vertex shaders that export a fixed clip-space plane, or pixel shaders that only write color.
    pub nonmat_stage_candidate: bool,
    pub stage: PcStage,
    pub family: PcPipelineFamily,
    pub variant: u32,
    pub layout: PcProgramLayout,
    pub sources: BTreeMap<PcSourceKey, PcBindingRef>,
    pub cbv_assignments: BTreeMap<PcCbvSourceKey, PcCbvBankAssignment>,
    /// Stage CBVs already demoted to `BufferRaw` bindings during extraction
    /// (overflowing 4th+ root/table CBVs or disqualified table CBVs), tracked so
    /// multi-stage pass linking stage-scopes unverified producers instead of
    /// merging distinct VS & PS demotions onto one shared binding (P1-5).
    pub extraction_demoted_cbvs: BTreeMap<PcCbvSourceKey, PcSourceKey>,
    /// Stock space2 selections in rank order, including sources already assigned a bank.
    pub promo_cbvs: Vec<super::PromoCbv>,
    pub promo_only: BTreeSet<PcCbvSourceKey>,
    pub cbv_static_loads: BTreeMap<PcCbvSourceKey, u32>,
    pub cbv_static_rows: BTreeMap<PcCbvSourceKey, BTreeSet<u16>>,
    pub static_sampler_indices: Vec<u32>,
    pub uses_hdr_layer_cbv: bool,
    pub uses_rect_draw_cbv: bool,
    pub uses_nvapi_op98: bool,
    pub has_legacy_resource_heap: bool,
    pub has_legacy_sampler_heap: bool,
    pub rr_raw_family: bool,
}

/// Maps console [`HwStage`] to ABI [`PcStage`] and default [`PcPipelineFamily`].
pub const fn pc_stage_and_family(
    stage: HwStage,
    has_rayquery: bool,
) -> Option<(PcStage, PcPipelineFamily)> {
    match stage {
        HwStage::Vs => Some((PcStage::Vs, PcPipelineFamily::Graphics)),
        HwStage::Ps => Some((PcStage::Ps, PcPipelineFamily::Graphics)),
        HwStage::Ms => Some((PcStage::Ms, PcPipelineFamily::Mesh)),
        HwStage::Cs => {
            let fam = if has_rayquery {
                PcPipelineFamily::RayQuery
            } else {
                PcPipelineFamily::Compute
            };
            Some((PcStage::Cs, fam))
        }
        _ => None,
    }
}

/// Shared operation-specific comparison-sampler classifier used identically by
/// manifest extraction (`pc_layout.rs`) and DXIL lowering (`lower.rs`).
pub fn is_comparison_sample_op(inst_name: &str) -> bool {
    matches!(
        inst_name,
        "image_sample_c" | "image_sample_c_cl" | "image_sample_c_lz"
    ) || inst_name.starts_with("image_sample_c_")
        || inst_name.starts_with("image_gather4_c")
}

/// Shared image dimension -> `(dxil_resource_kind, PcResourceShape)` classifier
/// used identically by manifest extraction (`pc_layout.rs`) and DXIL lowering
/// (`lower.rs`), preserving `TextureCubeArray` (`9`) whenever `cube_arrays` is
/// active on an `image_sample*` of console dim `5`.
pub fn image_dim_shape(dim: u8, inst_name: &str, cube_arrays: bool) -> (u8, PcResourceShape) {
    match dim {
        0 => (1, PcResourceShape::Texture1D),
        1 => (2, PcResourceShape::Texture2D),
        2 => (4, PcResourceShape::Texture3D),
        3 => (5, PcResourceShape::TextureCube),
        4 => (6, PcResourceShape::Texture1DArray),
        5 => {
            if inst_name.starts_with("image_sample") && cube_arrays {
                (9, PcResourceShape::TextureCubeArray)
            } else {
                (7, PcResourceShape::Texture2DArray)
            }
        }
        6 => (3, PcResourceShape::Texture2DMS),
        7 => (8, PcResourceShape::Texture2DMSArray),
        _ => (2, PcResourceShape::Texture2D),
    }
}

/// Shared untyped/typed buffer classifier matching `lower.rs` DXIL handle emission:
/// - `buffer_load_format*` / `buffer_store_format*` -> `BufferTyped` (`10`)
/// - ALL other buffer ops (including `idxen: true` with `stride >= 4 && stride % 4 == 0`,
///   which `lower.rs` always lowers as raw byte offsets `element * stride + off` on
///   a raw handle `(11 | u, 0)` to avoid NVIDIA structured-view zero reads) -> `BufferRaw` (`11`).
pub fn buffer_op_shape(
    inst_name: &str,
) -> (PcResourceShape, PcComponentType, u8, u32, PcBindingMetadataNeeds) {
    if inst_name.starts_with("buffer_load_format")
        || inst_name.starts_with("buffer_store_format")
    {
        let comp_type = if inst_name.contains("_d16") {
            PcComponentType::F16
        } else {
            PcComponentType::F32
        };
        return (
            PcResourceShape::BufferTyped,
            comp_type,
            4,
            0,
            PcBindingMetadataNeeds::NONE,
        );
    }

    // `lower.rs` always lowers untyped/structured buffer ops through raw handles
    // `(11 | u, 0)` (multiplying by `used.stride` when known, or reading runtime
    // stride metadata when `used.stride == 0`).
    (
        PcResourceShape::BufferRaw,
        PcComponentType::None,
        0,
        0,
        PcBindingMetadataNeeds {
            byte_length: false,
            stride: false,
            raw_bias: true,
            validity_word: false,
        },
    )
}

fn producer_id_for(
    source: PcSourceKey,
    access: PcResourceAccess,
    shape: PcResourceShape,
    comp_type: PcComponentType,
    comp_count: u8,
    stride: u32,
    comparison: bool,
) -> u32 {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-producer-v2");
    h.update(&source.semantic_id().to_le_bytes());
    h.update(&[
        access as u8,
        shape as u8,
        comp_type as u8,
        comp_count,
        u8::from(comparison),
    ]);
    h.update(&stride.to_le_bytes());
    let digest = h.finalize();
    u32::from_le_bytes(digest.as_bytes()[..4].try_into().unwrap())
}

fn reads_cbv_through_raw_view(
    name: &str,
    is_dynamic: bool,
    used: Option<&crate::UsedResource>,
) -> bool {
    !is_dynamic
        && name.starts_with("buffer_load_dword")
        && used.is_some_and(|u| u.kind == ResourceType::Cbv)
}

pub const fn table_cbv_producer_id(table_slot: u8, entry_idx: u16) -> u32 {
    0x0100_0000 | ((table_slot as u32) << 16) | entry_idx as u32
}

fn align_cbv_len(bytes: u32) -> u32 {
    if bytes == 0 {
        return 0;
    }
    bytes
        .next_multiple_of(PC_CBV_ALIGNMENT_BYTES)
        .min(PC_CBV_MAX_BYTES)
}

fn classify_inst_binding(
    inst_name: &str,
    fields: &Fields,
    used_kind: Option<&crate::UsedResource>,
    is_sampler: bool,
    cube_arrays: bool,
    image_int_kind: Option<super::lower::ImageIntKind>,
    buffer_class: BufferClass,
) -> (
    PcResourceAccess,
    PcResourceShape,
    PcComponentType,
    u8,
    u32,
    bool,
    PcBindingMetadataNeeds,
) {
    if is_sampler {
        let cmp = is_comparison_sample_op(inst_name);
        return (
            PcResourceAccess::ReadOnly,
            PcResourceShape::Sampler,
            PcComponentType::None,
            0,
            0,
            cmp,
            PcBindingMetadataNeeds::NONE,
        );
    }

    let is_uav = inst_name.contains("_store")
        || inst_name.contains("_atomic")
        || used_kind.is_some_and(|u| u.kind == ResourceType::Uav);
    let access = if is_uav {
        PcResourceAccess::ReadWrite
    } else {
        PcResourceAccess::ReadOnly
    };

    if inst_name.starts_with("image_") {
        if inst_name.starts_with("image_bvh") {
            return (
                PcResourceAccess::ReadOnly,
                PcResourceShape::BufferRaw,
                PcComponentType::None,
                0,
                0,
                false,
                PcBindingMetadataNeeds {
                    byte_length: false,
                    stride: false,
                    raw_bias: true,
                    validity_word: false,
                },
            );
        }
        let shape = match fields {
            Fields::Image { dim, .. } => image_dim_shape(*dim, inst_name, cube_arrays).1,
            _ => PcResourceShape::Texture2D,
        };
        let comp_type = if inst_name.starts_with("image_get_") {
            PcComponentType::None
        } else if let Some(kind) = image_int_kind {
            match kind {
                super::lower::ImageIntKind::I32 => PcComponentType::I32,
                super::lower::ImageIntKind::U32 => PcComponentType::U32,
            }
        } else if inst_name.contains("_i32")
            || matches!(inst_name, "image_atomic_smin" | "image_atomic_smax")
        {
            PcComponentType::I32
        } else if inst_name.starts_with("image_atomic_") || inst_name.contains("_u32") {
            PcComponentType::U32
        } else {
            PcComponentType::F32
        };
        let cmp = is_comparison_sample_op(inst_name);
        return (
            access,
            shape,
            comp_type,
            4,
            0,
            cmp,
            PcBindingMetadataNeeds::NONE,
        );
    }

    let (shape, comp_type, comp_count, stride, meta) =
        buffer_op_shape(inst_name);
    let (comp_type, comp_count) = match buffer_class {
        BufferClass::Uint { channels } => (PcComponentType::U32, channels),
        BufferClass::Float | BufferClass::ViewDefined => (comp_type, comp_count),
    };
    (access, shape, comp_type, comp_count, stride, false, meta)
}

fn find_used_resource(
    native: &NativeProgram,
    user_data: u8,
    dword: u32,
) -> Option<&crate::UsedResource> {
    native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)
}

/// Parses optional `PSV0` resource binding ranges `(kind, space, lower_bound, upper_bound)`
/// from a console DXBC container so dynamic array extents can be derived from exact
/// declared bounds rather than heuristics.
fn parse_container_psv0_ranges(c: &Container) -> Vec<(u32, u32, u32, u32)> {
    let Some(psv) = c.part(FourCC::PSV0) else {
        return Vec::new();
    };
    let data = psv.data;
    if data.len() < 8 {
        return Vec::new();
    }
    let info_size = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let table_start = 4 + info_size;
    let Some(table) = data.get(table_start..) else {
        return Vec::new();
    };
    let Some(cnt_bytes) = table.get(0..4) else {
        return Vec::new();
    };
    let count = u32::from_le_bytes(cnt_bytes.try_into().unwrap()) as usize;
    if count == 0 {
        return Vec::new();
    }
    let Some(stride_bytes) = table.get(4..8) else {
        return Vec::new();
    };
    let stride = u32::from_le_bytes(stride_bytes.try_into().unwrap()) as usize;
    if stride < 16 {
        return Vec::new();
    }
    let Some(records) = table.get(8..8 + count * stride) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(count);
    for rec in records.chunks_exact(stride) {
        let w = |off: usize| u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
        out.push((w(0), w(4), w(8), w(12)));
    }
    out
}

fn psv_kind_matches_resource_type(psv_kind: u32, rty: ResourceType) -> bool {
    match rty {
        ResourceType::Sampler => psv_kind == 1,
        ResourceType::Cbv => psv_kind == 2,
        ResourceType::Srv => matches!(psv_kind, 3..=6),
        ResourceType::Uav => matches!(psv_kind, 7..=9),
        ResourceType::Other(_) => false,
    }
}

/// Optional `RTS0` descriptor-table ranges parsed from a container when present:
/// `None` iff the container has NO `RTS0` part; `Some(ranges)` whenever an `RTS0`
/// part is present (even if empty or malformed, so a present `RTS0` miss fails
/// closed instead of falling through to `PSV0`, P1-3).
fn parse_container_rts0_table_ranges(c: &Container) -> Option<Vec<(u8, u32, u32, u32, u32, u32)>> {
    let rts0 = c.part(FourCC::RTS0)?;
    let d = rts0.data;
    let rd = |off: usize| -> Option<u32> {
        let b = d.get(off..off + 4)?;
        Some(u32::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(ver) = rd(0) else {
        return Some(Vec::new());
    };
    if ver != 1 && ver != 2 {
        return Some(Vec::new());
    }
    let (Some(num_params), Some(params_off)) = (rd(4), rd(8)) else {
        return Some(Vec::new());
    };
    let range_stride = if ver == 2 { 24usize } else { 20usize };
    let mut out = Vec::new();
    for slot in 0..num_params {
        let ph = params_off as usize + (slot as usize) * 12;
        let (Some(ptype), Some(poff)) = (rd(ph), rd(ph + 8)) else {
            break;
        };
        if ptype != 0 {
            continue;
        }
        let (Some(num_ranges), Some(ranges_off)) = (rd(poff as usize), rd(poff as usize + 4)) else {
            continue;
        };
        let mut cursor = 0u32;
        for r in 0..num_ranges {
            let ro = ranges_off as usize + (r as usize) * range_stride;
            let (Some(rtype), Some(num_desc), Some(base_reg), Some(space)) =
                (rd(ro), rd(ro + 4), rd(ro + 8), rd(ro + 12))
            else {
                break;
            };
            let raw_off = if ver == 2 { rd(ro + 20) } else { rd(ro + 16) };
            let Some(raw_off) = raw_off else {
                break;
            };
            let desc_off = if raw_off == u32::MAX { cursor } else { raw_off };
            if let Ok(slot_u8) = u8::try_from(slot) {
                out.push((slot_u8, rtype, space, base_reg, num_desc, desc_off));
            }
            if num_desc != u32::MAX {
                cursor = desc_off.saturating_add(num_desc);
            }
        }
    }
    Some(out)
}

fn rts0_range_matches_resource_type(range_type: u32, rty: ResourceType) -> bool {
    match rty {
        ResourceType::Srv => range_type == 0,
        ResourceType::Uav => range_type == 1,
        ResourceType::Cbv => range_type == 2,
        ResourceType::Sampler => range_type == 3,
        ResourceType::Other(_) => false,
    }
}

/// Derives the exact bounded element count of a dynamically indexed descriptor
/// table array strictly from exact producer declarations (`RTS0` + `PSV0`),
/// matching **exact table base, root slot, descriptor size, and register space**.
///
/// Never synthesizes fake arrays from adjacent `native.used` records or gaps,
/// and rejects ambiguous multi-space or unbounded declarations (P1-3).
#[allow(clippy::too_many_arguments)]
fn derive_dynamic_array_extent(
    rts0_ranges: Option<&[(u8, u32, u32, u32, u32, u32)]>,
    psv_ranges: &[(u32, u32, u32, u32)],
    native: &NativeProgram,
    table_slot: u8,
    user_data: u8,
    base_dword: u32,
    is_sampler: bool,
    used: Option<&crate::UsedResource>,
) -> Option<u32> {
    let desc_dwords = if is_sampler { 4u32 } else { 8u32 };
    if !base_dword.is_multiple_of(desc_dwords) {
        return None;
    }
    // Require an exact producer declaration at `base_dword` on `(table_slot, user_data)`.
    let u = used?;
    if u.root != RootType::Table
        || u.user_data != user_data
        || u.slot != table_slot
        || u.table_offset_dwords != base_dword
        || u32::from(u.dwords) != desc_dwords
    {
        return None;
    }

    let base_desc_idx = base_dword / desc_dwords;

    // 1. Explicitly distinguish PRESENT `RTS0` from ABSENT `RTS0` (P1-3):
    //    when `RTS0` is present, a missing/ambiguous table range MUST fail closed
    //    instead of falling through to same-register `PSV0`!
    let count = if let Some(ranges) = rts0_ranges {
        let rts0_matches: Vec<(u32, u32, u32)> = ranges
            .iter()
            .filter_map(|&(slot, rtype, space, base_reg, num_desc, desc_off)| {
                (slot == table_slot
                    && rts0_range_matches_resource_type(rtype, u.kind)
                    && desc_off == base_desc_idx
                    && base_reg == u.lower_bound)
                    .then_some((space, base_reg, num_desc))
            })
            .collect();
        if rts0_matches.len() != 1 {
            return None;
        }
        let (rts0_space, base_reg, num_desc) = rts0_matches[0];
        if num_desc == u32::MAX || !(2..=PC_PASS_ID_BLOCK_MAX_DWORDS).contains(&num_desc) {
            return None;
        }
        if !psv_ranges.is_empty() {
            let psv_exact: Vec<(u32, u32)> = psv_ranges
                .iter()
                .filter_map(|&(psv_kind, space, lo, hi)| {
                    (psv_kind_matches_resource_type(psv_kind, u.kind)
                        && space == rts0_space
                        && lo == base_reg)
                        .then_some((lo, hi))
                })
                .collect();
            if psv_exact.len() != 1 {
                return None;
            }
            let (lo, hi) = psv_exact[0];
            if hi == u32::MAX || hi.checked_sub(lo)?.checked_add(1)? != num_desc {
                return None;
            }
        }
        num_desc
    } else {
        // 2. Without `RTS0`, match `PSV0` strictly: collect ALL ranges matching
        //    `(psv_kind, lower_bound)` across all register spaces. Any ambiguity
        //    (> 1 matching space/range) or non-zero register space (which
        //    `UsedResource` cannot prove without `RTS0`) fails closed!
        let psv_matches: Vec<(u32, u32, u32)> = psv_ranges
            .iter()
            .filter_map(|&(psv_kind, space, lo, hi)| {
                (psv_kind_matches_resource_type(psv_kind, u.kind) && lo == u.lower_bound)
                    .then_some((space, lo, hi))
            })
            .collect();
        if psv_matches.len() != 1 {
            return None;
        }
        let (space, lo, hi) = psv_matches[0];
        if space != 0 || hi == u32::MAX || hi <= lo {
            return None;
        }
        let declared = hi.checked_sub(lo)?.checked_add(1)?;
        if !(2..=PC_PASS_ID_BLOCK_MAX_DWORDS).contains(&declared) {
            return None;
        }
        declared
    };

    // 3. Reject if any unrelated `native.used` entry sits inside `(base_dword, end_dword)`
    //    or conflicts with the declared range's `(kind, dwords, register progression)`.
    let end_dword = base_dword.checked_add(count.checked_mul(desc_dwords)?)?;
    for other in &native.used {
        if other.root == RootType::Table
            && other.user_data == user_data
            && other.slot == table_slot
            && other.table_offset_dwords > base_dword
            && other.table_offset_dwords < end_dword
        {
            return None;
        }
    }

    Some(count)
}

/// Shared normalized RTAS table-coordinate resolver used identically by
/// semantic extraction (`pc_layout.rs`) and RayQuery lowering (`rayquery.rs`).
pub(super) fn resolve_rtas_table_coords(
    native: &NativeProgram,
    p: &Program,
    scalar: &BTreeMap<Site, Address>,
    view_offset: usize,
) -> Result<(u8, u32), &'static str> {
    let at = p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| {
            block
                .insts
                .iter()
                .position(|i| i.machine.offset == view_offset)
                .map(|i| (b, i))
        })
        .ok_or("a ray-query site's structure view load is gone")?;
    let a = scalar
        .get(&at)
        .copied()
        .ok_or("an untracked structure view load")?;
    let rp = *native
        .layout
        .get(a.param)
        .ok_or("a structure view not in a table")?;
    if rp.root != RootType::Table || a.dynamic.is_some() || !a.offset.is_multiple_of(32) {
        return Err("a structure view not at a fixed place of a table");
    }
    Ok((rp.slot, a.offset / 4))
}

#[derive(Default)]
struct ExtractedEntry {
    access: Option<PcResourceAccess>,
    shape: Option<PcResourceShape>,
    comp_type: Option<PcComponentType>,
    comp_count: u8,
    stride: u32,
    comparison: bool,
    metadata: PcBindingMetadataNeeds,
    dynamic_count: u32,
}

impl ExtractedEntry {
    #[allow(clippy::too_many_arguments)]
    fn merge(
        &mut self,
        access: PcResourceAccess,
        shape: PcResourceShape,
        comp_type: PcComponentType,
        comp_count: u8,
        stride: u32,
        comparison: bool,
        metadata: PcBindingMetadataNeeds,
    ) -> Result<(), &'static str> {
        if let Some(prev_shape) = self.shape
            && prev_shape != shape
        {
            
            return Err("PC binding source used under incompatible resource shapes");
        }
        if let Some(prev_comp) = self.comp_type
            && prev_comp != PcComponentType::None
            && comp_type != PcComponentType::None
            && prev_comp != comp_type
        {
            return Err("PC binding source used under incompatible component types");
        }
        if self.shape == Some(PcResourceShape::Sampler) && self.comparison != comparison {
            return Err("PC sampler source used as both comparison and non-comparison");
        }
        if self.access.is_none() || matches!(access, PcResourceAccess::ReadWrite) {
            self.access = Some(access);
        }
        if self.shape.is_none() {
            self.shape = Some(shape);
        }
        if self.comp_type.is_none() || matches!(self.comp_type, Some(PcComponentType::None)) {
            self.comp_type = Some(comp_type);
        }
        self.comp_count = self.comp_count.max(comp_count);
        if stride > 0 {
            self.stride = stride;
        }
        self.comparison |= comparison;
        self.metadata.byte_length |= metadata.byte_length;
        self.metadata.stride |= metadata.stride;
        self.metadata.raw_bias |= metadata.raw_bias
            || matches!(shape, PcResourceShape::BufferRaw | PcResourceShape::BufferStructured);
        self.metadata.validity_word |= metadata.validity_word;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct PcTableProducer {
    pub(super) table_slot: u8,
    pub(super) entry_idx: u16,
    pub(super) dynamic: bool,
    pub(super) is_sampler: bool,
}

impl PcTableProducer {
    pub(super) const fn key(self) -> PcSourceKey {
        if self.dynamic {
            PcSourceKey::TableDynamicArray {
                table_slot: self.table_slot,
                base_entry: self.entry_idx,
                is_sampler: self.is_sampler,
            }
        } else {
            PcSourceKey::TableEntry {
                table_slot: self.table_slot,
                entry_idx: self.entry_idx,
                is_sampler: self.is_sampler,
            }
        }
    }
}

pub(super) fn pc_table_producer(
    layout: &[RootParam],
    scalar: &crate::det::HashMap<Site, Address>,
    waterfall_loads: &[Site],
    leaf: &Source,
    is_sampler: bool,
) -> Option<PcTableProducer> {
    let (load, first, fetched) = match leaf {
        Source::Loaded { load, first } => (load, *first, false),
        Source::Fetched { load, first } => (load, *first, true),
        _ => return None,
    };
    let addr = scalar.get(load)?;
    let rp = layout.get(addr.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let byte_stride = if is_sampler { 16u32 } else { 32u32 };
    let total = addr.offset.saturating_add(4 * u32::from(first));
    Some(PcTableProducer {
        table_slot: rp.slot,
        entry_idx: (total / byte_stride).min(u32::from(u16::MAX)) as u16,
        dynamic: fetched || addr.dynamic.is_some() || waterfall_loads.contains(load),
        is_sampler,
    })
}

/// Screen draws can generate vertices from system values or read a single XY
/// POSITION. Require a fixed clip-space plane as well, so vertex-pulled and
/// transformed geometry with varying depth or perspective keeps material rows.
fn screen_space_vertex(c: &Container, native: &NativeProgram, p: &Program, stage_io: &io::Io) -> bool {
    let StageIo::Vs { inputs, .. } = &native.io else { return false };
    let Some(sig) = c.part(FourCC::ISG1).and_then(|part| super::signature_with(part.data, false).ok()) else {
        return false;
    };
    let mut attributes = sig.iter().filter(|element| !matches!(element.kind, 1 | 2 | 10));
    match (inputs.as_slice(), attributes.next()) {
        ([], None) => {}
        ([input], Some(element)) if input.mask == 0b0011 && element.kind == 0
            && element.name.eq_ignore_ascii_case("POSITION") && element.index == 0
            && element.row == Some(u32::from(input.row))
            && element.comp == 9 && element.col == 0 && element.cols == 2
            && attributes.next().is_none() => {}
        _ => return false,
    }

    let [block] = p.blocks.as_slice() else { return false };
    if block.exit != Exit::End || block.insts.iter().any(|inst| matches!(inst.fields, Fields::Buffer { .. })) {
        return false;
    }
    let mut positions = stage_io.exports.iter().filter(|export| export.target == io::Target::Position(0));
    let Some(position) = positions.next() else { return false };
    if positions.next().is_some() || position.compressed {
        return false;
    }
    let literal = |channel: usize| {
        let value = position.values[channel]?;
        let mov = block.insts.iter().find(|inst| inst.writes.iter().any(|&(_, v)| v == value))?;
        if mov.machine.encoding != Encoding::Vop1 || mov.name() != "v_mov_b32" {
            return None;
        }
        let Fields::Valu(operands) = &mov.fields else { return None };
        if operands.sdwa.is_some() || operands.dpp.is_some() {
            return None;
        }
        match operands.src.as_slice() {
            [Operand::Literal(bits)] => Some(f32::from_bits(*bits)),
            [Operand::Const(code)] => resource::inline(*code).map(f32::from_bits),
            _ => None,
        }
    };
    literal(2).is_some_and(|z| (0.0..=1.0).contains(&z)) && literal(3) == Some(1.0)
}

/// Extracts the full semantic PC binding manifest from already-decoded shader IR.
pub(crate) fn extract_pc_program_from_parts(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    res: &Resources,
    stage_io: &io::Io,
    variant: u32,
    family_override: Option<PcPipelineFamily>,
) -> Result<PcExtractedProgram, ShaderError> {
    let shader_hash = super::by_hash::hash(c);
    let lowering_rules = super::by_hash::lowering(c);
    let cube_arrays = lowering_rules.cube_arrays;
    let rts0_ranges = parse_container_rts0_table_ranges(c);
    let psv_ranges = parse_container_psv0_ranges(c);
    // P1-6: Share exact `image_load` def-use integer analysis with `lower.rs`.
    let readers = super::lower::Readers::of(p, res);
    let scalar_hash: crate::det::HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let desc_map: crate::det::HashMap<(Site, bool), &Source> = res
        .descriptors
        .iter()
        .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
        .collect();
    let int_image_entries = super::lower::collect_int_image_entries(
        p,
        &native.layout,
        &scalar_hash,
        &res.waterfall.loads,
        &desc_map,
        &readers,
    );

    let typed_buffers = classify_typed_buffers(
        p,
        native,
        &scalar_hash,
        &res.waterfall.loads,
        &readers,
        res.descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
            .map(|d| BufferSource { site: d.site, source: &d.source }),
        lowering_rules.uint_buffer,
    );

    // Where every ray misses the sites' instructions trace nothing (`rayquery`, `synthetic_miss`):
    // a compute program like any other, with no structure among its bindings.
    let first_rq = sites::first_synthetic(p).filter(|_| !sites::rays_miss());
    let has_rayquery = first_rq.is_some();
    let (stage, default_family) = pc_stage_and_family(native.stage, has_rayquery).ok_or(
        ShaderError::Unsupported {
            offset: 0,
            what: "unsupported shader stage for PC bindless layout extraction",
        },
    )?;
    let family = family_override.unwrap_or(default_family);

    let scalar: BTreeMap<Site, Address> = res.scalar.iter().copied().collect();
    let mut entries: BTreeMap<PcSourceKey, ExtractedEntry> = BTreeMap::new();
    let mut cbv_read_bytes: BTreeMap<PcCbvSourceKey, u32> = BTreeMap::new();
    let mut cbv_static_loads: BTreeMap<PcCbvSourceKey, u32> = BTreeMap::new();
    let mut static_sampler_set: BTreeSet<u32> = BTreeSet::new();
    let mut access_flags = PcAccessFlags::NONE;
    let mut has_legacy_resource_heap = false;
    let mut has_legacy_sampler_heap = false;
    let mut uses_nvapi_op98 = false;

    // 1. Reserve `b2 space0` (`PassB2`) when console user-data constants exist.
    let mut user_const_dwords = 0u32;
    for rp in &native.layout {
        if rp.root == RootType::Constants {
            user_const_dwords = user_const_dwords.saturating_add(rp.sgprs);
        }
    }
    if user_const_dwords > 0 {
        cbv_read_bytes.insert(
            PcCbvSourceKey::PassUserData,
            align_cbv_len(user_const_dwords * 4),
        );
    }

    // 2. Scan memory accesses (`MEMORY` param -> fixed globals `995_905` / `995_906`).
    for &(_, addr) in &res.scalar {
        if addr.param == MEMORY {
            access_flags = access_flags
                .union(PcAccessFlags::USES_SIDE_DIRECTORY)
                .union(PcAccessFlags::USES_FAULT_UAV)
                .union(PcAccessFlags::WRITES_UAV);
            let entry = cbv_read_bytes
                .entry(PcCbvSourceKey::PassUserData)
                .or_insert(0);
            *entry = (*entry).max(PC_CBV_ALIGNMENT_BYTES);
        }
    }

    // Exact format-correct typed SRVs keep hardware bounds. Numeric descriptor
    // reads still need a logical extent, even when a different load supplies the ID.
    let measured_loads: Vec<_> = res.scalar.iter().filter_map(|&(site, addr)| {
        let inst = &p.blocks[site.0].insts[site.1];
        (inst.name().starts_with("s_load_dword")
            && super::lower::descriptor_read_as_numbers(p, &readers, site, inst)).then_some(addr)
    }).collect();
    // 3. Scan every tracked descriptor use in the IR.
    let mut dynamic_table_counts: BTreeMap<(u8, u16, bool), u32> = BTreeMap::new();
    let mut table_cbv_candidates: BTreeMap<(u8, u16), u32> = BTreeMap::new();
    let mut computed_cbvs = BTreeSet::new();
    let mut cbv_static_rows: BTreeMap<PcCbvSourceKey, BTreeSet<u16>> = BTreeMap::new();
    let mut table_cbv_disqualified: BTreeSet<(u8, u16)> = BTreeSet::new();

    for desc in &res.descriptors {
        let is_sampler = desc.role == Role::Sampler;
        let inst = &p.blocks[desc.site.0].insts[desc.site.1];
        let name = inst.name();
        // P1-6: Resolve ONE typed component contract (`U32` vs `I32` vs float) over
        // the ENTIRE use (`desc.source`), matching `lower.rs::image_int_kind` identically!
        let whole_use_image_int_kind = super::lower::image_use_int_kind(
            p,
            &native.layout,
            &scalar_hash,
            &res.waterfall.loads,
            &int_image_entries,
            &readers,
            inst,
            &desc.source,
        )
        .map_err(|what| ShaderError::Unsupported {
            offset: inst.machine.offset,
            what,
        })?;

        for leaf in desc.source.leaves() {
            match leaf {
                Source::Constant(words) if is_sampler && words.len() >= 4 => {
                    let cmp = is_comparison_sample_op(name);
                    let w: [u32; 4] = [words[0], words[1], words[2], words[3]];
                    if let Some(idx) = StaticSampler::from_words_for(w, cmp).title_index() {
                        static_sampler_set.insert(idx);
                    } else {
                        // P1-7: Unlisted immediate sampler must NEVER alias canonical
                        // `s0..=s26`; allocate a linked dynamic `PcSamplerId` in `b4`/`b5`.
                        let key = PcSourceKey::UnlistedImmediateSampler {
                            words: w,
                            comparison: cmp,
                        };
                        entries.entry(key).or_default().merge(
                            PcResourceAccess::ReadOnly,
                            PcResourceShape::Sampler,
                            PcComponentType::None,
                            0,
                            0,
                            cmp,
                            PcBindingMetadataNeeds::NONE,
                        ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
                    }
                }
                Source::Built { address, .. } => {
                    if address.param == CODE || address.param == MEMORY {
                        continue;
                    }
                    let Some(rp) = native.layout.get(address.param) else {
                        continue;
                    };
                    if rp.root != RootType::Descriptor {
                        continue;
                    }
                    let used = native.used.iter().find(|u| u.user_data == rp.user_data);
                    match used.map(|u| u.kind) {
                        Some(ResourceType::Cbv) | None
                            if name.starts_with("s_buffer_load_dword") =>
                        {
                            let count = match name.strip_prefix("s_buffer_load_dword") {
                                Some("x2") => 2,
                                Some("x4") => 4,
                                Some("x8") => 8,
                                Some("x16") => 16,
                                _ => 1,
                            };
                            let end = match &inst.fields {
                                Fields::Smem { offset, soffset: Operand::Scalar { code: crate::gfx10::NULL, .. }, .. }
                                    if address.dynamic.is_none() =>
                                {
                                    u32::try_from(*offset).ok()
                                        .and_then(|offset| address.offset.checked_add(offset))
                                        .map(|base| base & !3)
                                        .and_then(|base| base.checked_add(4 * count))
                                        .filter(|end| *end <= PC_CBV_MAX_BYTES)
                                }
                                _ => None,
                            };
                            if let Some(end) = end {
                                let key = PcCbvSourceKey::RootCbv { slot: rp.slot };
                                *cbv_static_loads.entry(key).or_default() += 1;
                                let saved = cbv_read_bytes.entry(key).or_default();
                                *saved = (*saved).max(align_cbv_len(end));
                            } else {
                                entries.entry(PcSourceKey::DemotedRootCbv { slot: rp.slot }).or_default().merge(
                                    PcResourceAccess::ReadOnly, PcResourceShape::BufferRaw, PcComponentType::None,
                                    0, 0, false, PcBindingMetadataNeeds {
                                        byte_length: true, raw_bias: true, ..PcBindingMetadataNeeds::NONE
                                    },
                                ).map_err(|what| ShaderError::Unsupported { offset: inst.machine.offset, what })?;
                            }
                        }
                        Some(ResourceType::Uav) => {
                            access_flags = access_flags.union(PcAccessFlags::WRITES_UAV);
                            let key = PcSourceKey::RootDescriptor {
                                slot: rp.slot,
                                is_uav: true,
                            };
                            entries.entry(key).or_default().merge(
                                PcResourceAccess::ReadWrite,
                                PcResourceShape::BufferRaw,
                                PcComponentType::None,
                                0,
                                0,
                                false,
                                PcBindingMetadataNeeds {
                                    byte_length: false,
                                    stride: false,
                                    raw_bias: true,
                                    validity_word: false,
                                },
                            ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
                        }
                        kind => {
                            let key = if kind == Some(ResourceType::Cbv) {
                                PcSourceKey::DemotedRootCbv { slot: rp.slot }
                            } else {
                                PcSourceKey::RootDescriptor {
                                    slot: rp.slot,
                                    is_uav: false,
                                }
                            };
                            entries.entry(key).or_default().merge(
                                PcResourceAccess::ReadOnly,
                                PcResourceShape::BufferRaw,
                                PcComponentType::None,
                                0,
                                0,
                                false,
                                PcBindingMetadataNeeds {
                                    byte_length: matches!(key, PcSourceKey::DemotedRootCbv { .. }),
                                    stride: false,
                                    raw_bias: true,
                                    validity_word: false,
                                },
                            ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
                        }
                    }
                }
                Source::Loaded { load, first } | Source::Fetched { load, first } => {
                    let Some(addr) = scalar.get(load) else {
                        continue;
                    };
                    let Some(rp) = native.layout.get(addr.param) else {
                        continue;
                    };
                    match rp.root {
                        RootType::ResourceHeap => {
                            has_legacy_resource_heap = true;
                            access_flags = access_flags
                                .union(PcAccessFlags::USES_LEGACY_MIRROR)
                                .union(PcAccessFlags::USES_SIDE_SHIFT);
                            if !name.starts_with("image_") {
                                access_flags = access_flags.union(PcAccessFlags::USES_SIDE_STRIDE);
                            }
                            if name.contains("_store") || name.contains("_atomic") {
                                access_flags = access_flags.union(PcAccessFlags::WRITES_UAV);
                            }
                        }
                        RootType::SamplerHeap => {
                            has_legacy_sampler_heap = true;
                        }
                        RootType::Table => {
                            let Some(producer) = pc_table_producer(
                                &native.layout,
                                &scalar_hash,
                                &res.waterfall.loads,
                                leaf,
                                is_sampler,
                            ) else {
                                continue;
                            };
                            let is_dynamic = producer.dynamic;
                            let entry_idx = producer.entry_idx;
                            let dword = addr.offset.saturating_add(4 * u32::from(*first)) / 4;
                            let used = find_used_resource(native, rp.user_data, dword);

                            let is_cbv_load = !is_sampler
                                && name.starts_with("s_buffer_load_dword")
                                && !matches!(
                                    used,
                                    Some(u) if u.kind == ResourceType::Srv || u.kind == ResourceType::Uav
                                );

                            if !is_dynamic && is_cbv_load {
                                *cbv_static_loads
                                    .entry(PcCbvSourceKey::TableCbv {
                                        table_slot: rp.slot,
                                        entry_idx,
                                    })
                                    .or_insert(0) += 1;
                                let (off_ok, base_bytes, end_bytes) = match &inst.fields {
                                    Fields::Smem {
                                        offset, soffset, ..
                                    } => {
                                        let cnt = match name.strip_prefix("s_buffer_load_dword") {
                                            Some("") => 1u32,
                                            Some("x2") => 2,
                                            Some("x4") => 4,
                                            Some("x8") => 8,
                                            Some("x16") => 16,
                                            _ => 1,
                                        };
                                        let static_off = matches!(
                                            soffset,
                                            Operand::Scalar {
                                                code: crate::gfx10::NULL,
                                                ..
                                            }
                                        );
                                        let base = *offset as u32;
                                        let end = base.saturating_add(cnt * 4);
                                        (
                                            static_off && (base & 3) == 0 && end <= PC_CBV_MAX_BYTES,
                                            base,
                                            end,
                                        )
                                    }
                                    _ => (false, 0, 0),
                                };
                                if off_ok && end_bytes > 0 {
                                    cbv_static_rows
                                        .entry(PcCbvSourceKey::TableCbv { table_slot: rp.slot, entry_idx })
                                        .or_default()
                                        .extend((base_bytes / 16) as u16..=((end_bytes - 1) / 16) as u16);
                                    let max_b = table_cbv_candidates
                                        .entry((rp.slot, entry_idx))
                                        .or_insert(0);
                                    *max_b = (*max_b).max(align_cbv_len(end_bytes));
                                } else {
                                    table_cbv_candidates
                                        .entry((rp.slot, entry_idx))
                                        .or_insert(0);
                                    computed_cbvs.insert((rp.slot, entry_idx));
                                }
                                continue;
                            } else if !is_sampler
                                && !reads_cbv_through_raw_view(name, is_dynamic, used)
                            {
                                table_cbv_disqualified.insert((rp.slot, entry_idx));
                            }

                            let (access, shape, comp_type, comp_count, stride, cmp, mut meta) =
                                classify_inst_binding(
                                    name,
                                    &inst.fields,
                                    used,
                                    is_sampler,
                                    cube_arrays,
                                    whole_use_image_int_kind,
                                    typed_buffers
                                        .get(&desc.site)
                                        .copied()
                                        .unwrap_or(BufferClass::Float),
                                );
                            if !is_sampler && !name.starts_with("image_")
                                && matches!(shape, PcResourceShape::BufferRaw | PcResourceShape::BufferTyped)
                            {
                                meta.byte_length = measured_loads.contains(addr)
                                    || access == PcResourceAccess::ReadOnly && shape == PcResourceShape::BufferRaw;
                                let indexed = matches!(&inst.fields, Fields::Buffer { idxen: true, .. });
                                meta.stride = used.is_none_or(|u| u.stride == 0)
                                    && (shape == PcResourceShape::BufferRaw && indexed
                                        || meta.byte_length && (shape == PcResourceShape::BufferTyped || measured_loads.contains(addr)));
                            }
                            if matches!(access, PcResourceAccess::ReadWrite) {
                                access_flags = access_flags.union(PcAccessFlags::WRITES_UAV);
                            }

                            // P1-8: Water resolve (`9a33a94e28209a2f`) auxiliary ray-ID SRV.
                            if !is_dynamic
                                && !is_sampler
                                && name.starts_with("image_")
                                && super::by_hash::water_ray_load(shader_hash, Some((1, 6 * 8)))
                                && let Some((ray_slot, ray_dword)) = super::by_hash::water_ray_view(
                                    Some((rp.slot, dword)),
                                    rp.user_data,
                                    &native.used,
                                )
                            {
                                let ray_key = PcSourceKey::TableEntry {
                                    table_slot: ray_slot,
                                    entry_idx: (ray_dword / 8) as u16,
                                    is_sampler: false,
                                };
                                entries.entry(ray_key).or_default().merge(
                                    PcResourceAccess::ReadOnly,
                                    PcResourceShape::Texture2D,
                                    PcComponentType::U32,
                                    4,
                                    0,
                                    false,
                                    PcBindingMetadataNeeds::NONE,
                                ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
                            }

                            if is_dynamic {
                                let base_entry = entry_idx;
                                let Some(extent) = derive_dynamic_array_extent(
                                    rts0_ranges.as_deref(),
                                    &psv_ranges,
                                    native,
                                    rp.slot,
                                    rp.user_data,
                                    dword,
                                    is_sampler,
                                    used,
                                ) else {
                                    return Err(ShaderError::Unsupported {
                                        offset: inst.machine.offset,
                                        what: "PC dynamic table array lacks bounded producer extent",
                                    });
                                };
                                let key = producer.key();
                                let e = entries.entry(key).or_default();
                                e.merge(access, shape, comp_type, comp_count, stride, cmp, meta)
                                    .map_err(|what| ShaderError::Unsupported {
                                        offset: inst.machine.offset,
                                        what,
                                    })?;
                                let cnt = dynamic_table_counts
                                    .entry((rp.slot, base_entry, is_sampler))
                                    .or_insert(extent);
                                if *cnt != extent {
                                    return Err(ShaderError::Unsupported {
                                        offset: inst.machine.offset,
                                        what: "PC dynamic table array has conflicting producer extents",
                                    });
                                }
                                e.dynamic_count = *cnt;
                            } else {
                                let key = producer.key();
                                // P1-6: If a static buffer table entry is used as BOTH `BufferTyped`
                                // (`buffer_load_format_*`) and `BufferRaw` (`buffer_atomic_*` /
                                // untyped load), split the raw view onto `TableEntryRawAlias` so
                                // D3D12 gets two distinct typed/raw heap descriptors (order-independent!).
                                // Every other shape/component-type/comparison mismatch fails closed!
                                let existing_shape = entries.get(&key).and_then(|e| e.shape);
                                let target_key = if !is_sampler
                                    && existing_shape == Some(PcResourceShape::BufferTyped)
                                    && shape == PcResourceShape::BufferRaw
                                {
                                    PcSourceKey::TableEntryRawAlias {
                                        table_slot: rp.slot,
                                        entry_idx,
                                    }
                                } else if !is_sampler
                                    && existing_shape == Some(PcResourceShape::BufferRaw)
                                    && shape == PcResourceShape::BufferTyped
                                {
                                    if let Some(prev_raw) = entries.remove(&key) {
                                        let alias_key = PcSourceKey::TableEntryRawAlias {
                                            table_slot: rp.slot,
                                            entry_idx,
                                        };
                                        entries.insert(alias_key, prev_raw);
                                    }
                                    key
                                } else {
                                    key
                                };
                                entries
                                    .entry(target_key)
                                    .or_default()
                                    .merge(access, shape, comp_type, comp_count, stride, cmp, meta)
                                    .map_err(|what| ShaderError::Unsupported {
                                        offset: inst.machine.offset,
                                        what,
                                    })?;
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    // 3b. `by_hash::COUNTED_VIEWS`: scan static `s_load_dwordx4` table loads of
    //     4-dword strided SRVs that `Lower::counted_view` lowers via a raw SRV
    //     handle (`(11, 0)`) for `getDimensions` record-count queries even when
    //     no `buffer_*` instruction consumes the descriptor.
    if lowering_rules.counted {
        for &(site, addr) in &res.scalar {
            if addr.dynamic.is_some()
                || addr.offset % 4 != 0
                || res.waterfall.loads.contains(&site)
            {
                continue;
            }
            let inst = &p.blocks[site.0].insts[site.1];
            if inst.name() != "s_load_dwordx4" {
                continue;
            }
            if readers.loaded_uses.get(&site).is_some_and(|u| !u.is_empty()) {
                continue;
            }
            let Some(rp) = native.layout.get(addr.param) else {
                continue;
            };
            if rp.root != RootType::Table {
                continue;
            }
            let dword = addr.offset / 4;
            let Some(used) = find_used_resource(native, rp.user_data, dword) else {
                continue;
            };
            if used.kind != ResourceType::Srv
                || used.dwords != 4
                || used.stride == 0
                || used.table_offset_dwords != dword
            {
                continue;
            }
            let entry_idx = (addr.offset / 32).min(u32::from(u16::MAX)) as u16;
            table_cbv_disqualified.insert((rp.slot, entry_idx));
            let key = PcSourceKey::TableEntry {
                table_slot: rp.slot,
                entry_idx,
                is_sampler: false,
            };
            let target_key =
                if entries.get(&key).and_then(|e| e.shape) == Some(PcResourceShape::BufferTyped) {
                    PcSourceKey::TableEntryRawAlias {
                        table_slot: rp.slot,
                        entry_idx,
                    }
                } else {
                    key
                };
            entries
                .entry(target_key)
                .or_default()
                .merge(
                    PcResourceAccess::ReadOnly,
                    PcResourceShape::BufferRaw,
                    PcComponentType::None,
                    0,
                    0,
                    false,
                    PcBindingMetadataNeeds {
                        byte_length: true,
                        stride: false,
                        raw_bias: true,
                        validity_word: false,
                    },
                )
                .map_err(|what| ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what,
                })?;
        }
    }

    // Any computed access through a root CBV keeps the whole producer out of
    // a direct bank. The demoted view carries the allocation's logical extent.
    cbv_read_bytes.retain(|source, _| match *source {
        PcCbvSourceKey::RootCbv { slot } => !entries.contains_key(&PcSourceKey::DemotedRootCbv { slot }),
        _ => true,
    });

    // 4. Assign direct `b0..=b3 space0` CBV banks for hot CBVs; demote any
    //    remaining/disqualified table CBVs (and overflowing root CBVs) to typed
    //    `BufferRaw` bindings in `b4`/`b5` with `raw_bias: true` metadata.
    let mut cbv_assignments: BTreeMap<PcCbvSourceKey, PcCbvBankAssignment> = BTreeMap::new();
    let mut extraction_demoted_cbvs: BTreeMap<PcCbvSourceKey, PcSourceKey> = BTreeMap::new();
    let mut cbv_banks = empty_cbv_banks();
    let mut used_banks = [false; PcCbvBank::COUNT];

    if let Some(&len) = cbv_read_bytes.get(&PcCbvSourceKey::PassUserData)
        && len > 0
    {
        let span = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, align_cbv_len(len))
            .map_err(|_| ShaderError::Malformed("PC PassB2 CBV bank span invalid"))?;
        cbv_banks[PcCbvBank::PassB2.as_usize()] = span;
        used_banks[PcCbvBank::PassB2.as_usize()] = true;
        cbv_assignments.insert(
            PcCbvSourceKey::PassUserData,
            PcCbvBankAssignment {
                source: PcCbvSourceKey::PassUserData,
                bank: PcCbvBank::PassB2,
                byte_offset: 0,
                byte_len: span.byte_len,
                shared_producer_id: None,
            },
        );
    }

    let root_cbv_keys: Vec<(PcCbvSourceKey, u32)> = cbv_read_bytes
        .iter()
        .filter_map(|(&k, &len)| matches!(k, PcCbvSourceKey::RootCbv { .. }).then_some((k, len)))
        .collect();
    for (k, len) in root_cbv_keys {
        let preferred = match k {
            PcCbvSourceKey::RootCbv { slot: 0 } => [
                PcCbvBank::FrameB0,
                PcCbvBank::ViewB1,
                PcCbvBank::DrawMaterialB3,
            ],
            PcCbvSourceKey::RootCbv { slot: 1 } => [
                PcCbvBank::ViewB1,
                PcCbvBank::FrameB0,
                PcCbvBank::DrawMaterialB3,
            ],
            _ => [
                PcCbvBank::DrawMaterialB3,
                PcCbvBank::ViewB1,
                PcCbvBank::FrameB0,
            ],
        };
        if let Some(bank) = preferred
            .into_iter()
            .find(|b| !used_banks[b.as_usize()])
        {
            let aligned = align_cbv_len(len.max(PC_CBV_ALIGNMENT_BYTES));
            let span = PcCbvBankSpan::new(bank, 0, aligned)
                .map_err(|_| ShaderError::Malformed("PC root CBV bank span invalid"))?;
            cbv_banks[bank.as_usize()] = span;
            used_banks[bank.as_usize()] = true;
            cbv_assignments.insert(
                k,
                PcCbvBankAssignment {
                    source: k,
                    bank,
                    byte_offset: 0,
                    byte_len: aligned,
                    shared_producer_id: None,
                },
            );
        } else if let PcCbvSourceKey::RootCbv { slot } = k {
            let demoted_key = PcSourceKey::DemotedRootCbv { slot };
            extraction_demoted_cbvs.insert(k, demoted_key);
            entries
                .entry(demoted_key)
                .or_default()
                .merge(
                    PcResourceAccess::ReadOnly,
                    PcResourceShape::BufferRaw,
                    PcComponentType::None,
                    0,
                    0,
                    false,
                    PcBindingMetadataNeeds {
                        byte_length: false,
                        stride: false,
                        raw_bias: true,
                        validity_word: false,
                    },
                ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        }
    }

    // Appended CBVs would leave values live across divergent barrier meetings.
    let mut selected: Vec<_> = if shader_hash == super::by_hash::SHADOW_RENDER_TILED_CASCADES {
        Vec::new()
    } else {
        super::lower::select_promo_cbvs(native, p, res, &desc_map, &scalar_hash, false)
            .into_values().collect()
    };
    selected.sort_by_key(|cb| cb.reg);
    // A computed byte offset disqualifies whole-bank replacement, but not
    // the fixed reads of the same immutable table entry. Keep its raw route.
    let mut promo_only = BTreeSet::new();
    let promo_cbvs = selected.into_iter().filter(|cb| {
        let key = (cb.table_slot, cb.entry_idx);
        if !table_cbv_candidates.contains_key(&key) || table_cbv_disqualified.contains(&key) {
            return false;
        }
        let (table_slot, entry_idx) = key;
        if !computed_cbvs.contains(&key)
            && !entries.contains_key(&PcSourceKey::TableEntry { table_slot, entry_idx, is_sampler: false })
        {
            promo_only.insert(PcCbvSourceKey::TableCbv { table_slot, entry_idx });
        }
        true
    }).collect();
    let mut ranked_table_cbvs: Vec<((u8, u16), u32)> = table_cbv_candidates.into_iter().collect();
    ranked_table_cbvs.sort_by_key(|&((table_slot, entry_idx), _)| {
        let loads = cbv_static_loads
            .get(&PcCbvSourceKey::TableCbv { table_slot, entry_idx })
            .copied()
            .unwrap_or(0);
        (table_slot, std::cmp::Reverse(loads), entry_idx)
    });
    for ((table_slot, entry_idx), len) in ranked_table_cbvs {
        let disqualified = table_cbv_disqualified.contains(&(table_slot, entry_idx))
            || computed_cbvs.contains(&(table_slot, entry_idx));
        let preferred = if table_slot == 0 {
            [PcCbvBank::FrameB0, PcCbvBank::ViewB1, PcCbvBank::DrawMaterialB3]
        } else {
            [PcCbvBank::DrawMaterialB3, PcCbvBank::ViewB1, PcCbvBank::FrameB0]
        };
        let assigned_bank = if !disqualified && len <= PC_CBV_MAX_BYTES {
            preferred.into_iter().find(|b| !used_banks[b.as_usize()])
        } else {
            None
        };
        if let Some(bank) = assigned_bank {
            let aligned = align_cbv_len(len.max(PC_CBV_ALIGNMENT_BYTES));
            let span = PcCbvBankSpan::new(bank, 0, aligned)
                .map_err(|_| ShaderError::Malformed("PC table CBV bank span invalid"))?;
            cbv_banks[bank.as_usize()] = span;
            used_banks[bank.as_usize()] = true;
            let key = PcCbvSourceKey::TableCbv {
                table_slot,
                entry_idx,
            };
            cbv_assignments.insert(
                key,
                PcCbvBankAssignment {
                    source: key,
                    bank,
                    byte_offset: 0,
                    byte_len: aligned,
                    shared_producer_id: Some(table_cbv_producer_id(table_slot, entry_idx)),
                },
            );
        } else {
            let cbv_key = PcCbvSourceKey::TableCbv {
                table_slot,
                entry_idx,
            };
            let demoted_key = PcSourceKey::TableEntry {
                table_slot,
                entry_idx,
                is_sampler: false,
            };
            extraction_demoted_cbvs.insert(cbv_key, demoted_key);
            entries
                .entry(demoted_key)
                .or_default()
                .merge(
                    PcResourceAccess::ReadOnly,
                    PcResourceShape::BufferRaw,
                    PcComponentType::None,
                    0,
                    0,
                    false,
                    PcBindingMetadataNeeds {
                        byte_length: true,
                        stride: false,
                        raw_bias: true,
                        validity_word: false,
                    },
                ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        }
    }

    // 5. Extract RayQuery / RTAS side resources using normalized `(table_slot, table_dword)`
    //    table coordinates — identical to `rayquery.rs::view_index` (P1-11).
    if let Some(first) = first_rq
        && let Some((_, rq_sites)) = sites::program_of(first)
    {
        access_flags = access_flags
            .union(PcAccessFlags::USES_RTAS)
            .union(PcAccessFlags::READS_RAYQUERY);
        let mut distinct_static_coords: Vec<(u8, u32)> = Vec::new();
        let mut needs_triangle_corners = false;
        let mut has_heap_rtas = false;
        for site in rq_sites {
            if site.heap_view() {
                has_heap_rtas = true;
            } else {
                let coords = resolve_rtas_table_coords(native, p, &scalar, site.view)
                    .map_err(|what| ShaderError::Unsupported {
                        offset: site.view,
                        what,
                    })?;
                if !distinct_static_coords.contains(&coords) {
                    distinct_static_coords.push(coords);
                }
            }
            if site.needs_triangle_vertices() {
                needs_triangle_corners = true;
            }
        }
        if distinct_static_coords.len() > usize::from(RTAS_VIEWS) {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "more structure views in a program than structure slots",
            });
        }
        if has_heap_rtas {
            has_legacy_resource_heap = true;
            access_flags = access_flags
                .union(PcAccessFlags::USES_LEGACY_MIRROR)
                .union(PcAccessFlags::USES_SIDE_SHIFT);
        }
        for &(table_slot, table_dword) in &distinct_static_coords {
            let key = PcSourceKey::RtasView {
                table_slot,
                table_dword,
            };
            entries.entry(key).or_default().merge(
                PcResourceAccess::ReadOnly,
                PcResourceShape::AccelerationStructure,
                PcComponentType::None,
                0,
                0,
                false,
                PcBindingMetadataNeeds {
                    byte_length: false,
                    stride: false,
                    raw_bias: false,
                    validity_word: true,
                },
            ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        }
        if needs_triangle_corners {
            if sites::nvapi_op98() {
                uses_nvapi_op98 = true;
                access_flags = access_flags.union(PcAccessFlags::USES_NVAPI_OP98);
            } else if !sites::triangle_positions_6_10() {
                for &(table_slot, table_dword) in &distinct_static_coords {
                    entries
                        .entry(PcSourceKey::RtasInstances {
                            table_slot,
                            table_dword,
                        })
                        .or_default()
                        .merge(
                            PcResourceAccess::ReadOnly,
                            PcResourceShape::BufferRaw,
                            PcComponentType::None,
                            0,
                            0,
                            false,
                            PcBindingMetadataNeeds::NONE,
                        ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
                }
                entries
                    .entry(PcSourceKey::RtasPositionPool)
                    .or_default()
                    .merge(
                        PcResourceAccess::ReadOnly,
                        PcResourceShape::BufferRaw,
                        PcComponentType::None,
                        0,
                        0,
                        false,
                        PcBindingMetadataNeeds::NONE,
                    ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
            }
        }
        if sites::counted() {
            access_flags = access_flags.union(PcAccessFlags::WRITES_UAV);
            entries
                .entry(PcSourceKey::RtasDiagCounts)
                .or_default()
                .merge(
                    PcResourceAccess::ReadWrite,
                    PcResourceShape::BufferRaw,
                    PcComponentType::None,
                    0,
                    0,
                    false,
                    PcBindingMetadataNeeds::NONE,
                ).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
        }
        if sites::sun_shadows::leaf_alpha(shader_hash) {
            has_legacy_resource_heap = true;
            access_flags = access_flags
                .union(PcAccessFlags::USES_LEGACY_MIRROR)
                .union(PcAccessFlags::USES_SIDE_SHIFT);
        }
    }

    // 5b. P1-3: Validate zero mixed static+dynamic or overlapping dynamic array
    //     declarations in the same descriptor table before materializing specs.
    let mut dynamic_ranges: Vec<(u8, u16, u32, bool)> = Vec::new();
    for (&key, entry) in &entries {
        if let PcSourceKey::TableDynamicArray {
            table_slot,
            base_entry,
            is_sampler,
        } = key
        {
            if entry.dynamic_count < 2 || entry.dynamic_count > PC_PASS_ID_BLOCK_MAX_DWORDS {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "invalid PC dynamic array element count",
                });
            }
            dynamic_ranges.push((table_slot, base_entry, entry.dynamic_count, is_sampler));
        }
    }
    for (idx_a, &(slot_a, base_a, count_a, samp_a)) in dynamic_ranges.iter().enumerate() {
        let end_a = u32::from(base_a).saturating_add(count_a);
        // Reject overlapping dynamic arrays in the same table/kind.
        for &(slot_b, base_b, count_b, samp_b) in &dynamic_ranges[idx_a + 1..] {
            if slot_a == slot_b && samp_a == samp_b {
                let end_b = u32::from(base_b).saturating_add(count_b);
                if u32::from(base_a) < end_b && u32::from(base_b) < end_a {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "overlapping PC dynamic table array ranges",
                    });
                }
            }
        }
        // Reject mixed static TableEntry inside or sharing base with a dynamic array.
        for &key in entries.keys() {
            if let PcSourceKey::TableEntry {
                table_slot,
                entry_idx,
                is_sampler,
            } = key
                && table_slot == slot_a
                && is_sampler == samp_a
                && u32::from(entry_idx) >= u32::from(base_a)
                && u32::from(entry_idx) < end_a
            {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "mixed static and dynamic addressing on overlapping PC table range",
                });
            }
        }
    }

    // 6. Materialize deterministic `PcBindingSpec`s and build `PcProgramLayout`.
    let mut specs = Vec::new();
    let mut sources = BTreeMap::new();

    for (source_key, entry) in entries {
        let access = entry.access.unwrap_or(PcResourceAccess::ReadOnly);
        let shape = entry.shape.unwrap_or(PcResourceShape::BufferRaw);
        let comp_type = entry.comp_type.unwrap_or(PcComponentType::None);
        let is_sampler = matches!(shape, PcResourceShape::Sampler);
        let is_dynamic_array = matches!(source_key, PcSourceKey::TableDynamicArray { .. });
        let element_count = if is_dynamic_array {
            entry.dynamic_count
        } else {
            1
        };
        let statically_addressed = !is_dynamic_array;
        let semantic_id = source_key.semantic_id();
        let producer_id = producer_id_for(
            source_key,
            access,
            shape,
            comp_type,
            entry.comp_count,
            entry.stride,
            entry.comparison,
        );

        for elem in 0..element_count {
            specs.push(PcBindingSpec {
                semantic_id,
                array_element: elem,
                producer_id,
                access,
                shape,
                comp_type,
                comp_count: entry.comp_count,
                stride: entry.stride,
                comparison: entry.comparison,
                statically_addressed,
                metadata: entry.metadata,
            });
        }

        sources.insert(
            source_key,
            PcBindingRef {
                semantic_id,
                element_count,
                statically_addressed,
                is_sampler,
                shape,
                access,
            },
        );
    }

    let mut layout = PcProgramLayout::build_with_manifest(
        family,
        stage,
        variant,
        specs,
        cbv_banks,
        access_flags,
    )
    .map_err(|_| ShaderError::Malformed("failed to build deterministic PcProgramLayout"))?;

    if matches!(family, PcPipelineFamily::Mesh | PcPipelineFamily::Graphics) {
        layout.title_constant_slot = native.layout.iter()
            .filter(|rp| rp.root == RootType::Constants && rp.sgprs != 0)
            .map(|rp| rp.slot)
            .reduce(|a, b| if a == b { a } else { larp_shader_abi::pc::PC_DRAW_RECORD_NO_SLOT });
    }
    let nonmat_stage_candidate = match stage {
        PcStage::Vs => screen_space_vertex(c, native, p, stage_io),
        PcStage::Ps => !access_flags.contains(PcAccessFlags::WRITES_UAV)
            && stage_io.exports.iter().any(|export| matches!(export.target, io::Target::Color(_)))
            && !stage_io.exports.iter().any(|export| export.target == io::Target::Depth),
        _ => false,
    };
    Ok(PcExtractedProgram {
        shader_hash,
        nonmat_stage_candidate,
        hw_stage: native.stage,
        stage,
        family,
        variant,
        layout,
        sources,
        cbv_assignments,
        extraction_demoted_cbvs,
        cbv_static_loads,
        cbv_static_rows,
        promo_cbvs,
        promo_only,
        static_sampler_indices: static_sampler_set.into_iter().collect(),
        uses_hdr_layer_cbv: false,
        uses_rect_draw_cbv: false,
        uses_nvapi_op98,
        has_legacy_resource_heap,
        has_legacy_sampler_heap,
        rr_raw_family: RR_RAW_SIBLING_HASHES.contains(&shader_hash),
    })
}

/// Decodes a console DXBC container and extracts its semantic [`PcExtractedProgram`].
pub fn extract_pc_program(
    container_bytes: &[u8],
    variant: u32,
) -> Result<PcExtractedProgram, ShaderError> {
    let c = Container::parse(container_bytes)?;
    let native = super::translated_program_for_pc(&c)?;
    let p = spill::build(&native)?;
    let p = sites::substituted(&c, &native, &p).unwrap_or(p);
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let stage_io = io::raise(&p, &native)?;
    extract_pc_program_from_parts(&c, &native, &p, &res, &stage_io, variant, None)
}

/// Pass-wide linking of one or more extracted stage programs (`VS`/`MS` + `PS`,
/// or single `CS`) into one shared [`PcPassLayout`] plus per-stage disjoint
/// `b2 space0` pass CBV slices and non-aliasing `b0`/`b1`/`b3` assignments (P1-5).
///
/// Guarantees:
/// - Distinct stages in a multi-stage pass receive **disjoint** 256B-aligned
///   regions in `b2 space0` (`PassB2`) so VS and PS `pass_cbv_words` NEVER alias.
/// - Distinct CBV producers across stages (`b0`/`b1`/`b3`) NEVER alias the same
///   bank; two stages share a bank ONLY when they reference the exact same
///   [`PcCbvSourceKey`].
/// - Any 4th+ distinct non-`b2` CBV producer across stages is demoted cleanly
///   into a linked `BufferRaw` binding in `b4`/`b5` with `raw_bias: true`
///   metadata (never silently reading `b0`!).
pub fn link_pc_pass_with_cbv_plan(
    family: PcPipelineFamily,
    variant: u32,
    stages: &[&PcExtractedProgram],
) -> Result<PcLinkedPassPlan, PcAbiError> {
    let hash = |stage| stages.iter().find(|s| s.stage == stage).map(|s| s.shader_hash);
    let inlining = hash(PcStage::Ms).zip(hash(PcStage::Ps)).is_some_and(|(ms, ps)| is_inline_pair(ms, ps));
    match link_with_inlining(family, variant, stages, inlining)? {
        Some(linked) => Ok(linked),
        None => link_with_inlining(family, variant, stages, false)?
            .ok_or(PcAbiError::InvalidInlineCbv { reason: "a direct pass asked for inlined rows" }),
    }
}

fn link_with_inlining(
    family: PcPipelineFamily,
    variant: u32,
    stages: &[&PcExtractedProgram],
    inlining: bool,
) -> Result<Option<PcLinkedPassPlan>, PcAbiError> {
    // Sort stages canonically by `PcStage` for order-independent pass linking.
    let mut ordered: Vec<&PcExtractedProgram> = stages.to_vec();
    ordered.sort_by_key(|s| s.stage);

    // Reject duplicate stages upfront.
    let mut seen_stages = BTreeSet::new();
    for s in &ordered {
        if !seen_stages.insert(s.stage) {
            return Err(PcAbiError::DuplicateStageInPass { stage: s.stage });
        }
    }

    let multi_stage = ordered.len() > 1;

    // 1. Collect all distinct non-`PassUserData` CBV producers across all stages.
    //    P1-5: Two stages share a direct `b0`/`b1`/`b3` bank ONLY when both carry
    //    the exact same verified `shared_producer_id: Some(id)`. Unverified stage-
    //    local CBVs (`None`) stay stage-scoped so same-numbered VS & PS slots NEVER
    //    silently alias!
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum PassCbvIdentity {
        Shared(u32),
        StageLocal(PcStage, PcCbvSourceKey),
    }

    struct PassCbvDemand {
        source: PcCbvSourceKey,
        byte_len: u32,
        pixel_loads: Option<u32>,
        geometry_loads: u32,
    }

    let mut distinct_cbvs: BTreeMap<PassCbvIdentity, PassCbvDemand> = BTreeMap::new();
    for s in &ordered {
        for (&src, assign) in &s.cbv_assignments {
            if matches!(src, PcCbvSourceKey::PassUserData) {
                continue;
            }
            let ident = match assign.shared_producer_id {
                Some(pid) => PassCbvIdentity::Shared(pid),
                None => PassCbvIdentity::StageLocal(s.stage, src),
            };
            let demand = distinct_cbvs.entry(ident).or_insert(PassCbvDemand {
                source: src,
                byte_len: 0,
                pixel_loads: None,
                geometry_loads: 0,
            });
            demand.byte_len = demand.byte_len.max(assign.byte_len);
            let loads = s.cbv_static_loads.get(&src).copied().unwrap_or(0);
            if s.stage == PcStage::Ps {
                demand.pixel_loads = Some(loads);
            } else {
                demand.geometry_loads += loads;
            }
        }
    }

    // Assign pass-wide banks from `[FrameB0, ViewB1, DrawMaterialB3]` without aliasing.
    let mut pass_bank_used = [false; PcCbvBank::COUNT];
    let mut global_cbv_map: BTreeMap<PassCbvIdentity, (PcCbvBank, u32, Option<u32>)> =
        BTreeMap::new();
    let mut demoted_cbvs: BTreeSet<PassCbvIdentity> = BTreeSet::new();

    let mut ranked_cbvs: Vec<(PassCbvIdentity, PassCbvDemand)> = distinct_cbvs.into_iter().collect();
    ranked_cbvs.sort_by_key(|(ident, demand)| {
        (
            demand.pixel_loads.is_none(),
            std::cmp::Reverse(demand.pixel_loads),
            std::cmp::Reverse(demand.geometry_loads),
            demand.source,
            *ident,
        )
    });

    let depth_mesh = family == PcPipelineFamily::Mesh && matches!(ordered.as_slice(), [stage] if stage.stage == PcStage::Ms);
    for (ident, demand) in ranked_cbvs {
        if depth_mesh && matches!(demand.source,
            PcCbvSourceKey::RootCbv { .. } | PcCbvSourceKey::TableCbv { table_slot: 1.., .. })
        {
            demoted_cbvs.insert(ident);
            continue;
        }
        let preferred = match demand.source {
            PcCbvSourceKey::RootCbv { slot: 0 }
            | PcCbvSourceKey::TableCbv { table_slot: 0, .. } => [
                PcCbvBank::FrameB0,
                PcCbvBank::ViewB1,
                PcCbvBank::DrawMaterialB3,
            ],
            PcCbvSourceKey::RootCbv { slot: 1 } => [
                PcCbvBank::ViewB1,
                PcCbvBank::FrameB0,
                PcCbvBank::DrawMaterialB3,
            ],
            _ => [
                PcCbvBank::DrawMaterialB3,
                PcCbvBank::ViewB1,
                PcCbvBank::FrameB0,
            ],
        };
        if let Some(bank) = preferred
            .into_iter()
            .find(|b| !pass_bank_used[b.as_usize()])
        {
            let aligned = align_cbv_len(demand.byte_len.max(PC_CBV_ALIGNMENT_BYTES));
            pass_bank_used[bank.as_usize()] = true;
            let shared_id = match ident {
                PassCbvIdentity::Shared(pid) => Some(pid),
                PassCbvIdentity::StageLocal(..) => None,
            };
            global_cbv_map.insert(ident, (bank, aligned, shared_id));
        } else {
            demoted_cbvs.insert(ident);
        }
    }

    let mesh_color = family == PcPipelineFamily::Mesh
        && matches!(ordered.as_slice(), [ms, ps] if ms.stage == PcStage::Ms && ps.stage == PcStage::Ps);
    let mut inline: BTreeMap<(u8, u16), (BTreeSet<u16>, u8)> = BTreeMap::new();
    if inlining && mesh_color {
        for (&source, assign) in ordered.iter().flat_map(|s| &s.cbv_assignments) {
            if let (PcCbvSourceKey::TableCbv { table_slot: table_slot @ 1.., entry_idx }, Some(id)) = (source, assign.shared_producer_id)
                && global_cbv_map.remove(&PassCbvIdentity::Shared(id)).is_some()
            {
                inline.insert((table_slot, entry_idx), Default::default());
            }
        }
        for s in &ordered {
            for (&(table_slot, entry_idx), (rows, readers)) in &mut inline {
                let source = PcCbvSourceKey::TableCbv { table_slot, entry_idx };
                let direct = s.cbv_assignments.contains_key(&source)
                    || s.promo_cbvs.iter().any(|cb| (cb.table_slot, cb.entry_idx) == (table_slot, entry_idx));
                if direct {
                    rows.extend(s.cbv_static_rows.get(&source).into_iter().flatten());
                    *readers |= 1 << s.stage as u8;
                }
            }
        }
    }

    // Allocate after the original three direct banks. Producer identity is the
    // complete table coordinate, shared by the pack plan across linked stages.
    let mut promoted = BTreeMap::new();
    let slots = &PcCbvBank::ALL[PcCbvBank::FIRST_PROMO..];
    for s in &ordered {
        for &super::PromoCbv { table_slot, entry_idx, reg, .. } in &s.promo_cbvs {
            if depth_mesh && table_slot != 0 {
                continue;
            }
            let src = PcCbvSourceKey::TableCbv { table_slot, entry_idx };
            let id = table_cbv_producer_id(table_slot, entry_idx);
            if s.cbv_assignments.get(&src).is_some_and(|a| a.shared_producer_id != Some(id))
                || inline.contains_key(&(table_slot, entry_idx))
                || promoted.contains_key(&src) || global_cbv_map.contains_key(&PassCbvIdentity::Shared(id))
            {
                continue;
            }
            // Preserve the selector rank where possible, then fill holes in bank order.
            if let Some(&bank) = slots.get(usize::from(reg)).into_iter().chain(slots)
                .find(|bank| !pass_bank_used[bank.as_usize()])
            {
                pass_bank_used[bank.as_usize()] = true;
                promoted.insert(src, bank);
            }
        }
    }
    let mut b2_cursor = 0u32;
    let mut stage_plans = BTreeMap::new();
    let mut rebuilt_layouts = Vec::with_capacity(ordered.len());

    for s in &ordered {
        let mut stage_banks = empty_cbv_banks();
        let mut stage_cbv_assignments = BTreeMap::new();
        let mut demoted_sources = BTreeMap::new();
        let mut specs: Vec<PcBindingSpec> = s.layout.bindings.iter().map(|b| b.spec).collect();
        // P1-5: Stage-scope unverified extraction-time demoted CBVs BEFORE pass linking so
        // two stages that each overflowed their 3 direct banks at extraction time NEVER
        // collide on one shared raw binding!
        for (&cbv_src, &demoted_key) in &s.extraction_demoted_cbvs {
            demoted_sources.insert(cbv_src, demoted_key);
            if multi_stage && !matches!(cbv_src, PcCbvSourceKey::TableCbv { .. }) {
                let sem = demoted_key.semantic_id();
                let mut h = blake3::Hasher::new();
                h.update(b"larp-pc-stage-demoted-cbv-v1");
                h.update(&[s.stage as u8]);
                h.update(&sem.to_le_bytes());
                let stage_prod = u32::from_le_bytes(h.finalize().as_bytes()[..4].try_into().unwrap());
                for sp in &mut specs {
                    if sp.semantic_id == sem && sp.array_element == 0 {
                        sp.producer_id = stage_prod;
                    }
                }
            }
        }
        let mut existing_sems: BTreeSet<(u32, u32)> = specs
            .iter()
            .map(|sp| (sp.semantic_id, sp.array_element))
            .collect();

        // Assign disjoint `b2` region for this stage.
        let declared_b2 = s
            .cbv_assignments
            .get(&PcCbvSourceKey::PassUserData)
            .map_or(s.layout.cbv_banks[PcCbvBank::PassB2.as_usize()].byte_len, |a| {
                a.byte_len
            });
        let (pass_cbv_base_dword, pass_cbv_limit_dwords) = if multi_stage {
            // Reserve a disjoint >=256B slice for every stage in a multi-stage pass
            // so even lowering-added host_words in VS vs PS can never alias byte 0!
            let slice_len = align_cbv_len(declared_b2.max(PC_CBV_ALIGNMENT_BYTES));
            let span = PcCbvBankSpan::new(PcCbvBank::PassB2, b2_cursor, slice_len)?;
            stage_banks[PcCbvBank::PassB2.as_usize()] = span;
            stage_cbv_assignments.insert(
                PcCbvSourceKey::PassUserData,
                PcCbvBankAssignment {
                    source: PcCbvSourceKey::PassUserData,
                    bank: PcCbvBank::PassB2,
                    byte_offset: b2_cursor,
                    byte_len: slice_len,
                    shared_producer_id: None,
                },
            );
            let base_dw = b2_cursor / 4;
            let limit_dw = slice_len / 4;
            b2_cursor = b2_cursor
                .checked_add(slice_len)
                .ok_or(PcAbiError::CbSliceOutOfBounds {
                    byte_offset: b2_cursor,
                    byte_len: slice_len,
                })?;
            (base_dw, limit_dw)
        } else if declared_b2 > 0 {
            let slice_len = align_cbv_len(declared_b2);
            let span = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, slice_len)?;
            stage_banks[PcCbvBank::PassB2.as_usize()] = span;
            stage_cbv_assignments.insert(
                PcCbvSourceKey::PassUserData,
                PcCbvBankAssignment {
                    source: PcCbvSourceKey::PassUserData,
                    bank: PcCbvBank::PassB2,
                    byte_offset: 0,
                    byte_len: slice_len,
                    shared_producer_id: None,
                },
            );
            (0, PC_CBV_MAX_BYTES / 4)
        } else {
            (0, PC_CBV_MAX_BYTES / 4)
        };

        // Apply pass-wide `b0`/`b1`/`b3` assignments or demote overflowing CBVs.
        for (&src, orig_assign) in &s.cbv_assignments {
            if matches!(src, PcCbvSourceKey::PassUserData)
                || matches!(src, PcCbvSourceKey::TableCbv { table_slot, entry_idx }
                    if inline.contains_key(&(table_slot, entry_idx)))
            {
                continue;
            }
            let ident = match orig_assign.shared_producer_id {
                Some(pid) => PassCbvIdentity::Shared(pid),
                None => PassCbvIdentity::StageLocal(s.stage, src),
            };
            if let Some(&(bank, byte_len, shared_producer_id)) = global_cbv_map.get(&ident) {
                stage_banks[bank.as_usize()] = PcCbvBankSpan::new(bank, 0, byte_len)?;
                stage_cbv_assignments.insert(
                    src,
                    PcCbvBankAssignment {
                        source: src,
                        bank,
                        byte_offset: 0,
                        byte_len,
                        shared_producer_id,
                    },
                );
            } else if demoted_cbvs.contains(&ident) {
                let demoted_key = match src {
                    PcCbvSourceKey::RootCbv { slot } => PcSourceKey::DemotedRootCbv { slot },
                    PcCbvSourceKey::TableCbv {
                        table_slot,
                        entry_idx,
                    } => PcSourceKey::TableEntry {
                        table_slot,
                        entry_idx,
                        is_sampler: false,
                    },
                    PcCbvSourceKey::PassUserData => continue,
                };
                demoted_sources.insert(src, demoted_key);
                let sem = demoted_key.semantic_id();
                if existing_sems.insert((sem, 0)) {
                    let prod = if orig_assign.shared_producer_id.is_some() || !multi_stage {
                        producer_id_for(
                            demoted_key,
                            PcResourceAccess::ReadOnly,
                            PcResourceShape::BufferRaw,
                            PcComponentType::None,
                            0,
                            0,
                            false,
                        )
                    } else {
                        // Stage-scoped producer_id so unverified VS & PS demoted CBVs
                        // at the same slot number get disjoint `b5` slots in PcPassLayout::link.
                        let mut h = blake3::Hasher::new();
                        h.update(b"larp-pc-stage-demoted-cbv-v1");
                        h.update(&[s.stage as u8]);
                        h.update(&sem.to_le_bytes());
                        u32::from_le_bytes(h.finalize().as_bytes()[..4].try_into().unwrap())
                    };
                    specs.push(PcBindingSpec {
                        semantic_id: sem,
                        array_element: 0,
                        producer_id: prod,
                        access: PcResourceAccess::ReadOnly,
                        shape: PcResourceShape::BufferRaw,
                        comp_type: PcComponentType::None,
                        comp_count: 0,
                        stride: 0,
                        comparison: false,
                        statically_addressed: true,
                        metadata: PcBindingMetadataNeeds {
                            byte_length: !matches!(demoted_key, PcSourceKey::DemotedRootCbv { .. }),
                            stride: false,
                            raw_bias: true,
                            validity_word: false,
                        },
                    });
                }
            }
        }

        for &super::PromoCbv { table_slot, entry_idx, max_bytes: reach, .. } in &s.promo_cbvs {
            let source = PcCbvSourceKey::TableCbv { table_slot, entry_idx };
            if stage_cbv_assignments.contains_key(&source) {
                continue;
            }
            if inline.contains_key(&(table_slot, entry_idx)) {
                if s.promo_only.contains(&source)
                    && let Some(key) = demoted_sources.remove(&source)
                {
                    specs.retain(|spec| spec.semantic_id != key.semantic_id());
                }
                continue;
            }
            let id = table_cbv_producer_id(table_slot, entry_idx);
            if s.cbv_assignments.get(&source).is_some_and(|a| a.shared_producer_id != Some(id)) {
                continue;
            }
            let (bank, byte_len) = if let Some(&bank) = promoted.get(&source) {
                (bank, align_cbv_len(reach))
            } else if let Some(&(bank, size, _)) = global_cbv_map.get(&PassCbvIdentity::Shared(id)) {
                (bank, size.max(align_cbv_len(reach)))
            } else {
                continue;
            };
            let mut span = PcCbvBankSpan::new(bank, 0, byte_len)?;
            if bank.as_usize() >= PcCbvBank::FIRST_PROMO {
                span.promotion = Some(larp_shader_abi::pc::PcPromotion {
                    table_slot, entry_idx, reach, stages: 1 << s.stage as u8,
                });
            }
            if s.promo_only.contains(&source)
                && let Some(key) = demoted_sources.remove(&source)
            {
                specs.retain(|spec| spec.semantic_id != key.semantic_id());
            }
            stage_banks[bank.as_usize()] = span;
            stage_cbv_assignments.insert(source, PcCbvBankAssignment {
                source, bank, byte_offset: 0, byte_len, shared_producer_id: Some(id),
            });
        }
        let mut rebuilt = PcProgramLayout::build_with_manifest(
            family,
            s.stage,
            variant,
            specs,
            stage_banks,
            s.layout.access_flags,
        )?;
        rebuilt.title_constant_slot = s.layout.title_constant_slot;
        rebuilt_layouts.push(rebuilt);
        stage_plans.insert(
            s.stage,
            PcStageCbvPlan {
                stage: s.stage,
                pass_cbv_base_dword,
                pass_cbv_limit_dwords,
                cbv_assignments: stage_cbv_assignments,
                demoted_sources,
            },
        );
    }

    let hybrid = pc_hybrid_b4b5();
    let graphics_nonmat = family == PcPipelineFamily::Graphics
        && matches!(ordered.as_slice(), [vs, ps] if vs.stage == PcStage::Vs && ps.stage == PcStage::Ps
            && vs.nonmat_stage_candidate && ps.nonmat_stage_candidate);
    let try_nonmat = hybrid == PcHybridB4B5::NonMat && (graphics_nonmat || mesh_color || depth_mesh);
    let sources_in = |table: fn(&PcSourceKey) -> bool| -> BTreeSet<u32> {
        ordered
            .iter()
            .flat_map(|s| s.sources.keys().copied())
            .chain(stage_plans.values().flat_map(|plan| plan.demoted_sources.values().copied()))
            .filter(table)
            .map(PcSourceKey::semantic_id)
            .collect()
    };
    let engine_table = sources_in(PcSourceKey::in_engine_table);
    let pass_layout = link_pass_ids(family, variant, &rebuilt_layouts, hybrid, try_nonmat, &engine_table, || {
        sources_in(PcSourceKey::in_per_shader_table)
    })?
    .append_inline_cbvs(&inline)?;
    if pass_layout.inline_cbvs.is_empty() != inline.is_empty() {
        return Ok(None);
    }
    Ok(Some(PcLinkedPassPlan {
        pass_layout,
        stage_plans,
    }))
}

fn link_pass_ids(
    family: PcPipelineFamily,
    variant: u32,
    programs: &[PcProgramLayout],
    hybrid: PcHybridB4B5,
    try_nonmat: bool,
    engine_table: &BTreeSet<u32>,
    material_sources: impl FnOnce() -> BTreeSet<u32>,
) -> Result<PcPassLayout, PcAbiError> {
    let link = |material: &BTreeSet<u32>| {
        PcPassLayout::link_with_tables(family, variant, programs, material, engine_table)
    };
    if !matches!(family, PcPipelineFamily::Graphics | PcPipelineFamily::Mesh) {
        return link(&BTreeSet::new());
    }
    if hybrid == PcHybridB4B5::All || try_nonmat {
        match link(&BTreeSet::new()) {
            Err(PcAbiError::PassIdBlockOverflow { .. }) => {}
            linked => return linked,
        }
    }
    let material = material_sources();
    // Static non-sampler sources in slots above the engine table can come from
    // either a material or a draw, including CBVs demoted during pass linking.
    // The shader layout has no owner information. Keep record-eligible entries
    // for other graphics passes and for direct layouts that exceed b5 capacity.
    link(&material)
}

/// Links one or more extracted stage programs (`VS`/`MS` + `PS`, or single `CS`)
/// through pass-wide CBV linking and [`PcPassLayout::link`], preserving
/// deterministic cross-stage merging and disjoint stage `b2` / producer allocation.
pub fn link_pc_pass(
    family: PcPipelineFamily,
    variant: u32,
    stages: &[&PcExtractedProgram],
) -> Result<PcPassLayout, PcAbiError> {
    link_pc_pass_with_cbv_plan(family, variant, stages).map(|p| p.pass_layout)
}

/// Deterministic, collision-free union-disambiguated `semantic_id` in the
/// dedicated `0x8000_0000..=0xFFFF_FFFF` namespace (disjoint from all base
/// `PcSourceKey::semantic_id()` tags `0x01..=0x07`).
///
/// Used by [`link_rr_raw_union_schema`] when sibling shaders bind incompatible
/// typed producers (e.g. `ReadOnly` SRV vs `ReadWrite` UAV, or `BufferRaw` vs
/// `Texture2D`) at the same console table offset so each distinct typed producer
/// receives its own disjoint stable slot inside ONE unified 5-hash `PcPassLayout`!
pub(super) fn union_disambiguated_semantic_id(base_semantic_id: u32, spec: &PcBindingSpec) -> u32 {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-union-slot-v1");
    h.update(&base_semantic_id.to_le_bytes());
    h.update(&spec.producer_id.to_le_bytes());
    h.update(&[
        spec.access as u8,
        spec.shape as u8,
        spec.comp_type as u8,
        spec.comp_count,
        u8::from(spec.comparison),
        u8::from(spec.statically_addressed),
    ]);
    h.update(&spec.stride.to_le_bytes());
    let raw = u32::from_le_bytes(h.finalize().as_bytes()[..4].try_into().unwrap());
    0x8000_0000 | (raw & 0x7FFF_FFFF)
}

/// Builds ONE unified union-schema [`PcPassLayout`] across multiple sibling
/// shaders and variants (covering ALL 5 Beer RR sibling hashes in
/// [`RR_RAW_SIBLING_HASHES`] and all `{stock, stripped, raw}` variants) so every
/// variant compiles against **identical** `b4`/`b5` binding offsets and `link_hash`.
///
/// Guarantees (P1-9):
/// - **NEVER upgrades `ReadOnly` (SRV) into `ReadWrite` (UAV)** at the same slot!
/// - Siblings with identical `(semantic_id, access, shape, comp_type, comp_count,
///   stride, comparison)` share the **exact same** slot.
/// - Siblings with incompatible typed producers at the same console slot (e.g.
///   `ReadOnly BufferRaw` vs `ReadOnly BufferTyped` vs `ReadWrite Texture2D`)
///   receive **disjoint stable slots** inside the ONE unified `PcPassLayout`,
///   resolved during lowering by exact `(stage, producer_id)` match!
/// - Rejects mismatched stages, pipeline families, NVAPI op98 requirements,
///   mixed static vs dynamic addressing on the same typed producer, or
///   mismatched dynamic array extents on the same typed producer.
pub fn link_rr_raw_union_schema(
    variants: &[&PcExtractedProgram],
    variant: u32,
) -> Result<PcPassLayout, PcAbiError> {
    let Some(first) = variants.first() else {
        return Err(PcAbiError::InvalidRootSpec {
            reason: "union schema requires at least one variant",
        });
    };
    let stage = first.stage;
    let family = first.family;
    let expected_nvapi = first.uses_nvapi_op98;

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct TypedProducerSig {
        access: PcResourceAccess,
        shape: PcResourceShape,
        comp_type: PcComponentType,
        comp_count: u8,
        stride: u32,
        comparison: bool,
        producer_id: u32,
    }

    impl TypedProducerSig {
        fn of(spec: &PcBindingSpec) -> Self {
            Self {
                access: spec.access,
                shape: spec.shape,
                comp_type: spec.comp_type,
                comp_count: spec.comp_count,
                stride: spec.stride,
                comparison: spec.comparison,
                producer_id: spec.producer_id,
            }
        }
    }

    struct GroupAcc {
        statically_addressed: bool,
        extent: u32,
        elems: BTreeMap<u32, PcBindingSpec>,
    }

    let mut merged_banks = empty_cbv_banks();
    let mut merged_flags = PcAccessFlags::NONE;
    // Map `base_semantic_id -> (TypedProducerSig -> GroupAcc)` (order-independent BTreeMap).
    let mut groups_by_sem: BTreeMap<u32, BTreeMap<TypedProducerSig, GroupAcc>> = BTreeMap::new();

    for prog in variants {
        if prog.stage != stage {
            return Err(PcAbiError::DuplicateStageInPass { stage: prog.stage });
        }
        if prog.family != family {
            return Err(PcAbiError::PipelineFamilyMismatch {
                expected: family,
                actual: prog.family,
            });
        }
        if prog.uses_nvapi_op98 != expected_nvapi {
            return Err(PcAbiError::InvalidRootSpec {
                reason: "RR sibling variants disagree on NVAPI op98 extension requirement",
            });
        }
        for (idx, span) in prog.layout.cbv_banks.into_iter().enumerate() {
            merged_banks[idx] = merged_banks[idx].union(span)?;
        }
        merged_flags = merged_flags.union(prog.layout.access_flags);

        let mut prog_by_sem: BTreeMap<u32, Vec<PcBindingSpec>> = BTreeMap::new();
        for b in &prog.layout.bindings {
            prog_by_sem
                .entry(b.spec.semantic_id)
                .or_default()
                .push(b.spec);
        }

        for (sem, mut elems) in prog_by_sem {
            elems.sort_by_key(|s| s.array_element);
            let first_spec = elems[0];
            let sig = TypedProducerSig::of(&first_spec);
            let is_dynamic = elems.iter().any(|e| !e.statically_addressed) || elems.len() > 1;
            let count = elems.len() as u32;

            for (expected_idx, e) in elems.iter().enumerate() {
                if e.array_element != expected_idx as u32 {
                    return Err(PcAbiError::ArrayBindingHole {
                        stage: Some(stage),
                        semantic_id: sem,
                        expected_element: expected_idx as u32,
                        found_element: e.array_element,
                    });
                }
                if TypedProducerSig::of(e) != sig
                    || e.statically_addressed != first_spec.statically_addressed
                {
                    return Err(PcAbiError::InvalidRootSpec {
                        reason: "RR sibling array elements disagree on typed producer spec",
                    });
                }
            }

            let per_sig = groups_by_sem.entry(sem).or_default();
            if let Some(acc) = per_sig.get_mut(&sig) {
                if acc.statically_addressed == is_dynamic
                    || acc.statically_addressed != first_spec.statically_addressed
                {
                    return Err(PcAbiError::MixedInlineDynamicArray {
                        stage: Some(stage),
                        semantic_id: sem,
                    });
                }
                if acc.extent != count {
                    return Err(PcAbiError::InvalidRootSpec {
                        reason: "RR sibling variants disagree on dynamic array extent",
                    });
                }
                for spec in elems {
                    let existing = acc
                        .elems
                        .get_mut(&spec.array_element)
                        .expect("validated matching extent");
                    existing.metadata.byte_length |= spec.metadata.byte_length;
                    existing.metadata.stride |= spec.metadata.stride;
                    existing.metadata.raw_bias |= spec.metadata.raw_bias;
                    existing.metadata.validity_word |= spec.metadata.validity_word;
                }
            } else {
                let mut elem_map = BTreeMap::new();
                for spec in elems {
                    elem_map.insert(spec.array_element, spec);
                }
                per_sig.insert(
                    sig,
                    GroupAcc {
                        statically_addressed: !is_dynamic && first_spec.statically_addressed,
                        extent: count,
                        elems: elem_map,
                    },
                );
            }
        }
    }

    let mut union_specs = Vec::new();
    let mut used_sems = BTreeSet::new();
    for (base_sem, sig_map) in groups_by_sem {
        let needs_disambig = sig_map.len() > 1;
        for (_sig, acc) in sig_map {
            let mut elems: Vec<PcBindingSpec> = acc.elems.into_values().collect();
            elems.sort_by_key(|s| s.array_element);
            let first_spec = elems[0];
            let mut combined_meta = first_spec.metadata;
            for e in &elems {
                combined_meta.byte_length |= e.metadata.byte_length;
                combined_meta.stride |= e.metadata.stride;
                combined_meta.raw_bias |= e.metadata.raw_bias;
                combined_meta.validity_word |= e.metadata.validity_word;
            }
            let assigned_sem = if needs_disambig {
                union_disambiguated_semantic_id(base_sem, &first_spec)
            } else {
                base_sem
            };
            if !used_sems.insert(assigned_sem) {
                return Err(PcAbiError::InvalidRootSpec {
                    reason: "union semantic_id collision across disambiguated RR slots",
                });
            }
            for mut e in elems {
                e.semantic_id = assigned_sem;
                e.metadata = combined_meta;
                union_specs.push(e);
            }
        }
    }

    let union_prog = PcProgramLayout::build_with_manifest(
        family,
        stage,
        variant,
        union_specs,
        merged_banks,
        merged_flags,
    )?;
    PcPassLayout::link(family, variant, &[union_prog])
}

/// Convenience helper returning the explicit [`PcPassAccessSummary`] of an extracted program.
pub const fn access_summary_of(prog: &PcExtractedProgram) -> PcPassAccessSummary {
    prog.layout.access_summary
}

#[cfg(test)]
mod placement_tests {
    use super::*;

    #[test]
    fn hybrid_pass_id_overflow_uses_the_material_layout() {
        let family = PcPipelineFamily::Graphics;
        let count = PC_PASS_ID_BLOCK_MAX_DWORDS / 2 + 5;
        let program = |stage, start| {
            let specs = (start..start + count).map(|semantic_id| PcBindingSpec {
                semantic_id,
                array_element: 0,
                producer_id: semantic_id,
                access: PcResourceAccess::ReadOnly,
                shape: PcResourceShape::Texture2D,
                comp_type: PcComponentType::F32,
                comp_count: 4,
                stride: 0,
                comparison: false,
                statically_addressed: true,
                metadata: PcBindingMetadataNeeds::default(),
            }).collect();
            PcProgramLayout::build(family, stage, 0, specs).unwrap()
        };
        let programs = [program(PcStage::Vs, 0), program(PcStage::Ps, count)];
        assert!(matches!(
            PcPassLayout::link(family, 0, &programs),
            Err(PcAbiError::PassIdBlockOverflow { .. })
        ));
        let material = || (0..count).collect();
        let hybrid = link_pass_ids(family, 0, &programs, PcHybridB4B5::All, false, &BTreeSet::new(), material).unwrap();
        let legacy = link_pass_ids(family, 0, &programs, PcHybridB4B5::MaterialRecords, false, &BTreeSet::new(), material).unwrap();
        let selective = link_pass_ids(family, 0, &programs, PcHybridB4B5::Selective, false, &BTreeSet::new(), material).unwrap();
        let nonmat = link_pass_ids(family, 0, &programs, PcHybridB4B5::NonMat, true, &BTreeSet::new(), material).unwrap();
        assert_eq!(nonmat, legacy);
        assert_eq!(hybrid, legacy);
        assert_eq!(selective, legacy);
        assert_eq!(u32::from(hybrid.material.payload_dwords), count);
    }
}
