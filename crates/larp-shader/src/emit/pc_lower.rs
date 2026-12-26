//! Native SM 6.6 Universal-Root PC DXIL lowering coordinator, audit verifier,
//! and Lane 6 handoff entry points.
//!
//! Translates console RDNA2 shaders directly against the frozen 48-DWORD
//! universal PC root signature (`larp_shader_abi::pc::UNIVERSAL_PC_ROOT_PARAMS`):
//! - `b0..=b3 space0` Root CBVs (`FrameCbv`, `ViewCbv`, `PassCbv`, `DrawMaterialCbv`)
//! - `b4 space0` 12-DWORD inline root constants (up to eight inline IDs,
//!   `D8` draw index, `D9` group X base, `D10` quad mask, `D11` flags)
//! - b5 pass IDs and per-element metadata, and b6 immutable material records
//! - `b7..=b14 space0` fixed table constant rows shared by producer
//! - `b13 space50` HDR layer CBV, `b0 space51` rect draw constants
//! - `u127 space99` fixed NVAPI op98 marker UAV (heap slot `999_998`)
//! - `s0..=s26 space0` 27 static `TITLE_SAMPLERS`
//! - Zero `t252`, `space1`, `space2`, `space3`, `t248..251`/`u248..251`/`u254`/`u252`!

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use larp_shader_abi::dxbc::{Container, FourCC};
use larp_shader_abi::emit::layout::{
    LAYER_CONSTANTS_REGISTER, LAYER_CONSTANTS_SPACE, RECT_DRAW_REGISTER, RECT_DRAW_SPACE,
    SAMPLER_SPACE,
};
use larp_shader_abi::emit::rr::{RrRaw, RrRtBlend};
use larp_shader_abi::emit::sites::{NVAPI_REGISTER, NVAPI_SPACE};
use larp_shader_abi::native::{HwStage, RootType};
use larp_shader_abi::pc::{
    PC_ABI_DIGEST, PC_ABI_VERSION, PC_CBV_ALIGNMENT_BYTES, PC_CBV_MAX_BYTES,
    PC_STATIC_VIEW_SPACE, PC_STATIC_VIEW_SRVS, PcStaticView, pc_static_view_slot,
    PcConstantRead, PcConstantSource, PcKeyedConstantRead,
    PC_MIN_SHADER_MODEL_MAJOR, PC_MIN_SHADER_MODEL_MINOR,
    PcAccessFlags, PcArrayBindingRange, PcBindingLocation, PcBindingMetadata,
    PcBindingMetadataNeeds, PcBindingSpec, PcCbvBank, PcCbvBankSpan, PcPassAccessSummary,
    PcPassLayout, PcPipelineFamily, PcProgramLayout, PcSharedProducerKey,
    PcStage, UNIVERSAL_PC_STATIC_SAMPLER_COUNT, empty_cbv_banks,
};

use crate::ShaderError;

use super::pc_layout::{
    PcCbvBankAssignment, PcCbvSourceKey, PcExtractedProgram, PcLinkedPassPlan, PcSourceKey,
    PcStageCbvPlan, extract_pc_program, link_pc_pass_with_cbv_plan,
    union_disambiguated_semantic_id,
};
use super::pc_root_blob::universal_pc_root_blob_sha256;
use super::pc_uniform::PcUniformityReport;
use super::{RectTransform, StoreProvenance, container, rect, shader};

/// One 32-bit pass constant word allocated in `b2 space0` (`PassCbv`, Ordinal 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcPassCbvWord {
    /// Dword offset inside `b2 space0` (`row = index >> 2`, `comp = index & 3`).
    pub index: u32,
    /// Original console root parameter slot.
    pub slot: u8,
    /// Original console root parameter kind (`RootType::Constants` or `RootType::Other`).
    pub root: RootType,
    /// Dword offset inside the original console parameter.
    pub dword: u32,
}

/// Resolved console-source to universal PC binding entry for Lane 6/7 packet building.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcResolvedSourceBinding {
    pub source: PcSourceKey,
    pub semantic_id: u32,
    pub location: PcBindingLocation,
    pub metadata: PcBindingMetadata,
    pub array_range: Option<PcArrayBindingRange>,
}

/// Complete Phase 2 Native PC SM 6.6 Bindless translation output for one stage.
#[derive(Debug, Clone)]
pub struct PcTranslatePlan {
    pub stage: HwStage,
    pub pc_stage: PcStage,
    pub family: PcPipelineFamily,
    pub variant: u32,
    pub shader_hash: u64,
    pub dxil: Vec<u8>,
    pub program_layout: PcProgramLayout,
    pub pass_layout: PcPassLayout,
    pub source_bindings: Vec<PcResolvedSourceBinding>,
    pub pass_cbv_words: Vec<PcPassCbvWord>,
    pub cbv_bank_assignments: Vec<PcCbvBankAssignment>,
    pub static_sampler_indices: Vec<u32>,
    pub access_flags: PcAccessFlags,
    pub access_summary: PcPassAccessSummary,
    pub uniformity: PcUniformityReport,
    pub rect_mesh: bool,
    pub wave_size: Option<u32>,
    pub store_provenance: StoreProvenance,
    pub static_views: Vec<PcStaticView>,
    pub bank_reads: [larp_shader_abi::pc::PcBankRead; PcCbvBank::COUNT],
    pub constant_reads: Vec<PcConstantRead>,
    pub keyed_constant_reads: Vec<PcKeyedConstantRead>,
    /// Exclusive byte end of unchecked fixed reads, keyed by linked table semantic ID.
    pub raw_srv_min: Vec<(u32, u32)>,
    /// Table bindings that use the Z1 end-of-view load.
    pub raw_srv_zero_tail: Vec<u32>,
    pub root_blob_sha256: [u8; 32],
    pub pc_cache_digest: [u8; 32],
}

/// One resource binding parsed from a DXIL container's `PSV0` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcDxilBinding {
    pub kind: u32,
    pub space: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    pub dxil_kind: u32,
}

/// Verification summary returned by [`verify_pc_dxil_bindings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcDxilAudit {
    pub shader_model_major: u8,
    pub shader_model_minor: u8,
    pub sfi0_flags: u64,
    pub bindings: Vec<PcDxilBinding>,
    pub uses_resource_heap: bool,
    pub uses_sampler_heap: bool,
    pub uses_nvapi_op98: bool,
    pub uses_hdr_layer_cbv: bool,
    pub uses_rect_draw_cbv: bool,
}

/// Distinguishes normal, rect-expanded, rect-expand-VS, and rect-mesh outputs
/// (plus PS rect requirements) so their `pc_cache_digest` values never collide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcRectKind {
    None,
    RectListMesh { ps_hash: u64 },
    RectListExpand { ps_hash: u64 },
    RectExpanded,
}

impl PcRectKind {
    fn tag_and_ps_hash(self) -> (u8, u64) {
        match self {
            Self::None => (0, 0),
            Self::RectListMesh { ps_hash } => (1, ps_hash),
            Self::RectListExpand { ps_hash } => (2, ps_hash),
            Self::RectExpanded => (3, 0),
        }
    }
}

/// Active per-thread PC lowering state shared between [`PcLowerScope`] and `Lower`.
#[derive(Debug, Clone)]
pub(crate) struct PcLowerState {
    pub stage: PcStage,
    pub pass_layout: PcPassLayout,
    pub cbv_assignments: BTreeMap<PcCbvSourceKey, PcCbvBankAssignment>,
    pub demoted_sources: BTreeMap<PcCbvSourceKey, PcSourceKey>,
    /// Maps console [`PcSourceKey`] to its resolved `semantic_id` inside
    /// `pass_layout` (handles union-disambiguated 5-hash RR slots without
    /// aliasing incompatible SRV/UAV/shape producers, P1-9).
    pub source_semantic_map: BTreeMap<PcSourceKey, u32>,
    /// Extracted sources whose required typed contract (`access`, `shape`,
    /// `comp_type`, `comp_count`, `stride`, `comparison`, `statically_addressed`,
    /// and dynamic array extent `count`) is absent or incompatible in `pass_layout`
    /// — must fail closed (NEVER emit stealth fallback `b5` reads!).
    pub mismatched_sources: BTreeSet<PcSourceKey>,
    /// Required element count for each extracted dynamic array source (P1-3).
    pub expected_array_counts: BTreeMap<PcSourceKey, u32>,
    /// Static table entries `(table_slot, entry_idx)` split during extraction into
    /// a dedicated `PcSourceKey::TableEntryRawAlias` (mixed `BufferTyped` primary +
    /// `BufferRaw` alias). Raw views on these entries resolve strictly through
    /// `TableEntryRawAlias` — NEVER falling through to `TableEntry` (P1-6, P1-10).
    pub extracted_raw_aliases: BTreeSet<(u8, u16)>,
    pub pass_cbv_base_dword: u32,
    pub pass_cbv_limit_dwords: u32,
    pub pass_cbv_words: Vec<PcPassCbvWord>,
    pub access_flags: PcAccessFlags,
    pub uniformity: PcUniformityReport,
    pub bank_reads: [larp_shader_abi::pc::PcBankRead; PcCbvBank::COUNT],
    pub keyed_constant_reads: BTreeMap<PcConstantSource, (u32, u32)>,
    pub raw_srv_min: BTreeMap<u32, u32>,
    pub raw_srv_zero_tail: BTreeSet<u32>,
}

fn binding_key_matches_spec(key: &PcSharedProducerKey, spec: &PcBindingSpec) -> bool {
    key.access == spec.access
        && key.shape == spec.shape
        && key.comp_type == spec.comp_type
        && key.comp_count == spec.comp_count
        && key.stride == spec.stride
        && key.comparison == spec.comparison
        && key.statically_addressed == spec.statically_addressed
}

fn binding_metadata_satisfies_needs(
    meta: &PcBindingMetadata,
    needs: PcBindingMetadataNeeds,
) -> bool {
    (!needs.byte_length || meta.byte_length.is_some())
        && (!needs.stride || meta.stride.is_some())
        && (!needs.raw_bias || meta.raw_bias.is_some())
        && (!needs.validity_word || meta.validity_word.is_some())
}

impl PcLowerState {
    pub(crate) fn new(
        extracted: &PcExtractedProgram,
        pass_layout: PcPassLayout,
        stage_cbv: &PcStageCbvPlan,
    ) -> Self {
        let stage = extracted.stage;
        let access_flags = pass_layout.access_flags.union(extracted.layout.access_flags);

        let mut source_semantic_map = BTreeMap::new();
        let mut mismatched_sources = BTreeSet::new();
        let mut expected_array_counts = BTreeMap::new();
        let mut extracted_raw_aliases = BTreeSet::new();

        for (&source, bref) in &extracted.sources {
            if let PcSourceKey::TableEntryRawAlias {
                table_slot,
                entry_idx,
            } = source
            {
                extracted_raw_aliases.insert((table_slot, entry_idx));
            }
            let orig_spec = extracted
                .layout
                .bindings
                .iter()
                .find(|b| b.spec.semantic_id == bref.semantic_id && b.spec.array_element == 0)
                .map(|b| b.spec);
            let Some(orig_spec) = orig_spec else {
                continue;
            };
            let is_dynamic_array = matches!(source, PcSourceKey::TableDynamicArray { .. })
                || !orig_spec.statically_addressed
                || bref.element_count > 1;
            if is_dynamic_array {
                expected_array_counts.insert(source, bref.element_count);
            }

            // P1-3 / P1-10: Validate exact typed contract, addressing mode, required
            // metadata (e.g. `raw_bias`), AND (for dynamic arrays) exact extent!
            let candidate_valid =
                |cand_sem: u32, key: &PcSharedProducerKey, meta: &PcBindingMetadata| -> bool {
                    if !binding_key_matches_spec(key, &orig_spec) {
                        return false;
                    }
                    if is_dynamic_array {
                        pass_layout.array_range_for(stage, cand_sem).is_some_and(|r| {
                            r.count == bref.element_count
                                && r.producer.statically_addressed == orig_spec.statically_addressed
                                && binding_metadata_satisfies_needs(&r.metadata, orig_spec.metadata)
                        })
                    } else {
                        pass_layout.array_range_for(stage, cand_sem).is_none()
                            && binding_metadata_satisfies_needs(meta, orig_spec.metadata)
                    }
                };

            let direct_match = pass_layout.bindings.iter().find(|b| {
                b.stages.contains(&stage)
                    && b.key.semantic_id == bref.semantic_id
                    && b.key.array_element == 0
                    && candidate_valid(b.key.semantic_id, &b.key, &b.metadata)
            });
            if let Some(b) = direct_match {
                source_semantic_map.insert(source, b.key.semantic_id);
                continue;
            }

            let union_sem = union_disambiguated_semantic_id(bref.semantic_id, &orig_spec);
            let union_match = pass_layout.bindings.iter().find(|b| {
                b.stages.contains(&stage)
                    && b.key.semantic_id == union_sem
                    && b.key.array_element == 0
                    && b.key.producer_id == orig_spec.producer_id
                    && candidate_valid(b.key.semantic_id, &b.key, &b.metadata)
            });
            if let Some(b) = union_match {
                source_semantic_map.insert(source, b.key.semantic_id);
                continue;
            }

            // P1-10: Raw aliases must resolve strictly by their extracted
            // `TableEntryRawAlias` semantic or its explicit union-disambiguated
            // semantic — never via producer-only fallback to an unrelated semantic.
            if matches!(source, PcSourceKey::TableEntryRawAlias { .. }) {
                mismatched_sources.insert(source);
                continue;
            }

            let prod_match = pass_layout.bindings.iter().find(|b| {
                b.stages.contains(&stage)
                    && b.key.array_element == 0
                    && b.key.producer_id == orig_spec.producer_id
                    && candidate_valid(b.key.semantic_id, &b.key, &b.metadata)
            });
            if let Some(b) = prod_match {
                source_semantic_map.insert(source, b.key.semantic_id);
            } else {
                mismatched_sources.insert(source);
            }
        }

        for &demoted_key in stage_cbv.demoted_sources.values() {
            let sem = demoted_key.semantic_id();
            let valid_demoted = pass_layout.bindings.iter().any(|b| {
                b.stages.contains(&stage)
                    && b.key.semantic_id == sem
                    && b.key.array_element == 0
                    && b.key.statically_addressed
                    && matches!(b.key.access, larp_shader_abi::pc::PcResourceAccess::ReadOnly)
                    && matches!(b.key.shape, larp_shader_abi::pc::PcResourceShape::BufferRaw)
                    && b.metadata.raw_bias.is_some()
            });
            if valid_demoted {
                source_semantic_map.insert(demoted_key, sem);
                mismatched_sources.remove(&demoted_key);
            } else {
                mismatched_sources.insert(demoted_key);
            }
        }

        Self {
            stage,
            pass_layout,
            cbv_assignments: stage_cbv.cbv_assignments.clone(),
            demoted_sources: stage_cbv.demoted_sources.clone(),
            source_semantic_map,
            mismatched_sources,
            expected_array_counts,
            extracted_raw_aliases,
            pass_cbv_base_dword: stage_cbv.pass_cbv_base_dword,
            pass_cbv_limit_dwords: stage_cbv.pass_cbv_limit_dwords,
            pass_cbv_words: Vec::new(),
            access_flags,
            uniformity: PcUniformityReport::default(),
            bank_reads: Default::default(),
            keyed_constant_reads: BTreeMap::new(),
            raw_srv_min: BTreeMap::new(),
            raw_srv_zero_tail: BTreeSet::new(),
        }
    }

    pub(crate) fn resolved_semantic_id(&self, source: PcSourceKey) -> u32 {
        self.source_semantic_map
            .get(&source)
            .copied()
            .unwrap_or_else(|| source.semantic_id())
    }

    pub(crate) fn note_access(&mut self, flag: PcAccessFlags) {
        self.access_flags = self.access_flags.union(flag);
    }

    /// Strictly resolves a static console source key to its `b4`/`b5` location
    /// and optional `b5` metadata addresses inside the linked [`PcPassLayout`].
    ///
    /// Fails closed (`Err`) whenever a binding is missing or incompatible with
    /// the shader's typed contract — NEVER allocates a stealth `b5` word past
    /// the finalized linked manifest (P1-10)!
    pub(crate) fn resolve_static(
        &mut self,
        source: PcSourceKey,
    ) -> Result<(PcBindingLocation, PcBindingMetadata), &'static str> {
        if matches!(source, PcSourceKey::TableDynamicArray { .. }) {
            return Err("PC dynamic array must resolve through linked PcArrayBindingRange");
        }
        if self.mismatched_sources.contains(&source) {
            return Err("PC static binding in linked PcPassLayout is incompatible with shader typed contract");
        }
        let sem = self.resolved_semantic_id(source);
        let Some(loc) = self.pass_layout.location_for(self.stage, sem, 0) else {
            return Err("required PC static binding missing from linked PcPassLayout");
        };
        let meta = self
            .pass_layout
            .metadata_for(self.stage, sem, 0)
            .unwrap_or(PcBindingMetadata::EMPTY);
        Ok((loc, meta))
    }

    /// Strictly resolves a linked static binding from `pass_layout` without
    /// allocating an untracked fallback slot (used for overflow CBV demotion
    /// and water-resolve ray-ID SRVs). Fails closed (`None`) if the binding is
    /// missing or incompatible with the shader's extracted typed contract.
    pub(crate) fn resolve_linked_static(
        &self,
        source: PcSourceKey,
    ) -> Option<(PcBindingLocation, PcBindingMetadata)> {
        if self.mismatched_sources.contains(&source) {
            return None;
        }
        let sem = self.resolved_semantic_id(source);
        let loc = self.pass_layout.location_for(self.stage, sem, 0)?;
        let meta = self
            .pass_layout
            .metadata_for(self.stage, sem, 0)
            .unwrap_or(PcBindingMetadata::EMPTY);
        Some((loc, meta))
    }

    /// Returns the resolved [`PcSharedProducerKey`] in `pass_layout` for `source`
    /// (used by P1-8 compatibility verification).
    pub(crate) fn binding_key_for(&self, source: PcSourceKey) -> Option<&PcSharedProducerKey> {
        if self.mismatched_sources.contains(&source) {
            return None;
        }
        let sem = self.resolved_semantic_id(source);
        self.pass_layout
            .bindings
            .iter()
            .find(|b| {
                b.stages.contains(&self.stage)
                    && b.key.semantic_id == sem
                    && b.key.array_element == 0
            })
            .map(|b| &b.key)
    }

    /// Returns the exact extraction-determined [`PcSourceKey`] for a static
    /// console table entry `(table_slot, entry_idx, is_sampler, raw_view)`.
    ///
    /// When `raw_view` is requested for a static non-sampler table entry whose
    /// extraction split a `BufferTyped` primary and `BufferRaw` alias, returns
    /// strictly [`PcSourceKey::TableEntryRawAlias`] — callers NEVER fall through
    /// to [`PcSourceKey::TableEntry`] for descriptor IDs or metadata (P1-6, P1-10).
    pub(crate) fn static_table_source_key(
        &self,
        table_slot: u8,
        entry_idx: u16,
        is_sampler: bool,
        raw_view: bool,
    ) -> PcSourceKey {
        if !is_sampler
            && raw_view
            && self.extracted_raw_aliases.contains(&(table_slot, entry_idx))
        {
            PcSourceKey::TableEntryRawAlias {
                table_slot,
                entry_idx,
            }
        } else {
            PcSourceKey::TableEntry {
                table_slot,
                entry_idx,
                is_sampler,
            }
        }
    }

    /// Strictly resolves a static console table entry for either its primary
    /// view (`raw_view == false`) or its raw buffer view (`raw_view == true`)
    /// using [`Self::static_table_source_key`]. Fails closed (`Err`) whenever
    /// the linked layout lacks or mismatches that exact key, its `BufferRaw`
    /// shape (when `raw_view`), or its required metadata.
    pub(crate) fn resolve_static_table(
        &mut self,
        table_slot: u8,
        entry_idx: u16,
        is_sampler: bool,
        raw_view: bool,
    ) -> Result<(PcBindingLocation, PcBindingMetadata), &'static str> {
        let key = self.static_table_source_key(table_slot, entry_idx, is_sampler, raw_view);
        let resolved = self.resolve_static(key)?;
        if !is_sampler
            && raw_view
            && !self
                .binding_key_for(key)
                .is_some_and(|k| k.shape == larp_shader_abi::pc::PcResourceShape::BufferRaw)
        {
            return Err("PC raw table view resolved to non-raw static binding in linked PcPassLayout");
        }
        Ok(resolved)
    }

    /// Resolves a dynamically indexed console table range to its contiguous
    /// `b5 space0` [`PcArrayBindingRange`], verifying BOTH addressing mode and
    /// exact extracted element count (P1-3).
    pub(crate) fn resolve_array(
        &self,
        table_slot: u8,
        base_entry: u16,
        is_sampler: bool,
    ) -> Option<&PcArrayBindingRange> {
        let source = PcSourceKey::TableDynamicArray {
            table_slot,
            base_entry,
            is_sampler,
        };
        if self.mismatched_sources.contains(&source) {
            return None;
        }
        let expected_count = *self.expected_array_counts.get(&source)?;
        let sem = self.resolved_semantic_id(source);
        let range = self.pass_layout.array_range_for(self.stage, sem)?;
        (range.count == expected_count && !range.producer.statically_addressed).then_some(range)
    }

    /// Strictly resolves a dynamic table array for either primary (`raw_view == false`)
    /// or raw buffer (`raw_view == true`) views, rejecting non-`BufferRaw` ranges
    /// when a raw view is requested.
    pub(crate) fn resolve_array_for(
        &self,
        table_slot: u8,
        base_entry: u16,
        is_sampler: bool,
        raw_view: bool,
    ) -> Option<&PcArrayBindingRange> {
        let range = self.resolve_array(table_slot, base_entry, is_sampler)?;
        if !is_sampler
            && raw_view
            && range.producer.shape != larp_shader_abi::pc::PcResourceShape::BufferRaw
        {
            return None;
        }
        Some(range)
    }

    /// Allocates or retrieves a 32-bit pass constant word inside this stage's
    /// disjoint slice of `b2 space0`.
    pub(crate) fn alloc_pass_cbv_word(
        &mut self,
        slot: u8,
        root: RootType,
        dword: u32,
    ) -> Result<Option<u32>, &'static str> {
        if root == RootType::Constants
            && self.pass_layout.draw_record.is_some_and(|record| record.contains_constant(slot, dword))
        {
            return Ok(None);
        }
        if let Some(found) = self
            .pass_cbv_words
            .iter()
            .find(|w| w.slot == slot && w.root == root && w.dword == dword)
        {
            return Ok(Some(found.index));
        }
        let local_idx = self.pass_cbv_words.len() as u32;
        if local_idx >= self.pass_cbv_limit_dwords {
            return Err("stage b2 pass CBV words exceeded linked disjoint stage slice");
        }
        let index = self
            .pass_cbv_base_dword
            .checked_add(local_idx)
            .ok_or("stage b2 pass CBV word index overflow")?;
        if index >= PC_CBV_MAX_BYTES / 4 {
            return Err("b2 pass CBV exceeded 64 KiB D3D12 CBV limit");
        }
        self.pass_cbv_words.push(PcPassCbvWord {
            index,
            slot,
            root,
            dword,
        });
        Ok(Some(index))
    }

    /// Current 256B-aligned byte size required for `b2 space0` (`PassCbv`).
    pub(crate) fn pass_cbv_byte_size(&self) -> u32 {
        let words_end_bytes = self
            .pass_cbv_base_dword
            .saturating_add(self.pass_cbv_words.len() as u32)
            .saturating_mul(4)
            .next_multiple_of(PC_CBV_ALIGNMENT_BYTES);
        let bank = self.pass_layout.cbv_bank(PcCbvBank::PassB2);
        let declared_end = bank.byte_offset.saturating_add(bank.byte_len);
        words_end_bytes
            .max(declared_end)
            .clamp(PC_CBV_ALIGNMENT_BYTES, PC_CBV_MAX_BYTES)
    }

    /// Current 16B-aligned byte size required for `b5 space0` (`PassIdBlockCbv`).
    pub(crate) fn pass_id_block_byte_size(&self) -> u32 {
        let dwords = self.pass_layout.pass_id_block_dwords.max(4);
        dwords
            .div_ceil(4)
            .saturating_mul(16)
            .min(PC_CBV_MAX_BYTES)
    }

    /// Looks up a direct `b0..=b3 space0` CBV bank assignment for `key`.
    pub(crate) fn cbv_bank_for(&self, key: PcCbvSourceKey) -> Option<PcCbvBankAssignment> {
        self.cbv_assignments.get(&key).copied()
    }

    pub(crate) fn inlines(&self, table_slot: u8, entry_idx: u16) -> bool {
        self.pass_layout.inline_cbvs.iter()
            .any(|span| span.source() == (table_slot, entry_idx) && span.stages & (1 << self.stage as u8) != 0)
    }

    pub(crate) fn inline_row(&self, table_slot: u8, entry_idx: u16, row: u32) -> Option<u32> {
        let spans = &self.pass_layout.inline_cbvs;
        let after = spans.partition_point(|s| (s.table_slot, s.entry_idx, u32::from(s.src_row)) <= (table_slot, entry_idx, row));
        let span = spans[..after].last()?;
        let into = row.checked_sub(u32::from(span.src_row))?;
        (span.source() == (table_slot, entry_idx) && into < u32::from(span.rows))
            .then(|| u32::from(span.dst_row) + into)
    }
}

thread_local! {
    static ACTIVE_PC_STATE: RefCell<Option<PcLowerState>> = const { RefCell::new(None) };
    static LAST_PC_RESULT: RefCell<Option<PcLowerState>> = const { RefCell::new(None) };
}

pub(crate) fn pc_lowering_active() -> bool {
    ACTIVE_PC_STATE.with(|s| s.borrow().is_some())
}

pub(crate) fn clone_active_pc_state() -> Option<PcLowerState> {
    ACTIVE_PC_STATE.with(|s| s.borrow().clone())
}

pub(crate) fn store_finished_pc_state(state: PcLowerState) {
    LAST_PC_RESULT.with(|s| *s.borrow_mut() = Some(state));
}

pub(crate) fn with_pc_state<R>(state: PcLowerState, f: impl FnOnce() -> R) -> (R, Option<PcLowerState>) {
    struct Restore(Option<PcLowerState>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_PC_STATE.with(|s| *s.borrow_mut() = self.0.take());
        }
    }
    let prev = ACTIVE_PC_STATE.with(|s| s.borrow_mut().replace(state));
    let _restore = Restore(prev);
    LAST_PC_RESULT.with(|s| *s.borrow_mut() = None);
    let out = f();
    let finished = LAST_PC_RESULT.with(|s| s.borrow_mut().take());
    (out, finished)
}

/// Parses and validates an emitted SM 6.6 DXIL container against the frozen
/// 48-DWORD Universal PC Root Signature (`UNIVERSAL_PC_ROOT_PARAMS`).
///
/// Rejects:
/// - Invalid DXBC container or MD5 checksum mismatch
/// - Shader Model `< 6.6`
/// - Any `space1`, `space2`, `space3`, or `space4` resource binding
/// - Any retired side resource (`t252`/`t253`/`t254`/`t255`, `t248..251`,
///   `u248..251`, `u252`, `u253`, `u254`)
/// - Any binding outside `b0..=b14 space0`, `b13 space50`, `b0 space51`,
///   `u127 space99`, or `s0..=s26 space0`
pub fn verify_pc_dxil_bindings(dxil: &[u8]) -> Result<PcDxilAudit, String> {
    if dxil.len() < 32 {
        return Err("DXIL container smaller than DXBC header".to_owned());
    }
    let digest = container::hash(&dxil[20..]);
    if dxil[4..20] != digest {
        return Err("DXIL container MD5 checksum mismatch".to_owned());
    }
    let parsed = Container::parse(dxil).map_err(|e| format!("invalid DXBC container: {e}"))?;

    // Check DXIL header shader model >= 6.6.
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
            "DXIL shader model {shader_model_major}.{shader_model_minor} is below required {}.{}",
            PC_MIN_SHADER_MODEL_MAJOR, PC_MIN_SHADER_MODEL_MINOR
        ));
    }

    // Parse SFI0 feature flags.
    let sfi0_flags = parsed
        .part(FourCC::SFI0)
        .filter(|p| p.data.len() >= 8)
        .map_or(0, |p| u64::from_le_bytes(p.data[0..8].try_into().unwrap()));

    // Parse PSV0 resource binding table.
    let psv = parsed
        .part(FourCC::PSV0)
        .ok_or_else(|| "DXBC container missing PSV0 part".to_owned())?;
    if psv.data.len() < 8 {
        return Err("PSV0 part truncated".to_owned());
    }
    let info_size = u32::from_le_bytes(psv.data[0..4].try_into().unwrap()) as usize;
    let table_start = 4 + info_size;
    let table = psv
        .data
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
        let records = table
            .get(8..8 + count * stride)
            .ok_or_else(|| "PSV0 binding records truncated".to_owned())?;
        for rec in records.chunks_exact(stride) {
            let w = |off: usize| u32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
            let b = PcDxilBinding {
                kind: w(0),
                space: w(4),
                lower_bound: w(8),
                upper_bound: w(12),
                dxil_kind: w(16),
            };
            // Strictly forbid legacy spaces 1..=4 and any binding outside universal PC root!
            if matches!(b.space, 1..=3) {
                return Err(format!(
                    "forbidden legacy register space {} (kind={}, reg={}..={}) in PC DXIL",
                    b.space, b.kind, b.lower_bound, b.upper_bound
                ));
            }
            let allowed = match (b.kind, b.space) {
                (kind, PC_STATIC_VIEW_SPACE) => pc_static_view_slot(kind, b.lower_bound, b.upper_bound).is_some(),
                // Universal root CBVs / constants: b0..=b14 space0
                (2, 0) => b.lower_bound == b.upper_bound && b.lower_bound <= 14,
                // HDR layer CBV: b13 space50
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
                // Rect draw root constants: b0 space51
                (2, sp) if sp == RECT_DRAW_SPACE => {
                    if b.lower_bound == RECT_DRAW_REGISTER && b.upper_bound == RECT_DRAW_REGISTER {
                        uses_rect_draw_cbv = true;
                        true
                    } else {
                        false
                    }
                }
                // Static samplers: s0..=s26 space0
                (1, sp) if sp == SAMPLER_SPACE => {
                    b.lower_bound == b.upper_bound
                        && (b.lower_bound as usize) < UNIVERSAL_PC_STATIC_SAMPLER_COUNT
                }
                // Fixed NVAPI op98 marker UAV: u127 space99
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

    // Exact SFI0 feature flags emitted by `shader.rs`: ResourceDescriptorHeapIndexing = 0x200_0000,
    // SamplerDescriptorHeapIndexing = 0x400_0000.
    let uses_resource_heap = (sfi0_flags & 0x200_0000) != 0;
    let uses_sampler_heap = (sfi0_flags & 0x400_0000) != 0;

    Ok(PcDxilAudit {
        shader_model_major,
        shader_model_minor,
        sfi0_flags,
        bindings,
        uses_resource_heap,
        uses_sampler_heap,
        uses_nvapi_op98,
        uses_hdr_layer_cbv,
        uses_rect_draw_cbv,
    })
}

fn compute_pc_cache_digest(
    shader_hash: u64,
    pc_stage: PcStage,
    family: PcPipelineFamily,
    rect_kind: PcRectKind,
    layout: &PcPassLayout,
    root_blob_sha256: &[u8; 32],
    rules_digest: &[u8; 32],
    raw_srv_min: &[(u32, u32)],
    bank_reads: &[larp_shader_abi::pc::PcBankRead; PcCbvBank::COUNT],
    static_views: &[PcStaticView],
) -> [u8; 32] {
    let (rect_tag, ps_hash) = rect_kind.tag_and_ps_hash();
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-shader-cache-v7");
    h.update(&[larp_shader_abi::pc::pc_hybrid_b4b5() as u8, larp_shader_abi::pc::pc_raw_check() as u8]);
    h.update(&[
        u8::from(larp_shader_abi::pc::pc_elide_proven_clamps()),
        u8::from(larp_shader_abi::pc::pc_exact_raw_dword_bounds()),
        u8::from(larp_shader_abi::pc::pc_static_views_enabled()),
    ]);
    h.update(&PC_ABI_VERSION.to_le_bytes());
    h.update(&PC_ABI_DIGEST);
    h.update(&shader_hash.to_le_bytes());
    h.update(&[pc_stage as u8, family as u8, rect_tag]);
    h.update(&ps_hash.to_le_bytes());
    h.update(&layout.link_hash);
    if let Some(record) = layout.draw_record {
        h.update(&record.stride_bytes.to_le_bytes());
        h.update(&[record.title_constant_slot]);
        h.update(&record.inline_first_row.to_le_bytes());
        h.update(&record.inline_rows.to_le_bytes());
    }
    larp_shader_abi::pc::hash_inline_cbvs(&mut h, &layout.inline_cbvs);
    h.update(root_blob_sha256);
    h.update(rules_digest);
    for view in static_views {
        h.update(&[view.slot, u8::from(view.raw)]).update(&view.semantic_id.to_le_bytes());
    }
    for read in bank_reads {
        h.update(&read.fixed_bank_end.to_le_bytes()).update(&[u8::from(read.has_dynamic_bank_load)]);
    }
    for &(semantic, end) in raw_srv_min {
        h.update(&semantic.to_le_bytes()).update(&end.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Rebuilds an extracted program's `PcProgramLayout` for a target `(stage, family)`
/// (used by P1-12 rect-mesh promotion `VS/Graphics -> MS/Mesh`).
fn restage_extracted(
    mut extracted: PcExtractedProgram,
    new_hw_stage: HwStage,
    new_pc_stage: PcStage,
    new_family: PcPipelineFamily,
    uses_rect_draw_cbv: bool,
) -> Result<PcExtractedProgram, ShaderError> {
    if extracted.stage == new_pc_stage
        && extracted.family == new_family
        && extracted.hw_stage == new_hw_stage
    {
        extracted.uses_rect_draw_cbv |= uses_rect_draw_cbv;
        return Ok(extracted);
    }
    let specs: Vec<PcBindingSpec> = extracted.layout.bindings.iter().map(|b| b.spec).collect();
    let mut layout = PcProgramLayout::build_with_manifest(
        new_family,
        new_pc_stage,
        extracted.variant,
        specs,
        extracted.layout.cbv_banks,
        extracted.layout.access_flags,
    )
    .map_err(|_| ShaderError::Malformed("failed to rebuild restaged PcProgramLayout"))?;
    extracted.hw_stage = new_hw_stage;
    extracted.stage = new_pc_stage;
    extracted.family = new_family;
    extracted.uses_rect_draw_cbv |= uses_rect_draw_cbv;
    layout.title_constant_slot = extracted.layout.title_constant_slot;
    extracted.layout = layout;
    Ok(extracted)
}

const fn stage_belongs_to_family(stage: PcStage, family: PcPipelineFamily) -> bool {
    match family {
        PcPipelineFamily::Graphics => matches!(stage, PcStage::Vs | PcStage::Ps),
        PcPipelineFamily::Mesh => matches!(stage, PcStage::Ms | PcStage::Ps),
        PcPipelineFamily::Compute | PcPipelineFamily::RayQuery | PcPipelineFamily::RrHelper => {
            matches!(stage, PcStage::Cs)
        }
    }
}

fn admit_into_family(
    extracted: PcExtractedProgram,
    family: PcPipelineFamily,
) -> Result<PcExtractedProgram, ShaderError> {
    if !stage_belongs_to_family(extracted.stage, family) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "linked PC pass: stage does not belong to the pipeline family",
        });
    }
    if extracted.stage == PcStage::Ps && extracted.family != family {
        return restage_extracted(extracted, HwStage::Ps, PcStage::Ps, family, false);
    }
    Ok(extracted)
}

/// Recompute with the same ABI implementation used at link and cache decode.
pub fn recompute_pass_link_hash(layout: &PcPassLayout) -> [u8; 32] {
    layout.recompute_link_hash()
}

/// Finalizes a linked [`PcPassLayout`] **in place** without ever re-linking or
/// re-allocating bindings, array ranges, union slots, or CBV demotions (P1-10).
///
/// Preserves `bindings`, `array_ranges`, `inline_count`, `pass_id_block_dwords`,
/// and `pass_id_block_rows` bit-for-bit verbatim, updating ONLY `access_flags`,
/// `access_summary`, unioned `cbv_banks`, and the recomputed `link_hash`.
fn finalize_pass_layout_in_place(
    pass_layout: &PcPassLayout,
    add_flags: PcAccessFlags,
    add_cbv_banks: [PcCbvBankSpan; PcCbvBank::COUNT],
) -> Result<PcPassLayout, ShaderError> {
    let mut out = pass_layout.clone();
    let mut changed = false;

    let merged_flags = out.access_flags.union(add_flags);
    if merged_flags != out.access_flags {
        out.access_flags = merged_flags;
        out.access_summary = PcPassAccessSummary::from_flags(merged_flags);
        changed = true;
    }

    for (idx, span) in add_cbv_banks.into_iter().enumerate() {
        if span.byte_len == 0 {
            continue;
        }
        let merged = out.cbv_banks[idx]
            .union(span)
            .map_err(|_| ShaderError::Malformed("failed to union finalized CBV bank span"))?;
        if merged != out.cbv_banks[idx] {
            out.cbv_banks[idx] = merged;
            changed = true;
        }
    }

    if changed {
        out.link_hash = recompute_pass_link_hash(&out);
    }
    Ok(out)
}

/// Derives a validated single-stage [`PcStageCbvPlan`] reconciled against a
/// pre-linked single-stage [`PcPassLayout`] (e.g. single-stage CS or 5-hash RR
/// union schema).
fn single_stage_cbv_plan_from_layout(
    extracted: &PcExtractedProgram,
    pass_layout: &PcPassLayout,
) -> Result<PcStageCbvPlan, ShaderError> {
    if pass_layout.stages.len() != 1 || pass_layout.stages[0] != extracted.stage {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "multi-stage prelinked translation requires PcLinkedPassPlan via translate_pc_with_linked_plan",
        });
    }
    let b2_span = pass_layout.cbv_bank(PcCbvBank::PassB2);
    let pass_cbv_base_dword = if b2_span.byte_len > 0 {
        b2_span.byte_offset / 4
    } else {
        0
    };
    let pass_cbv_limit_dwords = (PC_CBV_MAX_BYTES / 4).saturating_sub(pass_cbv_base_dword);
    let mut cbv_assignments = BTreeMap::new();
    let mut demoted_sources = BTreeMap::new();

    for (&src, &assign) in &extracted.cbv_assignments {
        if matches!(src, PcCbvSourceKey::PassUserData) {
            cbv_assignments.insert(
                src,
                PcCbvBankAssignment {
                    byte_offset: pass_cbv_base_dword.saturating_mul(4),
                    ..assign
                },
            );
            continue;
        }
        if let PcCbvSourceKey::TableCbv { table_slot, entry_idx } = src
            && pass_layout.inline_cbvs.iter().any(|span| span.source() == (table_slot, entry_idx))
        {
            continue;
        }
        if pass_layout.cbv_bank(assign.bank).byte_len > 0 {
            cbv_assignments.insert(src, assign);
        } else {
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
        }
    }

    for span in &pass_layout.cbv_banks {
        let Some(p) = span.promotion else { continue };
        let source = PcCbvSourceKey::TableCbv { table_slot: p.table_slot, entry_idx: p.entry_idx };
        if !extracted.promo_cbvs.iter().any(|cb| cb.table_slot == p.table_slot
            && cb.entry_idx == p.entry_idx && cb.max_bytes <= p.reach)
        {
            return Err(ShaderError::Malformed("prelinked promotion does not cover the source"));
        }
        cbv_assignments.insert(source, PcCbvBankAssignment {
            source, bank: span.bank, byte_offset: 0, byte_len: span.byte_len,
            shared_producer_id: Some(super::pc_layout::table_cbv_producer_id(p.table_slot, p.entry_idx)),
        });
    }

    Ok(PcStageCbvPlan {
        stage: extracted.stage,
        pass_cbv_base_dword,
        pass_cbv_limit_dwords,
        cbv_assignments,
        demoted_sources,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_pc_plan(
    container_bytes: &[u8],
    extracted: PcExtractedProgram,
    pass_layout: PcPassLayout,
    host_shader: super::HostShader,
    finished_state: PcLowerState,
    rect_kind: PcRectKind,
    rect_mesh: bool,
    wave_size: Option<u32>,
) -> Result<PcTranslatePlan, ShaderError> {
    let audit = verify_pc_dxil_bindings(&host_shader.dxil).map_err(|_reason| {
        ShaderError::Malformed("emitted PC DXIL failed universal 48-DWORD root binding audit")
    })?;

    if let Some(record) = pass_layout.draw_record
        && (pass_layout.family != PcPipelineFamily::Mesh || record.stride_bytes == 0
            || record.stride_bytes > PC_CBV_MAX_BYTES || record.stride_bytes != 16 * pass_layout.pass_id_block_rows)
    {
        return Err(ShaderError::Malformed("invalid indexed mesh CBV extent"));
    }
    pass_layout.validate_inline_cbvs()
        .map_err(|_| ShaderError::Malformed("invalid inlined mesh constant rows"))?;
    for b in &audit.bindings {
        if b.kind == 2 && b.space == 0 && b.lower_bound >= 7
            && !finished_state.cbv_assignments.values().any(|a| a.bank.shader_register() == b.lower_bound)
        {
            return Err(ShaderError::Malformed("unassigned promoted DXIL register"));
        }
    }

    // P1-10: Merge extraction-time flags, lowering-time flags, post-opt scanned
    // DXIL flags, and audited PSV0 NVAPI usage, then publish finalized stage +
    // pass layouts with matching `access_flags`, `access_summary`, and `link_hash`.
    let mut final_stage_flags = extracted
        .layout
        .access_flags
        .union(finished_state.access_flags);
    if audit.uses_nvapi_op98 {
        final_stage_flags = final_stage_flags.union(PcAccessFlags::USES_NVAPI_OP98);
    }

    let mut final_stage_banks = larp_shader_abi::pc::empty_cbv_banks();
    for assign in finished_state.cbv_assignments.values() {
        let mut span = PcCbvBankSpan::new(assign.bank, assign.byte_offset, assign.byte_len)
            .map_err(|_| ShaderError::Malformed("finalized PC CBV bank span invalid"))?;
        let linked = pass_layout.cbv_bank(assign.bank);
        if let Some(p) = linked.promotion {
            if assign.source != (PcCbvSourceKey::TableCbv { table_slot: p.table_slot, entry_idx: p.entry_idx })
                || p.stages & (1 << extracted.stage as u8) == 0 || assign.byte_offset != 0
                || assign.byte_len > linked.byte_len
            {
                return Err(ShaderError::Malformed("promoted bank disagrees with its pass"));
            }
            // Another consumer may reach into a later 256-byte page.
            span = linked;
        }
        final_stage_banks[assign.bank.as_usize()] = final_stage_banks[assign.bank.as_usize()]
            .union(span)
            .map_err(|_| ShaderError::Malformed("failed to union finalized stage CBV bank"))?;
    }
    if !finished_state.pass_cbv_words.is_empty() {
        let base_bytes = finished_state.pass_cbv_base_dword.saturating_mul(4);
        let len_bytes = (finished_state.pass_cbv_words.len() as u32)
            .saturating_mul(4)
            .next_multiple_of(PC_CBV_ALIGNMENT_BYTES)
            .max(PC_CBV_ALIGNMENT_BYTES);
        let b2_span = PcCbvBankSpan::new(PcCbvBank::PassB2, base_bytes, len_bytes)
            .map_err(|_| ShaderError::Malformed("finalized b2 pass CBV span invalid"))?;
        final_stage_banks[PcCbvBank::PassB2.as_usize()] =
            final_stage_banks[PcCbvBank::PassB2.as_usize()]
                .union(b2_span)
                .map_err(|_| ShaderError::Malformed("failed to union finalized b2 span"))?;
    }

    let final_stage = extracted.stage;
    let final_family = pass_layout.family;

    // P1-10: NEVER discard union slots or link-created CBV demotions by rebuilding
    // from stage-local extracted specs! Update `pass_layout` in place (preserving
    // `bindings`, `array_ranges`, `inline_count`, and `pass_id_block_dwords` verbatim),
    // and derive `final_program_layout` from the actual linked stage bindings.
    let final_pass_layout =
        finalize_pass_layout_in_place(&pass_layout, final_stage_flags, final_stage_banks)?;

    let linked_stage_specs: Vec<PcBindingSpec> = final_pass_layout
        .bindings
        .iter()
        .filter(|b| b.stages.contains(&final_stage))
        .map(|b| PcBindingSpec {
            semantic_id: b.key.semantic_id,
            array_element: b.key.array_element,
            producer_id: b.key.producer_id,
            access: b.key.access,
            shape: b.key.shape,
            comp_type: b.key.comp_type,
            comp_count: b.key.comp_count,
            stride: b.key.stride,
            comparison: b.key.comparison,
            statically_addressed: b.key.statically_addressed,
            metadata: b.key.metadata,
        })
        .collect();
    let mut final_program_layout = PcProgramLayout::build_with_manifest(
        final_family,
        final_stage,
        final_pass_layout.variant,
        linked_stage_specs,
        final_stage_banks,
        final_stage_flags,
    )
    .map_err(|_| ShaderError::Malformed("failed to build finalized PcProgramLayout"))?;

    final_program_layout.title_constant_slot = extracted.layout.title_constant_slot;
    let mut source_bindings = Vec::new();
    let mut emitted_sources = BTreeSet::new();
    for &source in extracted.sources.keys() {
        let sem = finished_state.resolved_semantic_id(source);
        let array_range = final_pass_layout.array_range_for(final_stage, sem).cloned();
        let location = if let Some(ref range) = array_range {
            PcBindingLocation::PassIdBlock(range.base)
        } else if !finished_state.mismatched_sources.contains(&source)
            && let Some(loc) = final_pass_layout.location_for(final_stage, sem, 0)
        {
            loc
        } else {
            continue;
        };
        let metadata = if let Some(ref range) = array_range {
            range.metadata
        } else {
            final_pass_layout
                .metadata_for(final_stage, sem, 0)
                .unwrap_or(PcBindingMetadata::EMPTY)
        };
        emitted_sources.insert(source);
        source_bindings.push(PcResolvedSourceBinding {
            source,
            semantic_id: sem,
            location,
            metadata,
            array_range,
        });
    }
    for &demoted_key in finished_state.demoted_sources.values() {
        if !emitted_sources.insert(demoted_key) {
            continue;
        }
        let sem = finished_state.resolved_semantic_id(demoted_key);
        if let Some(loc) = final_pass_layout.location_for(final_stage, sem, 0) {
            let metadata = final_pass_layout
                .metadata_for(final_stage, sem, 0)
                .unwrap_or(PcBindingMetadata::EMPTY);
            source_bindings.push(PcResolvedSourceBinding {
                source: demoted_key,
                semantic_id: sem,
                location: loc,
                metadata,
                array_range: None,
            });
        }
    }

    let static_sampler_indices: Vec<u32> = host_shader
        .static_samplers
        .iter()
        .filter_map(|s| s.title_index())
        .collect();
    let access_flags = final_pass_layout.access_flags;
    let access_summary = final_pass_layout.access_summary;
    let root_blob_sha256 = universal_pc_root_blob_sha256();
    let rules_digest = super::rules_for(container_bytes);
    let mut static_views: Vec<_> = host_shader.static_views.iter().map(|view| {
        let source = finished_state.static_table_source_key(view.table_slot, view.entry_idx, false, view.shape == 11);
        let slot = view.reg + if view.uav { PC_STATIC_VIEW_SRVS as u8 } else { 0 };
        PcStaticView { slot, raw: view.shape == 11, semantic_id: finished_state.resolved_semantic_id(source) }
    }).collect();
    static_views.sort_unstable();
    if audit.bindings.iter().filter(|b| b.space == PC_STATIC_VIEW_SPACE).any(|b| {
        !pc_static_view_slot(b.kind, b.lower_bound, b.upper_bound)
            .is_some_and(|slot| static_views.iter().any(|view| view.slot == slot && view.raw == (b.kind == 4)))
    }) {
        return Err(ShaderError::Malformed("unassigned static DXIL descriptor"));
    }
    let raw_srv_min: Vec<_> = finished_state.raw_srv_min.into_iter().collect();
    let pc_cache_digest = compute_pc_cache_digest(
        extracted.shader_hash,
        final_stage,
        final_pass_layout.family,
        rect_kind,
        &final_pass_layout,
        &root_blob_sha256,
        &rules_digest,
        &raw_srv_min,
        &finished_state.bank_reads,
        &static_views,
    );

    Ok(PcTranslatePlan {
        stage: host_shader.stage,
        pc_stage: final_stage,
        family: final_pass_layout.family,
        variant: final_pass_layout.variant,
        shader_hash: extracted.shader_hash,
        dxil: host_shader.dxil,
        program_layout: final_program_layout,
        pass_layout: final_pass_layout,
        source_bindings,
        pass_cbv_words: finished_state.pass_cbv_words,
        cbv_bank_assignments: finished_state.cbv_assignments.into_values().collect(),
        static_sampler_indices,
        access_flags,
        access_summary,
        uniformity: finished_state.uniformity,
        rect_mesh,
        wave_size,
        store_provenance: host_shader.store_provenance,
        static_views,
        bank_reads: finished_state.bank_reads,
        constant_reads: host_shader.constant_reads,
        keyed_constant_reads: finished_state.keyed_constant_reads.into_iter()
            .map(|(source, (end, computed))| (source, end, computed)).collect(),
        raw_srv_min,
        raw_srv_zero_tail: finished_state.raw_srv_zero_tail.into_iter().collect(),
        root_blob_sha256,
        pc_cache_digest,
    })
}

/// Translates a single console shader container directly into a Phase 2 Native
/// PC SM 6.6 Bindless DXIL container targeting the universal 48-DWORD root.
pub fn translate_pc(container_bytes: &[u8]) -> Result<PcTranslatePlan, ShaderError> {
    let extracted = extract_pc_program(container_bytes, 0)?;
    let linked = link_pc_pass_with_cbv_plan(extracted.family, 0, &[&extracted])
        .map_err(|_| ShaderError::Malformed("failed to link single-stage PcPassLayout"))?;
    let stage_cbv = linked
        .stage_plans
        .get(&extracted.stage)
        .ok_or(ShaderError::Malformed("missing stage CBV plan after single-stage link"))?;
    translate_pc_with_extracted(
        container_bytes,
        extracted,
        linked.pass_layout.clone(),
        stage_cbv,
    )
}

/// Translates a single console shader stage against a pre-linked
/// [`PcLinkedPassPlan`] (preserving exact pass-wide disjoint `b2` word offsets,
/// non-aliasing `b0`/`b1`/`b3` banks, and demoted CBV bindings — P1-5).
pub fn translate_pc_with_linked_plan(
    container_bytes: &[u8],
    linked: &PcLinkedPassPlan,
) -> Result<PcTranslatePlan, ShaderError> {
    let extracted = extract_pc_program(container_bytes, linked.pass_layout.variant)?;
    let stage_cbv = linked
        .stage_plans
        .get(&extracted.stage)
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "shader stage missing from prelinked PcLinkedPassPlan",
        })?;
    translate_pc_with_extracted(
        container_bytes,
        extracted,
        linked.pass_layout.clone(),
        stage_cbv,
    )
}

/// Translates a single-stage console shader against a pre-linked single-stage
/// [`PcPassLayout`] (e.g. a 5-hash `rr_raw` union schema).
///
/// Fails closed on multi-stage layouts: callers translating a stage of a
/// multi-stage pass MUST pass the full [`PcLinkedPassPlan`] to
/// [`translate_pc_with_linked_plan`] so per-stage `b2` offsets and CBV bank
/// assignments are never discarded (P1-5).
pub fn translate_pc_with_layout(
    container_bytes: &[u8],
    pass_layout: &PcPassLayout,
) -> Result<PcTranslatePlan, ShaderError> {
    let extracted = extract_pc_program(container_bytes, pass_layout.variant)?;
    let stage_cbv = single_stage_cbv_plan_from_layout(&extracted, pass_layout)?;
    translate_pc_with_extracted(container_bytes, extracted, pass_layout.clone(), &stage_cbv)
}

fn translate_pc_with_extracted(
    container_bytes: &[u8],
    extracted: PcExtractedProgram,
    pass_layout: PcPassLayout,
    stage_cbv: &PcStageCbvPlan,
) -> Result<PcTranslatePlan, ShaderError> {
    let init = PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv);
    let (res, finished) = with_pc_state(init, || super::translate(container_bytes));
    let host_shader = res?;
    let finished_state =
        finished.unwrap_or_else(|| PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv));
    assemble_pc_plan(
        container_bytes,
        extracted,
        pass_layout,
        host_shader,
        finished_state,
        PcRectKind::None,
        false,
        None,
    )
}

/// Extracts and links a multi-stage pipeline (`VS`/`MS` + `PS`, or single `CS`)
/// into one shared [`PcPassLayout`] with pass-wide disjoint `b2` slices and
/// non-aliasing `b0`/`b1`/`b3` CBV assignments, and translates every stage
/// against it.
pub fn translate_pc_linked(
    family: PcPipelineFamily,
    variant: u32,
    stage_containers: &[&[u8]],
) -> Result<(PcPassLayout, Vec<PcTranslatePlan>), ShaderError> {
    let extracted = stage_containers.iter()
        .map(|&bytes| extract_pc_program(bytes, variant))
        .collect::<Result<_, _>>()?;
    translate_pc_extracted(family, variant, stage_containers, extracted)
}

pub fn translate_pc_extracted(
    family: PcPipelineFamily,
    variant: u32,
    stage_containers: &[&[u8]],
    extracted: Vec<PcExtractedProgram>,
) -> Result<(PcPassLayout, Vec<PcTranslatePlan>), ShaderError> {
    let extracted_list = extracted.into_iter()
        .map(|program| admit_into_family(program, family))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&PcExtractedProgram> = extracted_list.iter().collect();
    let linked = link_pc_pass_with_cbv_plan(family, variant, &refs)
        .map_err(|_| ShaderError::Malformed("failed to link multi-stage PcPassLayout"))?;

    let mut plans = Vec::with_capacity(stage_containers.len());
    for (&bytes, extracted) in stage_containers.iter().zip(extracted_list) {
        let stage_cbv = linked
            .stage_plans
            .get(&extracted.stage)
            .ok_or(ShaderError::Malformed("missing linked stage CBV plan"))?;
        plans.push(translate_pc_with_extracted(
            bytes,
            extracted,
            linked.pass_layout.clone(),
            stage_cbv,
        )?);
    }

    let rect_kinds = vec![PcRectKind::None; plans.len()];
    let final_pass_layout =
        finalize_linked_plans(&linked.pass_layout, &mut plans, stage_containers, &rect_kinds)?;
    Ok((final_pass_layout, plans))
}

fn finalize_linked_plans(
    linked_layout: &PcPassLayout,
    plans: &mut [PcTranslatePlan],
    stage_containers: &[&[u8]],
    rect_kinds: &[PcRectKind],
) -> Result<PcPassLayout, ShaderError> {
    // P1-10: Finalize the shared linked pass layout IN PLACE without re-linking
    // from stage-local specs so every binding, array range, union slot, and CBV
    // demotion offset stays 100% bit-identical to what the emitted DXIL reads!
    let mut merged_flags = linked_layout.access_flags;
    let mut merged_banks = empty_cbv_banks();
    for plan in plans.iter() {
        merged_flags = merged_flags.union(plan.pass_layout.access_flags);
        for (i, span) in plan.pass_layout.cbv_banks.into_iter().enumerate() {
            if span.byte_len > 0 {
                merged_banks[i] = merged_banks[i]
                    .union(span)
                    .map_err(|_| ShaderError::Malformed("failed to union finalized multi-stage CBV bank"))?;
            }
        }
    }
    let final_pass_layout = finalize_pass_layout_in_place(linked_layout, merged_flags, merged_banks)?;

    for ((plan, &bytes), &rect_kind) in plans.iter_mut().zip(stage_containers.iter()).zip(rect_kinds) {
        if plan.pass_layout.link_hash != final_pass_layout.link_hash {
            let rules_digest = super::rules_for(bytes);
            plan.pass_layout = final_pass_layout.clone();
            plan.access_flags = final_pass_layout.access_flags;
            plan.access_summary = final_pass_layout.access_summary;
            plan.pc_cache_digest = compute_pc_cache_digest(
                plan.shader_hash,
                plan.pc_stage,
                final_pass_layout.family,
                rect_kind,
                &final_pass_layout,
                &plan.root_blob_sha256,
                &rules_digest,
                &plan.raw_srv_min,
                &plan.bank_reads,
                &plan.static_views,
            );
        }
    }
    Ok(final_pass_layout)
}

fn checked_rect_ps_hash(ps_dxil: Option<&[u8]>, mode: RectTransform) -> Result<u64, ShaderError> {
    let ps_info = rect::inspect_ps_for_rect(ps_dxil)?;
    if ps_info.wants_barycentrics {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "zero-GS rect: pixel shader requires barycentrics or AttributeAtVertex",
        });
    }
    if mode == RectTransform::ExpandTriangles && ps_info.wants_prim_id {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "zero-GS rect expand-vs: pixel shader requires SV_PrimitiveID",
        });
    }
    Ok(ps_info.cache_hash())
}

fn extract_linked_ps(
    ps_container: Option<&[u8]>,
    family: PcPipelineFamily,
) -> Result<Option<PcExtractedProgram>, ShaderError> {
    let Some(bytes) = ps_container else {
        return Ok(None);
    };
    let ps = extract_pc_program(bytes, 0)?;
    if ps.stage != PcStage::Ps {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "linked zero-GS rect: second stage is not a pixel shader",
        });
    }
    admit_into_family(ps, family).map(Some)
}

fn translate_linked_ps(
    ps_container: Option<&[u8]>,
    ps: Option<PcExtractedProgram>,
    linked: &PcLinkedPassPlan,
) -> Result<Option<PcTranslatePlan>, ShaderError> {
    let (Some(bytes), Some(ps)) = (ps_container, ps) else {
        return Ok(None);
    };
    let stage_cbv = linked
        .stage_plans
        .get(&PcStage::Ps)
        .ok_or(ShaderError::Malformed("missing linked rect PS CBV plan"))?;
    translate_pc_with_extracted(bytes, ps, linked.pass_layout.clone(), stage_cbv).map(Some)
}

fn finish_linked_rect(
    linked: &PcLinkedPassPlan,
    first: (PcTranslatePlan, PcRectKind, &[u8]),
    ps: Option<(PcTranslatePlan, &[u8])>,
) -> Result<(PcPassLayout, Vec<PcTranslatePlan>), ShaderError> {
    let (first_plan, first_kind, first_bytes) = first;
    let mut plans = vec![first_plan];
    let mut kinds = vec![first_kind];
    let mut containers = vec![first_bytes];
    if let Some((ps_plan, ps_bytes)) = ps {
        plans.push(ps_plan);
        kinds.push(PcRectKind::None);
        containers.push(ps_bytes);
    }
    let layout = finalize_linked_plans(&linked.pass_layout, &mut plans, &containers, &kinds)?;
    Ok((layout, plans))
}

/// Links a zero-GS rectangle-list first stage (`ms_6_6` for [`RectTransform::MeshShader`],
/// `vs_6_6` for [`RectTransform::ExpandTriangles`]) with its optional pixel shader under one
/// shared [`PcPassLayout`] that carries the Ordinal-7 rect draw constants.
pub fn translate_pc_linked_rect_list(
    vs_container: &[u8],
    ps_container: Option<&[u8]>,
    mode: RectTransform,
) -> Result<(PcPassLayout, Vec<PcTranslatePlan>), ShaderError> {
    let (hw_stage, stage, family) = match mode {
        RectTransform::MeshShader => (HwStage::Ms, PcStage::Ms, PcPipelineFamily::Mesh),
        RectTransform::ExpandTriangles => (HwStage::Vs, PcStage::Vs, PcPipelineFamily::Graphics),
    };
    let first = restage_extracted(extract_pc_program(vs_container, 0)?, hw_stage, stage, family, true)?;
    let ps = extract_linked_ps(ps_container, family)?;
    let mut refs = vec![&first];
    refs.extend(ps.as_ref());
    let linked = link_pc_pass_with_cbv_plan(family, 0, &refs)
        .map_err(|_| ShaderError::Malformed("failed to link zero-GS rect PcPassLayout"))?;
    let ps_plan = translate_linked_ps(ps_container, ps, &linked)?;
    let ps_dxil = ps_plan.as_ref().map(|plan| plan.dxil.as_slice());
    let ps_hash = checked_rect_ps_hash(ps_dxil, mode)?;
    let stage_cbv = linked
        .stage_plans
        .get(&stage)
        .ok_or(ShaderError::Malformed("missing linked rect first-stage CBV plan"))?;
    let init = PcLowerState::new(&first, linked.pass_layout.clone(), stage_cbv);
    let (res, finished) = with_pc_state(init, || super::translate_rect_list(vs_container, ps_dxil, mode));
    let host_shader = res?;
    if host_shader.stage != hw_stage {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "linked zero-GS rect: first stage came back in another hardware stage",
        });
    }
    let finished_state =
        finished.unwrap_or_else(|| PcLowerState::new(&first, linked.pass_layout.clone(), stage_cbv));
    let rect_mesh = mode == RectTransform::MeshShader;
    let rect_kind = if rect_mesh {
        PcRectKind::RectListMesh { ps_hash }
    } else {
        PcRectKind::RectListExpand { ps_hash }
    };
    let first_plan = assemble_pc_plan(
        vs_container,
        first,
        linked.pass_layout.clone(),
        host_shader,
        finished_state,
        rect_kind,
        rect_mesh,
        None,
    )?;
    let ps_pair = ps_plan.zip(ps_container);
    finish_linked_rect(&linked, (first_plan, rect_kind, vs_container), ps_pair)
}

/// Links an `AUTO_ZERO_GS` triangle-list expanded vertex shader (`rect_vs.rs`) with its
/// optional pixel shader under one shared [`PcPassLayout`], returning the expansion plan.
pub fn translate_pc_linked_rect_expanded(
    vs_container: &[u8],
    ps_container: Option<&[u8]>,
) -> Result<(PcPassLayout, Vec<PcTranslatePlan>, super::RectVsPlan), ShaderError> {
    let first = extract_pc_program(vs_container, 0)?;
    if first.stage != PcStage::Vs {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "linked rect-expanded: first stage is not a vertex shader",
        });
    }
    let ps = extract_linked_ps(ps_container, PcPipelineFamily::Graphics)?;
    let mut refs = vec![&first];
    refs.extend(ps.as_ref());
    let linked = link_pc_pass_with_cbv_plan(PcPipelineFamily::Graphics, 0, &refs)
        .map_err(|_| ShaderError::Malformed("failed to link rect-expanded PcPassLayout"))?;
    let ps_plan = translate_linked_ps(ps_container, ps, &linked)?;
    let stage_cbv = linked
        .stage_plans
        .get(&PcStage::Vs)
        .ok_or(ShaderError::Malformed("missing linked rect-expanded VS CBV plan"))?;
    let init = PcLowerState::new(&first, linked.pass_layout.clone(), stage_cbv);
    let (res, finished) = with_pc_state(init, || super::translate_rect_expanded(vs_container));
    let (host_shader, rect_plan) = res?;
    let finished_state =
        finished.unwrap_or_else(|| PcLowerState::new(&first, linked.pass_layout.clone(), stage_cbv));
    let first_plan = assemble_pc_plan(
        vs_container,
        first,
        linked.pass_layout.clone(),
        host_shader,
        finished_state,
        PcRectKind::RectExpanded,
        false,
        None,
    )?;
    let ps_pair = ps_plan.zip(ps_container);
    let (layout, plans) = finish_linked_rect(&linked, (first_plan, PcRectKind::RectExpanded, vs_container), ps_pair)?;
    Ok((layout, plans, rect_plan))
}

/// Pure-native `AUTO_ZERO_GS` rectangle-list translation (`ms_6_6` or `vs_6_6`
/// expansion) targeting the universal 48-DWORD PC root (with `b0 space51` Ordinal 7).
pub fn translate_pc_rect_list(
    vs_container: &[u8],
    ps_dxil: Option<&[u8]>,
    mode: RectTransform,
) -> Result<PcTranslatePlan, ShaderError> {
    let ps_hash = checked_rect_ps_hash(ps_dxil, mode)?;

    // P1-12: Restage rect-mesh outputs to `(PcStage::Ms, PcPipelineFamily::Mesh)`
    // BEFORE linking so `program_layout`, `pass_layout`, and `PcTranslatePlan`
    // match the emitted `ms_6_6` DXIL stage/family identically.
    let raw_extracted = extract_pc_program(vs_container, 0)?;
    let extracted = match mode {
        RectTransform::MeshShader => restage_extracted(
            raw_extracted,
            HwStage::Ms,
            PcStage::Ms,
            PcPipelineFamily::Mesh,
            true,
        )?,
        RectTransform::ExpandTriangles => restage_extracted(
            raw_extracted,
            HwStage::Vs,
            PcStage::Vs,
            PcPipelineFamily::Graphics,
            true,
        )?,
    };
    let linked = link_pc_pass_with_cbv_plan(extracted.family, 0, &[&extracted])
        .map_err(|_| ShaderError::Malformed("failed to link rect PcPassLayout"))?;
    let stage_cbv = linked
        .stage_plans
        .get(&extracted.stage)
        .ok_or(ShaderError::Malformed("missing rect stage CBV plan"))?;
    let pass_layout = linked.pass_layout.clone();
    let init = PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv);
    let (res, finished) = with_pc_state(init, || {
        super::translate_rect_list(vs_container, ps_dxil, mode)
    });
    let host_shader = res?;
    let finished_state =
        finished.unwrap_or_else(|| PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv));
    let rect_mesh = mode == RectTransform::MeshShader && host_shader.stage == HwStage::Ms;
    // Ensure emitted stage/family matches actual `host_shader.stage` even if
    // a future fallback produces `HwStage::Vs`.
    let (final_extracted, final_pass_layout) = if rect_mesh {
        (extracted, pass_layout)
    } else if extracted.stage != PcStage::Vs || extracted.family != PcPipelineFamily::Graphics {
        let re = restage_extracted(
            extracted,
            HwStage::Vs,
            PcStage::Vs,
            PcPipelineFamily::Graphics,
            true,
        )?;
        let pl = link_pc_pass_with_cbv_plan(re.family, 0, &[&re])
            .map_err(|_| ShaderError::Malformed("failed to re-link VS rect PcPassLayout"))?
            .pass_layout;
        (re, pl)
    } else {
        (extracted, pass_layout)
    };
    let rect_kind = if rect_mesh {
        PcRectKind::RectListMesh { ps_hash }
    } else {
        PcRectKind::RectListExpand { ps_hash }
    };
    assemble_pc_plan(
        vs_container,
        final_extracted,
        final_pass_layout,
        host_shader,
        finished_state,
        rect_kind,
        rect_mesh,
        None,
    )
}

/// Pure-native `AUTO_ZERO_GS` (`rect_vs.rs`) triangle-list expansion under the
/// universal 48-DWORD PC root signature.
pub fn translate_pc_rect_expanded(
    vs_container: &[u8],
) -> Result<(PcTranslatePlan, super::RectVsPlan), ShaderError> {
    let extracted = extract_pc_program(vs_container, 0)?;
    let linked = link_pc_pass_with_cbv_plan(extracted.family, 0, &[&extracted])
        .map_err(|_| ShaderError::Malformed("failed to link rect-expanded PcPassLayout"))?;
    let stage_cbv = linked
        .stage_plans
        .get(&extracted.stage)
        .ok_or(ShaderError::Malformed("missing rect-expanded stage CBV plan"))?;
    let pass_layout = linked.pass_layout.clone();
    let init = PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv);
    let (res, finished) = with_pc_state(init, || super::translate_rect_expanded(vs_container));
    let (host_shader, rect_plan) = res?;
    let finished_state =
        finished.unwrap_or_else(|| PcLowerState::new(&extracted, pass_layout.clone(), stage_cbv));
    let plan = assemble_pc_plan(
        vs_container,
        extracted,
        pass_layout,
        host_shader,
        finished_state,
        PcRectKind::RectExpanded,
        false,
        None,
    )?;
    Ok((plan, rect_plan))
}

/// Translates a Beer RR `rr_raw` sibling shader under the universal 48-DWORD PC
/// root, optionally locked to a shared union-schema [`PcPassLayout`].
pub fn translate_pc_rr_raw(
    container_bytes: &[u8],
    raw: RrRaw,
    union_layout: Option<&PcPassLayout>,
) -> Result<PcTranslatePlan, ShaderError> {
    super::by_hash::with_rr_raw(raw, || match union_layout {
        Some(layout) => translate_pc_with_layout(container_bytes, layout),
        None => translate_pc(container_bytes),
    })
}

/// Translates a stripped RR opaque denoiser sibling shader under the universal
/// 48-DWORD PC root, optionally locked to a shared union-schema [`PcPassLayout`].
pub fn translate_pc_rr_stripped(
    container_bytes: &[u8],
    blend: RrRtBlend,
    union_layout: Option<&PcPassLayout>,
) -> Result<PcTranslatePlan, ShaderError> {
    super::by_hash::with_rr_strip(blend, || match union_layout {
        Some(layout) => translate_pc_with_layout(container_bytes, layout),
        None => translate_pc(container_bytes),
    })
}

/// PC-mode quad-mask pixel shader reading `USER_QUAD_MASK` directly from
/// `b4 space0` `D10` (`PC_INLINE_QUAD_MASK_DWORD`, Ordinal 4) instead of legacy
/// `b0 space0` `UserData`.
pub fn quad_mask_ps_pc(first: &[u8]) -> Result<Vec<u8>, ShaderError> {
    use larp_shader_abi::pc::{PC_INLINE_CONST_DWORDS, PC_INLINE_QUAD_MASK_DWORD};

    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => super::host_signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;

    let mut s = shader::Shader::new_pc(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.pc_cbv_handle(4, PC_INLINE_CONST_DWORDS * 4);
    let row = s.m.i32(PC_INLINE_QUAD_MASK_DWORD >> 2);
    let r = s.op(
        b,
        "cbufferLoadLegacy.i32",
        super::bitcode::Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[h, row],
    );
    let mask = s.m.extract(b, r, PC_INLINE_QUAD_MASK_DWORD & 3);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, super::bitcode::Term::Ret);
    let dxil = s.finish();
    if verify_pc_dxil_bindings(&dxil).is_err() {
        return Err(ShaderError::Malformed("quad_mask_ps_pc failed PC binding audit"));
    }
    Ok(dxil)
}

/// Builds a synthetic SM 6.6 PC compute shader exercising all 6 universal CBV
/// slots (`b0..=b14 space0`), all 4 fixed global side slots (`995_903..=995_906`),
/// both diagnostic report slots (`999_996`, `999_997`), NVAPI op98 (`u127 space99`),
/// and low-domain `606_782` / `255` clamp isolation for integration tests.
#[doc(hidden)]
pub fn build_pc_fixed_slots_and_clamps_fixture(
    include_nvapi: bool,
) -> (Vec<u8>, PcUniformityReport) {
    use larp_shader_abi::pc::{
        PC_LEGACY_SAMPLER_CLAMP_SLOT, PC_SLOT_GLOBAL_DIRECTORY_SRV, PC_SLOT_GLOBAL_FAULT_UAV,
        PC_SLOT_GLOBAL_SHIFT_SRV, PC_SLOT_GLOBAL_STRIDE_SRV, PC_SLOT_LEGACY_TITLE_CLAMP_NULL,
    };

    use super::bitcode::{Attr, Bin, Cast, Term};
    use super::shader::Shader;

    let mut s = Shader::new_pc(false);
    s.threads = Some([32, 1, 1]);
    let b = s.entry;
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let zero = s.m.i32(0);
    let undef_i32 = s.m.undef(i32t);
    let align4 = s.m.i32(4);
    let mask1 = s.m.i8(1);

    // Load 1 dword from each universal CBV bank b0..=b14 space0.
    let mut acc = zero;
    for (reg, bytes) in [
        (0u32, 256u32),
        (1, 256),
        (2, 256),
        (3, 256),
        (4, 48),
        (5, 64),
    ] {
        let h = s.pc_cbv_handle(reg, bytes);
        let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, zero]);
        let w = s.m.extract(b, row, 0);
        acc = s.m.bin(b, Bin::Add, acc, w);
    }

    // Read fixed global side SRVs: 995_903 (stride), 995_904 (shift), 995_905 (directory).
    for slot in [
        PC_SLOT_GLOBAL_STRIDE_SRV,
        PC_SLOT_GLOBAL_SHIFT_SRV,
        PC_SLOT_GLOBAL_DIRECTORY_SRV,
    ] {
        let gh = s.pc_global_raw_handle(b, slot, false);
        let r = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[gh, zero, undef_i32, mask1, align4],
        );
        let f = s.m.extract(b, r, 0);
        let bits = s.m.cast(b, Cast::Bitcast, f, i32t);
        acc = s.m.bin(b, Bin::Add, acc, bits);
    }

    // Low-domain legacy clamps: ResourceHeap clamped strictly at 606_782, SamplerHeap strictly at 255.
    let lane = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let raw_idx = s.m.bin(b, Bin::Add, acc, lane);
    let legacy_tex_h = s.heap_handle_clamped(
        b,
        raw_idx,
        false,
        true,
        (2, 0x409),
        Some(PC_SLOT_LEGACY_TITLE_CLAMP_NULL),
    );
    let legacy_samp_h = s.heap_handle_clamped(
        b,
        raw_idx,
        true,
        true,
        (14, 0),
        Some(PC_LEGACY_SAMPLER_CLAMP_SLOT),
    );
    let fzero = s.m.f32(0);
    let fu = s.m.undef(f32t);
    let samp_r = s.op(
        b,
        "sampleLevel.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        62,
        &[legacy_tex_h, legacy_samp_h, fzero, fzero, fu, fu, zero, zero, undef_i32, fzero],
    );
    let samp_f = s.m.extract(b, samp_r, 0);
    let samp_bits = s.m.cast(b, Cast::Bitcast, samp_f, i32t);
    acc = s.m.bin(b, Bin::Add, acc, samp_bits);

    // Fixed global fault UAV 995_906, loop report 999_996, mesh report 999_997.
    let fault_uav = s.pc_global_raw_handle(b, PC_SLOT_GLOBAL_FAULT_UAV, true);
    let void = s.t.void;
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[fault_uav, zero, undef_i32, acc, undef_i32, undef_i32, undef_i32, mask1, align4],
    );
    s.report_loop(b, 0x1234_5678_9abc_def0, 0x40);
    let mesh_uav = s.mesh_report_handle(b);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[mesh_uav, zero, undef_i32, acc, undef_i32, undef_i32, undef_i32, mask1, align4],
    );

    if include_nvapi {
        let (counter, _stores) = s.nvapi_handles();
        let inc = s.m.i8(1);
        let _tok = s.op(b, "bufferUpdateCounter", Attr::NoUnwind, i32t, 70, &[counter, inc]);
    }

    s.m.terminate(b, Term::Ret);
    let mut stores = StoreProvenance::no_stores();
    let mut report = PcUniformityReport::default();
    let mut emitted_flags = PcAccessFlags::NONE;
    let dxil = s.finish_pc(&mut stores, &mut report, &mut emitted_flags);
    (dxil, report)
}

/// Builds a minimal PC compute shader that emits diagnostic `loop_report`
/// (`999_996`) and/or `mesh_report` (`999_997`) UAV writes and returns
/// `(dxil, emitted_access_flags)` for P1-10 verification.
#[doc(hidden)]
pub fn build_pc_diagnostic_uav_flags_fixture(
    emit_loop_report: bool,
    emit_mesh_report: bool,
) -> (Vec<u8>, PcAccessFlags) {
    use super::bitcode::{Attr, Term};
    use super::shader::Shader;

    let mut s = Shader::new_pc(false);
    s.threads = Some([32, 1, 1]);
    let b = s.entry;
    if emit_loop_report {
        s.report_loop(b, 0xabcd_1234_5678_90ef, 0x20);
    }
    if emit_mesh_report {
        let h = s.mesh_report_handle(b);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[h, zero, undef, zero, undef, undef, undef, mask1, align4],
        );
    }
    s.m.terminate(b, Term::Ret);
    let mut stores = StoreProvenance::no_stores();
    let mut report = PcUniformityReport::default();
    let mut emitted_flags = PcAccessFlags::NONE;
    let dxil = s.finish_pc(&mut stores, &mut report, &mut emitted_flags);
    (dxil, emitted_flags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader_abi::pc::{PcInlineCbv, PcProgramLayout};

    fn digest(layout: &PcPassLayout) -> [u8; 32] {
        compute_pc_cache_digest(
            1, PcStage::Ps, PcPipelineFamily::Mesh, PcRectKind::None, layout, &[2; 32], &[3; 32], &[],
            &Default::default(), &[],
        )
    }

    #[test]
    fn every_inlined_row_field_reaches_the_shader_cache_digest() {
        let family = PcPipelineFamily::Mesh;
        let stages = [PcStage::Ms, PcStage::Ps].map(|stage| PcProgramLayout::build(family, stage, 0, vec![]).unwrap());
        let sources = [((1, 7), 1 << PcStage::Ms as u8), ((2, 4), 1 << PcStage::Ps as u8)];
        let rows = sources.into_iter().map(|(source, readers)| (source, (BTreeSet::from([0, 1, 4]), readers))).collect();
        let layout = PcPassLayout::link(family, 0, &stages).unwrap().append_inline_cbvs(&rows).unwrap();
        let mut digests = BTreeSet::from([digest(&layout)]);
        let edits: [fn(&mut PcInlineCbv); 6] = [
            |span| span.table_slot ^= 1,
            |span| span.entry_idx ^= 1,
            |span| span.src_row ^= 1,
            |span| span.rows ^= 1,
            |span| span.dst_row ^= 1,
            |span| span.stages ^= 1 << PcStage::Cs as u8,
        ];
        for at in 0..layout.inline_cbvs.len() {
            for edit in edits {
                let mut changed = layout.clone();
                edit(&mut changed.inline_cbvs[at]);
                assert!(digests.insert(digest(&changed)), "span {at} edit collides");
            }
        }
        for edit in [|l: &mut PcPassLayout| l.draw_record.as_mut().unwrap().inline_first_row ^= 1,
            |l: &mut PcPassLayout| l.draw_record.as_mut().unwrap().inline_rows ^= 1,
            |l: &mut PcPassLayout| l.link_hash[0] ^= 1]
        {
            let mut changed = layout.clone();
            edit(&mut changed);
            assert!(digests.insert(digest(&changed)));
        }
    }
}
