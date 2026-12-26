//! Native PC SM6.6 bindless descriptors and materials: typed handles, a fence-retired view heap and versioned material tables.

mod book;
mod census;
pub(crate) mod direct;
pub(crate) mod dynslot;
pub(crate) mod emit;
mod handle;
mod heap;
mod material;
pub(crate) mod placed;
pub(crate) mod records;
mod sampler;
pub(crate) mod watch;

#[cfg(test)]
mod tests;

pub use book::{MaterialBook, MaterialKey, RecordRow, bound_material, material_bound, material_destroyed};
pub use census::{CensusError, TITLE_RECORD_BYTES, TitleViewCensus, publish_title_census, title_census};
pub use dynslot::{
    SLOT_CONSTANT, SLOT_NO_WINDOW, SLOT_RAW, SLOT_TAG, SLOT_TEXEL_SHIFT, SLOT_WINDOWS, count_slot_writes, count_tail_windows, use_tail_proof, use_tail_validation,
};
pub use handle::{
    CB_SLICE_ALIGNMENT, CB_SLICE_MAX_BYTES, DEFAULT_BLOCK, FALLBACK_SLOTS, HandleError, INVALID_NULL_SRV,
    LOOP_REPORT_UAV, MAX_VIEW_ID, MESH_REPORT_UAV, NVAPI_OP98_MARKER_UAV, NullRole, PHYSICAL_END_CLAMP_NULL,
    PORTABLE_VIEWS, PcCbSlice, PcCutMode, PcFallbackClass, PcSamplerId, PcSamplerSlotRole, PcSlotRole, PcViewClass,
    PcViewHandle, ResourceId, ResourceIds, SAMPLER_POOL_END, SAMPLER_POOL_START, SAMPLER_SLOTS, TYPED_DEFAULTS_START,
    TypedNullEntry, TypedNullTable, ViewKind, ViewShape, persistent_pool, sampler_pool,
};
pub(crate) use heap::DirectSlotBatch;
pub use heap::{
    HeapConfig, HeapError, HeapLayout, HeapSlots, HeapStats, LiveList, LiveTracker, PcDescriptorHeap, QueueFences,
    Reclaimed, ResourceDeps, ResourceState, RetireEntry, RetireTicket, RotateError, SlotMagazine, TransientLease,
    TransientRing, TransientStats, ViewMeta,
};
pub use material::{
    MaterialBlock, MaterialError, MaterialId, MaterialSlotBinding, MaterialStats, MaterialVersion, PcMaterialListSnapshot,
    PcMaterialSnapshot, PcMaterialTable, ViewId, ViewUpdate,
};
pub use records::{PcListRecords, PcMaterialRecord, PcMaterialRecords, RecordRoom};
pub use sampler::{PcSamplerDesc, SamplerError, PcSamplerHeap};

use std::sync::OnceLock;

pub fn report_exit() {
    records::report_exit();
}

/// The first DWORD of a table entry that names a view record of the title's view heap by its index, in the second,
/// instead of holding a copy of it. The third to fifth hold the address and generation of the material it was filled
/// for, zero for none. The last three sign the whole table's references, zero for unsigned.
pub const TABLE_REFERENCE_TAG: u32 = u32::from_le_bytes(*b"vREF");

/// The address of view record `index` of the title's view heap, for an index the census counted.
pub fn title_record(index: u32) -> Option<u64> {
    let (census, records) = title_census()?;
    (index < records).then(|| census.heap_base + u64::from(index) * TITLE_RECORD_BYTES)
}

/// Whether the title's table fills sign the references they write, so a material's draws can be bound by its tables'
/// signs instead of the records those name.
pub fn signs_tables() -> bool {
    identity_mode() && crate::perf_flags::pc_material_cut3()
}

/// Whether the title's buffer slot writers leave records of the bytes they name ([`SLOT_TAG`]) in place of console
/// views (`LARP_PC_DYNSLOTS`), which only the title-index heap reads.
pub fn dynslots() -> bool {
    identity_mode() && crate::perf_flags::pc_dynslots()
}

pub fn native_emit() -> bool {
    identity_mode() && crate::perf_flags::pc_native_emit()
}

pub fn cut_mode() -> Option<PcCutMode> {
    static MODE: OnceLock<Option<PcCutMode>> = OnceLock::new();
    let mode = *MODE.get_or_init(|| parse_cut_mode(std::env::var("LARP_PC_BINDLESS").ok().as_deref()));
    census::sized(mode?, census::published())
}

/// Whether this process mirrors the title's view heap slot for slot, or would once the title has made it.
pub fn identity_mode() -> bool {
    matches!(cut_mode(), Some(PcCutMode::Identity { .. }))
}

pub fn parse_cut_mode(value: Option<&str>) -> Option<PcCutMode> {
    match value.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
        Some("cut1" | "cut2") => Some(PcCutMode::Cuts1To2),
        Some("cut3") => Some(PcCutMode::Cut3Final),
        Some("0" | "off" | "false" | "no") => None,
        _ => Some(PcCutMode::Identity { title_records: 0 }),
    }
}
