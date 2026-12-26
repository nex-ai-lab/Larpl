use std::hash::BuildHasher;
use std::fmt;
use std::sync::{Mutex, PoisonError, Weak};

use larp_shader_abi::pc::{
    PC_INLINE_CONST_DWORDS, PC_INLINE_QUAD_MASK_DWORD, PC_SAMPLER_HEAP_CAPACITY,
    PC_SLOT_NVAPI_OP98_MARKER_UAV, PcBindingLocation, PcBindingSourceDesc, PcCbvBank, PcCbvBankSource, PcComponentType,
    PcPassBinding, PcPassCbvWordDesc, PcPassCbvWordKind, PcResourceShape, PcRootOrdinal,
};
use larp_shader::emit::StoreProvenance;

use super::*;
use crate::descriptor::host::{
    HostHeap, IdentityHeap, ListSlots, PcView, PlacedSrv, RAW_MISSES, RecordRead, SIDE_SHIFT, SIDE_STRIDE, TitleCbv,
    buffer_copy, typed_buffer_stride,
};
use crate::descriptor::{REFERENCE_TAG, VIEW_TAG};
use crate::heapfeed::StoreWriter;
use crate::host::FastMap;
use crate::pc_bindless::direct::{BlockWords, DirectBinding, TableSign};
use crate::pc_bindless::dynslot::{SLOT_NO_WINDOW, SLOT_TAG, SLOT_WINDOWS, Slot};
use crate::pc_bindless::{
    MaterialKey, MaterialVersion, PcListRecords, PcMaterialRecord, PcViewHandle, RecordRoom, RecordRow, TITLE_RECORD_BYTES,
    ViewKind,
};
use crate::host::RecordPart;
use crate::pipeline::pc_root::{InlineCopy, InlineSource, PcPackPlan, PcPassPipelineMeta, RawReadPolicy};
use crate::shadow::{FedSpan, Found};

mod direct;
mod native;
pub(super) use native::MeshRunStats;
pub(super) mod telemetry;
mod verify;
#[cfg(all(test, feature = "runtime-shader-compiler"))]
mod tests;

use super::mesh_batch::INLINE_COUNTS;
use crate::pc_bindless::emit::{Fact, Fallback};
use telemetry::{CbvSource, CopySite, Failure, Site};
use direct::{ListRecordSpan, MAT_COUNTS, Quiet, SlotUse, Used, UsedRoom, Wanted};
pub(crate) use native::{FLUSH_WORDS as NATIVE_FLUSH_WORDS, FrozenTables, NativeState, native_free_horizon, native_free_ticket, native_view_tracker};

const INLINE_WORDS: usize = PC_INLINE_CONST_DWORDS as usize;
const PC_HEAP: u64 = 1 << 63;
const RAW_VIEW_MAX: u64 = 512 << 20;
const ROOT_VIEW: u64 = 1 << 63;
const TYPED_VIEW: u64 = 1 << 62;
const ROOT_BLOCK_BYTES: u32 = 1 << 16;
const USED_ROOMS: usize = 1024;
const KNOWN_DIRECTS: usize = 4096;
const MOVES_PER_LIST: u32 = 2;
const ROWS: usize = 32;
const ROWS_PER_KEY: usize = 4;
const FED_SPANS: usize = 4;
const STORE_BIAS_MAX: u32 = 15;

static WORK: [AtomicU64; WORK_COUNTS] = [const { AtomicU64::new(0) }; WORK_COUNTS];
const PACK_HIT: usize = 0;
const PACK_MISS: usize = 1;
const RAW_HIT: usize = 2;
const RAW_CREATE: usize = 3;
const HOLD_DEDUPE: usize = 4;
const HOLD_ADDREF: usize = 5;
const ROOT_SKIP: usize = 6;
const SEEN_HIT: usize = 7;
const SEEN_MISS: usize = 8;
const WORDS_SKIPPED: usize = 9;
const WORDS_WRITTEN: usize = 10;
const RAW_PERSISTENT: usize = 11;
const RAW_MISS: usize = 12;
const ROW_MISS: usize = RAW_MISS + RAW_MISSES;
const ZERO_ARC_VIEW: usize = ROW_MISS + 6;
const ZERO_ARC_MIRROR_REUSE: usize = ZERO_ARC_VIEW + 1;
const ZERO_ARC_MISMATCH: usize = ZERO_ARC_MIRROR_REUSE + 1;
const KNOWN_DIRECT_HIT: usize = ZERO_ARC_MISMATCH + 1;
const KNOWN_DIRECT_STALE: usize = KNOWN_DIRECT_HIT + 1;
const KNOWN_DIRECT_MISS: usize = KNOWN_DIRECT_STALE + 1;
const LIST_RECORD_HIT: usize = KNOWN_DIRECT_MISS + 1;
const LIST_RECORD_NEW: usize = LIST_RECORD_HIT + 1;
const FED_REBIND_HIT: usize = LIST_RECORD_NEW + 1;
const FED_REBIND_MISS: usize = FED_REBIND_HIT + 1;
const PLACED_SRV_HIT: usize = FED_REBIND_MISS + 1;
const PLACED_SRV_MISS: usize = PLACED_SRV_HIT + 1;
const SLOT_FED: usize = PLACED_SRV_MISS + 1;
const SLOT_NONFED: usize = SLOT_FED + 1;
const SLOT_BIASED: usize = SLOT_NONFED + 1;
const SLOT_EXACT: usize = SLOT_BIASED + 1;
const SLOT_MEASURED: usize = SLOT_EXACT + 1;
const SLOT_UNCLAMPED: usize = SLOT_MEASURED + 1;
const SLOT_WINDOW_SRV: usize = SLOT_UNCLAMPED + 1;
const VIEW_CACHE: usize = SLOT_WINDOW_SRV + 1;
const PADDED_CPU: usize = VIEW_CACHE + 2;
const PADDED_GPU: usize = PADDED_CPU + 1;
const PADDED_MISS: usize = PADDED_GPU + 1;
const SHORT_SRV_EXACT: usize = PADDED_MISS + PADDED_MISSES;
const Z1_OWNED_TAIL: usize = SHORT_SRV_EXACT + 1;
const Z1_PUBLISHED_EXACT: usize = Z1_OWNED_TAIL + 1;
const Z1_TRANSIENT_CREATES: usize = Z1_PUBLISHED_EXACT + 1;
const SHORT_SRV_KEPT: usize = Z1_TRANSIENT_CREATES + 1;
const COPY_CONFIRMED: usize = SHORT_SRV_KEPT + 1;
const RAW_NULL: usize = COPY_CONFIRMED + 1;
const NULL_NO_RECORD: usize = RAW_NULL + 1;
const NULL_ENDED_TAIL: usize = NULL_NO_RECORD + 1;
const NULL_ENDED_VIEW: usize = NULL_ENDED_TAIL + 1;
const WORK_COUNTS: usize = NULL_ENDED_VIEW + 1;
const PADDED_MISSES: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InPlaceMiss {
    Align,
    Short,
    Reach,
}

impl InPlaceMiss {
    fn of(gpu: u64, block: u64, needed: u64, left: u64, reach: u64) -> Option<Self> {
        if !gpu.is_multiple_of(256) {
            Some(Self::Align)
        } else if block < needed {
            Some(Self::Short)
        } else {
            (left < reach).then_some(Self::Reach)
        }
    }
}

#[derive(Clone, Copy)]
struct Work([u64; WORK_COUNTS]);

impl Default for Work {
    fn default() -> Self {
        Self([0; WORK_COUNTS])
    }
}

impl std::ops::Deref for Work {
    type Target = [u64; WORK_COUNTS];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Work {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowMiss {
    NoRow,
    Table,
    View,
    Pipeline,
    Constants,
    Stamp,
}

static B4_B5_PASSES: AtomicU64 = AtomicU64::new(0);
static MATERIAL_RECORD_PASSES: AtomicU64 = AtomicU64::new(0);
static B4_B5_OVERFLOW_PASSES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_pc_pass_placement(meta: &PcPassPipelineMeta) {
    use larp_shader_abi::pc::{PcHybridB4B5, PcPipelineFamily, pc_hybrid_b4b5};
    if !matches!(meta.family, PcPipelineFamily::Graphics | PcPipelineFamily::Mesh) || meta.bindings.is_empty() {
        return;
    }
    let counter = if meta.material.payload_dwords == 0 {
        &B4_B5_PASSES
    } else if pc_hybrid_b4b5() == PcHybridB4B5::All {
        &B4_B5_OVERFLOW_PASSES
    } else {
        &MATERIAL_RECORD_PASSES
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

static PC_DRAWS: AtomicU64 = AtomicU64::new(0);
static LEGACY_FALLBACK_DRAWS: AtomicU64 = AtomicU64::new(0);
static REJECTS: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches so far through the PC path, through the legacy pipelines kept for passes without a PC build,
/// and refused.
pub(crate) fn pc_counts() -> [u64; 3] {
    [&PC_DRAWS, &LEGACY_FALLBACK_DRAWS, &REJECTS].map(|count| count.load(Ordering::Relaxed))
}

pub(crate) fn log_pc_counts() {
    crate::pc_bindless::emit::log_counts();
    telemetry::log();
    if crate::pc_bindless::identity_mode() {
        let [pc_draws, legacy_fallback_draws, rejects] = pc_counts();
        let [pc_pack_hits, pc_pack_misses, pc_raw_srv_cache_hits, pc_raw_srv_creates,
            pc_hold_dedupes, pc_hold_addrefs, pc_root_sets_skipped, pc_seen_content_hits, pc_seen_content_misses,
            pc_slot_words_skipped, pc_slot_words_written, raw_persistent_hits, raw_miss_offset, raw_miss_evict,
            raw_miss_serial, miss_no_pkt, miss_table, miss_view, miss_pso, miss_const, miss_stamp,
            zero_arc_view_hits, zero_arc_mirror_reuses, zero_arc_mismatches,
            known_direct_hits, known_direct_stale, known_direct_misses, list_record_hits, list_record_new,
            fed_rebind_hits, fed_rebind_misses, placed_srv_hits, placed_srv_misses, dynslots_fed_window_hits,
            dynslots_nonfed_fallbacks, dynslots_biased_hits, dynslots_exact_views, dynslots_measured_views,
            dynslots_unclamped_srv_exact, dynslots_window_srvs, view_cache_hits, view_cache_misses,
            pc_padded_cbv_cpu_copies, pc_padded_cbv_gpu_copies, pc_padded_cbv_align, pc_padded_cbv_short,
            pc_padded_cbv_reach, short_srv_exact_view_fallbacks, z1_owned_tail_hits, z1_published_exact_hits, z1_transient_creates, short_srv_persistent_views, copies_confirmed,
            raw_null_reads, null_no_record, null_ended_tail, null_ended_view] =
            WORK.each_ref().map(|counter| counter.load(Ordering::Relaxed));
        tracing::info!(pc_pack_hits, pc_pack_misses, pc_raw_srv_cache_hits, pc_raw_srv_creates,
            pc_hold_dedupes, pc_hold_addrefs, pc_root_sets_skipped, "pc bindless: recorder totals");
        tracing::info!(miss_no_pkt, miss_table, miss_view, miss_pso, miss_const, miss_stamp,
            pc_seen_content_hits, pc_seen_content_misses, "pc bindless: pack misses");
        tracing::info!(pc_slot_words_skipped, pc_slot_words_written, raw_persistent_hits, raw_miss_offset,
            raw_miss_evict, raw_miss_serial, "pc bindless: view writes");
        tracing::info!(zero_arc_view_hits, zero_arc_mirror_reuses, zero_arc_mismatches, "pc bindless: inline views");
        tracing::info!(known_direct_hits, known_direct_stale, known_direct_misses, list_record_hits, list_record_new,
            fed_rebind_hits, fed_rebind_misses, "pc bindless: direct reuse");
        tracing::info!(placed_srv_hits, placed_srv_misses, view_cache_hits, view_cache_misses, "pc bindless: view reuse");
        tracing::info!(pc_padded_cbv_cpu_copies, pc_padded_cbv_gpu_copies, pc_padded_cbv_align, pc_padded_cbv_short,
            pc_padded_cbv_reach, "pc bindless: padded constants");
        tracing::info!(dynslots_on = crate::pc_bindless::dynslots(), dynslots_writes = crate::pc_bindless::dynslot::slot_writes(),
            dynslots_fed_window_hits, dynslots_nonfed_fallbacks, dynslots_biased_hits, dynslots_exact_views,
            dynslots_measured_views, dynslots_unclamped_srv_exact, dynslots_window_srvs, "pc bindless: dynamic slots");
        tracing::info!(short_srv_exact_view_fallbacks, short_srv_persistent_views, copies_confirmed, raw_null_reads, z1_owned_tail_hits, z1_published_exact_hits, z1_transient_creates,
            raw_check = ?larp_shader_abi::pc::pc_raw_check(), "pc bindless: raw read bounds");
        let [null_static_bounds, null_static_unmade, null_static_bias] = crate::descriptor::host::static_view_losses();
        tracing::info!(null_no_record, null_ended_tail, null_ended_view, null_static_bounds,
            null_static_unmade, null_static_bias, "pc bindless: null reads");
        let ([page_alloc, page_retire, chain_retire, record_retire, record_alloc, whole_alloc], not_exhausted) =
            crate::descriptor::host::raw_view_losses();
        tracing::info!(page_alloc, page_retire, chain_retire, record_retire, record_alloc, whole_alloc, not_exhausted,
            "pc bindless: raw views refused by the persistent pool");
        tracing::info!(pc_draws, legacy_fallback_draws, rejects, "pc bindless: draws and dispatches");
        direct::log_counts();
        verify::log_counts();
        let [transient_exact_writes, stable_exact_writes] = crate::descriptor::host::exact_producer_counts();
        let [rawviews_cap, rawviews_evict, rawviews_recycle, evict_reused] = crate::descriptor::host::raw_record_counts();
        let [ring_tail_windows, frame_tail_windows, list_tail_windows] = crate::pc_bindless::dynslot::tail_window_writes();
        tracing::info!(tail_window_writes = ring_tail_windows + frame_tail_windows + list_tail_windows, transient_exact_writes,
            stable_exact_writes, rawviews_cap, rawviews_evict, rawviews_recycle, "pc bindless: producer views");
        let [outside_ring, alias_miss, page_cross, interior_slice, instance_list] = crate::descriptor::host::stable_sources();
        let [stable_hits, pinned_hits] = crate::descriptor::host::stable_hits();
        tracing::info!(ring_tail_windows, frame_tail_windows, list_tail_windows, ring_page_exact = transient_exact_writes,
            stable_hits, pinned_hits, outside_ring, alias_miss, page_cross, interior_slice,
            instance_list, evict_unused = rawviews_evict.saturating_sub(evict_reused), evict_reused,
            "pc bindless: producer causes");
        tracing::info!(
            pc_hybrid_b4b5 = larp_shader_abi::pc::pc_hybrid_b4b5().as_str(),
            pc_elide_proven_clamps = larp_shader_abi::pc::pc_elide_proven_clamps(),
            b4_b5_passes = B4_B5_PASSES.load(Ordering::Relaxed),
            material_record_passes = MATERIAL_RECORD_PASSES.load(Ordering::Relaxed),
            overflow_fallback_passes = B4_B5_OVERFLOW_PASSES.load(Ordering::Relaxed),
            "pc bindless: graphics and mesh pass placement"
        );
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PackError {
    NoIdentityHeap,
    Source(PcBindingSourceDesc),
    Kind(PcResourceShape),
    Unrouted(u32),
    Structure(u8, u32),
    Bank(PcCbvBank),
    Upload,
    Slots,
    StaticSlice,
    Record,
    ViewId(u32),
    Dispatch,
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoIdentityHeap => f.write_str("the bound view heap has no identity heap"),
            Self::Source(source) => write!(f, "no route for {source:?}"),
            Self::Kind(shape) => write!(f, "no view kind for {shape:?}"),
            Self::Unrouted(id) => write!(f, "binding {id:#x} names no title source"),
            Self::Structure(slot, dword) => write!(f, "no host structure for table {slot} dword {dword}"),
            Self::Bank(bank) => write!(f, "no constants for {bank:?}"),
            Self::Upload => f.write_str("no upload memory"),
            Self::Slots => f.write_str("no view heap slot for the list's own view"),
            Self::StaticSlice => f.write_str("no static view table for the pass"),
            Self::Record => f.write_str("no room for a material record"),
            Self::ViewId(id) => write!(f, "view ID {id} exceeds the PC descriptor heap"),
            Self::Dispatch => f.write_str("no argument slot for a mesh dispatch"),
        }
    }
}

#[derive(Clone, Copy)]
enum Lasting {
    Null,
    View(PcViewHandle),
    List(Listed),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Listed {
    RawAlias,
    Transient,
    CbvRaw,
    CbvUpload,
    Rtas,
    HalfTwin,
}

#[derive(Clone, Copy)]
struct Bound {
    id: u32,
    raw_bias: u32,
    byte_length: u32,
    stride: u32,
    word: u32,
    owed: u8,
    valid: bool,
    lasting: Lasting,
}

impl Bound {
    fn listed(own: &PcView, owed: u8, listed: Listed) -> Self {
        Self {
            id: own.id,
            raw_bias: own.raw_bias,
            byte_length: own.byte_length,
            stride: own.stride,
            word: own.word,
            owed,
            valid: true,
            lasting: Lasting::List(listed),
        }
    }

    fn pooled(handle: PcViewHandle, raw_bias: u32, byte_length: u32, stride: u32) -> Self {
        Self { id: handle.index(), raw_bias, byte_length, stride, word: 0, owed: 0, valid: true, lasting: Lasting::View(handle) }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Stamps {
    views: u32,
    refreshes: u32,
    textures: u32,
}

const NEEDS_USE: u8 = 1;
const NEEDS_REFRESHES: u8 = 2;
const NEEDS_TEXTURES: u8 = 4;
const NEEDS_SLOT: u8 = 8;
const NEEDS_COUNTS: u8 = NEEDS_REFRESHES | NEEDS_TEXTURES;

impl Stamps {
    fn stand(self, needs: u8, now: Self) -> bool {
        needs & NEEDS_USE == 0
            && self.views == now.views
            && (needs & NEEDS_REFRESHES == 0 || self.refreshes == now.refreshes)
            && (needs & NEEDS_TEXTURES == 0 || self.textures == now.textures)
    }
}

fn needs_of(steady: Option<Steady>) -> u8 {
    match steady {
        None => NEEDS_USE,
        Some(Steady::Held { .. } | Steady::Object) => 0,
        Some(Steady::Read) => NEEDS_REFRESHES,
        Some(Steady::Texture) => NEEDS_TEXTURES,
        Some(Steady::Any) => NEEDS_COUNTS,
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Head {
    record: u64,
    allocation: u64,
    generation: u32,
    past_index: u32,
    slot: Option<Slot>,
}

#[derive(Clone, Copy)]
struct ExactRaw {
    id: u32,
    bias: u32,
    owner: u64,
}

impl ExactRaw {
    fn matches_owner(self, owner: u64) -> bool {
        self.owner == owner
    }
}

const HEAD_EXACT: u32 = 1 << 31;
const HEAD_RING_EXACT: u32 = 1 << 30;

impl Head {
    fn view([tag, entry, generation, ..]: [u32; 5]) -> u64 {
        crate::descriptor::view_key([tag, entry, generation])
    }

    fn of_slot(slot: Slot) -> Self {
        Self { slot: Some(slot), ..Self::default() }
    }

    #[inline(always)]
    fn of_row(pc: &IdentityHeap, at: u64, record: [u32; 8]) -> Self {
        if let Some(slot) = Slot::of(record) {
            return Self::of_slot(slot);
        }
        let [tag, entry, low, high, generation, ..] = record;
        let titled = |index: u64| u32::try_from(index).ok().filter(|index| pc.holds(*index)).map_or(0, |index| index + 1);
        if tag == REFERENCE_TAG {
            let past_index = titled(u64::from(entry));
            let record =
                if past_index == 0 { 0 } else { Self::view(crate::descriptor::read_record(pc.title_handle(entry))) };
            return Self { record, allocation: u64::from(low) | u64::from(high) << 32, generation, past_index, slot: None };
        }
        let past_index = at.checked_sub(pc.title_handle(0)).map_or(0, |past| titled(past / TITLE_RECORD_BYTES));
        let record_key = Self::view([tag, entry, low, high, generation]);
        if past_index == 0 && tag == VIEW_TAG && matches!(record[7], crate::descriptor::EXACT_RAW_RECORD | crate::descriptor::RING_RAW_RECORD) {
            return Self {
                record: record_key,
                past_index: HEAD_EXACT | (u32::from(record[7] == crate::descriptor::RING_RAW_RECORD) * HEAD_RING_EXACT) | (record[3] & 0xff_ffff),
                generation: if record[3] >> 24 | (record[5] & !255) == pc.raw_identity() { record[6] } else { 0 },
                allocation: u64::from(record[4]) | u64::from(record[5] & 255) << 32,
                slot: None,
            };
        }
        Self { record: record_key, past_index, ..Self::default() }
    }

    #[inline(never)]
    fn viewed(self) -> Self {
        self.slot.map_or(self, |slot| Self { record: crate::descriptor::slot_view_key(slot), ..Self::default() })
    }

    fn words(self) -> (u32, u32) {
        (self.record as u32, (self.record >> 32) as u32)
    }

    fn index(self) -> Option<u32> {
        (self.past_index < HEAD_EXACT).then(|| self.past_index.checked_sub(1)).flatten()
    }

    fn owner(self) -> Option<MaterialKey> {
        (self.past_index < HEAD_EXACT && self.allocation != 0).then_some(MaterialKey { allocation: self.allocation, generation: self.generation })
    }

    fn ring_exact(self) -> bool {
        self.past_index & HEAD_RING_EXACT != 0
    }

    #[inline]
    fn names_ring(&self) -> bool {
        self.ring_exact() || self.slot.is_some_and(Slot::owns_zero_tail)
    }

    fn ring_live(self, pc: &IdentityHeap) -> bool {
        (!self.ring_exact() || self.exact_raw(pc).is_some()) && self.slot.is_none_or(|slot| slot.live(slot.length()))
    }

    fn exact_raw(self, pc: &IdentityHeap) -> Option<ExactRaw> {
        self.carried_raw().filter(|raw| pc.shows_raw_record(raw.id, self.generation))
    }

    fn carried_raw(self) -> Option<ExactRaw> {
        let id = self.past_index & larp_shader_abi::pc::PC_VIEW_ID_MASK;
        (self.past_index >= HEAD_EXACT && id != 0 && self.generation != 0)
            .then_some(ExactRaw { id, bias: (self.past_index >> 20) & 15, owner: self.allocation })
    }

    fn resolve(self) -> Option<View> {
        if let Some(slot) = self.slot {
            return Some(slot.view());
        }
        let (entry, generation) = self.words();
        crate::descriptor::view_at_record(entry, generation)
    }

    fn constant(self) -> Option<TitleCbv> {
        if let Some(slot) = self.slot {
            return slot.is_constant().then(|| TitleCbv::new(slot.address, slot.bytes)).flatten();
        }
        let (entry, generation) = self.words();
        crate::descriptor::constant_at_record(entry, generation).and_then(|(va, bytes)| TitleCbv::new(va, bytes))
    }

    fn holds_constant(self) -> bool {
        if let Some(slot) = self.slot {
            return slot.is_constant();
        }
        let (entry, generation) = self.words();
        crate::descriptor::holds_constant([VIEW_TAG, entry, generation])
    }

    fn listed_constant(self) -> Option<(u64, u32)> {
        let (entry, generation) = self.words();
        crate::descriptor::is_table_generation(generation).then(|| crate::descriptor::constant_at_record(entry, generation)).flatten()
    }

    fn peek(self) -> Option<View> {
        if let Some(slot) = self.slot {
            return Some(slot.view());
        }
        let (entry, generation) = self.words();
        crate::descriptor::peek_at_record(entry, generation)
    }
}

struct Seen {
    record: u64,
    stamps: Stamps,
    needs: u8,
    buffer: usize,
    bound: Bound,
    policy: RawReadPolicy,
}

impl Seen {
    fn matches_footprint(&self, policy: RawReadPolicy) -> bool {
        self.policy == policy
    }

    fn stands(&self, pass: &Pass<'_>, head: Head, now: Stamps) -> bool {
        self.record == head.record && self.stamps.stand(self.needs, now) && pass.shows(head, self.needs)
    }
}

enum Copied<'a> {
    Held(&'a Arc<Shadow>),
    Found(Found),
}

impl std::ops::Deref for Copied<'_> {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Self::Held(copy) => copy,
            Self::Found(copy) => copy,
        }
    }
}

struct Backing {
    views: u32,
    copy: Arc<Shadow>,
    address: u64,
    bytes: u64,
}

struct Raw {
    buffer: usize,
    offset: u64,
    stamps: Stamps,
    bound: Bound,
}

type Raws = Cached<(u64, u64, bool), Raw>;

enum BlockBuffer {
    Copy(Arc<Shadow>),
    Scratch(ID3D12Resource),
}

impl BlockBuffer {
    fn resource(&self) -> &ID3D12Resource {
        match self {
            Self::Copy(shadow) => &shadow.buffer,
            Self::Scratch(buffer) => buffer,
        }
    }

    fn generation(&self) -> Option<u64> {
        match self {
            Self::Copy(shadow) => Some(shadow.id()),
            Self::Scratch(_) => None,
        }
    }
}

struct Block {
    buffer: BlockBuffer,
    offset: u64,
    width: u64,
    gpu: u64,
    stamps: Stamps,
    padded: u32,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct RowKey {
    pso: usize,
    compute: bool,
    layout: [u8; 32],
    routes: [u8; 32],
    material: Option<MaterialKey>,
    direct: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaterialFrom {
    Record,
    Direct(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowFound {
    Same,
    Changed,
    Beside(usize),
    New(RowMiss),
}

#[derive(Default)]
struct Row {
    key: RowKey,
    heads: Vec<Head>,
    needs: Vec<u8>,
    stamps: Vec<Stamps>,
    inline: [u32; INLINE_WORDS],
    block: Vec<u32>,
    pass_block: u64,
    record: Vec<u32>,
    record_rows: Vec<RecordRow>,
    record_listed: Vec<Option<Listed>>,
    record_id: Option<u32>,
    banks: [u64; PcCbvBank::COUNT],
    color_cbvs: native::ColorCbvs,
}

impl Row {
    fn copy_from(&mut self, other: &Self) {
        self.heads.clone_from(&other.heads);
        self.needs.clone_from(&other.needs);
        self.stamps.clone_from(&other.stamps);
        self.block.clone_from(&other.block);
        self.record.clone_from(&other.record);
        self.record_rows.clone_from(&other.record_rows);
        self.record_listed.clone_from(&other.record_listed);
        (self.key, self.inline, self.banks) = (other.key, other.inline, other.banks);
        self.color_cbvs = other.color_cbvs;
        (self.pass_block, self.record_id) = (other.pass_block, other.record_id);
    }

    fn renew(&mut self, key: RowKey, meta: &PcPassPipelineMeta) {
        fn zeroed<T: Clone>(words: &mut Vec<T>, len: usize, zero: T) {
            words.clear();
            words.resize(len, zero);
        }
        let reads = meta.plan.reads.len();
        self.key = key;
        zeroed(&mut self.heads, reads, Head::default());
        zeroed(&mut self.needs, reads, 0);
        zeroed(&mut self.stamps, reads, Stamps::default());
        self.inline = [0; INLINE_WORDS];
        zeroed(&mut self.block, meta.pass_block_rows as usize * 4, 0);
        self.pass_block = 0;
        zeroed(&mut self.record, material_dwords(meta), 0);
        let header = meta.material.to_dwords();
        if let Some(at) = self.record.get_mut(..header.len()) {
            at.copy_from_slice(&header);
        }
        let null = RecordRow { kind: ViewKind::RawBuffer, handle: None, byte_bias: None, byte_length: None };
        zeroed(&mut self.record_rows, meta.plan.material_rows, null);
        zeroed(&mut self.record_listed, meta.plan.material_rows, None);
        self.record_id = None;
        self.banks = [0; PcCbvBank::COUNT];
        self.color_cbvs = [None; 4];
    }

    fn put(&mut self, binding: &PcPassBinding, bound: &Bound, include_record: bool) -> Moved {
        let mut moved = Moved::default();
        let mut word = |at: Option<PcBindingLocation>, word: u32| {
            let (held, moved) = match at {
                Some(PcBindingLocation::InlineRoot { dword }) => {
                    self.inline[usize::from(dword)] = word;
                    return;
                }
                Some(PcBindingLocation::PassIdBlock(at)) => (&mut self.block[at.index as usize], &mut moved.block),
                Some(PcBindingLocation::MaterialRow { dword }) if include_record => {
                    (&mut self.record[dword as usize], &mut moved.record)
                }
                Some(PcBindingLocation::MaterialRow { .. }) => return,
                None => return,
            };
            *moved |= *held != word;
            *held = word;
        };
        word(Some(binding.location), bound.id);
        word(binding.metadata.raw_bias, bound.raw_bias);
        word(binding.metadata.byte_length, bound.byte_length);
        word(binding.metadata.stride.map(PcBindingLocation::PassIdBlock), bound.stride);
        word(binding.metadata.validity_word.map(PcBindingLocation::PassIdBlock), u32::from(bound.valid));
        moved
    }

    fn put_material(&mut self, rank: u32, kind: ViewKind, binding: &PcPassBinding, bound: &Bound) -> bool {
        let (handle, listed) = match bound.lasting {
            Lasting::Null => (None, None),
            Lasting::View(handle) => (Some(handle), None),
            Lasting::List(reason) => (None, Some(reason)),
        };
        let in_record = matches!(binding.metadata.raw_bias, Some(PcBindingLocation::MaterialRow { .. }));
        let row = RecordRow {
            kind, handle,
            byte_bias: in_record.then_some(bound.raw_bias),
            byte_length: matches!(binding.metadata.byte_length, Some(PcBindingLocation::MaterialRow { .. }))
                .then_some(bound.byte_length),
        };
        let at = rank as usize;
        let moved = (self.record_rows[at], self.record_listed[at]) != (row, listed);
        (self.record_rows[at], self.record_listed[at]) = (row, listed);
        moved
    }
}

#[derive(Clone, Copy, Default)]
struct Moved {
    block: bool,
    record: bool,
}

enum DrawRecord {
    Shared(Arc<PcMaterialRecord>),
    Listed(ListRecordSpan),
}

impl DrawRecord {
    fn material_id(&self) -> u32 {
        match self {
            Self::Shared(record) => record.material_id(),
            Self::Listed(span) => span.dword,
        }
    }

    fn words<'a>(&'a self, rec: &'a PcRecorder) -> Option<&'a [u32]> {
        match self {
            Self::Shared(record) => Some(record.words()),
            Self::Listed(span) => rec.list_words(*span),
        }
    }

    fn shows(&self, rec: &PcRecorder, words: &[u32]) -> bool {
        self.words(rec).is_some_and(|own| own.get(1..) == words.get(1..))
    }
}

struct Published {
    version: Arc<MaterialVersion>,
    moves: u32,
}

#[derive(Default)]
struct Uploaded {
    words: Vec<u32>,
    gpu: u64,
    sent: Vec<(u64, usize, usize)>,
}

struct Cached<K, V> {
    now: FastMap<K, V>,
    replaced: Vec<(K, V)>,
}

impl<K, V> Default for Cached<K, V> {
    fn default() -> Self {
        Self { now: FastMap::default(), replaced: Vec::new() }
    }
}

impl<K: std::hash::Hash + Eq + Copy, V> Cached<K, V> {
    fn get(&self, key: &K) -> Option<&V> {
        self.now.get(key)
    }

    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.now.get_mut(key)
    }

    fn insert(&mut self, key: K, value: V) {
        if let Some(old) = self.now.insert(key, value)
            && crate::perf_flags::pc_material_verify()
        {
            self.replaced.push((key, old));
        }
    }

    fn all(&self, key: K) -> impl Iterator<Item = &V> {
        let replaced = self.replaced.iter().rev().filter(move |(at, _)| *at == key).map(|(_, value)| value);
        self.now.get(&key).into_iter().chain(replaced)
    }

    fn clear(&mut self) {
        self.now.clear();
        self.replaced.clear();
    }
}

#[derive(Default)]
pub(super) struct PcRecorder {
    producer: bool,
    admission: verify::Admission,
    list: u64,
    heap: usize,
    views: [u64; 5],
    refreshes: (u64, u64),
    textures: u64,
    stamps: Stamps,
    slots: ListSlots,
    seen: FastMap<(u64, u8), Seen>,
    backings: FastMap<u64, Backing>,
    raws: Raws,
    blocks: Cached<(u64, u32), Block>,
    filled: Cached<(u64, u32), (u64, u64, Stamps)>,
    structures: FastMap<u64, u32>,
    versions: FastMap<(MaterialKey, [u8; 32]), Published>,
    records: FastMap<u64, (MaterialKey, Arc<PcMaterialRecord>)>,
    last_material: Option<MaterialKey>,
    list_records: PcListRecords,
    list_record_words: Vec<u32>,
    list_record_index: FastMap<u64, ListRecordSpan>,
    list_versions: Option<Arc<Mutex<Vec<Arc<MaterialVersion>>>>>,
    fed_spans: [Option<FedSpan>; FED_SPANS],
    fed_span_next: usize,
    fed_held: bool,
    last_record: Option<DrawRecord>,
    pass_words: Uploaded,
    pass_rows: Uploaded,
    layer_words: Uploaded,
    words: Vec<u32>,
    counts: [u64; 3],
    work: Work,
    point: Option<bool>,
    rows: [Option<Box<Row>>; ROWS],
    row_tags: [u64; ROWS],
    row_used: [u64; ROWS],
    packs: u64,
    heads: Vec<Head>,
    inline_cards: Vec<InlineCard>,
    inline_was: Vec<u32>,
    static_tables: native::StaticTables,
    same: Vec<bool>,
    needs: u8,
    last_row: usize,
    mat: [u64; MAT_COUNTS],
    signs: Vec<TableSign>,
    block_words: Vec<BlockWords>,
    directs: Vec<Option<Used>>,
    directs_at: FastMap<u64, usize>,
    known_directs: FastMap<u64, Weak<DirectBinding>>,
    used_pool: Vec<UsedRoom>,
    uses: FastMap<u32, SlotUse>,
    quiet: Quiet,
    wanted: Option<Wanted>,
}

impl PcRecorder {
    fn begin(&mut self, list: &HostList, pc: &IdentityHeap) {
        let heap = pc.heap.as_raw() as usize;
        if (self.list, self.heap) != (list.id(), heap) {
            self.leave_list();
            if self.heap != heap {
                self.known_directs.clear();
                self.quiet = Quiet::default();
            }
            (self.list, self.heap) = (list.id(), heap);
            pc.open_windows();
        }
        let views = [
            crate::descriptor::stage::moved(),
            crate::descriptor::stage::seq(),
            crate::bufobj::opened(),
            crate::frame::current(),
            crate::descriptor::ended_count(),
        ];
        if self.views != views {
            self.views = views;
            self.stamps.views += 1;
        }
        let refreshes = list.refresh_key();
        if self.refreshes != refreshes {
            self.refreshes = refreshes;
            self.stamps.refreshes += 1;
        }
        let textures = list.texture_writes();
        if self.textures != textures {
            self.textures = textures;
            self.stamps.textures += 1;
        }
    }

    pub(super) fn leave_list(&mut self) {
        self.flush_counts();
        self.list = 0;
        self.point = None;
        self.forget_rows();
        self.static_tables = Default::default();
        self.slots = ListSlots::default();
        self.seen.clear();
        self.backings.clear();
        self.raws.clear();
        self.blocks.clear();
        self.filled.clear();
        self.structures.clear();
        self.versions.clear();
        self.records.clear();
        self.list_records = PcListRecords::default();
        self.list_record_words.clear();
        self.list_record_index.clear();
        self.list_versions = None;
        self.fed_held = false;
        self.last_record = None;
        let room = USED_ROOMS.saturating_sub(self.used_pool.len());
        self.used_pool.extend(self.directs.drain(..).flatten().take(room).map(Used::into_room));
        self.directs_at.clear();
        self.uses.clear();
        self.wanted = None;
        for uploaded in [&mut self.pass_words, &mut self.pass_rows, &mut self.layer_words] {
            uploaded.words.clear();
            uploaded.sent.clear();
            uploaded.gpu = 0;
        }
    }

    fn backing<'a>(
        backings: &'a mut FastMap<u64, Backing>, views: u32, record: u64, view: &View, writes: bool,
    ) -> Option<(Copied<'a>, u64, u64)> {
        Self::backing_by(backings, views, record, writes, || buffer_copy(view))
    }

    fn backing_by<'a>(
        backings: &'a mut FastMap<u64, Backing>, views: u32, record: u64, writes: bool,
        find: impl Fn() -> Option<(Found, u64, u64)>,
    ) -> Option<(Copied<'a>, u64, u64)> {
        let stands = backings.get(&record).is_some_and(|held| held.views == views && !(writes && held.copy.uploaded()));
        if !stands {
            let mut found = find()?;
            if writes && let Some(object) = found.0.uploaded_object() {
                object.leave(crate::bufobj::Leave::ShaderWrites);
                found = find()?;
            }
            let (copy, address, bytes) = found;
            if copy.fed() {
                return Some((Copied::Found(copy), address, bytes));
            }
            let copy = copy.shared();
            backings.insert(record, Backing { views, copy, address, bytes });
        }
        let held = backings.get(&record)?;
        Some((Copied::Held(&held.copy), held.address, held.bytes))
    }

    fn forget_rows(&mut self) {
        self.row_tags = [0; ROWS];
        self.row_used = [0; ROWS];
    }

    fn row_tag(key: &RowKey) -> u64 {
        crate::host::FastHash::default().hash_one((key.pso, key.material)) | 1
    }

    fn row_for(&self, key: &RowKey) -> (usize, RowFound) {
        let tag = Self::row_tag(key);
        let mut ours = 0;
        let (mut oldest, mut newest) = (0, 0);
        for at in (0..ROWS).filter(|&at| self.row_tags[at] == tag) {
            let Some(row) = self.rows[at].as_deref().filter(|row| row.key == *key) else { continue };
            if row.heads == self.heads {
                return (at, RowFound::Same);
            }
            if ours == 0 || self.row_used[at] < self.row_used[oldest] {
                oldest = at;
            }
            if ours == 0 || self.row_used[at] > self.row_used[newest] {
                newest = at;
            }
            ours += 1;
        }
        let room = (0..ROWS).min_by_key(|&at| self.row_used[at]).unwrap_or(0);
        let empty = self.row_tags[room] == 0;
        match ours {
            0 => (room, RowFound::New(if empty { RowMiss::NoRow } else { RowMiss::Pipeline })),
            1..ROWS_PER_KEY if empty => (room, RowFound::Beside(newest)),
            _ => (oldest, RowFound::Changed),
        }
    }

    fn flush_counts(&mut self) {
        self.work[RAW_HIT] += std::mem::take(&mut self.slots.raw_hits);
        self.work[RAW_CREATE] += std::mem::take(&mut self.slots.raw_creates);
        self.work[HOLD_DEDUPE] += std::mem::take(&mut self.slots.dedupes);
        self.work[HOLD_ADDREF] += std::mem::take(&mut self.slots.addrefs);
        self.work[WORDS_SKIPPED] += std::mem::take(&mut self.slots.words_skipped);
        self.work[WORDS_WRITTEN] += std::mem::take(&mut self.slots.words_written);
        self.work[RAW_PERSISTENT] += std::mem::take(&mut self.slots.raw_persistent);
        for (count, seen) in self.work[VIEW_CACHE..].iter_mut().zip(crate::descriptor::take_view_cache_counts()) {
            *count += seen;
        }
        for (count, missed) in self.work[RAW_MISS..].iter_mut().zip(&mut self.slots.raw_misses) {
            *count += std::mem::take(missed);
        }
        for (total, count) in WORK.iter().zip(self.work.iter_mut()) {
            if *count != 0 {
                total.fetch_add(std::mem::take(count), Ordering::Relaxed);
            }
        }
        direct::flush_counts(&mut self.mat);
        for (total, count) in [&PC_DRAWS, &LEGACY_FALLBACK_DRAWS, &REJECTS].into_iter().zip(&mut self.counts) {
            if *count != 0 {
                total.fetch_add(std::mem::take(count), Ordering::Relaxed);
            }
        }
    }
}

impl Drop for PcRecorder {
    fn drop(&mut self) {
        self.flush_counts();
    }
}

impl Uploaded {
    fn of(&mut self, list: &HostList, words: &[u32], bytes: u64) -> Result<u64, PackError> {
        if self.gpu != 0 && self.words == words {
            return Ok(self.gpu);
        }
        let bytes = bytes.max(size_of_val(words) as u64);
        let (gpu, data) = list.scratch(bytes).ok_or(PackError::Upload)?;
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast(), words.len());
            zero_tail(data, size_of_val(words), bytes as usize);
        }
        self.words.clear();
        self.words.extend_from_slice(words);
        self.gpu = gpu;
        if crate::perf_flags::pc_material_verify() {
            self.sent.push((gpu, data as usize, words.len()));
        }
        Ok(gpu)
    }

    fn sent_at(&self, gpu: u64) -> Option<Vec<u32>> {
        let &(_, data, len) = self.sent.iter().rev().find(|(at, ..)| *at == gpu)?;
        Some((0..len).map(|at| unsafe { (data as *const u32).add(at).read_volatile() }).collect())
    }
}

struct Pass<'a> {
    list: &'a HostList,
    host: &'a HostHeap,
    pc: &'a IdentityHeap,
    pipeline: &'a HostPipeline,
    meta: &'a PcPassPipelineMeta,
    compute: bool,
}

impl Pass<'_> {
    fn null(&self, kind: ViewKind) -> Bound {
        let id = self.pc.pool().nulls().null(kind);
        Bound { id, raw_bias: 0, byte_length: 0, stride: 0, word: 0, owed: 0, valid: false, lasting: Lasting::Null }
    }

    fn readable_or_open(&self, class: ResourceType, view: &View, stores: Option<bool>, writer: Option<StoreWriter<'_>>) -> Option<Steady> {
        let readied = readable_view(self.list, class, view, None, stores, writer);
        if readied.untracked_texture {
            self.list.note_open_textures(
                crate::queues::OpenTextureReason::PackFromFallback,
                self.pipeline.stages.first().map_or("", |stage| &stage.shader.hash),
            );
        }
        readied.steady
    }

    fn shows(&self, head: Head, needs: u8) -> bool {
        needs & NEEDS_SLOT == 0 || head.index().is_some_and(|index| self.host.shows_record(index, head.record))
    }

    fn side_words(&self) -> u8 {
        let access = self.meta.access_summary;
        let shift = if access.uses_side_shift { SIDE_SHIFT } else { 0 };
        shift | if access.uses_side_stride { SIDE_STRIDE } else { 0 }
    }

    fn settle(&self, slots: &mut ListSlots, bound: &mut Bound) -> Bound {
        let due = bound.owed & !slots.unread_words;
        if due != 0 {
            self.pc.write_words(slots, bound.id, bound.raw_bias, bound.word, due);
            bound.owed &= !due;
        }
        *bound
    }

    fn table_entry(source: PcBindingSourceDesc, element: u32) -> Option<(u8, u32)> {
        const RECORD_DWORDS: u32 = (TITLE_RECORD_BYTES / 4) as u32;
        let (PcBindingSourceDesc::TableEntry { table_slot, entry_idx: entry, .. }
        | PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx: entry }
        | PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry: entry, .. }) = source
        else {
            return None;
        };
        Some((table_slot, (u32::from(entry) + element) * RECORD_DWORDS))
    }

    fn stores_to(&self, source: PcBindingSourceDesc, element: u32) -> Option<bool> {
        let (slot, dword) = Self::table_entry(source, element)?;
        crate::perf_flags::store_provenance().then(|| {
            self.pipeline.stages.iter().any(|stage| stage.plan.store_provenance.writes_table_buffer(slot, dword))
        })
    }

    fn can_store(&self, source: PcBindingSourceDesc, element: u32) -> bool {
        let Some((slot, dword)) = Self::table_entry(source, element) else { return true };
        may_store(self.pipeline.stages.iter().map(|stage| &stage.plan.store_provenance), slot, dword)
    }
}

fn may_store<'a>(stages: impl IntoIterator<Item = &'a StoreProvenance>, slot: u8, dword: u32) -> bool {
    let mut stages = stages.into_iter().peekable();
    stages.peek().is_none() || stages.any(|stores| stores.writes_table_buffer(slot, dword))
}

#[cfg(test)]
#[test]
fn may_store_reads_the_recorded_stores_and_fails_closed() {
    use larp_shader::emit::StoreKind;
    let recorded = |dword, kind| {
        let mut stores = StoreProvenance::no_stores();
        stores.note_table(0, dword, kind);
        stores
    };
    let images = recorded(272, StoreKind::Image);
    let buffers = recorded(1480, StoreKind::Buffer);
    let unknown = StoreProvenance::unknown();
    assert!(!may_store([&images], 0, 272));
    assert!(may_store([&buffers], 0, 1480));
    assert!(!may_store([&buffers], 0, 272));
    assert!(!may_store([&buffers], 1, 1480));
    assert!(may_store([&unknown], 0, 272));
    assert!(may_store([], 0, 272));
    assert!(may_store([&images, &buffers, &images], 0, 1480));
    assert!(may_store([&images, &unknown], 0, 272));
    assert!(!may_store([&images, &buffers, &images], 0, 272));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Packet {
    banks: [u64; PcCbvBank::COUNT],
    inline: [u32; INLINE_WORDS],
    pass_block: u64,
    material_va: u64,
    layer: u64,
    static_slice: u32,
}

struct InlineCard {
    source: InlineSource,
    block: TitleCbv,
    copy: Option<Arc<Shadow>>,
}

fn table_constant(pass: &Pass<'_>, head: Head) -> Option<TitleCbv> {
    if head.slot.is_none() && head.record == 0 {
        return None;
    }
    if let Some(index) = head.index()
        && let Some(fact) = pass.pc.published().get(index, head.record)
    {
        if fact.has(Fact::ENDED) {
            return None;
        }
        if fact.has(Fact::CONSTANT) {
            return TitleCbv::new(fact.address, fact.byte_length);
        }
    }
    head.constant()
}

const INLINE_ROW_BYTES: usize = size_of::<[u32; 4]>();

unsafe fn copy_inline_rows(block: &mut [u32], copies: &[InlineCopy], from: u64, bytes: u32) {
    for copy in copies {
        let at = copy.dst_dword as usize;
        let (rows, rest) = block[at..at + copy.dwords as usize].as_chunks_mut::<4>();
        debug_assert!(rest.is_empty());
        let mut from = (from as *const u8).wrapping_add(copy.src_byte as usize);
        let mut held = copy.held(bytes) as usize;
        for row in rows {
            *row = if held >= INLINE_ROW_BYTES {
                unsafe { from.cast::<[u32; 4]>().read_unaligned() }
            } else {
                unsafe { partial_inline_row(from, held) }
            };
            from = from.wrapping_add(INLINE_ROW_BYTES);
            held = held.saturating_sub(INLINE_ROW_BYTES);
        }
    }
}

unsafe fn partial_inline_row(from: *const u8, held: usize) -> [u32; 4] {
    let mut row = [0; 4];
    for byte in 0..held {
        row[byte / 4] |= u32::from(unsafe { from.add(byte).read() }) << (8 * (byte % 4));
    }
    row
}

fn hold_inline_rows(list: &HostList, block: &[u32], copies: &[InlineCopy], from: u64, bytes: u32) {
    list.with_inline_check(|check| {
        for copy in copies {
            let held = copy.held(bytes) as usize;
            if held != 0 {
                let rows = unsafe { std::slice::from_raw_parts(block[copy.dst_dword as usize..].as_ptr().cast(), held) };
                check.hold(from + u64::from(copy.src_byte), rows);
            }
        }
    });
}

fn record_parts<'a>(plan: &'a PcPackPlan, cards: &'a [InlineCard]) -> impl Iterator<Item = RecordPart<'a>> + Clone {
    cards.iter().flat_map(|card| {
        plan.copies_of(card.source).iter().map(move |copy| RecordPart {
            copy: card.copy.as_ref(),
            address: card.block.va() + u64::from(copy.src_byte),
            at: 4 * copy.dst_dword,
            len: copy.held(card.block.bytes()),
        })
    }).filter(|part| part.len != 0)
}

fn card_record(rec: &mut PcRecorder, pass: &Pass<'_>, block: &[u32], cards: &[InlineCard]) -> Option<u64> {
    for card in cards {
        if let Some(copy) = &card.copy {
            let len = u64::from(card.block.bytes());
            copy.refresh(pass.list, card.block.va(), len, Ask::sized(Who::TableCbv, len));
            rec.slots.keep(pass.list, &copy.buffer);
        }
    }
    pass.list.card_record(block, record_parts(&pass.meta.plan, cards))
}

fn material_dwords(meta: &PcPassPipelineMeta) -> usize {
    let header = &meta.material;
    if header.payload_dwords == 0 { 0 } else { header.total_dwords() as usize }
}

fn note_exact_srv(work: &mut Work, policy: RawReadPolicy, bytes: u64) {
    work[SHORT_SRV_EXACT] += u64::from(bytes < u64::from(policy.srv_min));
}

fn raw_bytes(bytes: u64, offset: u64, width: u64) -> u32 {
    bytes.min(width.saturating_sub(offset)).min(RAW_VIEW_MAX) as u32 & !3
}

unsafe fn zero_tail(data: *mut u8, filled: usize, room: usize) {
    unsafe { std::ptr::write_bytes(data.add(filled), 0, room - filled) };
}

fn only_card_holds(copy: &Shadow, address: u64, bytes: u64) -> bool {
    let (from, to) = (address as usize, (address + bytes) as usize);
    let unwritten = || crate::pieces::readable_unwritten(address, bytes, crate::pieces::Reader::Constants).is_some();
    if copy.fed() {
        crate::heapfeed::may_hold_gpu_write(address, bytes) || !unwritten()
    } else if copy.owned() {
        !crate::pieces::holds(address, bytes) || !unwritten()
    } else {
        crate::host::flights_write(from, to) && crate::host::flights_write_only(copy, from, to)
    }
}

fn card_padded(
    rec: &mut PcRecorder, pass: &Pass<'_>, copy: &Arc<Shadow>, (address, bytes): (u64, u64), room: u64, miss: InPlaceMiss, site: CopySite,
) -> Option<(ID3D12Resource, u64)> {
    copy.refresh(pass.list, address, bytes, Ask::sized(Who::TableCbv, bytes));
    let (zero, _) = zero_cb()?;
    let made = pass.list.card_constants_padded(copy, address, bytes, room, zero)?;
    rec.slots.keep(pass.list, &copy.buffer);
    rec.work[PADDED_GPU] += 1;
    if crate::perf_flags::pc_native_telemetry() {
        telemetry::gpu_copy(site, CbvSource::for_copy(copy), 1 + u64::from(room > bytes));
    }
    rec.work[PADDED_MISS + miss as usize] += 1;
    Some(made)
}

fn title_padded(
    rec: &mut PcRecorder, pass: &Pass<'_>, data: *mut u8, (address, bytes): (u64, u64), room: u64, miss: InPlaceMiss,
) {
    unsafe { zero_tail(data, bytes as usize, room as usize) };
    pass.list.defer_fill(data, address as *const u8, bytes as usize, crate::host::StepFrom::FillTable);
    rec.work[PADDED_CPU] += 1;
    rec.work[PADDED_MISS + miss as usize] += 1;
}

pub(crate) fn constants_in_reach(list: &HostList, block: TitleCbv, reach: u64) -> Option<u64> {
    let (address, bytes) = (block.va(), u64::from(block.bytes()).min(reach));
    if crate::shadow::in_null_page(address) {
        return None;
    }
    let room = reach.next_multiple_of(256);
    let copy = crate::shadow::find(address, bytes);
    if copy.as_ref().is_some_and(|copy| copy.left(address) < bytes) {
        return None;
    }
    if let Some(copy) = copy.filter(|copy| only_card_holds(copy, address, bytes)) {
        let (zero, _) = zero_cb()?;
        copy.refresh(list, address, bytes, Ask::sized(Who::TableCbv, bytes));
        let (buffer, offset) = list.card_constants_padded(&copy, address, bytes, room, zero)?;
        list.hold_copy(&copy);
        list.keep(&copy.buffer);
        list.keep(&buffer);
        return Some(unsafe { buffer.GetGPUVirtualAddress() } + offset);
    }
    let (gpu, data) = list.scratch(room)?;
    unsafe { zero_tail(data, bytes as usize, room as usize) };
    list.defer_fill(data, address as *const u8, bytes as usize, crate::host::StepFrom::FillTable);
    Some(gpu)
}

fn same_rows(record: &PcMaterialRecord, words: &[u32]) -> bool {
    record.words().get(1..) == words.get(1..)
}

fn fallback_samplers() -> Option<&'static ID3D12DescriptorHeap> {
    static HEAP: std::sync::OnceLock<Option<ID3D12DescriptorHeap>> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| {
        let host = crate::host::host()?;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: PC_SAMPLER_HEAP_CAPACITY,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let sampler = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: D3D12_FLOAT32_MAX,
            ..Default::default()
        };
        unsafe {
            let heap = host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc).ok()?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = host.device.GetDescriptorHandleIncrementSize(desc.Type) as usize;
            for slot in 0..PC_SAMPLER_HEAP_CAPACITY as usize {
                host.device.CreateSampler(&sampler, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + slot * step });
            }
            Some(heap)
        }
    })
    .as_ref()
}

impl State {
    pub(super) fn prepare_pc_point(&mut self, list: &HostList, compute: bool) {
        let Some(rec) = self.pc.as_deref_mut() else { return };
        if rec.list != list.id() {
            self.host_view_heap_id = 0;
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.sent.invalidate_all();
        } else if rec.point.is_some_and(|point| point != compute) {
            self.host_roots[usize::from(compute)] = 0;
        }
    }

    fn pc_heap(&self) -> Option<(&'static HostHeap, &'static IdentityHeap)> {
        let heap = self.heaps[0];
        let host = (heap != 0).then(|| crate::descriptor::heap(heap as This))?.host()?;
        Some((host, host.identity()?))
    }

    pub(super) fn pc_heaps_bound(&self) -> bool {
        self.host_heaps == self.heaps && self.host_view_heap_id == self.view_heap_id | PC_HEAP
    }

    pub(super) fn set_pc_heaps(&mut self, list: &HostList) -> bool {
        let samplers = match self.heaps[1] {
            0 => None,
            heap => crate::descriptor::heap(heap as This).host().map(|host| &host.heap),
        };
        let (Some((_, pc)), Some(samplers)) = (self.pc_heap(), samplers.or_else(|| fallback_samplers())) else {
            self.pc_refused(&PackError::NoIdentityHeap);
            return false;
        };
        list.keep(&pc.heap);
        list.keep(samplers);
        unsafe { list.resource_free_commands().SetDescriptorHeaps(&[Some(pc.heap.clone()), Some(samplers.clone())]) };
        list.note_views_bound(None);
        self.host_heaps = self.heaps;
        self.host_view_heap_id = self.view_heap_id | PC_HEAP;
        self.host_roots = [0; 2];
        true
    }

    /// The view at entry `entry` of the title's compute table `slot`, read as a pass of the PC
    /// heap reads it ([`Self::read_heads`]): a record the title's thread has just filled, a
    /// reference to another record, a slot of the title's heap.
    pub(super) fn pc_compute_view(&self, slot: u8, entry: u32) -> Option<View> {
        let (_, pc) = self.pc_heap()?;
        let at = self.pc_table(true, slot)? + u64::from(entry) * TITLE_RECORD_BYTES;
        let filled =
            self.table_slots[1].get(usize::from(slot)).is_some_and(|slot| matches!(slot.described, Described::Transient(_)));
        let record = if filled { crate::descriptor::read_filled_record::<8>(at) } else { crate::descriptor::read_record::<8>(at) };
        Head::of_row(pc, at, record).resolve()
    }

    /// `view`, a texture's, in a slot of the PC heap that is the list's own, its texture held
    /// with the list; `None` where the list has another heap set or the host cannot make it.
    pub(super) fn pc_own_slot(&mut self, list: &HostList, view: &View) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        if !self.pc_heaps_bound() {
            return None;
        }
        let (_, pc) = self.pc_heap()?;
        let rec = self.pc.as_deref_mut().filter(|rec| rec.list == list.id())?;
        let own = pc.transient_texture(list, &mut rec.slots, view)?;
        // (none: a null view was made there)
        own.held.as_ref()?;
        own.hold(list);
        Some(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pc.gpu_handle(own.id) })
    }

    fn pc_refused(&mut self, why: &PackError) {
        once!(%why, "pc draw: refused");
        self.pc.get_or_insert_default().counts[2] += 1;
    }

    pub(super) fn bind_legacy_fallback(&mut self, compute: bool) {
        let mut recorder = self.pc.take().unwrap_or_default();
        recorder.counts[1] += 1;
        let slots = &self.table_slots[usize::from(compute)];
        for (root, slot) in self.roots_ref(compute).iter().zip(slots) {
            if let (&Root::Table(table), Described::Transient(_)) = (root, slot.described) {
                crate::descriptor::copy_references(table, slot.described, &mut recorder.words);
            }
        }
        self.pc = Some(recorder);
    }

    pub(super) fn bind_pc(
        &mut self,
        list: &HostList,
        pipeline: &HostPipeline,
        meta: &PcPassPipelineMeta,
        compute: bool,
    ) -> bool {
        let Some((host, pc)) = self.pc_heap() else {
            self.pc_refused(&PackError::NoIdentityHeap);
            return false;
        };
        let access = meta.access_summary;
        let hash = pipeline.stages.first().map_or("", |stage| &stage.shader.hash);
        if meta.needs_heap_structures() && !crate::rt::heap_structures(list, hash) {
            return false;
        }
        if access.uses_side_stride || access.uses_side_shift || access.uses_legacy_mirror {
            list.note_open_picks();
            if pipeline.stages.iter().any(|stage| stage.plan.picks_textures) {
                list.note_open_textures(crate::queues::OpenTextureReason::SideShiftOrLegacyMirror, hash);
            }
            self.heap_buffers(list);
        }
        if let Some(stage) = pipeline.stages.iter().find(|stage| stage.plan.replaced) {
            list.note_open_textures(crate::queues::OpenTextureReason::ReplacedShader, &stage.shader.hash);
        }
        if self.scratch.mesh_deferred && !compute {
            return true;
        }
        let mut recorder = self.pc.take().unwrap_or_default();
        recorder.begin(list, pc);
        recorder.point = Some(compute);
        let pass = Pass { list, host, pc, pipeline, meta, compute };
        recorder.slots.unread_words = (SIDE_SHIFT | SIDE_STRIDE) & !pass.side_words();
        STORES.set(access.writes_uav);
        let packed = match self.pack_native(&mut recorder, &pass) {
            Some(packed) => packed,
            None => self.pack_pc(&mut recorder, &pass),
        };
        STORES.set(true);
        let packed = packed.and_then(|packet| {
            if meta.plan.static_table.is_some() && packet.static_slice == 0 {
                return Err(PackError::StaticSlice);
            }
            Ok(packet)
        });
        recorder.counts[0] += u64::from(packed.is_ok());
        self.pc = Some(recorder);
        match packed {
            Ok(packet) => {
                if compute
                    && crate::pt::sun::needed()
                    && let Some(trace) = crate::pt::sun::trace(hash)
                {
                    self.capture_sun_inputs(host, pc, trace);
                }
                self.send_pc(list, pc, meta, compute, &packet);
                true
            }
            Err(PackError::Structure(..)) if meta.plan.static_table.is_none() => false,
            Err(why) => {
                self.pc_refused(&why);
                false
            }
        }
    }

    fn capture_sun_inputs(&self, host: &HostHeap, pc: &IdentityHeap, trace: &'static str) {
        let head = |slot, entry| {
            let table = self.pc_table(true, slot)?;
            let at = table + u64::from(entry) * TITLE_RECORD_BYTES;
            let filled = self.table_slots[1].get(usize::from(slot))
                .is_some_and(|state| matches!(state.described, Described::Transient(_)));
            let record = if filled { crate::descriptor::read_filled_record(at) } else { crate::descriptor::read_record(at) };
            Some(Head::of_row(pc, at, record))
        };
        use crate::pt::sun::{self, Refusal};
        let depth = head(0, sun::MAIN_DEPTH_ENTRY).and_then(Head::peek);
        let Some(depth) = depth.and_then(|view| crate::descriptor::host::texture_use(&view)?.side.copy) else {
            sun::no_depth();
            return;
        };
        let constants = head(0, 70).and_then(Head::constant).ok_or(Refusal::Absent);
        let buffers = [10, 1, 21].map(|entry| {
            head(0, entry).and_then(Head::peek).ok_or(Refusal::Absent).and_then(sun::Raw::capture)
        });
        let textures = [45, 43, 25].map(|entry| {
            let source = head(0, entry).ok_or(Refusal::Absent)?;
            let index = source.index().ok_or(Refusal::Slot)?;
            let resident = pc.read_pt_slot_meta(index)
                .is_some_and(|meta| meta.is_resident() && meta.kind() == crate::pt::scene::PT_SLOT_KIND_TEX2D);
            if !resident {
                let mut read = crate::descriptor::host::RecordRead::default();
                let _ = host.title_pc_view(index, source.record, &mut read);
            }
            sun::Texture::capture(pc, index, source.peek().ok_or(Refusal::Absent)?)
        });
        sun::publish(trace, pc.raw_identity(), &depth, constants, buffers, textures);
    }

    fn send_pc(&mut self, list: &HostList, pc: &IdentityHeap, meta: &PcPassPipelineMeta, compute: bool, packet: &Packet) {
        let mut skipped = 0;
        if meta.draw_record.is_some() && meta.pass_cbv_words.is_empty() && packet.banks[PcCbvBank::PassB2.as_usize()] == 0
            && let Some((_, gpu)) = zero_cb()
        {
            unsafe { self.sent.emit_set(list, compute, PcRootOrdinal::PassCbv.as_u32(), Arg::Cbv, *gpu) };
        }
        let banks = meta.plan.occupied_banks.iter().map(|bank| (bank.ordinal(), packet.banks[bank.as_usize()]));
        let blocks = [
            (PcRootOrdinal::PassIdBlockCbv, packet.pass_block),
            (PcRootOrdinal::MaterialIdCbv, packet.material_va),
            (PcRootOrdinal::HdrLayerCbv, packet.layer),
        ];
        unsafe {
            skipped += u64::from(!self.sent.emit_constants(list, compute, PcRootOrdinal::InlineConstants.as_u32(), &packet.inline));
            for (ordinal, at) in banks.chain(blocks).filter(|(_, at)| *at != 0) {
                skipped += u64::from(!self.sent.emit_set(list, compute, ordinal.as_u32(), Arg::Cbv, at));
            }
            if packet.static_slice != 0 {
                let handle = pc.gpu_handle(packet.static_slice);
                skipped += u64::from(!self.sent.emit_set(list, compute, PcRootOrdinal::StaticViews.as_u32(), Arg::Table, handle));
            }
            if meta.uses_nvapi_op98 {
                let marker = pc.gpu_handle(PC_SLOT_NVAPI_OP98_MARKER_UAV);
                skipped += u64::from(!self.sent.emit_set(list, compute, PcRootOrdinal::NvapiOp98MarkerUav.as_u32(), Arg::Table, marker));
            }
        }
        if let Some(rec) = self.pc.as_deref_mut() {
            rec.work[ROOT_SKIP] += skipped;
        }
    }

    fn pack_pc(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<Packet, PackError> {
        let meta = pass.meta;
        if meta.routes.len() != meta.bindings.len() {
            return Err(PackError::Unrouted(meta.bindings.get(meta.routes.len()).map_or(0, |b| b.key.semantic_id)));
        }
        if meta.plan.static_table.is_some() {
            rec.wanted = None;
        } else if let Some(at) = self.pc_direct(rec, pass) {
            return self.pack_direct(rec, pass, at);
        }
        self.pc_heads(rec, pass);
        let packed = self.pack_heads(rec, pass);
        if packed.is_ok() && let Some(wanted) = rec.wanted.take() {
            self.pc_publish(rec, pass, wanted);
        }
        packed
    }

    fn pack_heads(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<Packet, PackError> {
        self.pack_from(rec, pass, MaterialFrom::Record)
    }

    #[inline(always)]
    fn pack_from(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, from: MaterialFrom) -> Result<Packet, PackError> {
        let meta = pass.meta;
        let material = match from {
            MaterialFrom::Record => meta.plan.material_reads.iter().find_map(|&read| rec.heads[read as usize].owner()),
            MaterialFrom::Direct(_) => None,
        };
        let key = RowKey {
            pso: self.host_pipeline,
            compute: pass.compute,
            layout: meta.link_hash,
            routes: meta.routing_digest,
            material,
            direct: from != MaterialFrom::Record,
        };
        let (at, mut found) = rec.row_for(&key);
        if material.is_some_and(|key| MaterialKey::of(key.allocation) != Some(key)) {
            found = RowFound::New(RowMiss::View);
        }
        let mut row = rec.rows[at].take().unwrap_or_default();
        rec.packs += 1;
        rec.last_row = at;
        (rec.row_tags[at], rec.row_used[at]) = (PcRecorder::row_tag(&key), rec.packs);
        let miss = Self::pc_same_reads(rec, pass, &key, &mut row, found);
        let packed = self.pack_row(rec, pass, &mut row, from);
        if packed.is_ok() && crate::perf_flags::mesh_diag() {
            native::color_cbv_census(meta, &row.color_cbvs);
        }
        match &packed {
            Ok((_, moved)) => match miss.or(moved.block.then_some(RowMiss::Constants)) {
                None => rec.work[PACK_HIT] += 1,
                Some(miss) => {
                    rec.work[PACK_MISS] += 1;
                    rec.work[ROW_MISS + miss as usize] += 1;
                }
            },
            Err(_) => {
                (rec.row_tags[at], rec.row_used[at]) = (0, 0);
                rec.work[PACK_MISS] += 1;
                rec.work[ROW_MISS + miss.unwrap_or(RowMiss::View) as usize] += 1;
            }
        }
        let packed = packed.and_then(|(mut packet, _)| {
            if pass.meta.plan.static_table.is_some() {
                #[cfg(test)]
                if native::BREAK.get() == native::Break::MissingStaticSlice {
                    return Ok(packet);
                }
                packet.static_slice = native::pack_legacy_static_table(rec, pass, &row)?;
            }
            Ok(packet)
        });
        rec.rows[at] = Some(row);
        packed
    }

    fn pc_heads(&self, rec: &mut PcRecorder, pass: &Pass<'_>) {
        self.read_heads(&mut rec.heads, pass, false);
    }

    fn read_heads(&self, heads: &mut Vec<Head>, pass: &Pass<'_>, direct: bool) {
        let slots = &self.table_slots[usize::from(pass.compute)];
        let mut last = None;
        heads.clear();
        for (read, &material_only) in pass.meta.plan.reads.iter().zip(&pass.meta.plan.material_only) {
            if direct && material_only {
                heads.push(Head::default());
                continue;
            }
            let (table, filled) = match last {
                Some((slot, table, filled)) if slot == read.table_slot => (table, filled),
                _ => {
                    let table = self.pc_table(pass.compute, read.table_slot);
                    if table.is_none() {
                        once!(table_slot = read.table_slot, "pc draw: a table the title did not set, it reads nulls");
                    }
                    let slot = slots.get(usize::from(read.table_slot));
                    let filled = slot.is_some_and(|slot| matches!(slot.described, Described::Transient(_)));
                    last = Some((read.table_slot, table, filled));
                    (table, filled)
                }
            };
            let Some(table) = table else {
                heads.push(Head::default());
                continue;
            };
            let at = table + u64::from(read.entry) * TITLE_RECORD_BYTES;
            let record = if filled { crate::descriptor::read_filled_record::<8>(at) } else { crate::descriptor::read_record::<8>(at) };
            heads.push(Head::of_row(pass.pc, at, record));
        }
    }

    fn pc_same_reads(
        rec: &mut PcRecorder, pass: &Pass<'_>, key: &RowKey, row: &mut Row, found: RowFound,
    ) -> Option<RowMiss> {
        rec.same.clear();
        if let RowFound::Beside(newest) = found
            && let Some(newest) = rec.rows[newest].as_deref()
        {
            row.copy_from(newest);
        }
        if let RowFound::New(miss) = found {
            row.renew(*key, pass.meta);
            rec.same.resize(rec.heads.len(), false);
            row.heads.copy_from_slice(&rec.heads);
            row.stamps.fill(rec.stamps);
            return Some(miss);
        }
        let mut miss = None;
        for (at, &head) in rec.heads.iter().enumerate() {
            let needs = row.needs[at];
            let why = if row.heads[at] != head {
                Some(RowMiss::Table)
            } else if !row.stamps[at].stand(needs & !NEEDS_USE, rec.stamps) {
                Some(RowMiss::Stamp)
            } else if needs & NEEDS_USE != 0 || !pass.shows(head, needs) {
                Some(RowMiss::View)
            } else {
                None
            };
            rec.same.push(why.is_none());
            if why.is_some() {
                (row.heads[at], row.needs[at], row.stamps[at]) = (head, 0, rec.stamps);
                if miss != Some(RowMiss::Table) {
                    miss = why;
                }
            }
        }
        rec.work[SEEN_HIT] += rec.same.iter().filter(|same| **same).count() as u64;
        miss
    }

    fn pack_row(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, row: &mut Row, from: MaterialFrom,
    ) -> Result<(Packet, Moved), PackError> {
        let meta = pass.meta;
        let plan = &meta.plan;
        let direct = matches!(from, MaterialFrom::Direct(_));
        let mut moved = Moved::default();
        if rec.same.iter().all(|same| *same) {
            for &at in &plan.loose {
                self.pc_place(rec, pass, row, at as usize, &mut moved)?;
            }
        } else {
            for (at, &read) in plan.binding_reads.iter().enumerate() {
                if direct && plan.material_ranks[at] != PcPackPlan::NO_READ {
                    continue;
                }
                if read == PcPackPlan::NO_READ || !rec.same[read as usize] {
                    self.pc_place(rec, pass, row, at, &mut moved)?;
                }
            }
        }
        if from == MaterialFrom::Record && !row.record.is_empty() && (moved.record || row.record_id.is_none()) {
            row.record_id = Some(Self::draw_record(rec, pass, row)?);
        }
        let id = if let MaterialFrom::Direct(at) = from {
            let used = rec.directs[at].as_ref().ok_or(PackError::Record)?;
            let block_extras = if used.active_live { used.block_extras.as_slice() } else { &[] };
            for &(binding, bound) in used.extras.iter().chain(block_extras) {
                moved.block |= row.put(&meta.bindings[binding as usize], &bound, false).block;
            }
            Some(used.material_id().ok_or(PackError::Record)?)
        } else {
            row.record_id
        };
        let banks = self.pc_banks(rec, pass, row)?;
        moved.block |= self.pc_title_row(meta, &mut row.block);
        let mut pass_block = 0;
        if !plan.inline_sources.is_empty() {
            let inlined = self.pc_inline_rows(rec, pass, &mut row.block)?;
            moved.block |= inlined.0;
            pass_block = inlined.1;
        }
        if pass_block != 0 {
            row.pass_block = 0;
        } else {
            if !row.block.is_empty() && (moved.block || row.pass_block == 0) {
                row.pass_block = rec.pass_rows.of(pass.list, &row.block, 0)?;
            }
            pass_block = row.pass_block;
        }
        let mut inline = row.inline;
        inline[PC_INLINE_QUAD_MASK_DWORD as usize] = self.quad_bits;
        let material_va = pass.pc.material_va(id.unwrap_or(0));
        let layer = if meta.uses_hdr_layer_cbv { rec.layer_words.of(pass.list, &crate::tonemap::constants(), 0)? } else { 0 };
        Ok((Packet { banks, inline, pass_block, material_va, layer, static_slice: 0 }, moved))
    }

    fn pc_inline_rows(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, block: &mut [u32],
    ) -> Result<(bool, u64), PackError> {
        rec.inline_was.clear();
        rec.inline_was.extend_from_slice(block);
        let heads = std::mem::take(&mut rec.heads);
        let mut cards = std::mem::take(&mut rec.inline_cards);
        let inlined = self.inline_rows(rec, pass, &heads, block, &mut cards);
        rec.heads = heads;
        let built = match inlined {
            Err(_) => Err(PackError::Record),
            Ok(()) if cards.is_empty() => Ok(0),
            Ok(()) => card_record(rec, pass, block, &cards).ok_or(PackError::Upload),
        };
        cards.clear();
        rec.inline_cards = cards;
        Ok((rec.inline_was != block, built?))
    }

    fn inline_rows(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, heads: &[Head], block: &mut [u32], cards: &mut Vec<InlineCard>,
    ) -> Result<(), Failure> {
        let plan = &pass.meta.plan;
        let mut counts = [0; INLINE_COUNTS];
        cards.clear();
        for &source in &plan.inline_sources {
            let copies = plan.copies_of(source);
            let head = *heads.get(source.read as usize).ok_or(Fallback::ExternalRoot)?;
            let constants = table_constant(pass, head).map(|constants| constants.for_bank(true));
            let Some(constants) = constants.filter(|constants| copies.iter().any(|copy| copy.held(constants.bytes()) != 0)) else {
                unsafe { copy_inline_rows(block, copies, 0, 0) };
                continue;
            };
            let (va, bytes) = (constants.va(), constants.bytes());
            let table = usize::from(plan.reads[source.read as usize].table_slot == 2);
            if crate::heapfeed::cpu_constants(va, u64::from(bytes)) {
                unsafe { copy_inline_rows(block, copies, va, bytes) };
                if crate::perf_flags::pc_material_verify() {
                    hold_inline_rows(pass.list, block, copies, va, bytes);
                }
                counts[table] += 1;
                continue;
            }
            unsafe { copy_inline_rows(block, copies, 0, 0) };
            let copy = self.inline_copy(rec, pass, va, u64::from(bytes))?;
            counts[if copy.is_some() { 2 } else { 4 } + table] += 1;
            if copy.is_none() && table == 0 {
                super::mesh_batch::note_close_t1_source(va);
            }
            cards.push(InlineCard { source, block: constants, copy });
        }
        super::mesh_batch::note_inline_sources(counts);
        Ok(())
    }

    #[inline]
    fn pc_place(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, row: &mut Row, at: usize, moved: &mut Moved,
    ) -> Result<(), PackError> {
        let (binding, (source, kind)) = (&pass.meta.bindings[at], pass.meta.routes[at]);
        let kind = kind.ok_or(PackError::Kind(binding.key.shape))?;
        let read = pass.meta.plan.binding_reads[at] as usize;
        let policy = pass.meta.raw_read_policy(at);
        rec.needs = 0;
        let bound = match rec.heads.get(read) {
            Some(&head) => {
                let bound = self.pc_entry(rec, pass, head, kind, binding, source, policy)?;
                row.needs[read] |= rec.needs;
                bound
            }
            None => self.pc_loose_view(rec, pass, source, binding, kind, policy.cbv_min)?,
        };
        // Both direct ID fields and material rows use this path. MaterialBook
        // records are accepted only when their ID words match the packed row.
        if binding.key.shape != PcResourceShape::Sampler && bound.id > larp_shader_abi::pc::PC_MAX_VIEW_ID {
            return Err(PackError::ViewId(bound.id));
        }
        let put = row.put(binding, &bound, true);
        moved.block |= put.block;
        moved.record |= put.record;
        let rank = pass.meta.plan.material_ranks[at];
        if rank != PcPackPlan::NO_READ {
            moved.record |= row.put_material(rank, kind, binding, &bound);
        }
        Ok(())
    }

    fn draw_record(rec: &mut PcRecorder, pass: &Pass<'_>, row: &Row) -> Result<u32, PackError> {
        let moving = pass.meta.plan.material_reads.iter().any(|&read| row.heads[read as usize].slot.is_some());
        let material = row.key.material;
        if rec.last_material == material
            && let Some(last) = rec.last_record.as_ref().filter(|last| last.shows(rec, &row.record))
        {
            return Ok(last.material_id());
        }
        let lasts = !moving && row.record_listed.iter().all(Option::is_none);
        let shared = material.filter(|_| lasts).and_then(|key| Self::shared_record(rec, pass, key, row));
        let record = match shared {
            Some(record) => DrawRecord::Shared(record),
            None if moving => DrawRecord::Listed(rec.live_list_record(pass, &row.record).ok_or(PackError::Record)?),
            None => DrawRecord::Listed(rec.list_record(pass, &row.record).ok_or(PackError::Record)?),
        };
        rec.last_material = material;
        Ok(rec.last_record.insert(record).material_id())
    }

    fn shared_record(
        rec: &mut PcRecorder, pass: &Pass<'_>, key: MaterialKey, row: &Row,
    ) -> Option<Arc<PcMaterialRecord>> {
        // Hash only selects a candidate. Always verify the full contents and
        // generation. The list already holds every published record or room.
        let hash = crate::host::FastHash::default().hash_one((key, &row.record));
        if let Some((_, record)) = rec.records.get(&hash).filter(|(owner, record)| *owner == key && same_rows(record, &row.record)) {
            return Some(Arc::clone(record));
        }
        if rec.lists_record(&row.record) {
            return None;
        }
        let record = Self::pc_material(&mut rec.versions, pass, key, row)?;
        rec.records.insert(hash, (key, Arc::clone(&record)));
        Some(record)
    }

    fn pc_material(
        versions: &mut FastMap<(MaterialKey, [u8; 32]), Published>, pass: &Pass<'_>, key: MaterialKey, row: &Row,
    ) -> Option<Arc<PcMaterialRecord>> {
        let at = (key, pass.meta.link_hash);
        let mut moves = 0;
        if let Some(published) = versions.get(&at) {
            if let Some(record) = published.version.record.as_ref().filter(|record| same_rows(record, &row.record)) {
                return Some(Arc::clone(record));
            }
            moves = published.moves + 1;
        }
        if moves > MOVES_PER_LIST {
            return None;
        }
        let version = match pass.pc.book().publish(key, pass.meta.link_hash, &row.record_rows) {
            Ok(version) => version,
            Err(error) => {
                once!(%error, "pc material: not published, its draws use records of their list's own");
                return None;
            }
        };
        let record = version.record.clone().filter(|record| same_rows(record, &row.record))?;
        pass.list.hold(Box::new(Arc::clone(&record)));
        versions.insert(at, Published { version, moves });
        Some(record)
    }

    fn pc_table(&self, compute: bool, slot: u8) -> Option<u64> {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) if table != 0 => Some(table),
            _ => None,
        }
    }

    fn pc_loose_view(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        source: PcBindingSourceDesc,
        binding: &PcPassBinding,
        kind: ViewKind,
        min: u32,
    ) -> Result<Bound, PackError> {
        match source {
            PcBindingSourceDesc::RootDescriptor { slot, is_uav: true } => self.pc_root_store(rec, pass, slot, kind),
            PcBindingSourceDesc::RootDescriptor { slot, is_uav: false } => self.pc_root_view(rec, pass, slot, kind, binding),
            PcBindingSourceDesc::DemotedRootCbv { slot } => match self.pc_root_block(pass.compute, slot) {
                Some(block) => self.pc_constants(rec, pass, block, binding, RawReadPolicy { cbv_min: min, ..RawReadPolicy::default() }),
                None => Ok(pass.null(kind)),
            },
            PcBindingSourceDesc::RtasView { table_slot, table_dword } => {
                let (structure, _) = self.pc_structure(pass, table_slot, table_dword)?;
                let id = match rec.structures.get(&structure) {
                    Some(&id) => id,
                    None => {
                        let id = pass.pc.transient_structure(pass.list, &mut rec.slots, structure).ok_or(PackError::Slots)?;
                        rec.structures.insert(structure, id);
                        id
                    }
                };
                Ok(Bound { id, valid: true, lasting: Lasting::List(Listed::Rtas), ..pass.null(kind) })
            }
            PcBindingSourceDesc::RtasInstances { table_slot, table_dword } => {
                let (_, instances) = self.pc_structure(pass, table_slot, table_dword)?;
                Self::pc_positions(rec, pass, Some(instances), kind)
            }
            PcBindingSourceDesc::RtasPositionPool => Self::pc_positions(rec, pass, None, kind),
            PcBindingSourceDesc::RtasDiagCounts => Ok(pass.null(kind)),
            _ => Err(PackError::Source(source)),
        }
    }

    fn pc_structure(&self, pass: &Pass<'_>, table_slot: u8, dword: u32) -> Result<(u64, u64), PackError> {
        let title = self.structure_view_address(pass.compute, table_slot, dword);
        let hash = pass.pipeline.stages.first().map_or("", |stage| &stage.shader.hash);
        crate::rt::structure(pass.list, title, hash, dword).ok_or(PackError::Structure(table_slot, dword))
    }

    fn pc_positions(rec: &mut PcRecorder, pass: &Pass<'_>, at: Option<u64>, kind: ViewKind) -> Result<Bound, PackError> {
        let (buffer, start) = crate::rt::pool_buffer().ok_or(PackError::Slots)?;
        let offset = at.unwrap_or(start).checked_sub(start).ok_or(PackError::Slots)?;
        pass.list.note_rt_read();
        Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, (start + offset, u64::MAX), (&buffer, offset, buffer_width(&buffer), None), u64::MAX, kind.is_uav())
            .map(|bound| Bound { lasting: Lasting::List(Listed::Rtas), ..bound })
    }

    fn pc_entry(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        head: Head,
        kind: ViewKind,
        binding: &PcPassBinding,
        source: PcBindingSourceDesc,
        policy: RawReadPolicy,
    ) -> Result<Bound, PackError> {
        self.pc_entry_from(rec, pass, head, kind, binding, source, None, policy)
    }

    fn pc_entry_from(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        head: Head,
        kind: ViewKind,
        binding: &PcPassBinding,
        source: PcBindingSourceDesc,
        decoded: Option<&View>,
        policy: RawReadPolicy,
    ) -> Result<Bound, PackError> {
        if let Some(slot) = head.slot {
            if let Some((bytes, _)) = Self::pc_slot_size(slot) && !slot.live(bytes) {
                rec.work[NULL_ENDED_TAIL] += 1;
                return Ok(pass.null(kind));
            }
            return match Self::pc_slot(rec, pass, slot, kind, binding, policy) {
                Some(bound) => Ok(bound),
                None => self.pc_entry_from(rec, pass, head.viewed(), kind, binding, source, None, policy),
            };
        }
        if head.record == 0 || head.ring_exact() && head.exact_raw(pass.pc).is_none() {
            rec.work[if head.record == 0 { NULL_NO_RECORD } else { NULL_ENDED_VIEW }] += 1;
            return Ok(pass.null(kind));
        }
        if let Some(&View::Constant(va, bytes)) = decoded {
            return match TitleCbv::new(va, bytes) {
                Some(block) => self.pc_constants(rec, pass, block, binding, policy),
                None => Ok(pass.null(kind)),
            };
        }
        let index = head.index();
        if index.is_none() && head.holds_constant() {
            return match head.constant() {
                Some(block) => self.pc_constants(rec, pass, block, binding, policy),
                None => Ok(pass.null(kind)),
            };
        }
        let key = (index.map_or(head.record, u64::from), kind as u8);
        let mut kept = None;
        if let Some(seen) = rec.seen.get_mut(&key).filter(|seen| seen.record == head.record) {
            if seen.matches_footprint(policy) && seen.stands(pass, head, rec.stamps) {
                rec.work[SEEN_HIT] += 1;
                rec.needs |= seen.needs;
                return Ok(pass.settle(&mut rec.slots, &mut seen.bound));
            }
            if seen.stamps.views == rec.stamps.views && matches!(seen.bound.lasting, Lasting::List(_)) {
                kept = Some((seen.buffer, seen.bound));
            }
        }
        rec.work[SEEN_MISS] += 1;
        let halves = binding.key.shape == PcResourceShape::BufferTyped && binding.key.comp_type == PcComponentType::U32;
        if index.is_none() && decoded.is_none() && !kind.is_uav() && !halves {
            let placed = Self::pc_placed_srv(rec, pass, head, kind, binding, kept, policy);
            rec.work[if placed.is_some() { PLACED_SRV_HIT } else { PLACED_SRV_MISS }] += 1;
            if let Some(bound) = placed {
                return bound;
            }
        }
        let stores = if kind.is_uav() { pass.stores_to(source, binding.key.array_element) } else { None };
        let writes = kind.is_uav() && stores.unwrap_or_else(|| STORES.get());
        let views = rec.stamps.views;
        let mut resolved = if writes { head.resolve() } else { None };
        // Transition an uploaded buffer before mirroring a newly written UAV.
        // The mirror must see the writable copy, not the old upload resource.
        if writes && index.is_some() && let Some(view) = &resolved {
            PcRecorder::backing(&mut rec.backings, views, head.record, view, true);
        }
        let mut read = match (decoded, &resolved) {
            (Some(view), _) => RecordRead::decoded(head.record, view),
            (_, Some(view)) if crate::perf_flags::pc_zero_arc_view() => RecordRead::decoded(head.record, view),
            _ => RecordRead::default(),
        };
        let titled = index.and_then(|index| pass.host.title_pc_view(index, head.record, &mut read));
        rec.work[ZERO_ARC_MIRROR_REUSE] += u64::from(read.reused);
        rec.work[ZERO_ARC_MISMATCH] += u64::from(read.differs);
        if titled.is_none() && resolved.is_none() && decoded.is_none() {
            resolved = head.resolve();
        }
        let slot = if index.is_some() { NEEDS_SLOT } else { 0 };
        let view = match &titled {
            Some(titled) => titled.view.as_ref(),
            None => decoded.or(resolved.as_ref()),
        };
        let view = match view {
            None => {
                rec.needs |= NEEDS_USE;
                return Ok(pass.null(kind));
            }
            Some(&View::Constant(va, bytes)) => {
                return match TitleCbv::new(va, bytes) {
                    Some(block) => self.pc_constants(rec, pass, block, binding, policy),
                    None => Ok(pass.null(kind)),
                };
            }
            Some(view) => view,
        };
        rec.work[ZERO_ARC_VIEW] += u64::from(matches!(view, View::Placed(..)));
        let backing = PcRecorder::backing(&mut rec.backings, views, head.record, view, writes);
        let buffer = backing.as_ref().map_or(0, |(copy, ..)| copy.buffer.as_raw() as usize);
        let kept = kept.filter(|(over, _)| *over == buffer).map(|(_, bound)| bound);
        let twin = if halves { crate::halves::twin(view) } else { None };
        let view = twin.as_ref().unwrap_or(view);
        let class = if kind.is_uav() { ResourceType::Uav } else { ResourceType::Srv };
        let writer = Some(StoreWriter {
            pipeline: pass.pipeline.name,
            can_store: !kind.is_uav() || pass.can_store(source, binding.key.array_element),
        });
        let steady = match &backing {
            Some((copy, address, bytes)) => readable_buffer(pass.list, class, copy, *address, *bytes, stores, writer).1,
            None => pass.readable_or_open(class, view, stores, writer),
        };
        let elsewhere = |titled: &PcView| {
            let copy = backing.as_ref().map(|(copy, ..)| copy).filter(|copy| !copy.has_grids());
            copy.is_some_and(|copy| pass.host.shows(titled.id, &copy.buffer) == Some(false))
        };
        let titled = titled.as_ref().filter(|titled| twin.is_none() && !elsewhere(titled));
        let typed = matches!(kind, ViewKind::RawBuffer | ViewKind::UavRawBuffer).then(|| typed_buffer_stride(view)).flatten();
        let window = backing.as_ref().and_then(|(copy, address, bytes)| {
            let stride = typed.unwrap_or_else(|| crate::descriptor::host::view_extent(view)[1]);
            Self::pc_fed_srv(&mut rec.slots, pass, binding, kind, (copy, *address, *bytes, stride), policy)
        });
        rec.work[SLOT_WINDOW_SRV] += u64::from(window.is_some());
        if window.is_none() && let Some((_, _, bytes)) = &backing {
            note_exact_srv(&mut rec.work, policy, *bytes);
        }
        let mut bound = match (window, typed, titled, kept) {
            (Some(window), ..) => window,
            (None, Some(stride), ..) => {
                Self::pc_raw_alias(&mut rec.raws, &mut rec.slots, rec.stamps, pass, backing.as_ref(), stride, kind)?
            }
            (None, _, Some(titled), _) => {
                let handle = pass.pc.pool().title_view(titled.id, kind).map_err(|_| PackError::Slots)?;
                Bound::pooled(handle, titled.raw_bias, titled.byte_length, titled.stride)
            }
            (.., Some(kept)) => kept,
            _ if kind == ViewKind::RawBuffer && !IdentityHeap::is_raw_srv(view) => {
                rec.work[RAW_NULL] += 1;
                pass.null(kind)
            }
            _ => {
                let copy = backing.as_ref().map(|(copy, ..)| &***copy);
                let own = pass.pc.transient(pass.list, &mut rec.slots, view, copy).ok_or(PackError::Slots)?;
                own.hold(pass.list);
                Bound::listed(&own, rec.slots.unread_words, Listed::Transient)
            }
        };
        if twin.is_some() && matches!(bound.lasting, Lasting::List(_)) {
            bound.lasting = Lasting::List(Listed::HalfTwin);
        }
        let bound = pass.settle(&mut rec.slots, &mut bound);
        let needs = needs_of(steady) | slot;
        rec.needs |= needs;
        rec.seen.insert(key, Seen { record: head.record, stamps: rec.stamps, needs, buffer, bound, policy });
        Ok(bound)
    }

    #[inline]
    fn pc_slot(
        rec: &mut PcRecorder, pass: &Pass<'_>, slot: Slot, kind: ViewKind, binding: &PcPassBinding, policy: RawReadPolicy,
    ) -> Option<Bound> {
        let Some(size) = Self::pc_slot_size(slot) else { return Some(pass.null(kind)) };
        Self::pc_slot_why(rec, pass, slot, kind, binding, policy, size).ok()
    }

    fn pc_slot_size(slot: Slot) -> Option<(u32, u32)> {
        let (bytes, stride) = if slot.is_constant() {
            match TitleCbv::new(slot.address, slot.bytes) {
                Some(block) => (block.bytes(), 1),
                None => return None,
            }
        } else if slot.is_raw() {
            (slot.length(), 1)
        } else if slot.stride != 0 {
            (slot.length(), slot.stride)
        } else {
            let element = crate::resource::element(slot.format()).map_or(0, |(bytes, _)| bytes as u32);
            (if element == slot.element() { slot.length() } else { 0 }, element)
        };
        Some((bytes, stride))
    }

    fn pc_private_window(
        pass: &Pass<'_>, slot: Slot, kind: ViewKind, binding: &PcPassBinding, bytes: u32, stride: u32, policy: RawReadPolicy,
    ) -> Result<Bound, Failure> {
        if binding.metadata.raw_bias.is_none() {
            return Err(Fallback::NoBias.into());
        }
        if binding.metadata.byte_length.is_none() || bytes == 0 || !slot.offset.is_multiple_of(4)
            || kind != ViewKind::RawBuffer || binding.key.shape == PcResourceShape::BufferTyped
        {
            return Err(Site::PrivateWindow.into());
        }
        let window = pass.pc.fed_window(slot.window as usize)
            .filter(|window| policy.window_fits(u64::from(bytes), slot.offset, window.bytes, slot.owns_zero_tail()))
            .ok_or(Fallback::Bounds)?;
        Ok(Bound::pooled(window.handle, slot.offset, bytes, stride))
    }

    #[inline]
    fn pc_slot_why(
        rec: &mut PcRecorder, pass: &Pass<'_>, mut slot: Slot, kind: ViewKind, binding: &PcPassBinding, policy: RawReadPolicy,
        (bytes, stride): (u32, u32),
    ) -> Result<Bound, Failure> {
        let constant = slot.is_constant();
        let tailed = slot.owns_zero_tail();
        let place = if tailed || slot.window != SLOT_NO_WINDOW {
            crate::heapfeed::card_buffer_ref().and_then(|(_, start, _)| {
                Some((IdentityHeap::window_at(slot.address.checked_sub(start)?), start))
            })
        } else {
            None
        };
        if tailed {
            let ((window, offset), _) = place.ok_or(Fallback::Bounds)?;
            slot.window = u32::try_from(window).map_err(|_| Fallback::Bounds)?;
            slot.offset = offset;
        }
        let mut reach = bytes.max(slot.bytes);
        if policy.zero_tail && tailed {
            reach = reach.checked_add(16).ok_or(Fallback::Bounds)?;
        }
        if slot.window == SLOT_NO_WINDOW || !place.is_some_and(|(window, start)| {
            window == (slot.window as usize, slot.offset) && Self::pc_fed_slot(rec, pass, slot, reach, start)
        }) {
            rec.work[SLOT_NONFED] += 1;
            rec.work[SLOT_EXACT] += u64::from(constant && binding.metadata.raw_bias.is_some());
            let fed = slot.window != SLOT_NO_WINDOW && crate::heapfeed::holds(slot.address, u64::from(reach).max(1));
            return Err(if fed { Fallback::OwnerChanged.into() } else { Site::PrivateSlot.into() });
        }
        rec.work[SLOT_FED] += 1;
        let window = Self::pc_private_window(pass, slot, kind, binding, bytes, stride, policy);
        if window.is_ok() {
            rec.work[SLOT_BIASED] += 1;
            rec.work[Z1_OWNED_TAIL] += u64::from(policy.zero_tail);
            rec.work[SLOT_WINDOW_SRV] += u64::from(!constant);
        } else {
            rec.work[SLOT_EXACT] += 1;
        }
        window
    }

    #[inline]
    fn pc_fed_slot(rec: &mut PcRecorder, pass: &Pass<'_>, slot: Slot, bytes: u32, start: u64) -> bool {
        let (address, len) = (slot.address, u64::from(bytes));
        if !rec.fed_spans.iter().flatten().any(|span| span.holds(address, len)) {
            let span = crate::heapfeed::copy_holding(address, len)
                .filter(|fed| fed.buffer_offset(address) == address - start)
                .and_then(|_| crate::shadow::fed_span(address, len));
            if span.is_none() {
                return false;
            }
            rec.fed_spans[rec.fed_span_next] = span;
            rec.fed_span_next = (rec.fed_span_next + 1) % FED_SPANS;
        }
        if !rec.fed_held || crate::heapfeed::check_on() {
            let Some(fed) = crate::heapfeed::copy_holding(address, len) else { return false };
            let who = if slot.is_constant() { Who::TableCbv } else { Who::TableSrv };
            fed.refresh(pass.list, address, len, Ask::sized(who, len));
            rec.slots.keep(pass.list, &fed.buffer);
            rec.fed_held = true;
        }
        true
    }

    fn pc_placed_srv(
        rec: &mut PcRecorder, pass: &Pass<'_>, head: Head, kind: ViewKind, binding: &PcPassBinding,
        kept: Option<(usize, Bound)>, policy: RawReadPolicy,
    ) -> Option<Result<Bound, PackError>> {
        let (entry, generation) = head.words();
        let view = PlacedSrv::at_record(entry, generation)?;
        let backing =
            PcRecorder::backing_by(&mut rec.backings, rec.stamps.views, head.record, false, || view.copy())?;
        let (copy, address, bytes) = &backing;
        let buffer = copy.buffer.as_raw() as usize;
        let needs = needs_of(readable_buffer(pass.list, ResourceType::Srv, copy, *address, *bytes, None, None).1);
        let typed = (kind == ViewKind::RawBuffer).then(|| view.typed_stride()).flatten();
        let window = Self::pc_fed_srv(
            &mut rec.slots, pass, binding, kind, (copy, *address, *bytes, view.stride()), policy,
        );
        rec.work[SLOT_WINDOW_SRV] += u64::from(window.is_some());
        if window.is_none() {
            note_exact_srv(&mut rec.work, policy, *bytes);
        }
        let bound = match (window, typed, kept) {
            (Some(window), ..) => Ok(window),
            (None, Some(stride), _) => {
                Self::pc_raw_alias(&mut rec.raws, &mut rec.slots, rec.stamps, pass, Some(&backing), stride, kind)
            }
            (None, None, Some((over, bound))) if over == buffer => Ok(bound),
            _ => pass.pc.transient_placed(pass.list, &mut rec.slots, view, copy).ok_or(PackError::Slots).map(|own| {
                own.hold(pass.list);
                Bound::listed(&own, rec.slots.unread_words, Listed::Transient)
            }),
        };
        let mut bound = match bound {
            Ok(bound) => bound,
            Err(why) => return Some(Err(why)),
        };
        rec.work[ZERO_ARC_VIEW] += 1;
        let bound = pass.settle(&mut rec.slots, &mut bound);
        rec.needs |= needs;
        let key = (head.record, kind as u8);
        rec.seen.insert(key, Seen { record: head.record, stamps: rec.stamps, needs, buffer, bound, policy });
        Some(Ok(bound))
    }

    fn pc_fed_srv(
        slots: &mut ListSlots, pass: &Pass<'_>, binding: &PcPassBinding, kind: ViewKind,
        (copy, address, bytes, stride): (&Shadow, u64, u64, u32), policy: RawReadPolicy,
    ) -> Option<Bound> {
        let bound = Self::pc_fed_window(pass, binding, kind, (copy, address, bytes, stride), policy)?;
        slots.raw_persistent += 1;
        Some(bound)
    }

    fn pc_fed_window(
        pass: &Pass<'_>, binding: &PcPassBinding, kind: ViewKind,
        (copy, address, bytes, stride): (&Shadow, u64, u64, u32), policy: RawReadPolicy,
    ) -> Option<Bound> {
        if kind != ViewKind::RawBuffer || binding.key.shape == PcResourceShape::BufferTyped
            || binding.metadata.raw_bias.is_none() || binding.metadata.byte_length.is_none()
            || !copy.fed()
            || !crate::heapfeed::card_buffer_ref().is_some_and(|(buffer, ..)| buffer.as_raw() == copy.buffer.as_raw())
        {
            return None;
        }
        let bytes = u32::try_from(bytes).ok()?;
        let offset = copy.buffer_offset(address);
        let (at, bias) = IdentityHeap::window_at(offset);
        let window = pass.pc.fed_window(at)?;
        if bytes == 0 || !bias.is_multiple_of(4) || !policy.window_fits(u64::from(bytes), bias, window.bytes, false) {
            return None;
        }
        Some(Bound::pooled(window.handle, bias, bytes, stride))
    }

    fn pc_raw_alias(
        raws: &mut Raws,
        slots: &mut ListSlots,
        stamps: Stamps,
        pass: &Pass<'_>,
        backing: Option<&(Copied<'_>, u64, u64)>,
        stride: u32,
        kind: ViewKind,
    ) -> Result<Bound, PackError> {
        let Some(&(ref shadow, address, bytes)) = backing else { return Ok(pass.null(kind)) };
        let (width, flags) = shadow.host_shape();
        let offset = shadow.buffer_offset(address);
        let writes = kind.is_uav();
        let writable = flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if !offset.is_multiple_of(4) || offset + 4 > width || bytes < 4 || (writes && !writable) {
            once!(offset, bytes, width, writes, "pc draw: a typed view with no raw view of its bytes, it reads zeros");
            return Ok(pass.null(kind));
        }
        let place = (&shadow.buffer, offset, width, Some(shadow.id()));
        let raw = Self::pc_raw(raws, slots, stamps, pass, (address, bytes | TYPED_VIEW), place, bytes, writes)?;
        Ok(Bound { stride, lasting: Lasting::List(Listed::RawAlias), ..raw })
    }

    fn pc_raw(
        raws: &mut Raws,
        slots: &mut ListSlots,
        stamps: Stamps,
        pass: &Pass<'_>,
        key: (u64, u64),
        (buffer, offset, width, generation): (&ID3D12Resource, u64, u64, Option<u64>),
        bytes: u64,
        writes: bool,
    ) -> Result<Bound, PackError> {
        let at = (key.0, key.1, writes);
        let object = buffer.as_raw() as usize;
        let bytes = raw_bytes(bytes, offset, width);
        if let Some(raw) = raws.get_mut(&at).filter(|raw| {
            (raw.buffer, raw.offset, raw.bound.byte_length) == (object, offset, bytes)
        }) {
            slots.raw_hits += u64::from(!writes);
            raw.stamps = stamps;
            return Ok(pass.settle(slots, &mut raw.bound));
        }
        let own = pass.pc.transient_raw(pass.list, slots, (buffer, offset, generation), bytes, writes).ok_or(PackError::Slots)?;
        let bound = Bound::listed(&own, slots.unread_words, Listed::Transient);
        raws.insert(at, Raw { buffer: object, offset, stamps, bound });
        Ok(bound)
    }

    fn pc_root_view(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        slot: u8,
        kind: ViewKind,
        binding: &PcPassBinding,
    ) -> Result<Bound, PackError> {
        let Some(&Root::View(address, size)) = self.roots_raw(pass.compute).get(usize::from(slot)) else {
            once!(slot, "pc draw: a root view the title did not set, it reads zeros");
            return Ok(pass.null(kind));
        };
        if crate::shadow::in_null_page(address) {
            return Ok(pass.null(kind));
        }
        let key = (address, size | ROOT_VIEW);
        if let Some(raw) = rec.raws.get_mut(&(key.0, key.1, false)).filter(|raw| raw.stamps == rec.stamps) {
            rec.slots.raw_hits += 1;
            return Ok(pass.settle(&mut rec.slots, &mut raw.bound));
        }
        let bound = if self.upload_view(pass.list, address).is_some() {
            let block = self.upload_blocks.iter().find(|b| b.start <= address && address - b.start < b.len);
            let Some((into, len, (buffer, offset, _))) =
                block.and_then(|b| Some((address - b.start, b.len, b.copy.as_ref()?)))
            else {
                return Err(PackError::Upload);
            };
            Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, key, (buffer, offset + into, offset + len, None), len - into, false)?
        } else {
            let Some(shadow) = self.memo.find(address, 1, Asker::RootSrv) else {
                return Ok(pass.null(kind));
            };
            let left = shadow.left(address);
            refresh_root_srv(pass.list, shadow, address, size, left);
            let place = (&shadow.buffer, shadow.buffer_offset(address), shadow.resource_width(), Some(shadow.id()));
            Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, key, place, left, false)?
        };
        if binding.metadata.raw_bias.is_none() && bound.raw_bias != 0 {
            once!(slot, "pc draw: a root view not on 16 bytes, it reads zeros");
            return Ok(pass.null(kind));
        }
        Ok(bound)
    }

    fn pc_root_store(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>, slot: u8, kind: ViewKind) -> Result<Bound, PackError> {
        let address = match self.roots_raw(pass.compute).get(usize::from(slot)) {
            Some(&Root::View(address, _)) if !crate::shadow::in_null_page(address) => address,
            _ => return Ok(pass.null(kind)),
        };
        let stores = &pass.pipeline.stages;
        let writes = !crate::perf_flags::store_provenance() || stores.iter().any(|s| s.plan.store_provenance.writes_root_uav());
        let writable = |shadow: &&Arc<Shadow>| shadow.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let Some(shadow) = self.memo.find(address, 1, Asker::RootSrv).filter(writable) else {
            return Ok(pass.null(kind));
        };
        let left = shadow.left(address);
        shadow.refresh(pass.list, address, left, Ask::sizeless(Who::RootUav));
        if writes {
            shadow.gpu_writes_sizeless(pass.list, address, left);
        }
        let place = (&shadow.buffer, shadow.buffer_offset(address), shadow.resource_width(), Some(shadow.id()));
        Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, (address, ROOT_VIEW), place, left, true)
    }

    fn pc_root_block(&mut self, compute: bool, slot: u8) -> Option<TitleCbv> {
        let left = self.unsized_root(compute, slot).and_then(|at| {
            self.upload_left(at).or_else(|| Some(self.memo.find(at, 1, Asker::RootCbv)?.left(at)))
        });
        self.pc_root_block_sized(compute, slot, left)
    }

    fn pc_root_block_sized(&self, compute: bool, slot: u8, left: Option<u64>) -> Option<TitleCbv> {
        let whole = u64::from(ROOT_BLOCK_BYTES);
        match self.roots_raw(compute).get(usize::from(slot)) {
            Some(&Root::View(address, size)) if !crate::shadow::in_null_page(address) => {
                let bytes = if size == 0 { left.unwrap_or(whole) } else { size };
                TitleCbv::new(address, bytes.min(whole) as u32)
            }
            _ => None,
        }
    }

    fn upload_left(&self, address: u64) -> Option<u64> {
        let block = self.upload_blocks.iter().find(|b| b.start <= address && address - b.start < b.len)?;
        Some(block.len - (address - block.start))
    }

    fn unsized_root(&self, compute: bool, slot: u8) -> Option<u64> {
        match self.roots_raw(compute).get(usize::from(slot)) {
            Some(&Root::View(address, 0)) if !crate::shadow::in_null_page(address) => Some(address),
            _ => None,
        }
    }

    fn pc_block<'r>(
        &mut self,
        rec: &'r mut PcRecorder,
        pass: &Pass<'_>,
        block: TitleCbv,
        reach: u64,
    ) -> Option<&'r Block> {
        let (va, bytes) = (block.va(), block.bytes());
        let stamps = rec.stamps;
        let held = rec.blocks.get(&(va, bytes));
        if held.is_none_or(|held| held.stamps != stamps || held.width - held.offset < reach) {
            let made = self.pc_block_made(pass, va, bytes, reach, stamps)?;
            rec.slots.keep(pass.list, made.buffer.resource());
            rec.blocks.insert((va, bytes), made);
        }
        rec.blocks.get(&(va, bytes))
    }

    fn fed_owner(&mut self, va: u64, size: u64) -> Option<&'static Arc<Shadow>> {
        let fed = crate::heapfeed::copy_holding(va, size)?;
        let owner = self.memo.find(va, size, Asker::Constants)?;
        Arc::ptr_eq(owner, fed).then_some(fed)
    }

    fn pc_fed_block(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, block: TitleCbv,
    ) -> Option<(&'static Arc<Shadow>, u64, u64)> {
        let (va, size) = (block.va(), u64::from(block.bytes()));
        let shadow = self.fed_owner(va, size)?;
        shadow.refresh(pass.list, va, size, Ask::sized(Who::TableCbv, size));
        rec.slots.keep(pass.list, &shadow.buffer);
        Some((shadow, shadow.buffer_offset(va), shadow.resource_width()))
    }

    fn pc_block_made(&mut self, pass: &Pass<'_>, va: u64, bytes: u32, reach: u64, stamps: Stamps) -> Option<Block> {
        match table_constants(pass.list, pass.host, &mut self.memo, va, bytes, reach)? {
            Constants::At((buffer, width), offset, _, source) => {
                let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
                let buffer = match source {
                    ConstantSource::Shadow(Some((shadow, _))) if shadow.buffer.as_raw() == buffer.as_raw() => BlockBuffer::Copy(shadow),
                    _ => BlockBuffer::Scratch(buffer),
                };
                Some(Block { buffer, offset, width, gpu, stamps, padded: 0 })
            }
            Constants::InHeap(_) => None,
        }
    }

    fn pc_window(slots: &mut ListSlots, pass: &Pass<'_>, offset: u64, bytes: u32) -> Option<(PcViewHandle, u32)> {
        let window = Self::pc_window_at(pass, offset, bytes)?;
        slots.raw_persistent += 1;
        Some(window)
    }

    fn pc_window_at(pass: &Pass<'_>, offset: u64, bytes: u32) -> Option<(PcViewHandle, u32)> {
        let (at, raw_bias) = IdentityHeap::window_at(offset);
        let window = pass.pc.fed_window(at)?;
        if bytes == 0 || !raw_bias.is_multiple_of(4) || u64::from(raw_bias) + u64::from(bytes) > window.bytes {
            return None;
        }
        Some((window.handle, raw_bias))
    }

    fn pc_constants(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        block: TitleCbv,
        binding: &PcPassBinding,
        policy: RawReadPolicy,
    ) -> Result<Bound, PackError> {
        let min = policy.min();
        let key = (block.va(), u64::from(block.bytes()));
        let bytes = u64::from(if policy.zero_tail { block.bytes() } else { block.view_bytes() });
        if block.bytes() >= min {
            if let Some((shadow, offset, width)) = self.pc_fed_block(rec, pass, block) {
                if !policy.zero_tail && binding.metadata.raw_bias.is_some()
                    && let Some((handle, raw_bias)) = Self::pc_window(&mut rec.slots, pass, offset, block.bytes())
                {
                    return Ok(Bound::pooled(handle, raw_bias, block.bytes(), 1));
                }
                if raw_bytes(bytes, offset, width) >= min {
                    note_exact_srv(&mut rec.work, policy, u64::from(block.bytes()));
                    let place = (&shadow.buffer, offset, width, Some(shadow.id()));
                    return Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, key, place, bytes, false)
                        .map(|bound| Bound { byte_length: block.bytes().min(bound.byte_length), lasting: Lasting::List(Listed::CbvRaw), ..bound });
                }
            } else {
                rec.needs |= NEEDS_COUNTS;
                self.pc_block(rec, pass, block, 0).ok_or(PackError::Upload)?;
                let made = rec.blocks.get(&(block.va(), block.bytes())).ok_or(PackError::Upload)?;
                if raw_bytes(bytes, made.offset, made.width) >= min {
                    let place = (made.buffer.resource(), made.offset, made.width, made.buffer.generation());
                    return Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, key, place, bytes, false)
                        .map(|bound| Bound { byte_length: block.bytes().min(bound.byte_length), lasting: Lasting::List(Listed::CbvUpload), ..bound });
                }
            }
        }

        rec.needs |= NEEDS_COUNTS;
        let at = (block.va(), block.bytes());
        if !rec.blocks.get(&at).is_some_and(|made| made.stamps == rec.stamps && made.padded >= min) {
            let Some(made) = self.pc_padded_constant(rec, pass, block, min) else {
                return Ok(pass.null(ViewKind::RawBuffer));
            };
            rec.slots.keep(pass.list, made.buffer.resource());
            rec.blocks.insert(at, made);
        }
        let made = rec.blocks.get(&at).ok_or(PackError::Upload)?;
        let place = (made.buffer.resource(), made.offset, made.width, made.buffer.generation());
        Self::pc_raw(&mut rec.raws, &mut rec.slots, rec.stamps, pass, key, place, bytes.max(u64::from(min)), false)
            .map(|bound| Bound { byte_length: block.bytes(), lasting: Lasting::List(Listed::CbvUpload), ..bound })
    }

    fn pc_padded_constant(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, block: TitleCbv, min: u32,
    ) -> Option<Block> {
        let (address, bytes) = (block.va(), u64::from(block.bytes()));
        let room = u64::from(block.view_bytes().max(min)).next_multiple_of(256);
        let miss = if block.bytes() < min { InPlaceMiss::Short } else { InPlaceMiss::Reach };
        let copy = self.memo.find(address, 1, Asker::Constants);
        if copy.is_some_and(|copy| copy.left(address) < bytes) {
            return None;
        }
        let (buffer, offset, gpu) = if let Some(copy) = copy.filter(|copy| only_card_holds(copy, address, bytes)) {
            let (buffer, offset) = card_padded(rec, pass, copy, (address, bytes), room, miss, CopySite::RawCbv)?;
            let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
            (buffer, offset, gpu)
        } else {
            let (buffer, offset, gpu, data) = pass.list.scratch_view(room)?;
            title_padded(rec, pass, data, (address, bytes), room, miss);
            (buffer.to_owned(), offset, gpu)
        };
        let width = buffer_width(&buffer);
        Some(Block { buffer: BlockBuffer::Scratch(buffer), offset, width, gpu, stamps: rec.stamps, padded: room as u32 })
    }

    fn pc_banks(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, row: &mut Row,
    ) -> Result<[u64; PcCbvBank::COUNT], PackError> {
        let meta = pass.meta;
        let Row { banks, color_cbvs, needs, .. } = row;
        let census = meta.draw_record.is_some() && crate::perf_flags::mesh_diag();
        let sources = meta.cbv_bank_sources.iter().zip(&meta.plan.bank_reads);
        for ((at, span), (source, &read)) in banks.iter_mut().zip(&meta.cbv_banks).zip(sources) {
            rec.needs = 0;
            let block = match *source {
                PcCbvBankSource::Unused => continue,
                PcCbvBankSource::PassUserData => {
                    if meta.draw_record.is_some() && meta.pass_cbv_words.is_empty() {
                        *at = zero_cb().ok_or(PackError::Bank(PcCbvBank::PassB2))?.1;
                        continue;
                    }
                    self.pc_emitted_pass_words(rec, pass);
                    *at = rec.pass_words.of(pass.list, &rec.words, u64::from(span.byte_len))?;
                    continue;
                }
                PcCbvBankSource::RootCbv { slot } => self.pc_root_block(pass.compute, slot),
                PcCbvBankSource::TableCbv { .. } if rec.same[read as usize] => continue,
                PcCbvBankSource::TableCbv { .. } => rec.heads[read as usize].constant(),
            };
            if census && let Some(cbv) = color_cbvs.get_mut(span.bank.as_usize()) {
                *cbv = block;
            }
            *at = match block {
                Some(block) => self.pc_bank(rec, pass, block.for_bank(meta.plan.bank_exact[span.bank.as_usize()]),
                    u64::from(meta.plan.bank_reach(*span)), u64::from(meta.plan.bank_min[span.bank.as_usize()]), source, span.bank),
                None => zero_cb().map(|(_, gpu)| *gpu),
            }
            .ok_or(PackError::Bank(span.bank))?;
            if let Some(needs) = needs.get_mut(read as usize) {
                *needs |= rec.needs;
            }
        }
        Ok(*banks)
    }

    #[allow(clippy::too_many_arguments)]
    fn pc_bank(
        &mut self,
        rec: &mut PcRecorder,
        pass: &Pass<'_>,
        block: TitleCbv,
        reach: u64,
        needed: u64,
        source: &PcCbvBankSource,
        bank: PcCbvBank,
    ) -> Option<u64> {
        if matches!(source, PcCbvBankSource::RootCbv { .. })
            && u64::from(block.bytes()) >= needed
            && let Some((_, gpu)) = self.upload_view(pass.list, block.va()).filter(|(_, gpu)| gpu.is_multiple_of(256))
        {
            return Some(gpu);
        }
        let held = u64::from(block.bytes());
        let (miss, unaligned_gpu, in_place_source) = if let Some((shadow, offset, width)) = self.pc_fed_block(rec, pass, block) {
            let gpu = shadow.gpu(block.va());
            match InPlaceMiss::of(gpu, held, needed, width - offset, reach) {
                Some(miss) => (miss, gpu, Some(CbvSource::Fed)),
                None => return Some(gpu),
            }
        } else if let Some(made) = self.pc_block(rec, pass, block, reach) {
            match InPlaceMiss::of(made.gpu, held, needed, made.width - made.offset, reach) {
                Some(miss) => {
                    let source = match &made.buffer {
                        BlockBuffer::Copy(copy) => Some(CbvSource::of(Some(copy))),
                        BlockBuffer::Scratch(_) => None,
                    };
                    (miss, made.gpu, source)
                }
                None => {
                    let gpu = made.gpu;
                    rec.needs |= NEEDS_COUNTS;
                    return Some(gpu);
                }
            }
        } else {
            (InPlaceMiss::Reach, 0, None)
        };
        rec.needs |= NEEDS_COUNTS;
        let key = (block.va(), block.bytes());
        if let Some(&(gpu, room, stamps)) = rec.filled.get(&key)
            && stamps == rec.stamps && room >= reach
        {
            return Some(gpu);
        }
        let room = u64::from(block.view_bytes()).max(reach).next_multiple_of(256);
        let copy = self.memo.find(block.va(), held, Asker::Constants);
        let bytes = copy.map_or(held, |copy| held.min(copy.left(block.va())));
        if bytes == 0 {
            return zero_cb().map(|(_, gpu)| *gpu);
        }
        let site = if matches!(source, PcCbvBankSource::RootCbv { .. }) { CopySite::RootBank } else { CopySite::TableBank };
        let gpu = if let Some(copy) = copy.filter(|copy| only_card_holds(copy, block.va(), bytes)) {
            let (buffer, offset) = card_padded(rec, pass, copy, (block.va(), bytes), room, miss, site)?;
            unsafe { buffer.GetGPUVirtualAddress() + offset }
        } else {
            let (gpu, data) = pass.list.scratch(room)?;
            title_padded(rec, pass, data, (block.va(), bytes), room, miss);
            gpu
        };
        if matches!(miss, InPlaceMiss::Align) && crate::perf_flags::pc_native_telemetry() {
            let source = in_place_source.unwrap_or_else(|| CbvSource::of(copy.map(|copy| copy.as_ref())));
            telemetry::align(source, bank.as_usize(), unaligned_gpu, held);
        }
        rec.filled.insert(key, (gpu, room, rec.stamps));
        Some(gpu)
    }

    fn pc_title_row(&self, meta: &PcPassPipelineMeta, block: &mut [u32]) -> bool {
        let Some(record) = meta.draw_record else { return false };
        let mut words = [0; 4];
        if record.title_constant_slot != larp_shader_abi::pc::PC_DRAW_RECORD_NO_SLOT
            && let Some(Root::Constants(values)) = self.roots_raw(false).get(usize::from(record.title_constant_slot))
        {
            for (i, word) in words.iter_mut().enumerate() {
                *word = values.get(i).copied().unwrap_or_default();
            }
        }
        let changed = block[..4] != words;
        block[..4].copy_from_slice(&words);
        changed
    }

    #[inline(always)]
    fn pc_emitted_pass_words(&self, rec: &mut PcRecorder, pass: &Pass<'_>) {
        if crate::perf_flags::pc_material_verify() {
            self.pc_noted_pass_words(rec, pass);
        } else {
            self.pc_pass_words(&mut rec.words, pass);
        }
    }

    fn pc_pass_words(&self, words: &mut Vec<u32>, pass: &Pass<'_>) {
        words.clear();
        words.resize(pass.meta.pass_cbv_words.last().map_or(0, |word| word.index as usize + 1), 0);
        for &PcPassCbvWordDesc { index, slot, root_kind, dword, .. } in &pass.meta.pass_cbv_words {
            words[index as usize] = match root_kind {
                PcPassCbvWordKind::Constants => match self.roots_raw(pass.compute).get(usize::from(slot)) {
                    Some(Root::Constants(constants)) => constants.get(dword as usize).copied().unwrap_or(0),
                    _ => 0,
                },
                PcPassCbvWordKind::Other(kind) => self.host_word(pass.compute, kind, slot, dword, None),
            };
        }
    }
}
