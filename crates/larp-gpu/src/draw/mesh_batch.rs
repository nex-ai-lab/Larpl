//! Batches of title mesh draws, recorded through [`crate::mesh_multidraw`].

use std::fmt;
use std::sync::atomic::AtomicUsize;

use larp_shader_abi::pc::{PcCbvBank, PcCbvBankSource};

use crate::descriptor::host::TitleCbv;
use crate::heapfeed::{self, ColorCbvMemory};

use super::*;
use crate::mesh_multidraw::{
    ARGUMENT_ALIGNMENT, MeshArgumentBuffer, MeshArgumentRings, MeshBatchItem, MeshEmission, MeshSignatureCache,
};
use super::mesh_contract::MeshBindlessBatch;
use super::pc_pass::PackError;

mod pc;

const DISPATCH_MESH: u32 = 10;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Pipeline,
    ArgumentBuffer,
    ArgumentSpan,
    ArgumentBounds,
    ArgumentShadow,
    ArgumentRing,
    ArgumentSlot,
    Signatures,
    Bind,
    StaticTable,
    IdentityHeap,
    Source,
    ViewKind,
    Unrouted,
    Structure,
    Bank,
    Upload,
    ViewSlots,
    StaticSlice,
    Record,
    ViewId,
    Dispatch,
    Dropped,
    NoPcMeta,
}

impl From<PackError> for Refusal {
    fn from(why: PackError) -> Self {
        match why {
            PackError::NoIdentityHeap => Self::IdentityHeap,
            PackError::Source(_) => Self::Source,
            PackError::Kind(_) => Self::ViewKind,
            PackError::Unrouted(_) => Self::Unrouted,
            PackError::Structure(..) => Self::Structure,
            PackError::Bank(_) => Self::Bank,
            PackError::Upload => Self::Upload,
            PackError::Slots => Self::ViewSlots,
            PackError::StaticSlice => Self::StaticSlice,
            PackError::Record => Self::Record,
            PackError::ViewId(_) => Self::ViewId,
            PackError::Dispatch => Self::Dispatch,
        }
    }
}

const REFUSALS: [Refusal; 24] = [
    Refusal::Pipeline,
    Refusal::ArgumentBuffer,
    Refusal::ArgumentSpan,
    Refusal::ArgumentBounds,
    Refusal::ArgumentShadow,
    Refusal::ArgumentRing,
    Refusal::ArgumentSlot,
    Refusal::Signatures,
    Refusal::Bind,
    Refusal::StaticTable,
    Refusal::IdentityHeap,
    Refusal::Source,
    Refusal::ViewKind,
    Refusal::Unrouted,
    Refusal::Structure,
    Refusal::Bank,
    Refusal::Upload,
    Refusal::ViewSlots,
    Refusal::StaticSlice,
    Refusal::Record,
    Refusal::ViewId,
    Refusal::Dispatch,
    Refusal::Dropped,
    Refusal::NoPcMeta,
];

const SPLIT: usize = REFUSED + REFUSALS.len();
const BANK_SPLITS: usize = SPLIT + 8;
const RUNS: usize = BANK_SPLITS + PcCbvBank::COUNT;
const CENSUS: usize = RUNS + 2;
const DETAILS: usize = super::pc_pass::MeshRunStats::DETAILS;
const CLASSES: usize = ColorCbvMemory::COUNT;
const INLINED: usize = CENSUS + 2 * CLASSES;
pub(super) const INLINE_COUNTS: usize = 6;
const COUNTERS: usize = INLINED + INLINE_COUNTS;
const BATCHES: usize = 0;
const DRAWS: usize = 1;
const EMITTED: usize = 2;
const REFUSED: usize = 5;

#[repr(align(64))]
struct Counters<const N: usize>([AtomicU64; N]);

type BatchCounters = Counters<COUNTERS>;

impl<const N: usize> Counters<N> {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }

    fn add(&self, shared: bool, slot: usize, count: u64) {
        let cell = &self.0[slot];
        if shared {
            cell.fetch_add(count, Ordering::Relaxed);
        } else {
            cell.store(cell.load(Ordering::Relaxed) + count, Ordering::Relaxed);
        }
    }
}

impl BatchCounters {
    fn record(&self, shared: bool, draws: u64, outcome: &Result<MeshEmission, Refusal>) {
        match outcome {
            Ok(emission) => {
                self.add(shared, BATCHES, 1);
                self.add(shared, DRAWS, draws);
                let MeshEmission {
                    dispatch_only,
                    layout_a,
                    sequential,
                } = *emission;
                for (index, count) in [dispatch_only, layout_a, sequential]
                    .into_iter()
                    .enumerate()
                {
                    if count != 0 {
                        self.add(shared, EMITTED + index, count.into());
                    }
                }
            }
            Err(refusal) => self.add(shared, REFUSED + *refusal as usize, 1),
        }
    }
}

const SHARD_COUNT: usize = 256;
static SHARDS: [BatchCounters; SHARD_COUNT] = [const { BatchCounters::new() }; SHARD_COUNT];
static OVERFLOW: BatchCounters = BatchCounters::new();
static DETAIL_SHARDS: [Counters<DETAILS>; SHARD_COUNT + 1] = [const { Counters::new() }; SHARD_COUNT + 1];
static CLAIMED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static SHARD_INDEX: usize = CLAIMED.fetch_add(1, Ordering::Relaxed).min(SHARD_COUNT);
    static BATCH_SHARD: Option<&'static BatchCounters> = SHARD_INDEX.with(|&index| SHARDS.get(index));
}

pub(super) fn note_color_cbvs(
    sources: &[PcCbvBankSource; PcCbvBank::COUNT], cbvs: &[Option<TitleCbv>; 4],
) {
    BATCH_SHARD.with(|shard| {
        let counts = shard.unwrap_or(&OVERFLOW);
        for bank in [0, 1, 3] {
            let PcCbvBankSource::TableCbv { table_slot: table @ (1 | 2), .. } = sources[bank] else {
                continue;
            };
            let memory = cbvs[bank].map_or(ColorCbvMemory::NullOrEnded, |block| {
                heapfeed::color_cbv_memory(block.va(), u64::from(block.for_bank(true).bytes()))
            });
            counts.add(shard.is_none(), CENSUS + (usize::from(table) - 1) * CLASSES + memory as usize, 1);
        }
    });
}

#[inline]
pub(super) fn note_inline_sources(sources: [u64; INLINE_COUNTS]) {
    BATCH_SHARD.with(|shard| {
        let counts = shard.unwrap_or(&OVERFLOW);
        for (slot, count) in sources.into_iter().enumerate().filter(|&(_, count)| count != 0) {
            counts.add(shard.is_none(), INLINED + slot, count);
        }
    });
}

const CLOSE_SOURCES: usize = 16;
static CLOSE_T1_SOURCES: [AtomicU64; CLOSE_SOURCES] = [const { AtomicU64::new(0) }; CLOSE_SOURCES];

fn note_distinct(sources: &[AtomicU64; CLOSE_SOURCES], address: u64) {
    if sources[CLOSE_SOURCES - 1].load(Ordering::Relaxed) != 0 {
        return;
    }
    for source in sources {
        let held = match source.load(Ordering::Relaxed) {
            0 => source.compare_exchange(0, address, Ordering::Relaxed, Ordering::Relaxed).err(),
            held => Some(held),
        };
        if held.is_none_or(|held| held == address) {
            return;
        }
    }
}

pub(super) fn note_close_t1_source(address: u64) {
    note_distinct(&CLOSE_T1_SOURCES, address);
}

struct SourceAddresses<'a>(&'a [AtomicU64; CLOSE_SOURCES]);

impl fmt::Display for SourceAddresses<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = self.0.iter().map(|source| source.load(Ordering::Relaxed)).filter(|&address| address != 0);
        f.write_str("[")?;
        for (nth, address) in held.enumerate() {
            write!(f, "{}{address:#x}", if nth == 0 { "" } else { ", " })?;
        }
        f.write_str("]")
    }
}

struct LateWrites(Option<u64>);

impl fmt::Display for LateWrites {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(count) => count.fmt(f),
            None => f.write_str("n/a"),
        }
    }
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn inline_totals() -> [u64; INLINE_COUNTS] {
    batch_totals()[INLINED..].try_into().unwrap()
}

struct CbvCensus<'a>(&'a [u64; CLASSES]);

impl fmt::Display for CbvCensus<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [transient, matcb, slab, heap0, heap1, heap2, heap3, heap4, heap5, gpupool, other, null_or_ended] =
            *self.0;
        let certified = transient + matcb + slab;
        let uncertified = self.0.iter().sum::<u64>() - certified;
        write!(f,
            "[transient={transient} matcb={matcb} constant_slab={slab} frame_heap_0={heap0} frame_heap_1={heap1} \
             frame_heap_2={heap2} frame_heap_3={heap3} frame_heap_4={heap4} frame_heap_5={heap5} \
             gpupool={gpupool} other={other} null_or_ended={null_or_ended} certified={certified} uncertified={uncertified}]"
        )
    }
}

fn log_color_cbvs(totals: &[u64]) {
    let (t1, t2) = totals.split_first_chunk::<CLASSES>().unwrap();
    tracing::info!(
        t1 = %CbvCensus(t1),
        t2 = %CbvCensus(t2.try_into().unwrap()),
        cpu_constants_moved = heapfeed::CPU_CONSTANTS_MOVED.load(Ordering::Relaxed),
        inline_bind_waits = heapfeed::INLINE_BIND_WAITS.load(Ordering::Relaxed),
        certified_alias_views = heapfeed::certified_alias_views(),
        certified_store_overlaps = heapfeed::certified_store_overlaps(),
        decertified = heapfeed::pool_decertified_mask(),
        "mesh g0 color cbv census"
    );
}

fn log_inline_sources([cpu_t1, cpu_t2, card_t1, card_t2, close_t1, close_t2]: [u64; INLINE_COUNTS]) {
    tracing::info!(
        inline_cpu_t1 = cpu_t1,
        inline_cpu_t2 = cpu_t2,
        inline_card_t1 = card_t1,
        inline_card_t2 = card_t2,
        inline_close_t1 = close_t1,
        inline_close_t2 = close_t2,
        inline_close_t1_sources = %SourceAddresses(&CLOSE_T1_SOURCES),
        inline_late_writes = %LateWrites(crate::perf_flags::pc_material_verify().then(crate::inlinecheck::late_writes)),
        cpu_constants_moved = heapfeed::CPU_CONSTANTS_MOVED.load(Ordering::Relaxed),
        inline_bind_waits = heapfeed::INLINE_BIND_WAITS.load(Ordering::Relaxed),
        certified_alias_views = heapfeed::certified_alias_views(),
        certified_store_overlaps = heapfeed::certified_store_overlaps(),
        decertified = heapfeed::pool_decertified_mask(),
        "mesh inlined constants"
    );
    heapfeed::log_constant_slab();
}

fn batch_totals() -> [u64; COUNTERS] {
    let mut totals = OVERFLOW
        .0
        .each_ref()
        .map(|counter| counter.load(Ordering::Relaxed));
    let used = CLAIMED.load(Ordering::Relaxed).min(SHARD_COUNT);
    for shard in &SHARDS[..used] {
        for (total, counter) in totals.iter_mut().zip(&shard.0) {
            *total += counter.load(Ordering::Relaxed);
        }
    }
    totals
}

pub unsafe fn draw_bindless_batch(batch: &MeshBindlessBatch<'_>) -> bool {
    let mut drawn = false;
    crate::list::with_state(batch.command_list as This, |list, state| {
        drawn = state.draw_bindless_batch(list, batch);
    });
    drawn
}

/// Logs what the batches became; silent if none arrived.
pub fn log_title_batches() {
    let totals = batch_totals();
    if crate::perf_flags::mesh_diag() {
        log_color_cbvs(&totals[CENSUS..INLINED]);
    }
    log_inline_sources(totals[INLINED..].try_into().unwrap());
    let refused: Vec<_> = REFUSALS
        .iter()
        .zip(&totals[REFUSED..])
        .filter(|&(_, &count)| count != 0)
        .collect();
    let batches = totals[BATCHES];
    if batches == 0 && refused.is_empty() {
        return;
    }
    let [legacy_rows, split_b2, split_inline_t0, split_inline, split_layer, joined_runs, mesh_fixed_records, mesh_record_bytes] =
        totals[SPLIT..BANK_SPLITS].try_into().unwrap();
    let banks = &totals[BANK_SPLITS..RUNS];
    if crate::perf_flags::mesh_diag() {
        let mut details = [0; DETAILS];
        for shard in &DETAIL_SHARDS {
            for (total, counter) in details.iter_mut().zip(&shard.0) {
                *total += counter.load(Ordering::Relaxed);
            }
        }
        super::pc_pass::MeshRunStats::log(&details, totals[RUNS], totals[RUNS + 1]);
    }
    tracing::info!(mesh_fixed_records, mesh_record_bytes, joined_runs,
        legacy_rows, split_b2, split_inline_t0, split_inline, split_layer,
        split_bank_b0 = banks[0], split_bank_b1 = banks[1], split_bank_b3 = banks[3],
        split_bank_b7 = banks[4], split_bank_b8 = banks[5], split_bank_b9 = banks[6], split_bank_b10 = banks[7],
        split_bank_b11 = banks[8], split_bank_b12 = banks[9], split_bank_b13 = banks[10], split_bank_b14 = banks[11],
        "mesh record splits");
    let [dispatch_only, layout_a, sequential] = totals[EMITTED..REFUSED].try_into().unwrap();
    tracing::info!(
        batches,
        draws = totals[DRAWS],
        dispatch_only,
        layout_a,
        sequential,
        ?refused,
        "mesh multi-draw batches"
    );
}

fn argument_span(items: &[MeshBatchItem]) -> Option<(u32, u64)> {
    if items[0].groups_y_or_stride == 0 {
        return None;
    }
    let offsets = || items.iter().map(|item| item.arg_offset_or_groups_x);
    let (low, high) = (offsets().min()?, offsets().max()?);
    offsets()
        .all(|offset| offset.is_multiple_of(ARGUMENT_ALIGNMENT))
        .then_some((low, u64::from(high - low) + 12))
}

#[inline]
fn unlikely(value: bool) -> bool {
    #[cold]
    fn cold() {}
    if value {
        cold();
    }
    value
}

fn mesh_addresses(items: &[MeshBatchItem], start: u64, low: u32) -> impl Iterator<Item = u64> {
    items
        .iter()
        .map(move |item| start + u64::from(item.arg_offset_or_groups_x - low))
}

#[cold]
fn record_mesh_reads(
    list: &HostList,
    pipeline: This,
    items: &[MeshBatchItem],
    shadow: &Shadow,
    start: u64,
    low: u32,
) {
    if crate::pipeline::flicker_shader_class(pipeline) != Some("foliage") {
        return;
    }
    let (pso, shader) = crate::pipeline::indirect_drop_identity(pipeline);
    let template = crate::flicker_indirect::Read {
        frame: crate::frame::current(),
        pso: pso.unwrap_or_default(),
        shader: shader.unwrap_or_default(),
        kind: DISPATCH_MESH,
        stride: 12,
        max: 1,
        list: list.id(),
        copy: shadow.id(),
        addr: start,
        bytes: 12,
        owned: shadow.only_held(),
        unwatched: shadow.unwatched(),
        count: false,
    };
    for addr in mesh_addresses(items, start, low) {
        let read = crate::flicker_indirect::Read { addr, ..template };
        list.note_flicker_indirect(|notes| notes.reader(read));
        crate::flicker_indirect::record_check(
            list,
            (&shadow.buffer, shadow.offset(read.addr)),
            None,
            read,
        );
    }
}

impl State {
    fn mesh_argument_range(
        &mut self, list: &HostList, resource: This, items: &[MeshBatchItem],
    ) -> Result<(Held, u64, u32, u64), Refusal> {
        let (data, size) = crate::resource::buffer_bytes(resource).ok_or(Refusal::ArgumentBuffer)?;
        let (low, len) = argument_span(items).ok_or(Refusal::ArgumentSpan)?;
        if u64::from(low) + len > size {
            return Err(Refusal::ArgumentBounds);
        }
        let start = data as u64 + u64::from(low);
        let shadow = self.memo.find_held(start, len, Asker::Indirect).ok_or(Refusal::ArgumentShadow)?;
        let stride = u32::from(items[0].groups_y_or_stride);
        let adjacent = |a: &MeshBatchItem, b: &MeshBatchItem| {
            b.arg_offset_or_groups_x == a.arg_offset_or_groups_x.wrapping_add(stride)
        };
        for run in items.chunk_by(adjacent) {
            let at = data as u64 + u64::from(run[0].arg_offset_or_groups_x);
            let len = (run.len() as u64 - 1) * u64::from(stride) + 12;
            shadow.refresh(list, at, len, Ask::sized(Who::Indirect, len));
        }
        Ok((shadow, start, low, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(offset: u32) -> MeshBatchItem {
        MeshBatchItem {
            pipeline_key: 1,
            sequence: 0,
            flags: 1,
            arg_offset_or_groups_x: offset,
            groups_y_or_stride: 32,
            groups_z_or_ring: 0,
            arg_buffer_gpu_va: 0,
            draw_view_gpu_va: 0,
            table_compat_key: 2,
        }
    }

    #[test]
    fn mesh_g0_census_keeps_t1_and_t2_separate() {
        let base = 0x7fff_feda_0000;
        let range = |at| (at, at + 32);
        let heaps = std::array::from_fn(|heap| {
            std::array::from_fn(|slot| range(base + (heap * 3 + slot) as u64 * 64))
        });
        let gpupool = range(base + 18 * 64);
        heapfeed::publish_cbv_regions(heaps, gpupool);
        for (heap, slots) in heaps.into_iter().enumerate() {
            for (at, _) in slots {
                assert_eq!(heapfeed::color_cbv_memory(at, 32) as usize, ColorCbvMemory::FrameHeap0 as usize + heap);
                assert!(matches!(heapfeed::color_cbv_memory(at, 33), ColorCbvMemory::Other));
            }
        }
        let table = |table_slot| PcCbvBankSource::TableCbv { table_slot, entry_idx: 0 };
        let mut sources = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
        sources[..4].copy_from_slice(&[table(1), table(2), table(2), table(0)]);
        let cbv = TitleCbv::new(gpupool.0 + 15, 17);
        let before = BATCH_SHARD.with(|shard| {
            shard.unwrap().0.each_ref().map(|cell| cell.load(Ordering::Relaxed))
        });
        let ((), allocations) = crate::pacing::counting::allocations(|| {
            note_color_cbvs(&sources, &[cbv, None, cbv, cbv]);
        });
        assert_eq!(allocations, 0);
        note_inline_sources([1, 2, 3, 4, 5, 6]);
        let after = BATCH_SHARD.with(|shard| {
            shard.unwrap().0.each_ref().map(|cell| cell.load(Ordering::Relaxed))
        });
        let mut expected = before;
        expected[CENSUS + ColorCbvMemory::GpuPool as usize] += 1;
        expected[CENSUS + CLASSES + ColorCbvMemory::NullOrEnded as usize] += 1;
        for (count, added) in expected[INLINED..].iter_mut().zip(1..) {
            *count += added;
        }
        assert_eq!(after, expected);
    }

    #[test]
    fn close_sources_keep_the_first_distinct_addresses() {
        let sources = [const { AtomicU64::new(0) }; CLOSE_SOURCES];
        assert_eq!(SourceAddresses(&sources).to_string(), "[]");
        for address in [0x9000, 0x7000, 0x9000, 0x7000] {
            note_distinct(&sources, address);
        }
        assert_eq!(SourceAddresses(&sources).to_string(), "[0x9000, 0x7000]");
        for address in 1..=2 * CLOSE_SOURCES as u64 {
            note_distinct(&sources, address);
        }
        let held = sources.each_ref().map(|source| source.load(Ordering::Relaxed));
        assert_eq!(held[..2], [0x9000, 0x7000]);
        assert!(held[2..].iter().copied().eq(1..=CLOSE_SOURCES as u64 - 2));
    }

    #[test]
    fn late_writes_are_a_number_only_when_they_were_looked_for() {
        assert_eq!([None, Some(0), Some(7)].map(|count| LateWrites(count).to_string()), ["n/a", "0", "7"]);
    }

    #[test]
    fn mesh_flicker_reads_use_original_offsets() {
        let items = [
            item(96),
            item(32),
            item(96),
        ];
        let addresses: Vec<_> = mesh_addresses(&items, 0x1020, 32).collect();
        assert_eq!(addresses, [0x1060, 0x1020, 0x1060]);
    }

    #[test]
    fn mesh_batch_argument_span_covers_the_last_slot_at_any_dword_phase() {
        let at = item;
        assert_eq!(argument_span(&[at(96), at(32), at(160)]), Some((32, 140)));
        assert_eq!(argument_span(&[at(48)]), Some((48, 12)));
        assert_eq!(argument_span(&[at(32), at(80)]), Some((32, 60)));
        let heap = |offset| MeshBatchItem { flags: 2, groups_y_or_stride: 16, ..at(offset) };
        assert_eq!(argument_span(&[heap(96), heap(40), heap(20)]), Some((20, 88)));
        assert_eq!(argument_span(&[heap(96), heap(42)]), None);
        let direct = MeshBatchItem {
            groups_y_or_stride: 0,
            ..at(0)
        };
        assert_eq!(argument_span(&[direct]), None);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    mod title_buffers {
        use super::*;
        use crate::descriptor::host::rig::{TitleWorld, in_child, title_buffer};
        use crate::draw::mesh_contract::{MeshBindlessItem, MeshSharedRoots, NO_ROOT, NO_ROWS};
        use crate::pipeline::host::GraphicsState;

        const VS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/identity-heap-vs.dxbc");
        const PS: &[u8] = include_bytes!("../../../larp-shader/tests/pc-fixtures/identity-heap-ps.dxbc");
        const BYTES: u32 = 0x400;
        const REFUSED_ARGUMENTS: [(bool, u32, u16, Refusal); 4] = [
            (false, 0, 16, Refusal::ArgumentBuffer),
            (true, 0, 0, Refusal::ArgumentSpan),
            (true, 0x42, 16, Refusal::ArgumentSpan),
            (true, BYTES - 8, 16, Refusal::ArgumentBounds),
        ];

        fn arguments() -> (This, u64) {
            let at = title_buffer(2);
            let words = [1, 0, 0, 0, BYTES, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            (crate::resource::addressed_for_paging_test(at, &words), at)
        }

        fn relayed(test: &str) -> bool {
            let Some(log) = in_child(test) else { return false };
            assert!(log.contains("PASS") || log.contains("SKIP"), "{log}");
            true
        }

        #[test]
        fn mesh_batch_joins_heap_slots_of_cullers_at_different_dword_phases() {
            if relayed("draw::mesh_batch::tests::title_buffers::mesh_batch_joins_heap_slots_of_cullers_at_different_dword_phases") {
                return;
            }
            let _world = TitleWorld::new(64, 16, 7);
            let (resource, at) = arguments();
            let list = crate::host::host().unwrap().new_list().unwrap();
            let mut state = Box::<State>::default();
            let offsets = [0x100, 0x110, 0x48, 0x58, 0x24];
            let items = offsets.map(|offset| MeshBatchItem { flags: 2, groups_y_or_stride: 16, ..item(offset) });
            let (shadow, start, low, len) = state.mesh_argument_range(&list, resource, &items).expect("one range over every slot");
            assert_eq!((start, low, len), (at + 0x24, 0x24, 0x110 - 0x24 + 12));
            let ring = MeshArgumentBuffer::new(&shadow.buffer, shadow.offset(start), len).unwrap();
            let base = ring.gpu_va();
            let window = [Some(ring)];
            let rings = MeshArgumentRings { slots32: &[], slots16: &window };
            for (offset, item) in offsets.into_iter().zip(items) {
                assert_eq!(base + u64::from(offset - low), shadow.gpu(at + u64::from(offset)));
                let rebased = |arg_offset_or_groups_x| MeshBatchItem { arg_offset_or_groups_x, arg_buffer_gpu_va: base, ..item };
                assert!(rings.hold(&rebased(offset - low)), "{offset:#x}");
                assert!(!rings.hold(&rebased(offset - low + 2)) && !rings.hold(&rebased(offset - low + len as u32)));
            }
            list.close();
            println!("PASS mixed phases");
        }

        #[test]
        fn mesh_batch_refused_before_its_first_draw_is_counted_under_its_reason() {
            if relayed("draw::mesh_batch::tests::title_buffers::mesh_batch_refused_before_its_first_draw_is_counted_under_its_reason") {
                return;
            }
            let world = TitleWorld::new(64, 16, 7);
            let host = crate::host::host().unwrap();
            if let Err(why) = crate::pipeline::pc_root::check_pc_bindless_admission(&host.device) {
                println!("SKIP SM 6.6: {why:?}");
                return;
            }
            crate::shader_replace::open().unwrap();
            let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
            let shaders = vec![crate::pipeline::shader("vertex", VS), crate::pipeline::shader("pixel", PS)];
            let made = HostPipeline::new(&shaders, Some(&GraphicsState::single_target(format)), false).unwrap();
            assert!(made.pc_meta().is_some());
            let mut unmeshed = HostPipeline::new(&shaders, Some(&GraphicsState::single_target(format)), false).unwrap();
            unmeshed.pc_meta = None;
            let unmeshed = crate::pipeline::test_pipeline(shaders.clone(), unmeshed);
            let pipeline = crate::pipeline::test_pipeline(shaders, made);
            let (resource, _) = arguments();
            let list = host.new_list().unwrap();
            let mut state = Box::<State>::default();
            state.set_heaps(&[std::ptr::from_ref::<crate::descriptor::Heap>(&world.heap).cast_mut().cast()]);
            state.pipeline = pipeline.as_this() as usize;
            let roots = MeshSharedRoots {
                persistent: [0; 4], srvs: [0; 8], constants: [0; 16], table_roots: [NO_ROOT; 4],
                srv_root: NO_ROOT, srv_count: 0, constant_root: NO_ROOT, constant_count: 0,
            };
            let at = |offset, stride| MeshBindlessItem {
                flags: 2, sequence: 0, arg_offset_or_groups_x: offset, groups_y_or_stride: stride, groups_z_or_ring: 0,
                draw_view_va: 0, constants: [0; 4], tables: [NO_ROWS; 4], table_rows: [0; 4],
            };
            let refused = |why: Refusal| batch_totals()[REFUSED + why as usize];
            let drawn = state.local_drawn;
            for (arguments, offset, stride, why) in REFUSED_ARGUMENTS {
                let items = [at(offset, stride)];
                let batch = MeshBindlessBatch {
                    command_list: 0, arg_resource: if arguments { resource as u64 } else { 0 },
                    roots: &roots, items: &items, rows: &[],
                };
                let before = refused(why);
                assert!(!state.draw_bindless_batch(&list, &batch), "{why:?} dropped its draws");
                assert_eq!(refused(why), before + 1, "{why:?}");
            }
            state.pipeline = unmeshed.as_this() as usize;
            let items = [at(0, 16), at(16, 16)];
            let batch = MeshBindlessBatch { command_list: 0, arg_resource: resource as u64, roots: &roots, items: &items, rows: &[] };
            let before = batch_totals();
            assert!(!state.draw_bindless_batch(&list, &batch));
            let mut wanted = before;
            wanted[REFUSED + Refusal::NoPcMeta as usize] += 1;
            assert_eq!(batch_totals()[..INLINED], wanted[..INLINED]);
            assert_eq!(state.local_drawn, drawn);
            list.close();
            println!("PASS refused batches");
        }
    }

    #[test]
    fn mesh_batch_shards_count_emissions_and_refusals() {
        let count = BatchCounters::new();
        for shared in [false, true] {
            count.record(
                shared,
                5,
                &Ok(MeshEmission {
                    dispatch_only: 1,
                    sequential: 2,
                    ..Default::default()
                }),
            );
            count.record(shared, 4, &Err(Refusal::ArgumentShadow));
        }
        let totals = count.0.each_ref().map(|v| v.load(Ordering::Relaxed));
        assert_eq!(&totals[..REFUSED], &[2, 10, 2, 0, 4]);
        assert_eq!(totals[REFUSED + Refusal::ArgumentShadow as usize], 2);
        assert_eq!(totals[REFUSED..].iter().sum::<u64>(), 2);
    }
}
