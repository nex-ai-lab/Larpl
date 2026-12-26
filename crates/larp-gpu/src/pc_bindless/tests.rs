use super::heap::ViewUse;
use super::*;
use larp_shader_abi::pc;
use std::collections::HashSet;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

fn config(persistent: u32, batch: u32) -> HeapConfig {
    HeapConfig {
        cut_mode: PcCutMode::Cuts1To2,
        persistent_views: persistent,
        transient_per_frame: 4,
        frames_in_flight: 3,
        magazine_batch: batch,
        generation_limit: u32::MAX,
    }
}

fn heap(persistent: u32, batch: u32) -> PcDescriptorHeap {
    PcDescriptorHeap::new(config(persistent, batch)).unwrap()
}

fn gfx(value: u64) -> QueueFences {
    QueueFences { gfx: value, ..QueueFences::NONE }
}

fn compute(value: u64) -> QueueFences {
    QueueFences { compute: value, ..QueueFences::NONE }
}

fn all(value: u64) -> QueueFences {
    QueueFences { gfx: value, compute: value, copy: value }
}

fn noop(_: u32) {}

fn assert_conserved(heap: &PcDescriptorHeap) -> HeapStats {
    let stats = heap.slots().audit().unwrap_or_else(|e| panic!("{e}: {:?}", heap.stats()));
    assert!(stats.conserved(), "{stats:?}");
    stats
}

fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::yield_now();
    }
}

fn backing_tickets(heap: &PcDescriptorHeap, id: ResourceId) -> Vec<RetireTicket> {
    heap.slots().pending().into_iter().filter(|entry| entry.backing == Some(id)).map(|entry| entry.ticket).collect()
}

fn slot_tickets(heap: &PcDescriptorHeap, handle: PcViewHandle) -> Vec<RetireTicket> {
    let pending = heap.slots().pending().into_iter();
    pending.filter(|entry| entry.heap_id == Some(handle.index())).map(|entry| entry.ticket).collect()
}

fn without_high_water(stats: HeapStats) -> HeapStats {
    HeapStats { high_water_mark: 0, ..stats }
}

trait RotateInfallibly {
    fn rotate_infallibly(
        &mut self,
        old: PcViewHandle,
        init: impl FnOnce(u32),
        publish: impl FnOnce(PcViewHandle),
        fences: QueueFences,
    ) -> Result<PcViewHandle, HeapError>;
}

impl RotateInfallibly for SlotMagazine<'_> {
    fn rotate_infallibly(
        &mut self,
        old: PcViewHandle,
        init: impl FnOnce(u32),
        publish: impl FnOnce(PcViewHandle),
        fences: QueueFences,
    ) -> Result<PcViewHandle, HeapError> {
        let published = self.rotate(
            old,
            init,
            |new| {
                publish(new);
                Ok::<_, std::convert::Infallible>(())
            },
            fences,
        );
        published.map(|(new, ())| new).map_err(|error| match error {
            RotateError::Heap(error) => error,
            RotateError::Publish(never) => match never {},
        })
    }
}

#[test]
fn pc_bindless_handle_abi_matches_the_frozen_layout() {
    let top = pc::PC_GLOBALS_START - 1;
    let handle = PcViewHandle::new(top, 3, PcViewClass::RawUav, 0xDEAD_BEEF).unwrap();
    assert_eq!(handle.bits(), u64::from(top) | 3 << 20 | 4 << 22 | 0xDEAD_BEEF << 32);
    assert_eq!(std::mem::size_of::<Option<PcViewHandle>>(), 8);
    assert_eq!(PcViewHandle::decode(0), Ok(None), "raw zero is an absent handle");
    assert_eq!(PcViewHandle::encode(None), 0);
    assert_eq!(PcViewHandle::encode(Some(handle)), handle.bits());

    for class in PcViewClass::ALL.into_iter().filter(|class| class.is_heap_view()) {
        let prefixes: &[u8] = if class.is_raw() { &[0, 1, 2, 3] } else { &[0] };
        for &prefix in prefixes {
            for generation in [1, 2, u32::MAX] {
                let handle = PcViewHandle::new(top, prefix, class, generation).unwrap();
                assert_eq!(
                    (handle.index(), handle.raw_prefix_dwords(), handle.class(), handle.generation()),
                    (top, prefix, class, generation)
                );
                assert_eq!(handle.checked_id(), Some(top));
                assert_eq!(PcViewHandle::decode(handle.bits()), Ok(Some(handle)));
            }
        }
    }

    let reserved = HandleError::ReservedSlot;
    let ids: [(u32, Result<u32, HandleError>, Result<u32, HandleError>); 23] = [
        (0, Err(reserved(0)), Err(reserved(0))),
        (1, Err(reserved(1)), Ok(1)),
        (606_781, Err(reserved(606_781)), Ok(606_781)),
        (606_782, Err(reserved(606_782)), Ok(606_782)),
        (606_783, Err(reserved(606_783)), Ok(606_783)),
        (607_807, Err(reserved(607_807)), Ok(607_807)),
        (607_808, Ok(607_808), Ok(607_808)),
        (799_038, Ok(799_038), Ok(799_038)),
        (799_039, Ok(799_039), Ok(799_039)),
        (995_646, Ok(995_646), Ok(995_646)),
        (995_647, Ok(995_647), Ok(995_647)),
        (995_906, Ok(995_906), Ok(995_906)),
        (995_907, Err(reserved(995_907)), Err(reserved(995_907))),
        (995_908, Err(reserved(995_908)), Err(reserved(995_908))),
        (999_742, Err(reserved(999_742)), Err(reserved(999_742))),
        (999_743, Err(reserved(999_743)), Err(reserved(999_743))),
        (999_744, Ok(999_744), Ok(999_744)),
        (999_747, Ok(999_747), Ok(999_747)),
        (999_748, Err(reserved(999_748)), Err(reserved(999_748))),
        (999_996, Err(reserved(999_996)), Err(reserved(999_996))),
        (999_999, Err(reserved(999_999)), Err(reserved(999_999))),
        (1_000_000, Err(HandleError::IdOutOfRange(1_000_000)), Err(HandleError::IdOutOfRange(1_000_000))),
        (1_048_575, Err(HandleError::IdOutOfRange(1_048_575)), Err(HandleError::IdOutOfRange(1_048_575))),
    ];
    for (id, cuts, cut3) in ids {
        for class in PcViewClass::ALL.into_iter().filter(|class| class.is_heap_view()) {
            for (mode, expected) in [(PcCutMode::Cuts1To2, cuts), (PcCutMode::Cut3Final, cut3)] {
                let built = PcViewHandle::new_in_mode(id, 0, class, 7, mode).map(|handle| handle.checked_id().unwrap());
                assert_eq!(built, expected, "new {id} {class:?} {mode:?}");
                let word = u64::from(id) | u64::from(class.code()) << 22 | 7 << 32;
                let decoded =
                    PcViewHandle::decode_in_mode(word, mode).map(|handle| handle.unwrap().checked_id().unwrap());
                assert_eq!(decoded, expected, "decode {id} {class:?} {mode:?}");
            }
            let default_mode = PcViewHandle::new(id, 0, class, 7).map(|handle| handle.index());
            assert_eq!(default_mode, cuts, "{id} defaults to Cuts 1-2");
        }
    }
    assert_eq!(PcViewHandle::new(1 << 20, 0, PcViewClass::TextureSrv, 1), Err(HandleError::IdOutOfRange(1 << 20)));
    let early = PcViewHandle::new_in_mode(5, 0, PcViewClass::TextureSrv, 3, PcCutMode::Cut3Final).unwrap();
    let moved = early.moved_to(607_808, 4, PcCutMode::Cuts1To2).unwrap();
    assert_eq!((moved.index(), moved.generation(), moved.class()), (607_808, 4, PcViewClass::TextureSrv));
    assert_eq!(moved.moved_to(5, 5, PcCutMode::Cuts1To2), Err(reserved(5)), "a Cuts 1-2 move never lands in legacy");

    let first = pc::PC_PERSISTENT_POOL_START;
    let good = PcViewHandle::new(first, 0, PcViewClass::TextureSrv, 1).unwrap().bits();
    for bit in 26..32 {
        assert_eq!(PcViewHandle::decode(good | 1 << bit), Err(HandleError::ReservedBits(1 << (bit - 26))), "bit {bit}");
    }
    assert_eq!(PcViewHandle::decode(good & 0xFFFF_FFFF), Err(HandleError::ZeroGeneration));
    for code in [0u8, 11, 12, 13, 14, 15] {
        let word = u64::from(first) | u64::from(code) << 22 | 1 << 32;
        assert_eq!(PcViewHandle::decode(word), Err(HandleError::InvalidClass(code)));
        assert_eq!(PcViewClass::from_code(code), Err(HandleError::InvalidClass(code)));
    }
    for class in PcViewClass::ALL {
        assert_eq!(PcViewClass::from_code(class.code()), Ok(class));
    }
    assert_eq!(
        PcViewHandle::decode(good | 1 << 20),
        Err(HandleError::PrefixOnNonRaw { prefix: 1, class: PcViewClass::TextureSrv })
    );
    assert_eq!(
        PcViewHandle::new(first, 2, PcViewClass::StructuredSrv, 1),
        Err(HandleError::PrefixOnNonRaw { prefix: 2, class: PcViewClass::StructuredSrv })
    );
    assert_eq!(PcViewHandle::new(first, 4, PcViewClass::RawSrv, 1), Err(HandleError::PrefixOutOfRange(4)));
    assert_eq!(PcViewHandle::new(first, 0, PcViewClass::TextureSrv, 0), Err(HandleError::ZeroGeneration));
    assert_eq!(PcViewHandle::new(first, 0, PcViewClass::CpuCbSlice, 1), Err(HandleError::CpuSliceNotHeapView));
}

#[test]
fn pc_bindless_cb_slices_and_sampler_ids_never_yield_a_view_word() {
    let slice = PcCbSlice::new(0xF_FFFF, 3, 512, CB_SLICE_MAX_BYTES).unwrap();
    assert_eq!((slice.token(), slice.generation(), slice.byte_offset(), slice.byte_len()), (0xF_FFFF, 3, 512, 65_536));
    let handle = slice.to_handle();
    assert_eq!(handle.class(), PcViewClass::CpuCbSlice);
    assert_eq!(handle.index(), 0xF_FFFF);
    assert_eq!(handle.checked_id(), None, "a CPU slice never becomes a GPU DWORD");
    assert_eq!(PcViewHandle::decode(handle.bits()), Ok(Some(handle)));
    assert_eq!(PcCbSlice::new(1, 1, 128, 16), Err(HandleError::CbSliceUnaligned(128)));
    assert_eq!(PcCbSlice::new(1, 1, 256, 0), Err(HandleError::CbSliceOutOfBounds { byte_offset: 256, byte_len: 0 }));
    assert_eq!(
        PcCbSlice::new(1, 1, 0, CB_SLICE_MAX_BYTES + 1),
        Err(HandleError::CbSliceOutOfBounds { byte_offset: 0, byte_len: CB_SLICE_MAX_BYTES + 1 })
    );
    assert_eq!(PcCbSlice::new(1, 0, 0, 16), Err(HandleError::ZeroGeneration));
    assert_eq!(PcCbSlice::new(1 << 20, 1, 0, 16), Err(HandleError::IdOutOfRange(1 << 20)));
    assert_eq!(CB_SLICE_ALIGNMENT, 256);

    let heap = heap(8, 4);
    let mut magazine = heap.magazine();
    assert!(!heap.is_live(handle));
    assert_eq!(heap.view_meta(handle), None);
    assert_eq!(heap.retire(handle, QueueFences::NONE), Err(HeapError::NotPersistent));
    assert_eq!(magazine.rotate_infallibly(handle, noop, |_| {}, QueueFences::NONE), Err(HeapError::NotPersistent));
    let fallback = PcViewHandle::new(FALLBACK_SLOTS.start, 0, PcViewClass::TextureSrv, 1).unwrap();
    assert_eq!(heap.retire(fallback, QueueFences::NONE), Err(HeapError::NotPersistent));

    assert_eq!(PcSamplerId::FIXED.map(PcSamplerId::get), [2045, 2046, 2047]);
    let reserved = HandleError::ReservedSampler;
    let ids: [(u32, Result<u32, HandleError>, Result<u32, HandleError>); 10] = [
        (0, Err(reserved(0)), Err(reserved(0))),
        (1, Err(reserved(1)), Ok(1)),
        (127, Err(reserved(127)), Ok(127)),
        (128, Err(reserved(128)), Ok(128)),
        (255, Err(reserved(255)), Ok(255)),
        (256, Ok(256), Ok(256)),
        (2044, Ok(2044), Ok(2044)),
        (2045, Err(reserved(2045)), Err(reserved(2045))),
        (2047, Err(reserved(2047)), Err(reserved(2047))),
        (2048, Err(HandleError::SamplerOutOfRange(2048)), Err(HandleError::SamplerOutOfRange(2048))),
    ];
    for (id, cuts, cut3) in ids {
        assert_eq!(PcSamplerId::new_dynamic(id).map(PcSamplerId::get), cuts, "{id}");
        assert_eq!(PcSamplerId::new_dynamic_in_mode(id, PcCutMode::Cuts1To2).map(PcSamplerId::get), cuts, "{id}");
        assert_eq!(PcSamplerId::new_dynamic_in_mode(id, PcCutMode::Cut3Final).map(PcSamplerId::get), cut3, "{id}");
    }
    assert_eq!(PcSamplerId::from_slot(2045), Ok(PcSamplerId::DEFAULT));
    assert_eq!(PcSamplerId::from_slot(2048), Err(HandleError::SamplerOutOfRange(2048)));
    for fixed in PcSamplerId::FIXED {
        assert!(!fixed.is_dynamic() && !fixed.is_dynamic_in(PcCutMode::Cut3Final), "{fixed:?}");
    }
    let roles = PcSamplerId::FIXED.map(|fixed| fixed.role(PcCutMode::Cuts1To2));
    assert_eq!(
        roles,
        [PcSamplerSlotRole::DefaultSampler, PcSamplerSlotRole::ComparisonSampler, PcSamplerSlotRole::PhysicalEndClamp]
    );
}

#[test]
fn pc_bindless_reserved_slots_match_the_shader_abi() {
    assert_eq!(
        (INVALID_NULL_SRV, FALLBACK_SLOTS, TYPED_DEFAULTS_START, LOOP_REPORT_UAV, MESH_REPORT_UAV, NVAPI_OP98_MARKER_UAV),
        (999_743, 999_744..999_748, 999_748, 999_996, 999_997, 999_998)
    );
    assert_eq!(
        (DEFAULT_BLOCK, PHYSICAL_END_CLAMP_NULL, PORTABLE_VIEWS, MAX_VIEW_ID),
        (999_743..999_999, 999_999, 1_000_000, 0xF_423F)
    );
    assert_eq!((SAMPLER_SLOTS, SAMPLER_POOL_START, SAMPLER_POOL_END), (2048, 256, 2045));
    assert_eq!((sampler_pool(PcCutMode::Cuts1To2), sampler_pool(PcCutMode::Cut3Final)), (256..2045, 1..2045));
    assert_eq!(
        (persistent_pool(PcCutMode::Cuts1To2), persistent_pool(PcCutMode::Cut3Final)),
        (607_808..799_039, 1..799_039)
    );
    let nulls = TypedNullTable::new();
    let fallbacks: Vec<_> = (0..4).map(|selector| nulls.fallback(selector)).collect();
    assert_eq!(fallbacks, [Ok(999_744), Ok(999_745), Ok(999_746), Ok(999_747)]);
    assert_eq!(nulls.fallback(4), Err(HandleError::InvalidFallbackSelector(4)));
    assert_eq!(PcFallbackClass::from_selector(3).map(PcFallbackClass::slot), Ok(999_747));

    let mut slots = HashSet::new();
    for entry in nulls.entries() {
        assert!((TYPED_DEFAULTS_START..LOOP_REPORT_UAV).contains(&entry.slot), "{entry:?}");
        assert!(nulls.view_range().contains(&entry.slot), "{entry:?}");
        assert!(slots.insert(entry.slot), "{entry:?} shares a slot");
        assert_eq!(entry.kind.default_slot(entry.role.abi()), Some(entry.slot), "{entry:?}");
    }
    assert_eq!(slots.len() as u32, TypedNullTable::VIEW_SLOTS);
    assert_eq!((TypedNullTable::VIEW_SLOTS, nulls.view_range()), (55, 999_748..999_803));
    for kind in ViewKind::ALL {
        assert!(nulls.view_range().contains(&nulls.null(kind)));
        assert_eq!(nulls.uav_sink(kind).is_some(), kind.is_uav(), "{kind:?}");
        assert_eq!(kind.is_uav(), kind.class().is_uav(), "{kind:?}");
        assert_eq!(ViewKind::from_abi(kind.abi(), kind.component()), Some(kind), "{kind:?}");
    }
    let entries: Vec<TypedNullEntry> = nulls.entries().collect();
    assert_eq!((ViewKind::ALL.len(), ViewKind::UAVS.len()), (39, 16));
    assert_eq!(entries.len(), ViewKind::ALL.len() + ViewKind::UAVS.len());
    assert_eq!(entries.iter().filter(|e| e.role == NullRole::WritableSink).count(), 16);
    for slot in DEFAULT_BLOCK {
        for mode in [PcCutMode::Cuts1To2, PcCutMode::Cut3Final] {
            let handle = PcViewHandle::new_in_mode(slot, 0, PcViewClass::TextureSrv, 1, mode);
            assert_eq!(handle.is_ok(), FALLBACK_SLOTS.contains(&slot), "slot {slot} {mode:?}");
        }
    }
}

fn role_ranges(layout: &HeapLayout) -> Vec<(Range<u32>, &'static str)> {
    let mut ranges = vec![
        (layout.title.clone(), "title"),
        (layout.legacy.clone(), "legacy"),
        (layout.persistent.clone(), "persistent"),
        (layout.transient.clone(), "transient"),
        (layout.planes.clone(), "planes"),
        (layout.side_resources.clone(), "side"),
        (layout.side_resources.end..layout.defaults.start, "undeclared globals"),
        (layout.defaults.clone(), "defaults"),
        (PHYSICAL_END_CLAMP_NULL..layout.capacity, "end clamp"),
    ];
    let pool = persistent_pool(layout.cut_mode);
    ranges.push((layout.persistent.end..pool.end, "persistent spare"));
    ranges.sort_by_key(|(range, _)| (range.start, range.end));
    ranges
}

#[test]
fn pc_bindless_partition_is_exact_and_disjoint() {
    let identity = [1, 360_448, 606_782, 606_783, 650_000, 798_000].map(|n| HeapConfig::identity(n).unwrap());
    for full in [HeapConfig::tier3(), HeapConfig::cut3()].into_iter().chain(identity) {
        let mode = full.cut_mode;
        for config in [full, HeapConfig { cut_mode: mode, ..config(64, 8) }] {
            let layout = HeapLayout::new(&config).unwrap();
            let ranges = role_ranges(&layout);
            let mut next = 0;
            for (range, name) in &ranges {
                assert_eq!(range.start, next, "{name} must start where the last range ended in {mode:?}");
                next = range.end;
            }
            assert_eq!(next, PORTABLE_VIEWS, "{mode:?} covers the whole heap");
            assert_eq!(layout.capacity, PORTABLE_VIEWS);
            assert_eq!(layout.globals, pc::PC_GLOBALS_START..pc::PC_GLOBALS_END);
            assert_eq!(layout.persistent_capacity(), config.persistent_views);
            for slot in 0..PORTABLE_VIEWS {
                let role = pc::classify_view_slot(slot, mode).unwrap();
                assert_eq!(layout.transient.contains(&slot), role == PcSlotRole::TransientPool, "{slot} {mode:?}");
                assert_eq!(layout.planes.contains(&slot), role == PcSlotRole::GlobalPlane, "{slot}");
                let side = matches!(role, PcSlotRole::GlobalSideResource);
                assert_eq!(layout.side_resources.contains(&slot), side, "{slot}");
                assert_eq!(layout.defaults.contains(&slot), DEFAULT_BLOCK.contains(&slot), "{slot}");
                assert_eq!(layout.title.contains(&slot), role == PcSlotRole::TitleIdentity, "{slot} {mode:?}");
                let reserved = matches!(role, PcSlotRole::Cut3ReservedZero | PcSlotRole::TitleIdentityGuard);
                assert_eq!(layout.legacy.contains(&slot), role.is_legacy() || reserved, "{slot} {mode:?}");
                if layout.persistent.contains(&slot) {
                    assert_eq!(role, PcSlotRole::PersistentPool, "{slot} {mode:?}");
                }
            }
        }
    }
    let cuts = HeapLayout::new(&HeapConfig::tier3()).unwrap();
    let cut3 = HeapLayout::new(&HeapConfig::cut3()).unwrap();
    assert_eq!((cuts.legacy.clone(), cuts.persistent.clone()), (0..607_808, 607_808..799_039));
    assert_eq!((cut3.legacy.clone(), cut3.persistent.clone()), (0..1, 1..799_039));
    let fixed = |layout: &HeapLayout| (layout.transient.clone(), layout.planes.clone(), layout.side_resources.clone());
    assert_eq!(fixed(&cuts), (799_039..995_647, 995_647..995_903, 995_903..995_907));
    assert_eq!(fixed(&cut3), fixed(&cuts), "Cut 3 moves no fixed slot");

    let refused = [
        HeapConfig { persistent_views: pc::PC_PERSISTENT_POOL_COUNT + 1, ..HeapConfig::tier3() },
        HeapConfig { persistent_views: pc::PC_CUT3_PERSISTENT_POOL_COUNT + 1, ..HeapConfig::cut3() },
        HeapConfig { frames_in_flight: 0, ..config(64, 8) },
        HeapConfig { frames_in_flight: 4, ..config(64, 8) },
        HeapConfig { magazine_batch: 0, ..config(64, 8) },
        HeapConfig { generation_limit: 0, ..config(64, 8) },
        HeapConfig { transient_per_frame: 0, ..config(64, 8) },
        HeapConfig { transient_per_frame: pc::PC_TRANSIENT_SLICE_SIZE + 1, ..config(64, 8) },
        HeapConfig { transient_per_frame: u32::MAX, ..config(64, 8) },
    ];
    for config in refused {
        assert!(matches!(HeapLayout::new(&config), Err(HeapError::InvalidLayout(_))), "{config:?}");
    }
    let tracker = LiveTracker::new();
    assert!(HeapSlots::new(PcCutMode::Cuts1To2, 607_807, 4, 1, 1).is_err(), "legacy slots never join the pool");
    assert!(HeapSlots::new(PcCutMode::Cuts1To2, 799_036, 4, 1, 1).is_err(), "transient slots never join the pool");
    assert!(HeapSlots::new(PcCutMode::Cut3Final, 0, 4, 1, 1).is_err(), "slot 0 stays reserved in Cut 3");
    assert!(HeapSlots::new(PcCutMode::Cut3Final, 1, 4, 1, 1).is_ok());
    assert!(TransientRing::new(pc::PC_TRANSIENT_SLICE_SIZE + 1, 3, tracker.clone()).is_err());
    assert!(TransientRing::new(4, 4, tracker).is_err());

    for mode in [PcCutMode::Cuts1To2, PcCutMode::Cut3Final] {
        let heap = PcDescriptorHeap::new(HeapConfig { cut_mode: mode, ..config(64, 8) }).unwrap();
        assert_eq!(heap.cut_mode(), mode);
        let layout = heap.layout().clone();
        for slot in layout.planes.clone().chain(layout.side_resources.clone()) {
            let global = heap.global(slot).unwrap();
            assert_eq!(global.index(), slot);
            let view = pc::fixed_global_view(slot).unwrap();
            assert_eq!(global.class().abi(), view.class, "{slot}");
            assert_eq!(heap.retire(global, QueueFences::NONE), Err(HeapError::NotPersistent));
        }
        for slot in [layout.side_resources.end, layout.planes.start - 1, INVALID_NULL_SRV, 0] {
            assert_eq!(heap.global(slot), Err(HeapError::GlobalOutOfRange(slot)), "{slot}");
        }
        let mut magazine = heap.magazine();
        let mut live: Vec<PcViewHandle> = Vec::new();
        for round in 0..5u64 {
            let fresh = || ResourceDeps::of(heap.create_resource().unwrap());
            while let Ok(handle) = magazine.alloc(ViewKind::Tex2D, 0, fresh(), noop) {
                assert!(layout.persistent.contains(&handle.index()));
                assert_eq!(pc::classify_view_slot(handle.index(), mode), Some(PcSlotRole::PersistentPool));
                live.push(handle);
            }
            assert_eq!(assert_conserved(&heap).live, 64);
            let retiring: Vec<PcViewHandle> = live.iter().copied().step_by(2).collect();
            live.retain(|handle| !retiring.contains(handle));
            for handle in &retiring {
                heap.retire(*handle, gfx(round + 1)).unwrap();
            }
            assert_eq!(assert_conserved(&heap).retired_pending as usize, retiring.len());
            assert_eq!(heap.reclaim(&gfx(round)).slots, 0);
            assert_eq!(heap.reclaim(&gfx(round + 1)).slots as usize, retiring.len());
            assert_eq!(assert_conserved(&heap).live as usize, live.len());
            drop(magazine);
            magazine = heap.magazine();
            let drained = assert_conserved(&heap);
            assert_eq!(drained.in_magazines, 0);
            assert_eq!(drained.live + drained.free_global, 64);
        }
        for index in 0..4 {
            let handle = heap.alloc_transient(ViewKind::RawBuffer, 3, noop).unwrap();
            assert!(layout.transient.contains(&handle.index()), "{index}");
            assert_eq!(pc::transient_slice_index(handle.index()), Some(0));
            assert_eq!(handle.raw_prefix_dwords(), 3);
        }
    }
}

#[test]
fn pc_bindless_identity_allocator_never_yields_a_title_slot() {
    for (title_records, pool_start) in [(360_448, 607_808), (606_782, 607_808), (650_000, 650_001), (799_037, 799_038)] {
        let config = HeapConfig { magazine_batch: 4_096, ..HeapConfig::identity(title_records).unwrap() };
        let heap = PcDescriptorHeap::new(config).unwrap();
        let layout = heap.layout();
        assert_eq!((layout.title.clone(), layout.persistent.clone()), (0..title_records, pool_start..799_039));
        let resource = heap.create_resource().unwrap();
        let mut magazine = heap.magazine();
        let mut yielded = Vec::new();
        while let Ok(handle) = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop) {
            yielded.push(handle.index());
        }
        yielded.sort_unstable();
        assert_eq!(yielded, (pool_start..799_039).collect::<Vec<_>>(), "{title_records}");
        let transient = heap.alloc_transient(ViewKind::RawBuffer, 0, noop).unwrap();
        assert_eq!(transient.index(), 799_039);
        assert_eq!(PcViewHandle::new_in_mode(0, 0, PcViewClass::TextureSrv, 1, heap.cut_mode()), Err(HandleError::ReservedSlot(0)));
        assert_eq!(pc::classify_view_slot(0, heap.cut_mode()), Some(PcSlotRole::TitleIdentity));
    }
}

#[test]
fn pc_bindless_identity_fails_closed_without_room_or_records() {
    assert_eq!(HeapConfig::identity(799_038).map(|config| config.persistent_views), Ok(0));
    for title_records in [0, 799_039, 1_245_184, u32::MAX] {
        assert!(matches!(HeapConfig::identity(title_records), Err(HeapError::InvalidLayout(_))), "{title_records}");
        let forced = HeapConfig { cut_mode: PcCutMode::Identity { title_records }, ..HeapConfig::tier3() };
        assert!(matches!(PcDescriptorHeap::new(forced), Err(HeapError::InvalidLayout(_))), "{title_records}");
        let empty = HeapConfig { persistent_views: 0, ..forced };
        assert!(matches!(PcDescriptorHeap::new(empty), Err(HeapError::InvalidLayout(_))), "{title_records}");
    }
    for (title_records, below_pool) in [(360_448, 607_807), (360_448, 0), (650_000, 650_000), (650_000, 607_808)] {
        let mode = PcCutMode::identity(title_records).unwrap();
        assert!(HeapSlots::new(mode, below_pool, 4, 1, 1).is_err(), "{below_pool} of {title_records}");
    }
}

#[test]
fn pc_bindless_sampler_partition_is_exact_in_every_mode() {
    for mode in [PcCutMode::Cuts1To2, PcCutMode::Cut3Final, PcCutMode::Identity { title_records: 360_448 }] {
        let pool = sampler_pool(mode);
        for slot in 0..SAMPLER_SLOTS {
            let role = pc::classify_sampler_slot(slot, mode).unwrap();
            assert_eq!(pool.contains(&slot), role == PcSamplerSlotRole::DynamicPool, "{slot} {mode:?}");
            assert_eq!(PcSamplerId::new_dynamic_in_mode(slot, mode).is_ok(), pool.contains(&slot), "{slot} {mode:?}");
        }
        let mut samplers = PcSamplerHeap::new_in_mode(LiveTracker::new(), mode);
        assert_eq!((samplers.cut_mode(), samplers.free_count()), (mode, pool.len()));
        let mut taken = Vec::new();
        for filter in 0..pool.len() as u32 {
            let id = samplers.acquire(PcSamplerDesc { filter, ..PcSamplerDesc::default() }, noop).unwrap();
            assert!(pool.contains(&id.get()), "{id:?} {mode:?}");
            taken.push(id);
        }
        let extra = PcSamplerDesc { filter: u32::MAX, ..PcSamplerDesc::default() };
        assert_eq!(samplers.acquire(extra, noop), Err(SamplerError::HeapFull));
        taken.sort_unstable_by_key(|id| id.get());
        assert_eq!(taken.first().map(|id| id.get()), Some(pool.start));
        assert_eq!(taken.last().map(|id| id.get()), Some(pool.end - 1));
        for fixed in PcSamplerId::FIXED {
            assert_eq!(samplers.release(fixed, QueueFences::NONE), Err(SamplerError::Fixed(fixed)));
        }
    }
}

#[test]
fn pc_bindless_rotate_waits_for_recording_lists_and_every_queue_fence() {
    let heap = heap(64, 8);
    let tracker = heap.tracker().clone();
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let list = tracker.begin();
    let fences = QueueFences { gfx: 10, compute: 20, copy: 30 };
    let mut written = None;
    let new = magazine.rotate_infallibly(old, |id| written = Some(id), |_| {}, fences).unwrap();
    assert_eq!(written, Some(new.index()));
    assert_ne!(new.index(), old.index());
    assert!(!heap.is_live(old));
    assert!(heap.is_live(new));
    assert_eq!(heap.deps(new), Some(ResourceDeps::of(resource)));
    assert_eq!(heap.deps(old), None);
    let pending = heap.slots().pending();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].ticket, RetireTicket { serial: list.serial(), fences });

    assert_eq!(heap.reclaim(&all(100)).slots, 0, "a list recording at retirement may still read the slot");
    drop(list);
    for completed in [
        QueueFences { gfx: 9, compute: 20, copy: 30 },
        QueueFences { gfx: 10, compute: 19, copy: 30 },
        QueueFences { gfx: 10, compute: 20, copy: 29 },
    ] {
        assert_eq!(heap.reclaim(&completed).slots, 0, "{completed:?}");
        assert_eq!(heap.stats().retired_pending, 1);
    }
    assert_eq!(heap.reclaim(&fences).slots, 1);
    assert_eq!(assert_conserved(&heap).retired_pending, 0);

    let other = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    heap.retire(other, gfx(5)).unwrap();
    assert_eq!(heap.reclaim(&gfx(5)).slots, 1, "queues the view never touched do not block");
}

#[test]
fn pc_bindless_submitted_lists_hold_retirements_until_their_fences_complete() {
    let heap = heap(64, 8);
    let tracker = heap.tracker().clone();
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();

    let view = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let captured = tracker.begin();
    heap.retire(view, gfx(5)).unwrap();
    assert_eq!(heap.slots().pending()[0].ticket.serial, captured.serial());
    let later = tracker.begin();
    captured.submit(QueueFences { gfx: 0, compute: 40, copy: 41 });
    later.submit(all(1000));
    assert_eq!((tracker.recording_count(), tracker.submitted_count()), (0, 2));
    for completed in [
        QueueFences { gfx: 5, compute: 39, copy: 41 },
        QueueFences { gfx: 5, compute: 40, copy: 40 },
        QueueFences { gfx: 4, compute: 40, copy: 41 },
    ] {
        assert_eq!(heap.reclaim(&completed).slots, 0, "the submitted list may still read the slot: {completed:?}");
    }
    assert_eq!(
        heap.reclaim(&QueueFences { gfx: 5, compute: 40, copy: 41 }).slots,
        1,
        "a list begun after the retirement never held it"
    );
    assert_eq!(tracker.submitted_count(), 1);

    let view = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let older = tracker.begin();
    let newer = tracker.begin();
    heap.retire(view, QueueFences::NONE).unwrap();
    newer.abandon();
    older.submit(compute(9));
    assert_eq!(heap.reclaim(&QueueFences { gfx: 99, compute: 8, copy: 99 }).slots, 0, "an older submitted list still holds");
    assert_eq!(heap.reclaim(&QueueFences { gfx: 0, compute: 9, copy: 0 }).slots, 0, "the later list is still in flight");
    assert_eq!(heap.reclaim(&all(1000)).slots, 1);
    assert_eq!(tracker.submitted_count(), 0);

    let view = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let empty = tracker.begin();
    heap.retire(view, QueueFences::NONE).unwrap();
    empty.submit(QueueFences::NONE);
    assert_eq!(tracker.submitted_count(), 0, "a submit with no fences releases like an abandon");
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 1);
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_abandoned_and_reset_lists_release_their_hold() {
    let heap = heap(64, 8);
    let tracker = heap.tracker().clone();
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();

    let mut recording = tracker.begin();
    let first = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    heap.retire(first, QueueFences::NONE).unwrap();
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 0);
    let before = recording.serial();
    recording.reset();
    assert!(recording.serial() > before);
    assert_eq!(tracker.recording_count(), 1);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 1, "a reset list no longer holds old serials");

    let second = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let abandoned = tracker.begin();
    heap.retire(second, QueueFences::NONE).unwrap();
    drop(recording);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 0);
    drop(abandoned);
    assert_eq!(tracker.recording_count(), 0);
    assert_eq!(tracker.horizon(&QueueFences::NONE), tracker.retire_serial() + 1);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 1, "an abandoned list unblocks retirement");
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_transient_ring_waits_for_frame_fences_and_submitted_lists() {
    let heap = heap(64, 8);
    let first: Vec<PcViewHandle> = (0..4).map(|_| heap.alloc_transient(ViewKind::RawBuffer, 2, noop).unwrap()).collect();
    assert_eq!(heap.alloc_transient(ViewKind::RawBuffer, 2, noop), Err(HeapError::TransientExhausted));
    assert_eq!(heap.stats().transient_used, 4);
    assert!(first.iter().all(|h| heap.transient().is_live(*h)));
    assert!(!heap.is_live(first[0]), "a transient view is not a persistent view");
    heap.end_frame(gfx(1), &gfx(0)).unwrap();
    assert!(first.iter().all(|h| !heap.transient().is_live(*h)));
    assert_eq!(heap.stats().transient_used, 0);
    let second = heap.alloc_transient(ViewKind::Tex2D, 0, noop).unwrap();
    assert!(first.iter().all(|h| h.index() != second.index()));
    heap.end_frame(gfx(2), &gfx(0)).unwrap();
    assert_eq!(heap.end_frame(gfx(3), &gfx(0)), Err(HeapError::FrameBusy));
    assert!(heap.transient().is_live(heap.alloc_transient(ViewKind::Tex2D, 0, noop).unwrap()));
    heap.end_frame(gfx(3), &gfx(1)).unwrap();
    let reused = heap.alloc_transient(ViewKind::RawBuffer, 0, noop).unwrap();
    assert_eq!(reused.index(), first[0].index());
    assert_ne!(reused.generation(), first[0].generation());
    assert_eq!(
        heap.alloc_transient(ViewKind::Tex2D, 1, noop),
        Err(HeapError::Handle(HandleError::PrefixOnNonRaw { prefix: 1, class: PcViewClass::TextureSrv }))
    );

    let heap = self::heap(64, 8);
    let list = heap.tracker().begin();
    heap.alloc_transient(ViewKind::Tex2D, 0, noop).unwrap();
    heap.end_frame(gfx(1), &all(0)).unwrap();
    heap.end_frame(gfx(2), &all(0)).unwrap();
    list.submit(compute(7));
    assert_eq!(heap.end_frame(gfx(3), &gfx(3)), Err(HeapError::FrameBusy), "a submitted list still reads frame 0");
    heap.end_frame(gfx(3), &QueueFences { gfx: 3, compute: 7, copy: 0 }).unwrap();
}

#[test]
fn pc_bindless_frame_busy_retry_never_lowers_the_latched_fences() {
    let heap = PcDescriptorHeap::new(HeapConfig { frames_in_flight: 1, ..config(8, 4) }).unwrap();
    let ring = heap.transient();
    let early = heap.alloc_transient(ViewKind::Tex2D, 0, noop).unwrap();
    assert_eq!(heap.end_frame(gfx(10), &gfx(0)), Err(HeapError::FrameBusy));
    assert_eq!(ring.pending_ticket(0).map(|t| t.fences), Some(gfx(10)));
    assert!(ring.is_live(early), "a refused end keeps the frame open");
    assert_eq!(heap.end_frame(gfx(3), &gfx(5)), Err(HeapError::FrameBusy), "a lower retry fence must not clear the slice");
    assert_eq!(heap.end_frame(compute(7), &gfx(9)), Err(HeapError::FrameBusy));
    assert_eq!(ring.pending_ticket(0).map(|t| t.fences), Some(QueueFences { gfx: 10, compute: 7, copy: 0 }));
    assert_eq!(heap.end_frame(gfx(1), &gfx(10)), Err(HeapError::FrameBusy), "compute is still short");
    assert_eq!(ring.pending_ticket(0).map(|t| t.fences), Some(QueueFences { gfx: 10, compute: 7, copy: 0 }));
    heap.end_frame(QueueFences::NONE, &QueueFences { gfx: 10, compute: 7, copy: 0 }).unwrap();
    assert_eq!(ring.pending_ticket(0), None);
    assert!(!ring.is_live(early));
    let reused = heap.alloc_transient(ViewKind::Tex2D, 0, noop).unwrap();
    assert_eq!(reused.index(), early.index());
    assert!(reused.generation() > early.generation());

    let list = heap.tracker().begin();
    assert_eq!(heap.end_frame(gfx(20), &all(100)), Err(HeapError::FrameBusy), "a recording list holds the only slice");
    assert_eq!(ring.pending_ticket(0).map(|t| t.serial), Some(list.serial()));
    let after = heap.tracker().begin();
    assert_eq!(heap.end_frame(QueueFences::NONE, &all(100)), Err(HeapError::FrameBusy));
    assert_eq!(ring.pending_ticket(0).map(|t| t.serial), Some(after.serial()), "the retry keeps the later serial");
    drop(list);
    assert_eq!(heap.end_frame(QueueFences::NONE, &all(100)), Err(HeapError::FrameBusy), "the later list still records");
    drop(after);
    heap.end_frame(QueueFences::NONE, &all(100)).unwrap();
}

#[test]
fn pc_bindless_release_is_once_and_queues_the_backing_once() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let view = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    let mut seen = Vec::new();
    let retired = heap.release_resource(resource, |views| seen.extend_from_slice(views), gfx(3)).unwrap();
    assert_eq!(retired, vec![view]);
    assert_eq!(seen, vec![view]);
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Released));
    assert_eq!(
        heap.release_resource(resource, |_| panic!("unpublish ran twice"), gfx(9)),
        Err(HeapError::AlreadyReleased(resource))
    );
    assert_eq!(
        magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), |_| panic!("wrote a view over a released resource")),
        Err(HeapError::ResourceReleased(resource))
    );
    assert_eq!(backing_tickets(&heap, resource).len(), 1, "the backing is queued exactly once");
    assert_eq!(heap.reclaim(&gfx(2)), Reclaimed::default());
    assert_eq!(heap.reclaim(&gfx(3)), Reclaimed { slots: 1, burned: 0, released: vec![resource] });
    assert_eq!(heap.reclaim(&gfx(100)), Reclaimed::default());
    assert_eq!(heap.resource_state(resource), None);
    assert_eq!(heap.release_resource(resource, |_| {}, gfx(1)), Err(HeapError::UnknownResource(resource)));
    assert_eq!(
        magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop),
        Err(HeapError::UnknownResource(resource))
    );
    let fresh = heap.create_resource().unwrap();
    assert_eq!((fresh.index(), fresh.generation()), (resource.index(), resource.generation() + 1));
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_backing_waits_for_every_view_ever_retired_over_it() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let first = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let rotated = magazine.rotate_infallibly(first, noop, |_| {}, compute(50)).unwrap();
    let other = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    heap.retire(other, QueueFences { copy: 60, ..QueueFences::NONE }).unwrap();
    assert_eq!(heap.release_resource(resource, |_| {}, gfx(1)).unwrap(), vec![rotated]);
    let tickets = backing_tickets(&heap, resource);
    assert_eq!(tickets.len(), 1);
    assert_eq!(tickets[0].fences, QueueFences { gfx: 1, compute: 50, copy: 60 });
    let short = heap.reclaim(&QueueFences { gfx: 1, compute: 50, copy: 59 });
    assert!(short.released.is_empty(), "{short:?}");
    assert_eq!(heap.reclaim(&all(60)).released, vec![resource]);
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_release_waits_for_an_alloc_already_in_flight() {
    let heap = heap(64, 8);
    let heap = &heap;
    let resource = heap.create_resource().unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    thread::scope(move |scope| {
        let alloc = scope.spawn(move || {
            let mut magazine = heap.magazine();
            magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), move |_| {
                entered_tx.send(()).unwrap();
                go_rx.recv().unwrap();
            })
        });
        entered_rx.recv().unwrap();
        assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 1 }));
        let release = scope.spawn(move || heap.release_resource(resource, |_| {}, gfx(4)));
        wait_for("release to start closing", || {
            heap.resource_state(resource) == Some(ResourceState::Closing { in_flight_ops: 1 })
        });
        assert_eq!(
            heap.magazine().alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), |_| panic!("admitted while closing")),
            Err(HeapError::ResourceClosing(resource))
        );
        assert!(!release.is_finished(), "release must wait for the pinned alloc");
        go_tx.send(()).unwrap();
        let made = alloc.join().unwrap().unwrap();
        let doomed = release.join().unwrap().unwrap();
        assert_eq!(doomed, vec![made], "the view published mid-release is retired, not orphaned");
        assert!(!heap.is_live(made));
    });
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Released));
    assert_eq!(heap.reclaim(&gfx(4)), Reclaimed { slots: 1, burned: 0, released: vec![resource] });
    assert_conserved(heap);
}

#[test]
fn pc_bindless_release_waits_for_a_rotation_already_in_flight() {
    let heap = heap(64, 8);
    let heap = &heap;
    let resource = heap.create_resource().unwrap();
    let old = heap.magazine().alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    thread::scope(move |scope| {
        let rotate = scope.spawn(move || {
            let mut magazine = heap.magazine();
            let publish = move |_| {
                entered_tx.send(()).unwrap();
                go_rx.recv().unwrap();
            };
            magazine.rotate_infallibly(old, noop, publish, gfx(2))
        });
        entered_rx.recv().unwrap();
        let release = scope.spawn(move || heap.release_resource(resource, |_| {}, gfx(3)));
        wait_for("release to start closing", || {
            heap.resource_state(resource) == Some(ResourceState::Closing { in_flight_ops: 1 })
        });
        assert!(!release.is_finished());
        go_tx.send(()).unwrap();
        let new = rotate.join().unwrap().unwrap();
        assert_eq!(release.join().unwrap().unwrap(), vec![new]);
        assert!(!heap.is_live(old) && !heap.is_live(new));
    });
    assert_eq!(heap.reclaim(&gfx(3)), Reclaimed { slots: 2, burned: 0, released: vec![resource] });
    assert_conserved(heap);
}

#[test]
fn pc_bindless_release_from_inside_its_own_operation_is_refused() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let mut inner = None;
    let view = magazine
        .alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), |_| {
            inner = Some(heap.release_resource(resource, |_| {}, QueueFences::NONE));
        })
        .unwrap();
    assert_eq!(inner, Some(Err(HeapError::ReleaseInsideOperation(resource))));
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    let mut inner = None;
    let rotated = magazine
        .rotate_infallibly(view, noop, |_| inner = Some(heap.release_resource(resource, |_| {}, QueueFences::NONE)), gfx(1))
        .unwrap();
    assert_eq!(inner, Some(Err(HeapError::ReleaseInsideOperation(resource))));
    assert_eq!(heap.release_resource(resource, |_| {}, gfx(1)).unwrap(), vec![rotated]);
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_releasing_a_counter_alone_retires_the_uav() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let primary = heap.create_resource().unwrap();
    let counter = heap.create_resource().unwrap();
    let uav = magazine
        .alloc(ViewKind::UavStructuredBuffer, 0, ResourceDeps::with_counter(Some(primary), counter), noop)
        .unwrap();
    let plain = magazine.alloc(ViewKind::StructuredBuffer, 0, ResourceDeps::of(primary), noop).unwrap();
    let counter_only = heap.create_resource().unwrap();
    let bare = magazine
        .alloc(ViewKind::UavRawBuffer, 1, ResourceDeps::with_counter(None, counter_only), noop)
        .unwrap();
    assert!(heap.is_live(bare), "a null primary with a real counter is a live view, not a typed null");

    let mut seen = Vec::new();
    let retired = heap.release_resource(counter, |views| seen.extend_from_slice(views), gfx(3)).unwrap();
    assert_eq!(retired, vec![uav]);
    assert_eq!(seen, vec![uav]);
    assert!(!heap.is_live(uav));
    assert_eq!(heap.deps(uav), None);
    assert!(heap.is_live(plain), "the primary's other views stay live");
    assert_eq!(heap.reclaim(&gfx(2)), Reclaimed::default());
    assert_eq!(heap.reclaim(&gfx(3)), Reclaimed { slots: 1, burned: 0, released: vec![counter] });

    assert_eq!(heap.release_resource(primary, |_| {}, gfx(4)).unwrap(), vec![plain]);
    assert_eq!(heap.release_resource(counter_only, |_| {}, gfx(4)).unwrap(), vec![bare]);
    let reclaimed = heap.reclaim(&gfx(4));
    assert_eq!(reclaimed.slots, 2);
    assert_eq!(reclaimed.released, vec![primary, counter_only]);

    let live = heap.create_resource().unwrap();
    let spare = heap.create_resource().unwrap();
    assert_eq!(
        magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::with_counter(Some(live), spare), noop),
        Err(HeapError::CounterOnNonUav(ViewKind::Tex2D))
    );
    assert_eq!(magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::default(), noop), Err(HeapError::NoResource));
    assert_eq!(
        magazine.alloc(ViewKind::UavRawBuffer, 0, ResourceDeps::with_counter(Some(live), primary), noop),
        Err(HeapError::UnknownResource(primary)),
        "a counter is admitted like a primary"
    );
    assert_eq!(heap.resource_state(live), Some(ResourceState::Live { in_flight_ops: 0 }), "a refused admit leaves no pin");
    assert_eq!(assert_conserved(&heap).live, 0);
}

#[test]
fn pc_bindless_one_rotation_per_view_at_a_time() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let mut second = None;
    let mut retire = None;
    let new = magazine
        .rotate_infallibly(
            old,
            |_| {
                second = Some(heap.magazine().rotate_infallibly(old, |_| panic!("a second rotation wrote a slot"), |_| {}, gfx(1)));
                retire = Some(heap.retire(old, gfx(1)));
            },
            |_| {},
            gfx(2),
        )
        .unwrap();
    assert_eq!(second, Some(Err(HeapError::Rotating)));
    assert_eq!(retire, Some(Err(HeapError::Rotating)));
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_eq!(heap.slots().pending().len(), 1, "the old view retires exactly once");

    let heap_ref = &heap;
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let newer = thread::scope(move |scope| {
        let first = scope.spawn(move || {
            heap_ref.magazine().rotate_infallibly(
                new,
                move |_| {
                    entered_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                },
                |_| {},
                gfx(3),
            )
        });
        entered_rx.recv().unwrap();
        let racer = scope.spawn(move || heap_ref.magazine().rotate_infallibly(new, noop, |_| panic!("published twice"), gfx(3)));
        assert_eq!(racer.join().unwrap(), Err(HeapError::Rotating));
        go_tx.send(()).unwrap();
        first.join().unwrap().unwrap()
    });
    assert!(heap.is_live(newer) && !heap.is_live(new));
    assert_eq!(heap.slots().pending().len(), 2);
    let after = magazine.rotate_infallibly(newer, noop, |_| {}, gfx(4)).unwrap();
    assert!(heap.is_live(after), "a finished rotation releases its claim");
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_failed_or_panicking_operations_release_their_claims() {
    let heap = heap(1, 1);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let only = magazine.alloc(ViewKind::Tex3D, 0, ResourceDeps::of(resource), noop).unwrap();
    let published = AtomicBool::new(false);
    let refused = magazine.rotate_infallibly(only, noop, |_| published.store(true, SeqCst), QueueFences::NONE);
    assert_eq!(refused, Err(HeapError::HeapExhausted));
    assert!(!published.load(SeqCst));
    assert!(heap.is_live(only), "a failed rotation keeps the old view");
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(assert_conserved(&heap).live, 1);
    heap.retire(only, QueueFences::NONE).unwrap();
    assert_eq!(magazine.rotate_infallibly(only, noop, |_| {}, QueueFences::NONE), Err(HeapError::StaleHandle));
    assert_eq!(heap.retire(only, QueueFences::NONE), Err(HeapError::StaleHandle));
    heap.reclaim(&QueueFences::NONE);

    let heap = self::heap(4, 2);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let before = assert_conserved(&heap);
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.rotate_infallibly(old, |_| panic!("device lost during rotate"), |_| {}, gfx(1))
    }));
    assert!(outcome.is_err());
    assert!(heap.is_live(old));
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(assert_conserved(&heap), before, "the popped slot went back to the magazine");
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), |_| panic!("device lost during alloc"))
    }));
    assert!(outcome.is_err());
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(assert_conserved(&heap), before);
    let new = magazine.rotate_infallibly(old, noop, |_| {}, gfx(1)).unwrap();
    assert!(heap.is_live(new), "a panicked rotation released its claim");
    assert_eq!(heap.release_resource(resource, |_| {}, gfx(1)).unwrap(), vec![new]);
}

#[test]
fn pc_bindless_retire_and_rotate_need_the_exact_handle() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let raw = magazine.alloc(ViewKind::RawBuffer, 2, ResourceDeps::of(resource), noop).unwrap();
    assert_eq!((raw.class(), raw.raw_prefix_dwords()), (PcViewClass::RawSrv, 2));
    let (index, generation) = (raw.index(), raw.generation());
    let impostors = [
        PcViewHandle::new(index, 1, PcViewClass::RawSrv, generation).unwrap(),
        PcViewHandle::new(index, 0, PcViewClass::RawSrv, generation).unwrap(),
        PcViewHandle::new(index, 2, PcViewClass::RawUav, generation).unwrap(),
        PcViewHandle::new(index, 0, PcViewClass::StructuredSrv, generation).unwrap(),
        PcViewHandle::new(index, 2, PcViewClass::RawSrv, generation + 1).unwrap(),
    ];
    for impostor in impostors {
        assert_eq!(heap.retire(impostor, gfx(1)), Err(HeapError::StaleHandle), "{impostor:?}");
        assert_eq!(magazine.rotate_infallibly(impostor, noop, |_| panic!("{impostor:?}"), gfx(1)), Err(HeapError::StaleHandle));
        assert!(!heap.is_live(impostor));
        assert_eq!(heap.view_meta(impostor), None);
    }
    assert!(heap.is_live(raw));
    assert!(heap.slots().pending().is_empty());
    assert_eq!(heap.view_meta(raw), Some(ViewMeta { kind: ViewKind::RawBuffer, deps: ResourceDeps::of(resource) }));
    let moved = magazine.rotate_infallibly(raw, noop, |_| {}, gfx(1)).unwrap();
    assert_eq!((moved.class(), moved.raw_prefix_dwords()), (PcViewClass::RawSrv, 2));
    assert_eq!(heap.view_meta(moved).map(|meta| meta.kind), Some(ViewKind::RawBuffer));
    heap.retire(moved, gfx(1)).unwrap();
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_generation_exhaustion_burns_the_identity() {
    let mut ids = ResourceIds::with_generation_limit(3);
    let mut seen = Vec::new();
    for generation in 1..=3 {
        let id = ids.create().unwrap();
        assert_eq!((id.index(), id.generation()), (0, generation));
        assert!(ids.release(id));
        assert!(!ids.release(id));
        seen.push(id);
    }
    assert_eq!(ids.burned(), 1);
    let next = ids.create().unwrap();
    assert_eq!((next.index(), next.generation()), (1, 1));
    assert!(seen.iter().all(|old| !ids.is_live(*old)));

    let heap = PcDescriptorHeap::new(HeapConfig { generation_limit: 2, ..config(1, 1) }).unwrap();
    let resource = heap.create_resource().unwrap();
    let mut magazine = heap.magazine();
    let mut handles = Vec::new();
    for (generation, expected) in [(1, (1, 0)), (2, (0, 1))] {
        let handle = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
        assert_eq!(handle.generation(), generation);
        heap.retire(handle, QueueFences::NONE).unwrap();
        handles.push(handle);
        let reclaimed = heap.reclaim(&QueueFences::NONE);
        assert_eq!((reclaimed.slots, reclaimed.burned), expected);
    }
    assert_eq!(magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop), Err(HeapError::HeapExhausted));
    assert!(handles.iter().all(|old| !heap.is_live(*old)));
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    let stats = assert_conserved(&heap);
    assert_eq!((stats.persistent_capacity, stats.burned), (0, 1));
}

#[test]
fn pc_bindless_exhaustion_fails_closed_and_recovers() {
    let heap = heap(64, 16);
    let tracker = heap.tracker().clone();
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let mut live = Vec::new();
    for _ in 0..64 {
        live.push(magazine.alloc(ViewKind::Tex2DArray, 0, ResourceDeps::of(resource), noop).unwrap());
    }
    let full = assert_conserved(&heap);
    assert_eq!(full.high_water_mark, 64);
    let mut wrote = false;
    assert_eq!(
        magazine.alloc(ViewKind::Tex2DArray, 0, ResourceDeps::of(resource), |_| wrote = true),
        Err(HeapError::HeapExhausted)
    );
    assert!(!wrote, "a refused allocation writes no descriptor");
    let after = assert_conserved(&heap);
    assert_eq!(HeapStats { exhaustion_events: full.exhaustion_events, ..after }, full);
    assert_eq!(after.exhaustion_events, full.exhaustion_events + 1);
    let unique: HashSet<u32> = live.iter().map(|h| h.index()).collect();
    assert_eq!(unique.len(), 64);

    let list = tracker.begin();
    for handle in live.drain(..10) {
        heap.retire(handle, gfx(7)).unwrap();
    }
    assert_eq!(magazine.alloc(ViewKind::Tex2DArray, 0, ResourceDeps::of(resource), noop), Err(HeapError::HeapExhausted));
    assert_eq!(heap.reclaim(&gfx(7)).slots, 0);
    drop(list);
    assert_eq!(heap.reclaim(&gfx(7)).slots, 10);
    for _ in 0..10 {
        let handle = magazine.alloc(ViewKind::Tex2DArray, 0, ResourceDeps::of(resource), noop).unwrap();
        assert!(!unique.contains(&handle.index()) || handle.generation() == 2);
        live.push(handle);
    }
    assert_eq!(assert_conserved(&heap).live, 64);
}

struct Scene {
    heap: Arc<PcDescriptorHeap>,
    table: PcMaterialTable,
    resources: [ResourceId; 4],
}

fn scene() -> Scene {
    let heap = Arc::new(heap(64, 8));
    let resources = [(); 4].map(|_| heap.create_resource().unwrap());
    let table = PcMaterialTable::new(heap.clone());
    Scene { heap, table, resources }
}

fn bind(slot: u16, view_id: ViewId, kind: ViewKind) -> MaterialSlotBinding {
    MaterialSlotBinding { slot, view_id, kind }
}

fn word(handle: PcViewHandle) -> u32 {
    handle.checked_id().unwrap()
}

#[test]
fn pc_bindless_material_rotation_bumps_only_dependents() {
    let Scene { heap, mut table, resources: [ra, rb, rc, counter] } = scene();
    let tracker = heap.tracker().clone();
    let mut magazine = heap.magazine();
    let a = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let b = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let (va, vb, vc) = (ViewId(1), ViewId(2), ViewId(3));
    table.register_view(va, ViewKind::Tex2D, Some(a)).unwrap();
    table.register_view(vb, ViewKind::Tex2D, Some(b)).unwrap();
    table.register_view(vc, ViewKind::UavStructuredBuffer, None).unwrap();
    let m1 = table.create_material(&[bind(0, va, ViewKind::Tex2D), bind(1, vc, ViewKind::UavStructuredBuffer)]).unwrap();
    let m2 = table.create_material(&[bind(0, vb, ViewKind::Tex2D)]).unwrap();
    let m3 = table.create_material(&[bind(1, va, ViewKind::Tex2D), bind(0, vb, ViewKind::Tex2D)]).unwrap();

    let first = table.current(m1).unwrap();
    let null_uav = heap.nulls().null(ViewKind::UavStructuredBuffer);
    assert_eq!(*first.words, [word(a), null_uav]);
    assert_eq!(*first.usage_set, [ra], "an absent view declares no resource");
    assert_eq!(*table.current(m3).unwrap().words, [word(b), word(a)]);
    assert_eq!(table.dependents(va), [m1, m3]);

    let m2_before = table.current(m2).unwrap();
    assert!(table.update_view(vb, Some(b), Some(b), gfx(1)).unwrap().unchanged());
    assert_eq!(table.stats().unchanged_lookups, 1);
    assert_eq!(table.stats().published_versions, 3);
    assert!(Arc::ptr_eq(&m2_before, &table.current(m2).unwrap()));

    let list = tracker.begin();
    let fences = QueueFences { gfx: 5, compute: 6, copy: 0 };
    let mut update = None;
    let a2 = magazine
        .rotate_infallibly(a, noop, |new| update = Some(table.on_view_rotated(va, a, new, fences).unwrap()), fences)
        .unwrap();
    assert_eq!(update.unwrap().bumped, vec![m1, m3]);
    assert!(Arc::ptr_eq(&m2_before, &table.current(m2).unwrap()), "an unrelated material took zero writes");
    let m1_now = table.current(m1).unwrap();
    assert_eq!(m1_now.version, 2);
    assert_eq!(*m1_now.words, [word(a2), null_uav]);
    assert_eq!(*m1_now.usage_set, [ra]);
    let m3_now = table.current(m3).unwrap();
    assert_eq!(*m3_now.words, [word(b), word(a2)]);
    assert_eq!(*m3_now.usage_set, [ra, rb]);
    assert_eq!(table.stats().fan_out_updates, 2);
    assert_eq!(table.stats().published_versions, 5);

    let kept = table.retired_versions(m1);
    assert_eq!(kept.len(), 1);
    assert!(Arc::ptr_eq(&kept[0], &first), "the old version survives until its ticket clears");
    assert_eq!(table.reclaim(&all(10)), 0, "the list is still recording");
    list.submit(QueueFences { copy: 12, ..QueueFences::NONE });
    assert_eq!(table.reclaim(&all(10)), 0, "the submitted list may still read the old version");
    assert_eq!(table.reclaim(&QueueFences { gfx: 5, compute: 5, copy: 12 }), 0);
    assert_eq!(table.reclaim(&QueueFences { gfx: 5, compute: 6, copy: 12 }), 2);
    assert!(table.retired_versions(m1).is_empty());
    assert_eq!(table.stats().reclaimed_versions, 2);
    assert_eq!(heap.reclaim(&QueueFences { gfx: 5, compute: 6, copy: 12 }).slots, 1);

    let uav = magazine
        .alloc(ViewKind::UavStructuredBuffer, 0, ResourceDeps::with_counter(Some(rc), counter), noop)
        .unwrap();
    assert_eq!(table.update_view(vc, None, Some(uav), gfx(9)).unwrap().bumped, vec![m1]);
    let m1_uav = table.current(m1).unwrap();
    assert_eq!(*m1_uav.words, [word(a2), word(uav)]);
    let mut expected = vec![ra, rc, counter];
    expected.sort_unstable();
    assert_eq!(*m1_uav.usage_set, *expected, "a UAV declares its counter, read from the heap");

    assert_eq!(table.update_view(vc, Some(uav), None, compute(33)).unwrap().bumped, vec![m1]);
    assert_eq!(heap.release_resource(counter, |_| {}, QueueFences::NONE).unwrap(), vec![uav]);
    let tickets = backing_tickets(&heap, counter);
    assert_eq!(tickets.len(), 1);
    assert_eq!(tickets[0].fences.compute, 33, "a superseded material version holds the backing too");
}

#[test]
fn pc_bindless_material_refuses_stale_and_mismatched_handles() {
    let Scene { heap, mut table, resources: [ra, rb, ..] } = scene();
    let mut magazine = heap.magazine();
    let array = magazine.alloc(ViewKind::Tex2DArray, 0, ResourceDeps::of(ra), noop).unwrap();
    assert_eq!(array.class(), PcViewClass::TextureSrv);
    let va = ViewId(7);
    assert_eq!(
        table.register_view(va, ViewKind::Tex2D, Some(array)),
        Err(MaterialError::KindMismatch { view_id: va, view: ViewKind::Tex2D, binding: ViewKind::Tex2DArray }),
        "the kind comes from the heap, not the shared class bits"
    );
    table.register_view(va, ViewKind::Tex2DArray, Some(array)).unwrap();
    assert_eq!(table.register_view(va, ViewKind::Tex2DArray, Some(array)), Err(MaterialError::DuplicateView(va)));
    assert_eq!(
        table.create_material(&[bind(0, va, ViewKind::TexCube)]),
        Err(MaterialError::KindMismatch { view_id: va, view: ViewKind::Tex2DArray, binding: ViewKind::TexCube })
    );
    assert_eq!(table.create_material(&[bind(1, va, ViewKind::Tex2DArray)]), Err(MaterialError::SparseSlots));
    assert_eq!(
        table.create_material(&[bind(0, va, ViewKind::Tex2DArray), bind(0, va, ViewKind::Tex2DArray)]),
        Err(MaterialError::SparseSlots)
    );
    assert_eq!(table.create_material(&[bind(0, ViewId(99), ViewKind::Tex2D)]), Err(MaterialError::UnknownView(ViewId(99))));
    assert_eq!(table.stats(), MaterialStats::default());
    let m = table.create_material(&[bind(0, va, ViewKind::Tex2DArray)]).unwrap();
    assert_eq!(*table.current(m).unwrap().usage_set, [ra]);

    let cube = magazine.alloc(ViewKind::TexCube, 0, ResourceDeps::of(rb), noop).unwrap();
    assert_eq!(
        table.update_view(va, Some(array), Some(cube), gfx(1)),
        Err(MaterialError::KindMismatch { view_id: va, view: ViewKind::Tex2DArray, binding: ViewKind::TexCube })
    );
    let slice = PcCbSlice::new(3, 1, 0, 256).unwrap().to_handle();
    let fallback = PcViewHandle::new(FALLBACK_SLOTS.start + 1, 0, PcViewClass::TextureSrv, 1).unwrap();
    let global = heap.global(pc::PC_GLOBAL_PLANES_START).unwrap();
    for foreign in [slice, fallback, global] {
        assert_eq!(
            table.update_view(va, Some(array), Some(foreign), gfx(1)),
            Err(MaterialError::StaleHandle { view_id: va, handle: foreign }),
            "{foreign:?}"
        );
    }

    let before = table.current(m).unwrap();
    let stats = table.stats();
    let (a2, _) = magazine.rotate(array, noop, |new| table.on_view_rotated(va, array, new, gfx(2)), gfx(2)).unwrap();
    assert_eq!(
        table.update_view(va, Some(a2), Some(array), gfx(3)),
        Err(MaterialError::StaleHandle { view_id: va, handle: array }),
        "a retired handle is never published"
    );
    let after = table.current(m).unwrap();
    assert_eq!(*after.words, [word(a2)]);
    assert_eq!(
        table.on_view_rotated(va, array, a2, gfx(4)),
        Err(MaterialError::StaleUpdate { view_id: va, expected: Some(array), current: Some(a2) }),
        "a delayed duplicate rotation fails instead of rewriting"
    );
    assert_eq!(
        table.update_view(va, Some(array), None, gfx(4)),
        Err(MaterialError::StaleUpdate { view_id: va, expected: Some(array), current: Some(a2) })
    );
    assert!(Arc::ptr_eq(&after, &table.current(m).unwrap()));
    assert_eq!(table.stats().published_versions, stats.published_versions + 1);
    assert!(!Arc::ptr_eq(&before, &after));

    let evicted = table.update_view(va, Some(a2), None, gfx(5)).unwrap();
    assert_eq!(evicted.bumped, vec![m]);
    let now = table.current(m).unwrap();
    assert_eq!(*now.words, [heap.nulls().null(ViewKind::Tex2DArray)], "eviction falls back to the kind's null");
    assert!(now.usage_set.is_empty());
    assert_eq!(table.view(va), Some(None));

    let small = Arc::new(self::heap(1, 1));
    let mut table = PcMaterialTable::new(small.clone());
    let resource = small.create_resource().unwrap();
    let mut magazine = small.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    small.retire(old, QueueFences::NONE).unwrap();
    assert_eq!(small.reclaim(&QueueFences::NONE).slots, 1);
    let reused = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    assert_eq!((reused.index(), reused.generation()), (old.index(), old.generation() + 1));
    let vx = ViewId(1);
    assert_eq!(table.register_view(vx, ViewKind::Tex2D, Some(old)), Err(MaterialError::StaleHandle { view_id: vx, handle: old }));
    table.register_view(vx, ViewKind::Tex2D, Some(reused)).unwrap();
    assert_eq!(
        table.update_view(vx, Some(reused), Some(old), gfx(1)),
        Err(MaterialError::StaleHandle { view_id: vx, handle: old }),
        "a same-slot handle from an older generation is stale"
    );
    assert_eq!(table.view(vx), Some(Some(reused)));
}

#[test]
fn pc_bindless_sampler_heap_dedups_bounds_and_fences() {
    let tracker = LiveTracker::new();
    let mut samplers = PcSamplerHeap::new(tracker.clone());
    let linear = PcSamplerDesc { filter: 0x15, max_anisotropy: 1, ..PcSamplerDesc::default() };
    let point = PcSamplerDesc::default();
    let mut writes = Vec::new();
    let a = samplers.acquire(linear, |slot| writes.push(slot)).unwrap();
    let again = samplers.acquire(linear, |_| panic!("a duplicate rewrote its sampler")).unwrap();
    assert_eq!(a, again);
    let b = samplers.acquire(point, |slot| writes.push(slot)).unwrap();
    assert_ne!(a, b);
    assert_eq!(writes, [a.get(), b.get()]);
    assert!(a.is_dynamic() && b.is_dynamic() && a.get() >= SAMPLER_POOL_START && b.get() >= SAMPLER_POOL_START);
    assert!(a.get() < SAMPLER_POOL_END && b.get() < SAMPLER_POOL_END);

    samplers.release(a, gfx(1)).unwrap();
    assert_eq!(samplers.get(&linear), Some(a), "one reference is left");
    let list = tracker.begin();
    samplers.release(a, gfx(4)).unwrap();
    assert_eq!(samplers.get(&linear), None);
    assert_eq!(samplers.release(a, gfx(4)), Err(SamplerError::NotLive(a)));
    assert_eq!(samplers.release(PcSamplerId::DEFAULT, gfx(1)), Err(SamplerError::Fixed(PcSamplerId::DEFAULT)));
    assert_eq!(samplers.release(PcSamplerId::COMPARISON, gfx(1)), Err(SamplerError::Fixed(PcSamplerId::COMPARISON)));
    assert_eq!(samplers.release(PcSamplerId::END_CLAMP, gfx(1)), Err(SamplerError::Fixed(PcSamplerId::END_CLAMP)));
    let c = samplers.acquire(linear, noop).unwrap();
    assert_ne!(c, a, "a retired slot is not reused before its ticket clears");
    assert_eq!(samplers.reclaim(&gfx(4)), 0, "a recording list may still read the slot");
    list.submit(compute(2));
    assert_eq!(samplers.reclaim(&gfx(4)), 0, "the submitted list may still read the slot");
    assert_eq!(samplers.reclaim(&QueueFences { gfx: 3, compute: 2, copy: 0 }), 0);
    assert_eq!(samplers.reclaim(&QueueFences { gfx: 4, compute: 2, copy: 0 }), 1);

    let mut held = HashSet::from([b.get(), c.get()]);
    for bias in 1u32.. {
        match samplers.acquire(PcSamplerDesc { mip_lod_bias: bias, ..PcSamplerDesc::default() }, noop) {
            Ok(id) => assert!(held.insert(id.get()), "slot {} handed out twice", id.get()),
            Err(error) => {
                assert_eq!(error, SamplerError::HeapFull);
                break;
            }
        }
    }
    assert_eq!(held.len() as u32, SAMPLER_POOL_END - SAMPLER_POOL_START);
    assert!(held.iter().all(|slot| (SAMPLER_POOL_START..SAMPLER_POOL_END).contains(slot)));
    assert_eq!((samplers.live_count(), samplers.free_count()), (1789, 0));
    assert_eq!(samplers.acquire(point, |_| panic!("dedup must not write")), Ok(b), "a full heap still dedups");

    samplers.release(c, QueueFences::NONE).unwrap();
    assert_eq!(samplers.reclaim(&QueueFences::NONE), 1);
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| samplers.acquire(linear, |_| panic!("device lost"))));
    assert!(outcome.is_err());
    assert_eq!((samplers.live_count(), samplers.free_count()), (1788, 1), "a panicking write returns its slot");
}

#[test]
fn pc_bindless_eight_workers_keep_the_pool_conserved() {
    const WORKERS: u32 = 8;
    const STEPS: u32 = 4000;
    let heap = heap(1024, 16);
    let tracker = heap.tracker().clone();
    let issued = AtomicU64::new(0);
    let completed = AtomicU64::new(0);
    let owners: Vec<AtomicU32> = (0..heap.layout().capacity).map(|_| AtomicU32::new(0)).collect();
    let done = AtomicBool::new(false);
    let resources: Vec<ResourceId> = (0..64).map(|_| heap.create_resource().unwrap()).collect();
    let claim = |handle: PcViewHandle, worker: u32| {
        let owner = owners[handle.index() as usize].swap(worker + 1, SeqCst);
        assert_eq!(owner, 0, "slot {} handed out twice", handle.index());
    };
    let unclaim = |handle: PcViewHandle| owners[handle.index() as usize].store(0, SeqCst);
    let advance = || {
        let next = issued.fetch_add(1, SeqCst) + 1;
        completed.fetch_max(next.saturating_sub(8), SeqCst);
        gfx(next)
    };
    let survivors: Vec<PcViewHandle> = thread::scope(|scope| {
        let auditor = scope.spawn(|| {
            let mut snapshots = 0u32;
            while !done.load(SeqCst) {
                let stats = heap.stats();
                assert!(stats.conserved(), "{stats:?}");
                snapshots += 1;
            }
            snapshots
        });
        let workers: Vec<_> = (0..WORKERS)
            .map(|worker| {
                let (heap, tracker, resources, completed) = (&heap, &tracker, &resources, &completed);
                let (claim, unclaim, advance) = (&claim, &unclaim, &advance);
                scope.spawn(move || {
                    let mut magazine = heap.magazine();
                    let mut live: Vec<PcViewHandle> = Vec::new();
                    let mut list: Option<LiveList> = None;
                    let mut seed = 0x9e37_79b9_u64.wrapping_mul(u64::from(worker) + 1);
                    for _ in 0..STEPS {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let pick = (seed >> 32) as usize;
                        match seed % 10 {
                            0..=3 => {
                                let deps = if pick.is_multiple_of(3) {
                                    ResourceDeps::with_counter(Some(resources[pick % 64]), resources[(pick + 1) % 64])
                                } else {
                                    ResourceDeps::of(resources[pick % 64])
                                };
                                let kind = if deps.counter.is_some() { ViewKind::UavRawBuffer } else { ViewKind::Tex2D };
                                match magazine.alloc(kind, 0, deps, noop) {
                                    Ok(handle) => {
                                        claim(handle, worker);
                                        live.push(handle);
                                    }
                                    Err(HeapError::HeapExhausted) => {
                                        heap.reclaim(&gfx(completed.load(SeqCst)));
                                    }
                                    Err(error) => panic!("{error}"),
                                }
                            }
                            4 | 5 if !live.is_empty() => {
                                let at = pick % live.len();
                                let old = live[at];
                                let handoff = |new| {
                                    claim(new, worker);
                                    unclaim(old);
                                };
                                match magazine.rotate_infallibly(old, noop, handoff, advance()) {
                                    Ok(new) => live[at] = new,
                                    Err(HeapError::HeapExhausted) => assert!(heap.is_live(old)),
                                    Err(error) => panic!("{error}"),
                                }
                            }
                            6 | 7 if !live.is_empty() => {
                                let old = live.swap_remove(pick % live.len());
                                unclaim(old);
                                heap.retire(old, advance()).unwrap();
                            }
                            8 => match list.take() {
                                Some(recording) if pick.is_multiple_of(4) => recording.abandon(),
                                Some(recording) => recording.submit(advance()),
                                None => list = Some(tracker.begin()),
                            },
                            _ => {
                                heap.reclaim(&gfx(completed.load(SeqCst)));
                            }
                        }
                        if live.len() > 96 {
                            for old in live.drain(..48) {
                                unclaim(old);
                                heap.retire(old, advance()).unwrap();
                            }
                        }
                    }
                    if let Some(recording) = list {
                        recording.submit(advance());
                    }
                    live
                })
            })
            .collect();
        let survivors = workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect();
        done.store(true, SeqCst);
        assert!(auditor.join().unwrap() > 0);
        survivors
    });
    let unique: HashSet<u32> = survivors.iter().map(|h| h.index()).collect();
    assert_eq!(unique.len(), survivors.len(), "duplicate live slots");
    assert!(survivors.iter().all(|h| heap.is_live(*h)));
    let stats = assert_conserved(&heap);
    assert_eq!(stats.live as usize, survivors.len());
    assert_eq!(stats.in_magazines, 0);
    assert_eq!(tracker.recording_count(), 0);
    heap.reclaim(&gfx(issued.load(SeqCst)));
    assert_eq!(tracker.submitted_count(), 0);
    let settled = assert_conserved(&heap);
    assert_eq!(settled.retired_pending, 0);
    assert_eq!(settled.live + settled.free_global, settled.persistent_capacity);
    assert!(settled.high_water_mark >= settled.live);
    assert!(resources.iter().all(|id| heap.resource_state(*id) == Some(ResourceState::Live { in_flight_ops: 0 })));
}

#[test]
fn pc_bindless_release_races_alloc_and_rotate_without_orphans() {
    const WORKERS: u32 = 4;
    const STEPS: u32 = 3000;
    const RELEASES: u32 = 300;
    let heap = heap(1024, 16);
    let issued = AtomicU64::new(0);
    let completed = AtomicU64::new(0);
    let pool: Mutex<Vec<ResourceId>> = Mutex::new((0..16).map(|_| heap.create_resource().unwrap()).collect());
    let released: Mutex<Vec<ResourceId>> = Mutex::new(Vec::new());
    let advance = || {
        let next = issued.fetch_add(1, SeqCst) + 1;
        completed.fetch_max(next.saturating_sub(8), SeqCst);
        gfx(next)
    };
    let survivors: Vec<PcViewHandle> = thread::scope(|scope| {
        let (heap, pool, released, advance, completed) = (&heap, &pool, &released, &advance, &completed);
        let releaser = scope.spawn(move || {
            let mut seed = 0x51ed_270b_u64;
            for _ in 0..RELEASES {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let victim = {
                    let mut pool = pool.lock().unwrap();
                    let at = (seed >> 32) as usize % pool.len();
                    let victim = pool.swap_remove(at);
                    pool.push(heap.create_resource().unwrap());
                    victim
                };
                heap.release_resource(victim, |_| {}, advance()).unwrap();
                match heap.release_resource(victim, |_| panic!("unpublish ran twice"), advance()) {
                    Err(HeapError::AlreadyReleased(id) | HeapError::UnknownResource(id)) => assert_eq!(id, victim),
                    other => panic!("a second release of {victim:?} returned {other:?}"),
                }
                released.lock().unwrap().push(victim);
                if seed.is_multiple_of(3) {
                    heap.reclaim(&gfx(completed.load(SeqCst)));
                }
                thread::yield_now();
            }
        });
        let workers: Vec<_> = (0..WORKERS)
            .map(|worker| {
                scope.spawn(move || {
                    let mut magazine = heap.magazine();
                    let mut live: Vec<PcViewHandle> = Vec::new();
                    let mut seed = 0x2545_f491_u64.wrapping_mul(u64::from(worker) + 1);
                    for _ in 0..STEPS {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let pick = (seed >> 32) as usize;
                        let (primary, counter) = {
                            let pool = pool.lock().unwrap();
                            (pool[pick % pool.len()], pool[(pick / 7) % pool.len()])
                        };
                        match seed % 8 {
                            0..=3 => {
                                let (kind, deps) = if pick.is_multiple_of(2) {
                                    (ViewKind::UavRawBuffer, ResourceDeps::with_counter(Some(primary), counter))
                                } else {
                                    (ViewKind::Tex2D, ResourceDeps::of(primary))
                                };
                                match magazine.alloc(kind, 0, deps, noop) {
                                    Ok(handle) => live.push(handle),
                                    Err(HeapError::HeapExhausted) => {
                                        heap.reclaim(&gfx(completed.load(SeqCst)));
                                    }
                                    Err(
                                        HeapError::ResourceClosing(_)
                                        | HeapError::ResourceReleased(_)
                                        | HeapError::UnknownResource(_),
                                    ) => {}
                                    Err(error) => panic!("{error}"),
                                }
                            }
                            4 | 5 if !live.is_empty() => {
                                let at = pick % live.len();
                                match magazine.rotate_infallibly(live[at], noop, |_| {}, advance()) {
                                    Ok(new) => live[at] = new,
                                    Err(HeapError::StaleHandle) => {
                                        live.swap_remove(at);
                                    }
                                    Err(HeapError::ResourceClosing(_) | HeapError::HeapExhausted) => {}
                                    Err(error) => panic!("{error}"),
                                }
                            }
                            6 if !live.is_empty() => {
                                let old = live.swap_remove(pick % live.len());
                                match heap.retire(old, advance()) {
                                    Ok(()) | Err(HeapError::StaleHandle) => {}
                                    Err(error) => panic!("{error}"),
                                }
                            }
                            _ => {
                                heap.reclaim(&gfx(completed.load(SeqCst)));
                            }
                        }
                        if live.len() > 96 {
                            for old in live.drain(..48) {
                                match heap.retire(old, advance()) {
                                    Ok(()) | Err(HeapError::StaleHandle) => {}
                                    Err(error) => panic!("{error}"),
                                }
                            }
                        }
                    }
                    live
                })
            })
            .collect();
        releaser.join().unwrap();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).filter(|h| heap.is_live(*h)).collect()
    });
    let released = released.into_inner().unwrap();
    assert_eq!(released.len() as u32, RELEASES);
    let unique: HashSet<u32> = survivors.iter().map(|h| h.index()).collect();
    assert_eq!(unique.len(), survivors.len(), "duplicate live slots");
    for handle in &survivors {
        for id in heap.deps(*handle).unwrap().iter() {
            assert_eq!(
                heap.resource_state(id),
                Some(ResourceState::Live { in_flight_ops: 0 }),
                "{handle:?} outlived the release of {id:?}"
            );
        }
    }
    let stats = assert_conserved(&heap);
    assert_eq!(stats.live as usize, survivors.len(), "every live view is one a worker still holds");
    let freed = heap.reclaim(&gfx(issued.load(SeqCst))).released;
    assert!(released.iter().all(|id| heap.resource_state(*id).is_none()), "every released backing was reclaimed");
    assert!(freed.iter().all(|id| released.contains(id)));
    assert_eq!(assert_conserved(&heap).retired_pending, 0);
}

#[test]
fn pc_bindless_typed_defaults_come_from_the_shared_catalog() {
    assert_eq!(
        (PORTABLE_VIEWS, MAX_VIEW_ID, INVALID_NULL_SRV, TYPED_DEFAULTS_START),
        (pc::PC_VIEW_HEAP_CAPACITY, pc::PC_MAX_VIEW_ID, pc::PC_SLOT_INVALID_NULL_SRV, pc::PC_TYPED_DEFAULT_START)
    );
    assert_eq!(DEFAULT_BLOCK.len() as u32, pc::PC_RESERVED_SLOT_COUNT);
    assert_eq!(
        (LOOP_REPORT_UAV, MESH_REPORT_UAV, NVAPI_OP98_MARKER_UAV, PHYSICAL_END_CLAMP_NULL),
        (
            pc::PC_SLOT_LOOP_REPORT_UAV,
            pc::PC_SLOT_MESH_REPORT_UAV,
            pc::PC_SLOT_NVAPI_OP98_MARKER_UAV,
            pc::PC_SLOT_PHYSICAL_END_CLAMP_NULL
        )
    );
    assert_eq!(FALLBACK_SLOTS, pc::PC_SLOT_FALLBACK_CLASS_0..pc::PC_SLOT_FALLBACK_CLASS_3 + 1);
    assert_eq!(
        (SAMPLER_SLOTS, SAMPLER_POOL_START, SAMPLER_POOL_END),
        (pc::PC_SAMPLER_HEAP_CAPACITY, pc::PC_SAMPLER_POOL_START, pc::PC_SAMPLER_POOL_END)
    );
    assert_eq!((CB_SLICE_MAX_BYTES, CB_SLICE_ALIGNMENT), (pc::PC_CBV_MAX_BYTES, pc::PC_CBV_ALIGNMENT_BYTES));
    for class in PcViewClass::ALL {
        assert_eq!(class.abi() as u8, class.code(), "{class:?}");
    }

    let nulls = TypedNullTable::new();
    let entries: Vec<TypedNullEntry> = nulls.entries().collect();
    let shared: Vec<pc::PcTypedDefaultEx> =
        (pc::PC_TYPED_DEFAULT_START..pc::PC_TYPED_DEFAULT_EXT_END).filter_map(pc::extended_typed_default_at).collect();
    assert_eq!(entries.len(), pc::PC_TYPED_DEFAULTS.len() + pc::PC_TYPED_DEFAULTS_EXTENDED.len());
    assert_eq!(entries.len(), shared.len());
    for (entry, shared) in entries.iter().zip(&shared) {
        assert_eq!(entry.slot, shared.slot, "{entry:?}");
        assert!(entry.kind.abi().same(shared.view), "{entry:?}");
        assert_eq!(entry.kind.component(), shared.component_class, "{entry:?}");
        assert_eq!(entry.role.abi(), shared.role, "{entry:?}");
    }
    assert_eq!(nulls.view_range(), pc::PC_TYPED_DEFAULT_START..pc::PC_TYPED_DEFAULT_EXT_END);
    assert_eq!(TypedNullTable::VIEW_SLOTS, pc::PC_TYPED_DEFAULT_COUNT + pc::PC_TYPED_DEFAULT_EXT_COUNT);
    let pinned = [
        (ViewKind::Tex2D, 999_749),
        (ViewKind::Rtas, 999_762),
        (ViewKind::Tex1DArray, 999_768),
        (ViewKind::Tex2DMSArray, 999_770),
        (ViewKind::TypedBufferSint, 999_772),
        (ViewKind::Tex2DMSSint, 999_780),
        (ViewKind::UavTex1D, 999_781),
        (ViewKind::UavTex3DSint, 999_800),
    ];
    for (kind, slot) in pinned {
        assert_eq!(nulls.null(kind), slot, "{kind:?}");
    }
    assert_eq!(nulls.uav_sink(ViewKind::UavTex2D), Some(999_763));

    for mode in [PcCutMode::Cuts1To2, PcCutMode::Cut3Final] {
        let pool = persistent_pool(mode).start;
        for kind in ViewKind::ALL {
            let (view, component) = (kind.abi(), kind.component());
            let check = |word| pc::validate_typed_gpu_view_word_in_mode(word, view, component, mode);
            assert_eq!(ViewKind::from_abi(view, component), Some(kind));
            let null = pc::extended_typed_default_slot(view, component, pc::PcTypedDefaultRole::Null);
            let sink = pc::extended_typed_default_slot(view, component, pc::PcTypedDefaultRole::WritableSink);
            assert_eq!((Some(nulls.null(kind)), nulls.uav_sink(kind)), (null, sink), "{kind:?}");
            let own = [Some(nulls.null(kind)), nulls.uav_sink(kind)];
            for word in own.into_iter().flatten() {
                assert_eq!(check(word), Ok(word), "{kind:?}");
            }
            for other in ViewKind::ALL.into_iter().filter(|other| *other != kind) {
                let foreign = [Some(nulls.null(other)), nulls.uav_sink(other)];
                for word in foreign.into_iter().flatten() {
                    assert!(check(word).is_err(), "{other:?} default {word} accepted as {kind:?}");
                }
            }
            assert_eq!(check(pool), Ok(pool), "{kind:?} {mode:?}");
            let refused =
                [INVALID_NULL_SRV, LOOP_REPORT_UAV, MESH_REPORT_UAV, NVAPI_OP98_MARKER_UAV, PHYSICAL_END_CLAMP_NULL];
            for reserved in refused.into_iter().chain([pc::PC_TYPED_DEFAULT_EXT_END, pc::PC_GLOBALS_GENERAL_START]) {
                assert!(check(reserved).is_err(), "{kind:?} accepted slot {reserved}");
            }
        }
    }
    let tex2d = ViewKind::Tex2D.abi();
    let refused = pc::validate_typed_gpu_view_word_in_mode(0, tex2d, pc::PcComponentType::None, PcCutMode::Cuts1To2);
    assert!(refused.is_err());
}

#[test]
fn pc_bindless_material_commits_refuse_closing_resources_and_hold_release() {
    let Scene { heap, mut table, resources: [ra, rb, rd, re] } = scene();
    let mut magazine = heap.magazine();
    let a = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let b = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let (va, vb, vx) = (ViewId(1), ViewId(2), ViewId(9));
    table.register_view(va, ViewKind::Tex2D, Some(a)).unwrap();
    table.register_view(vb, ViewKind::Tex2D, Some(b)).unwrap();

    let (metas, admission) = heap.admit_views(&[ViewUse { handle: a, kept: false }]).unwrap();
    assert_eq!(metas, vec![ViewMeta { kind: ViewKind::Tex2D, deps: ResourceDeps::of(ra) }]);
    assert_eq!(heap.resource_state(ra), Some(ResourceState::Live { in_flight_ops: 1 }));
    let heap_ref = &*heap;
    thread::scope(|scope| {
        let release = scope.spawn(move || heap_ref.release_resource(ra, |_| {}, gfx(2)));
        wait_for("release to start closing", || heap_ref.resource_state(ra) == Some(ResourceState::Closing { in_flight_ops: 1 }));
        assert_eq!(
            table.register_view(vx, ViewKind::Tex2D, Some(a)),
            Err(MaterialError::ResourceNotLive { view_id: vx, resource: ra })
        );
        assert_eq!(
            table.create_material(&[bind(0, vb, ViewKind::Tex2D), bind(1, va, ViewKind::Tex2D)]),
            Err(MaterialError::ResourceNotLive { view_id: va, resource: ra })
        );
        assert!(!release.is_finished(), "release waits for the commit admitted before it closed");
        drop(admission);
        assert_eq!(release.join().unwrap().unwrap(), vec![a]);
    });
    assert_eq!(table.view(vx), None);
    assert!(table.current(MaterialId(0)).is_none());

    let d1 = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rd), noop).unwrap();
    let d2 = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rd), noop).unwrap();
    let (vd1, vd2) = (ViewId(3), ViewId(4));
    table.register_view(vd1, ViewKind::Tex2D, Some(d1)).unwrap();
    table.register_view(vd2, ViewKind::Tex2D, Some(d2)).unwrap();
    let md = table
        .create_material(&[bind(0, vd1, ViewKind::Tex2D), bind(1, vd2, ViewKind::Tex2D), bind(2, vb, ViewKind::Tex2D)])
        .unwrap();
    let before = table.current(md).unwrap();
    let mut outcomes = None;
    let retired = heap
        .release_resource(
            rd,
            |doomed| {
                let one = table.update_view(vd1, Some(d1), None, gfx(7));
                let unchanged = (table.view(vd1), Arc::ptr_eq(&before, &table.current(md).unwrap()));
                let changes: Vec<_> = doomed
                    .iter()
                    .map(|handle| (if *handle == d1 { vd1 } else { vd2 }, Some(*handle), None))
                    .collect();
                outcomes = Some((one, unchanged, table.update_views(&changes, gfx(7))));
            },
            gfx(7),
        )
        .unwrap();
    let (one, unchanged, batch) = outcomes.unwrap();
    assert_eq!(one, Err(MaterialError::ResourceNotLive { view_id: vd2, resource: rd }));
    assert_eq!(unchanged, (Some(Some(d1)), true), "a refused eviction changes nothing");
    assert_eq!(batch.unwrap().bumped, vec![md]);
    assert_eq!(retired.len(), 2);
    let null = heap.nulls().null(ViewKind::Tex2D);
    assert_eq!(*table.current(md).unwrap().words, [null, null, word(b)]);
    assert_eq!(*table.current(md).unwrap().handles, [None, None, Some(b)]);

    let e = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(re), noop).unwrap();
    let ve = ViewId(5);
    table.register_view(ve, ViewKind::Tex2D, Some(e)).unwrap();
    let me = table.create_material(&[bind(0, ve, ViewKind::Tex2D)]).unwrap();
    let me_before = table.current(me).unwrap();
    let stats_before = without_high_water(heap.stats());
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let table_ref = &mut table;
    thread::scope(move |scope| {
        let rotate = scope.spawn(move || {
            let mut magazine = heap_ref.magazine();
            let mut staged = None;
            let outcome = magazine.rotate(
                e,
                noop,
                |new| {
                    staged = Some(new);
                    entered_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                    table_ref.on_view_rotated(ve, e, new, gfx(8))
                },
                gfx(8),
            );
            (outcome, staged.unwrap())
        });
        entered_rx.recv().unwrap();
        let release = scope.spawn(move || heap_ref.release_resource(re, |_| {}, gfx(9)));
        wait_for("release to start closing", || heap_ref.resource_state(re) == Some(ResourceState::Closing { in_flight_ops: 1 }));
        go_tx.send(()).unwrap();
        let (outcome, staged) = rotate.join().unwrap();
        assert_eq!(outcome, Err(RotateError::Publish(MaterialError::ResourceNotLive { view_id: ve, resource: re })));
        assert_eq!(release.join().unwrap().unwrap(), vec![e], "only the old view was live to retire");
        assert!(!heap_ref.is_live(staged), "the refused rotation unpublished its new view");
    });
    assert_eq!(table.view(ve), Some(Some(e)));
    assert!(Arc::ptr_eq(&me_before, &table.current(me).unwrap()));
    let stats_after = without_high_water(heap.stats());
    assert_eq!(stats_after.live + 1, stats_before.live);
    assert_eq!(stats_after.retired_pending, stats_before.retired_pending + 1);
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_failed_or_panicking_publish_rolls_the_rotation_back() {
    let heap = heap(64, 8);
    let mut magazine = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let old = magazine.alloc(ViewKind::RawBuffer, 2, ResourceDeps::of(resource), noop).unwrap();
    let before = without_high_water(assert_conserved(&heap));

    let mut staged = None;
    let refused = magazine.rotate(
        old,
        noop,
        |new| {
            staged = Some(new);
            assert!(heap.is_live(new), "publish sees its new view live");
            Err::<(), _>("material refused")
        },
        gfx(4),
    );
    assert_eq!(refused, Err(RotateError::Publish("material refused")));
    let staged = staged.unwrap();
    assert!(heap.is_live(old), "the old view stays live");
    assert!(!heap.is_live(staged));
    assert!(heap.slots().pending().is_empty(), "nothing retired");
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(without_high_water(assert_conserved(&heap)), before);
    let reused = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    assert_eq!(
        (reused.index(), reused.generation()),
        (staged.index(), staged.generation() + 1),
        "the rolled-back slot never comes back under the escaped generation"
    );
    heap.retire(reused, QueueFences::NONE).unwrap();

    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.rotate(old, noop, |_| -> Result<(), ()> { panic!("device lost during publish") }, gfx(5))
    }));
    assert!(outcome.is_err());
    assert!(heap.is_live(old));
    assert_eq!(slot_tickets(&heap, old), vec![], "a panicking publish retires nothing");
    assert_eq!(heap.resource_state(resource), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_conserved(&heap);

    let (new, value) = magazine.rotate(old, noop, |_| Ok::<_, ()>(7), gfx(6)).unwrap();
    assert_eq!(value, 7);
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_eq!(slot_tickets(&heap, old).len(), 1);
    drop(magazine);
    assert_conserved(&heap);

    let burning = PcDescriptorHeap::new(HeapConfig { generation_limit: 1, ..config(4, 4) }).unwrap();
    let mut magazine = burning.magazine();
    let resource = burning.create_resource().unwrap();
    let only = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    assert_eq!(magazine.rotate(only, noop, |_| Err::<(), _>(()), gfx(1)), Err(RotateError::Publish(())));
    let stats = assert_conserved(&burning);
    assert_eq!((stats.burned, stats.persistent_capacity, stats.live), (1, 3, 1), "an exhausted generation burns the slot");
    assert!(burning.is_live(only));
}

#[test]
fn pc_bindless_superseded_material_versions_hold_their_descriptor_slots() {
    let Scene { heap, mut table, resources: [ra, rb, ..] } = scene();
    let mut magazine = heap.magazine();
    let a = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let b = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let (va, vb) = (ViewId(1), ViewId(2));
    table.register_view(va, ViewKind::Tex2D, Some(a)).unwrap();
    table.register_view(vb, ViewKind::Tex2D, Some(b)).unwrap();
    let ma = table.create_material(&[bind(0, va, ViewKind::Tex2D)]).unwrap();
    let mb = table.create_material(&[bind(0, vb, ViewKind::Tex2D)]).unwrap();
    assert_eq!(*table.current(ma).unwrap().handles, [Some(a)]);

    assert_eq!(table.update_view(va, Some(a), None, compute(33)).unwrap().bumped, vec![ma]);
    assert_eq!(heap.release_resource(ra, |_| {}, QueueFences::NONE).unwrap(), vec![a]);
    let held = slot_tickets(&heap, a);
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].fences, compute(33), "the superseded version holds the slot it read");
    assert_eq!(heap.reclaim(&compute(32)).slots, 0);
    assert_eq!(heap.reclaim(&compute(33)).slots, 1);

    assert_eq!(heap.release_resource(rb, |_| {}, gfx(1)).unwrap(), vec![b]);
    assert_eq!(table.update_view(vb, Some(b), None, compute(40)).unwrap().bumped, vec![mb]);
    assert_eq!(slot_tickets(&heap, b)[0].fences, QueueFences { gfx: 1, compute: 40, copy: 0 });
    assert_eq!(heap.reclaim(&QueueFences { gfx: 1, compute: 39, copy: 0 }).slots, 0);
    assert_eq!(heap.reclaim(&QueueFences { gfx: 1, compute: 40, copy: 0 }).slots, 1);

    let single = Arc::new(PcDescriptorHeap::new(config(1, 1)).unwrap());
    let mut table = PcMaterialTable::new(single.clone());
    let rc = single.create_resource().unwrap();
    let mut magazine = single.magazine();
    let c = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rc), noop).unwrap();
    let vc = ViewId(3);
    table.register_view(vc, ViewKind::Tex2D, Some(c)).unwrap();
    let mc = table.create_material(&[bind(0, vc, ViewKind::Tex2D)]).unwrap();
    assert_eq!(single.release_resource(rc, |_| {}, gfx(2)).unwrap(), vec![c]);
    assert_eq!(single.reclaim(&gfx(2)).slots, 1);
    let rd = single.create_resource().unwrap();
    let d = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rd), noop).unwrap();
    assert_eq!((d.index(), d.generation()), (c.index(), c.generation() + 1));
    single.retire(d, QueueFences::NONE).unwrap();
    assert_eq!(table.update_view(vc, Some(c), None, compute(99)).unwrap().bumped, vec![mc]);
    assert_eq!(slot_tickets(&single, d)[0].fences, QueueFences::NONE, "a hold never reaches the slot's next occupant");
    assert_eq!(single.reclaim(&QueueFences::NONE).slots, 1);
}

#[test]
fn pc_bindless_shared_sampler_waits_for_every_release_fence() {
    let tracker = LiveTracker::new();
    let mut samplers = PcSamplerHeap::new(tracker.clone());
    let desc = PcSamplerDesc { filter: 0x55, ..PcSamplerDesc::default() };
    let first = samplers.acquire(desc, noop).unwrap();
    assert_eq!(samplers.acquire(desc, noop).unwrap(), first);
    samplers.release(first, gfx(10)).unwrap();
    samplers.release(first, compute(4)).unwrap();
    assert_eq!(samplers.retired_count(), 1);
    assert_eq!(samplers.reclaim(&compute(4)), 0, "the earlier owner's gfx work may still read it");
    assert_eq!(samplers.reclaim(&gfx(10)), 0, "the last owner's compute work may still read it");
    assert_eq!(samplers.reclaim(&QueueFences { gfx: 10, compute: 4, copy: 0 }), 1);

    let again = samplers.acquire(desc, noop).unwrap();
    samplers.release(again, QueueFences::NONE).unwrap();
    assert_eq!(samplers.reclaim(&QueueFences::NONE), 1, "a reacquired slot starts with no fences from its last life");
}

#[test]
fn pc_bindless_overlapping_releases_evict_a_shared_material_in_one_batch() {
    let Scene { heap, table, resources: [r1, r2, ..] } = scene();
    let mut magazine = heap.magazine();
    let h1 = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(r1), noop).unwrap();
    let h2 = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(r2), noop).unwrap();
    let table = Mutex::new(table);
    let (v1, v2) = (ViewId(1), ViewId(2));
    let shared = {
        let mut table = table.lock().unwrap();
        table.register_view(v1, ViewKind::Tex2D, Some(h1)).unwrap();
        table.register_view(v2, ViewKind::Tex2D, Some(h2)).unwrap();
        table.create_material(&[bind(0, v1, ViewKind::Tex2D), bind(1, v2, ViewKind::Tex2D)]).unwrap()
    };
    let (heap_ref, table_ref) = (&*heap, &table);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    thread::scope(move |scope| {
        let second = scope.spawn(move || {
            heap_ref.release_resource(
                r2,
                |_| {
                    entered_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                    let evicted = table_ref.lock().unwrap().view(v2);
                    assert_eq!(evicted, Some(None), "the second release finds its view evicted");
                },
                gfx(4),
            )
        });
        entered_rx.recv().unwrap();
        assert_eq!(heap_ref.resource_state(r2), Some(ResourceState::Closing { in_flight_ops: 0 }));
        let mut outcomes = None;
        let retired = heap_ref
            .release_resource(
                r1,
                |_| {
                    let mut table = table_ref.lock().unwrap();
                    let alone = table.update_view(v1, Some(h1), None, compute(21));
                    let widened = table.update_views(&[(v1, Some(h1), None), (v2, Some(h2), None)], compute(21));
                    outcomes = Some((alone, widened));
                },
                gfx(3),
            )
            .unwrap();
        let (alone, widened) = outcomes.unwrap();
        assert_eq!(alone, Err(MaterialError::ResourceNotLive { view_id: v2, resource: r2 }));
        assert_eq!(widened.unwrap().bumped, vec![shared]);
        assert_eq!(retired, vec![h1]);
        go_tx.send(()).unwrap();
        assert_eq!(second.join().unwrap().unwrap(), vec![h2]);
    });
    let table = table.into_inner().unwrap();
    let null = heap.nulls().null(ViewKind::Tex2D);
    let current = table.current(shared).unwrap();
    assert_eq!((&*current.words, &*current.handles), (&[null, null][..], &[None, None][..]));
    assert_eq!(slot_tickets(&heap, h1)[0].fences, QueueFences { gfx: 3, compute: 21, copy: 0 });
    assert_eq!(slot_tickets(&heap, h2)[0].fences, QueueFences { gfx: 4, compute: 21, copy: 0 });
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_rotation_drains_admitted_commits_and_refuses_new_ones() {
    let Scene { heap, mut table, resources: [ra, rb, ..] } = scene();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let (v, stale) = (ViewId(1), ViewId(2));
    table.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    table.register_view(stale, ViewKind::Tex2D, Some(old)).unwrap();
    let first = table.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let (admitted_tx, admitted_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    table.commit_gate = Some((admitted_tx, go_rx));
    let table = Mutex::new(table);
    let initialised = AtomicBool::new(false);
    let (heap_ref, table_ref, initialised) = (&*heap, &table, &initialised);
    let fresh = [ViewUse { handle: old, kept: false }];
    let kept = [ViewUse { handle: old, kept: true }];
    let (second, new, update, late) = thread::scope(move |scope| {
        let committer = scope.spawn(move || {
            let mut table = table_ref.lock().unwrap();
            let created = table.create_material(&[bind(0, v, ViewKind::Tex2D)]);
            table.commit_gate = None;
            created
        });
        admitted_rx.recv().unwrap();
        let rotation = scope.spawn(move || {
            heap_ref.magazine().rotate(
                old,
                |_| initialised.store(true, SeqCst),
                |new| {
                    let mut table = table_ref.lock().unwrap();
                    let update = table.on_view_rotated(v, old, new, gfx(5))?;
                    Ok::<_, MaterialError>((update, table.create_material(&[bind(0, stale, ViewKind::Tex2D)])))
                },
                gfx(5),
            )
        });
        let refused = Some((old, HeapError::Rotating));
        wait_for("the rotation to claim old", || heap_ref.admit_views(&fresh).err() == refused);
        assert!(heap_ref.admit_views(&kept).is_ok(), "a commit keeping old where it already is still admits");
        let deadline = Instant::now() + Duration::from_millis(50);
        while Instant::now() < deadline {
            assert!(!initialised.load(SeqCst), "the rotation ran ahead of a commit admitted before its claim");
            thread::yield_now();
        }
        assert!(!rotation.is_finished());
        go_tx.send(()).unwrap();
        let second = committer.join().unwrap().unwrap();
        let (new, (update, late)) = rotation.join().unwrap().unwrap();
        (second, new, update, late)
    });
    let table = table.into_inner().unwrap();
    assert_eq!(update.bumped, vec![first, second], "the rotation also moved the material committed while it waited");
    for id in [first, second] {
        let current = table.current(id).unwrap();
        assert_eq!((&*current.words, &*current.handles), (&[word(new)][..], &[Some(new)][..]));
    }
    assert_eq!(late, Err(MaterialError::StaleHandle { view_id: stale, handle: old }));
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_eq!(slot_tickets(&heap, old).len(), 1);

    let lone = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let (_, admission) = heap.admit_views(&[ViewUse { handle: lone, kept: false }]).unwrap();
    let lone_kept = [ViewUse { handle: lone, kept: true }];
    let heap_ref = &*heap;
    thread::scope(|scope| {
        let retire = scope.spawn(move || heap_ref.retire(lone, gfx(6)));
        wait_for("the retirement to claim the view", || {
            heap_ref.admit_views(&lone_kept).err() == Some((lone, HeapError::StaleHandle))
        });
        assert!(heap_ref.is_live(lone) && !retire.is_finished(), "the retirement waits for the admitted commit");
        drop(admission);
        assert_eq!(retire.join().unwrap(), Ok(()));
    });
    assert!(!heap.is_live(lone));
    assert_eq!(slot_tickets(&heap, lone)[0].fences, gfx(6));
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_panic_after_publication_keeps_the_new_view_and_retires_the_old() {
    let Scene { heap, mut table, resources: [ra, ..] } = scene();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let v = ViewId(1);
    table.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    let material = table.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let table = Mutex::new(table);
    let mut staged = None;
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.rotate(
            old,
            noop,
            |new| -> Result<(), MaterialError> {
                staged = Some(new);
                table.lock().unwrap().on_view_rotated(v, old, new, compute(12)).unwrap();
                panic!("device lost after the material went live")
            },
            gfx(9),
        )
    }));
    assert!(outcome.is_err());
    let new = staged.unwrap();
    let mut table = table.into_inner().unwrap();
    assert!(heap.is_live(new), "a published view is never recycled");
    assert!(!heap.is_live(old), "the old view still retires");
    assert_eq!(table.view(v), Some(Some(new)));
    assert_eq!(*table.current(material).unwrap().words, [word(new)]);
    assert_eq!(slot_tickets(&heap, new), vec![]);
    assert_eq!(slot_tickets(&heap, old)[0].fences, QueueFences { gfx: 9, compute: 12, copy: 0 });
    heap.reclaim(&gfx(9));
    assert_eq!(slot_tickets(&heap, old).len(), 1, "the old slot waits for the material fence too");
    assert_eq!(heap.resource_state(ra), Some(ResourceState::Live { in_flight_ops: 0 }));
    let fresh = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    assert_ne!(fresh.index(), new.index());
    heap.retire(fresh, QueueFences::NONE).unwrap();
    assert_conserved(&heap);

    let mut newer = None;
    let refused = magazine.rotate(
        new,
        noop,
        |next| {
            newer = Some(next);
            table.on_view_rotated(v, new, next, gfx(10)).unwrap();
            Err::<(), _>("refused after publishing")
        },
        gfx(10),
    );
    assert_eq!(refused, Err(RotateError::Publish("refused after publishing")));
    let newer = newer.unwrap();
    assert!(heap.is_live(newer) && !heap.is_live(new), "an Err after publication still completes the rotation");
    assert_eq!(table.view(v), Some(Some(newer)));

    let mut marked = None;
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.rotate(
            newer,
            noop,
            |next| -> Result<(), ()> {
                marked = Some(next);
                assert!(heap.mark_published(next));
                panic!("published outside a material table")
            },
            gfx(11),
        )
    }));
    assert!(outcome.is_err());
    let marked = marked.unwrap();
    assert!(heap.is_live(marked) && heap.is_live(newer), "the material still reads newer, so it stays live");
    assert_eq!(table.view(v), Some(Some(newer)));
    assert!(!heap.mark_published(new), "only a live view can be marked");
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_rotation_refuses_a_material_that_still_reads_old_through_another_view() {
    let Scene { heap, mut table, resources: [ra, ..] } = scene();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let (v, alias) = (ViewId(1), ViewId(2));
    table.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    table.register_view(alias, ViewKind::Tex2D, Some(old)).unwrap();
    let material = table.create_material(&[bind(0, v, ViewKind::Tex2D), bind(1, alias, ViewKind::Tex2D)]).unwrap();
    let before = table.current(material).unwrap();

    let mut staged = None;
    let refused = magazine.rotate(
        old,
        noop,
        |new| {
            staged = Some(new);
            table.on_view_rotated(v, old, new, gfx(3))
        },
        gfx(3),
    );
    assert_eq!(refused, Err(RotateError::Publish(MaterialError::StaleHandle { view_id: alias, handle: old })));
    assert!(heap.is_live(old) && !heap.is_live(staged.unwrap()), "the rotation rolled back");
    assert!(Arc::ptr_eq(&before, &table.current(material).unwrap()));
    assert_eq!(table.view(v), Some(Some(old)));

    let both = |new| [(v, Some(old), Some(new)), (alias, Some(old), Some(new))];
    let (new, update) = magazine.rotate(old, noop, |new| table.update_views(&both(new), gfx(4)), gfx(4)).unwrap();
    assert_eq!(update.bumped, vec![material]);
    assert_eq!(*table.current(material).unwrap().words, [word(new), word(new)]);
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_rotate_and_retire_refuse_a_view_another_material_still_reads() {
    let Scene { heap, mut table, resources: [ra, rb, ..] } = scene();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let b = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let b2 = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(rb), noop).unwrap();
    let (v, alias, vb) = (ViewId(1), ViewId(2), ViewId(3));
    table.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    table.register_view(alias, ViewKind::Tex2D, Some(old)).unwrap();
    table.register_view(vb, ViewKind::Tex2D, Some(b)).unwrap();
    let m1 = table.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let m2 = table.create_material(&[bind(0, alias, ViewKind::Tex2D), bind(1, vb, ViewKind::Tex2D)]).unwrap();

    let mut staged = None;
    let refused = magazine.rotate(
        old,
        noop,
        |new| {
            staged = Some(new);
            table.on_view_rotated(v, old, new, gfx(3))?;
            table.update_view(vb, Some(b), Some(b2), gfx(3))
        },
        gfx(3),
    );
    assert_eq!(refused, Err(RotateError::Heap(HeapError::ReadersActive)));
    let new = staged.unwrap();
    assert!(heap.is_live(old) && heap.is_live(new), "a view a current version still reads is never retired");
    assert_eq!(*table.current(m1).unwrap().words, [word(new)]);
    assert_eq!(*table.current(m2).unwrap().words, [word(old), word(b2)], "the update on B kept old in M2");
    assert_eq!(heap.retire(old, gfx(4)), Err(HeapError::ReadersActive));
    assert!(heap.is_live(old), "a refused retirement leaves the view live");
    assert_eq!(heap.resource_state(ra), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(heap.retire(b, gfx(4)), Ok(()), "B left every current version");

    assert_eq!(table.update_view(alias, Some(old), Some(new), gfx(5)).unwrap().bumped, vec![m2]);
    assert_eq!(heap.retire(old, gfx(5)), Ok(()));
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_panic_between_two_tables_keeps_both_views_live() {
    let Scene { heap, table, resources: [ra, ..] } = scene();
    let mut t1 = table;
    let mut t2 = PcMaterialTable::new(heap.clone());
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let v = ViewId(1);
    t1.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    t2.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    let m1 = t1.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let m2 = t2.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let before = assert_conserved(&heap);

    let t1 = Mutex::new(t1);
    let mut staged = None;
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        magazine.rotate(
            old,
            noop,
            |new| -> Result<(), MaterialError> {
                staged = Some(new);
                t1.lock().unwrap().on_view_rotated(v, old, new, gfx(7)).unwrap();
                panic!("device lost before the second table")
            },
            gfx(7),
        )
    }));
    assert!(outcome.is_err());
    let new = staged.unwrap();
    let t1 = t1.into_inner().unwrap();
    assert!(heap.is_live(new), "T1 publishes the new view");
    assert!(heap.is_live(old), "T2 still reads the old view");
    assert_eq!(*t1.current(m1).unwrap().words, [word(new)]);
    assert_eq!(*t2.current(m2).unwrap().words, [word(old)]);
    let after = assert_conserved(&heap);
    assert_eq!(after.live, before.live + 1);
    assert_eq!(heap.resource_state(ra), Some(ResourceState::Live { in_flight_ops: 0 }));

    assert_eq!(t2.on_view_rotated(v, old, new, gfx(8)).unwrap().bumped, vec![m2]);
    assert_eq!(heap.retire(old, gfx(8)), Ok(()));
    assert!(!heap.is_live(old) && heap.is_live(new));
    assert_eq!(assert_conserved(&heap).live, before.live);
    assert_eq!(heap.retire(new, gfx(9)), Err(HeapError::ReadersActive));
    drop((t1, t2));
    assert_eq!(heap.retire(new, gfx(9)), Ok(()), "a dropped table no longer reads its views");
}

#[test]
fn pc_bindless_retire_latches_its_fences_before_waiting_for_admissions() {
    let heap = heap(64, 8);
    let resource = heap.create_resource().unwrap();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let (_, admission) = heap.admit_views(&[ViewUse { handle: old, kept: false }]).unwrap();
    let (paused_tx, paused) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    *heap.retire_gate.lock().unwrap() = Some((paused_tx, go_rx));
    let probe = [ViewUse { handle: old, kept: true }];
    let heap_ref = &heap;
    thread::scope(|scope| {
        let retire = scope.spawn(move || heap_ref.retire(old, gfx(50)));
        wait_for("the retirement to claim the view", || {
            heap_ref.admit_views(&probe).err() == Some((old, HeapError::StaleHandle))
        });
        drop(admission);
        paused.recv().unwrap();
        let release = scope.spawn(move || heap_ref.release_resource(resource, |_| {}, QueueFences::NONE));
        assert_eq!(release.join().unwrap(), Ok(vec![old]), "the release won the lock while the retirement waited");
        go.send(()).unwrap();
        assert_eq!(retire.join().unwrap(), Ok(()));
    });
    assert_eq!(slot_tickets(&heap, old)[0].fences, gfx(50));
    assert_eq!(backing_tickets(&heap, resource)[0].fences, gfx(50));
    let early = heap.reclaim(&gfx(49));
    assert_eq!((early.slots, early.released.len()), (0, 0), "neither the slot nor the backing outruns gfx 50");
    let done = heap.reclaim(&gfx(50));
    assert_eq!((done.slots, done.released), (1, vec![resource]));
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_rollback_waits_for_a_commit_already_admitted_on_the_new_view() {
    let Scene { heap, mut table, resources: [ra, ..] } = scene();
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let v = ViewId(1);
    table.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    table.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let before = assert_conserved(&heap);
    let mut worker = PcMaterialTable::new(heap.clone());
    let (admitted_tx, admitted) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    worker.commit_gate = Some((admitted_tx, go_rx));
    let heap_ref = &*heap;
    let (new, refused, worker, material) = thread::scope(|scope| {
        let (handed_tx, handed) = mpsc::channel();
        let (probe_tx, probe_rx) = mpsc::channel();
        let committer = scope.spawn(move || {
            let new: PcViewHandle = handed.recv().unwrap();
            worker.register_view(ViewId(2), ViewKind::Tex2D, Some(new)).unwrap();
            let material = worker.create_material(&[bind(0, ViewId(2), ViewKind::Tex2D)]);
            (worker, material)
        });
        let gate = scope.spawn(move || {
            let new: PcViewHandle = probe_rx.recv().unwrap();
            let probe = [ViewUse { handle: new, kept: false }];
            wait_for("the rollback to close the new view", || {
                heap_ref.admit_views(&probe).err() == Some((new, HeapError::StaleHandle))
            });
            go.send(()).unwrap();
        });
        let mut staged = None;
        let refused = magazine.rotate(
            old,
            noop,
            |new| {
                staged = Some(new);
                handed_tx.send(new).unwrap();
                admitted.recv().unwrap();
                probe_tx.send(new).unwrap();
                Err::<(), _>("lost before publishing")
            },
            gfx(5),
        );
        gate.join().unwrap();
        let (worker, material) = committer.join().unwrap();
        (staged.unwrap(), refused, worker, material)
    });
    assert_eq!(refused, Err(RotateError::Publish("lost before publishing")));
    let material = material.unwrap();
    assert!(heap.is_live(new), "a view an admitted commit published is never recycled");
    assert_eq!(*worker.current(material).unwrap().words, [word(new)]);
    assert_eq!(heap.retire(new, gfx(6)), Err(HeapError::ReadersActive), "the committed material reads it");
    assert!(heap.is_live(old), "the first table still reads old");
    assert_eq!(assert_conserved(&heap).live, before.live + 1);
    assert_eq!(heap.resource_state(ra), Some(ResourceState::Live { in_flight_ops: 0 }));
}

#[test]
fn pc_bindless_old_left_live_by_a_partial_rotation_keeps_its_fences() {
    let Scene { heap, table, resources: [ra, ..] } = scene();
    let mut t1 = table;
    let mut t2 = PcMaterialTable::new(heap.clone());
    let mut magazine = heap.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let v = ViewId(1);
    t1.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    t2.register_view(v, ViewKind::Tex2D, Some(old)).unwrap();
    t1.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    t2.create_material(&[bind(0, v, ViewKind::Tex2D)]).unwrap();
    let mut staged = None;
    let refused = magazine.rotate(
        old,
        noop,
        |new| {
            staged = Some(new);
            t1.on_view_rotated(v, old, new, QueueFences::NONE)
        },
        gfx(50),
    );
    assert_eq!(refused, Err(RotateError::Heap(HeapError::ReadersActive)));
    let new = staged.unwrap();
    t2.on_view_rotated(v, old, new, QueueFences::NONE).unwrap();
    assert_eq!(heap.retire(old, QueueFences::NONE), Ok(()));
    drop((t1, t2));
    heap.retire(new, QueueFences::NONE).unwrap();
    heap.release_resource(ra, |_| {}, QueueFences::NONE).unwrap();
    assert_eq!(slot_tickets(&heap, old)[0].fences, gfx(50));
    assert_eq!(backing_tickets(&heap, ra)[0].fences, gfx(50));
    let early = heap.reclaim(&gfx(49));
    assert_eq!(early.released.len(), 0, "the backing waits for the rotation's fences");
    assert!(!slot_tickets(&heap, old).is_empty(), "the slot waits for the rotation's fences");
    let done = heap.reclaim(&gfx(50));
    assert_eq!(done.released, vec![ra]);
    assert!(slot_tickets(&heap, old).is_empty());
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_rotation_refused_before_publication_keeps_its_fences_on_old() {
    let held_until_gfx_50 = |heap: &PcDescriptorHeap, old: PcViewHandle, resource: ResourceId| {
        assert_eq!(heap.retire(old, QueueFences::NONE), Ok(()));
        heap.release_resource(resource, |_| {}, QueueFences::NONE).unwrap();
        assert_eq!(slot_tickets(heap, old)[0].fences, gfx(50));
        assert_eq!(backing_tickets(heap, resource)[0].fences, gfx(50));
        let early = heap.reclaim(&gfx(49));
        assert_eq!((early.slots, early.released.len()), (0, 0), "the slot and backing wait for the rotation's fences");
        let done = heap.reclaim(&gfx(50));
        assert_eq!((done.slots, done.released), (1, vec![resource]));
        assert_conserved(heap);
    };

    let refused = heap(4, 4);
    let resource = refused.create_resource().unwrap();
    let mut magazine = refused.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let rolled_back = magazine.rotate(old, noop, |_| Err::<(), _>("not handed to readers"), gfx(50));
    assert_eq!(rolled_back, Err(RotateError::Publish("not handed to readers")));
    assert!(refused.is_live(old));
    drop(magazine);
    held_until_gfx_50(&refused, old, resource);

    let full = heap(1, 1);
    let resource = full.create_resource().unwrap();
    let mut magazine = full.magazine();
    let old = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let mut wrote = false;
    let exhausted = magazine.rotate(old, |_| wrote = true, |_| Ok::<_, ()>(()), gfx(50));
    assert_eq!(exhausted, Err(RotateError::Heap(HeapError::HeapExhausted)));
    assert!(!wrote && full.is_live(old));
    drop(magazine);
    held_until_gfx_50(&full, old, resource);
}

#[test]
fn pc_bindless_transient_leases_reserve_a_bounded_run_and_count_stranded_slots() {
    let heap = heap(8, 4);
    let bounds = pc::PC_TRANSIENT_SLICE_BOUNDS;
    let mut lease = heap.begin_batch_lease(u32::MAX).unwrap();
    let granted = (lease.len(), lease.remaining(), heap.transient().used());
    assert_eq!(granted, (4, 4, 4), "u32::MAX is clamped to the slice");
    assert_eq!(heap.begin_batch_lease(1).err(), Some(HeapError::TransientExhausted));
    let a = lease.alloc(ViewKind::Tex2D, 0, noop).unwrap();
    let b = lease.alloc(ViewKind::RawBuffer, 2, noop).unwrap();
    assert_eq!((a.index(), b.index(), b.raw_prefix_dwords()), (bounds[0], bounds[0] + 1, 2));
    assert!(heap.transient().is_live(a) && heap.transient().is_live(b));
    assert_eq!(
        lease.alloc(ViewKind::Tex2D, 1, noop),
        Err(HeapError::Handle(HandleError::PrefixOnNonRaw { prefix: 1, class: PcViewClass::TextureSrv }))
    );
    assert_eq!(lease.remaining(), 2, "a refused alloc consumes nothing");
    let open = heap.transient().lease_stats();
    assert_eq!((open.reserved, open.consumed, open.stranded, open.open_leases), (4, 0, 0, 1));
    drop(lease);
    let closed = heap.transient().lease_stats();
    assert_eq!((closed.reserved, closed.consumed, closed.stranded, closed.open_leases), (4, 2, 2, 0));
    let dark = heap.alloc_transient(ViewKind::Tex2D, 0, noop);
    assert_eq!(dark, Err(HeapError::TransientExhausted), "stranded slots stay dark");

    heap.end_frame(gfx(1), &gfx(0)).unwrap();
    let mut partial = heap.begin_batch_lease(3).unwrap();
    let c = partial.alloc(ViewKind::Tex2D, 0, noop).unwrap();
    assert_eq!(c.index(), bounds[1], "the next frame uses the next absolute slice");
    let rest = heap.begin_batch_lease(u32::MAX).unwrap();
    assert_eq!(rest.len(), 1, "a lease takes only what is left");
    let mut empty = heap.begin_batch_lease(0).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.alloc(ViewKind::Tex2D, 0, noop), Err(HeapError::TransientExhausted));
    drop((partial, rest, empty));
    let totals = heap.transient().lease_stats();
    assert_eq!((totals.reserved, totals.consumed, totals.stranded), (8, 3, 5));
    assert_eq!(totals.reserved, totals.consumed + totals.stranded);
    assert!(heap.transient().exhaustion_events() >= 2);
}

#[test]
fn pc_bindless_end_frame_waits_for_an_init_still_writing_its_view() {
    let heap = Arc::new(heap(8, 4));
    let (started, wait_started) = mpsc::channel();
    let (go, wait_go) = mpsc::channel::<()>();
    let order = Arc::new(Mutex::new(Vec::new()));
    let writer = {
        let (heap, order) = (heap.clone(), order.clone());
        thread::spawn(move || {
            heap.alloc_transient(ViewKind::Tex2D, 0, |slot| {
                started.send(slot).unwrap();
                wait_go.recv().unwrap();
                order.lock().unwrap().push("init");
            })
        })
    };
    let slot = wait_started.recv().unwrap();
    let ender = {
        let (heap, order) = (heap.clone(), order.clone());
        thread::spawn(move || {
            let ended = heap.end_frame(gfx(1), &gfx(0));
            order.lock().unwrap().push("end");
            ended
        })
    };
    wait_for("the frame end to seal the ring", || heap.transient().lease_stats().ending);
    assert_eq!(heap.transient().lease_stats().open_leases, 1);
    let (probe, probed) = mpsc::channel();
    let late = {
        let heap = heap.clone();
        thread::spawn(move || {
            let lease = heap.begin_batch_lease(1).map(|lease| lease.len());
            probe.send(()).unwrap();
            lease
        })
    };
    assert!(probed.recv_timeout(Duration::from_millis(50)).is_err(), "a sealed ring opens no lease");
    go.send(()).unwrap();
    let handle = writer.join().unwrap().unwrap();
    assert_eq!(ender.join().unwrap(), Ok(()));
    assert_eq!(*order.lock().unwrap(), ["init", "end"], "the frame ended only after the init finished");
    assert_eq!(late.join().unwrap(), Ok(1));
    assert_eq!(handle.index(), slot);
    assert!(!heap.transient().is_live(handle), "the view belongs to the frame that ended");
    assert_eq!(heap.transient().pending_ticket(0).map(|ticket| ticket.fences), Some(gfx(1)));
    assert!(!heap.transient().lease_stats().ending);
}

#[test]
fn pc_bindless_frame_busy_lifts_the_seal_and_keeps_every_queue_maximum() {
    let heap = Arc::new(PcDescriptorHeap::new(HeapConfig { frames_in_flight: 1, ..config(8, 4) }).unwrap());
    let ring = heap.transient();
    let mut lease = ring.begin_batch_lease(2).unwrap();
    let early = lease.alloc(ViewKind::Tex2D, 0, noop).unwrap();
    drop(lease);
    assert_eq!(ring.end_frame(QueueFences { gfx: 5, compute: 0, copy: 9 }, &gfx(4)), Err(HeapError::FrameBusy));
    assert!(!ring.lease_stats().ending, "a refused frame end lifts its seal");
    let (sent, got) = mpsc::channel();
    let probe = {
        let heap = heap.clone();
        thread::spawn(move || sent.send(heap.begin_batch_lease(1).map(|lease| lease.len())).unwrap())
    };
    assert_eq!(got.recv_timeout(Duration::from_secs(30)), Ok(Ok(1)), "a lease opens after FrameBusy");
    probe.join().unwrap();
    assert_eq!(ring.end_frame(compute(7), &gfx(4)), Err(HeapError::FrameBusy));
    assert_eq!(ring.pending_ticket(0).map(|t| t.fences), Some(QueueFences { gfx: 5, compute: 7, copy: 9 }));
    assert!(ring.is_live(early));
    let short = QueueFences { gfx: 5, compute: 7, copy: 8 };
    assert_eq!(ring.end_frame(QueueFences::NONE, &short), Err(HeapError::FrameBusy));
    ring.end_frame(QueueFences::NONE, &QueueFences { gfx: 5, compute: 7, copy: 9 }).unwrap();
    assert!(!ring.is_live(early));
    let stats = ring.lease_stats();
    assert_eq!((stats.reserved, stats.consumed, stats.stranded, stats.open_leases), (3, 1, 2, 0));
}

#[test]
fn pc_bindless_material_snapshot_pins_versions_for_its_list() {
    let Scene { heap, mut table, resources: [ra, rb, ..] } = scene();
    let mut magazine = heap.magazine();
    let a = magazine.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(ra), noop).unwrap();
    let b = magazine.alloc(ViewKind::RawBuffer, 1, ResourceDeps::of(rb), noop).unwrap();
    let (va, vb) = (ViewId(1), ViewId(2));
    table.register_view(va, ViewKind::Tex2D, Some(a)).unwrap();
    table.register_view(vb, ViewKind::RawBuffer, Some(b)).unwrap();
    let m = table.create_material(&[bind(0, va, ViewKind::Tex2D), bind(1, vb, ViewKind::RawBuffer)]).unwrap();
    let n = table.create_material(&[bind(0, vb, ViewKind::RawBuffer)]).unwrap();

    let foreign = LiveTracker::new().begin();
    assert_eq!(table.pin_for_list(&foreign).err(), Some(MaterialError::WrongTracker));
    let list = heap.tracker().begin();
    let snapshot = table.pin_for_list(&list).unwrap();
    assert_eq!((snapshot.serial(), snapshot.snapshot().len()), (list.serial(), 2));
    assert_eq!(snapshot.words(m), Some(&[word(a), word(b)][..]));
    assert_eq!(snapshot.words(n), Some(&[word(b)][..]));
    assert_eq!(snapshot.words(MaterialId(9)), None);
    let again = table.pin_for_list(&list).unwrap();
    let shared = std::ptr::eq(again.words(m).unwrap(), snapshot.words(m).unwrap());
    assert!(shared, "an unchanged table shares its snapshot");
    drop(again);

    let (a2, _) = magazine.rotate(a, noop, |new| table.on_view_rotated(va, a, new, gfx(2)), gfx(2)).unwrap();
    assert_eq!(snapshot.words(m), Some(&[word(a), word(b)][..]), "a pinned snapshot never changes");
    let later = table.pin_for_list(&list).unwrap();
    assert_eq!(later.words(m), Some(&[word(a2), word(b)][..]));
    assert!(std::ptr::eq(later.words(n).unwrap(), snapshot.words(n).unwrap()), "an untouched version is shared");
    drop(later);
    assert_eq!(heap.reclaim(&all(9)).slots, 0, "the pinned list still reads the old view");

    let owned = snapshot.snapshot().clone();
    drop(table);
    assert_eq!(snapshot.words(m), Some(&[word(a), word(b)][..]), "the snapshot outlives its table");
    assert_eq!(owned.version(m).map(|version| version.version), Some(1));
    assert!(Arc::ptr_eq(owned.heap(), &heap));
    drop(snapshot);
    list.submit(gfx(3));
    assert_eq!(heap.reclaim(&gfx(2)).slots, 0, "the submitted list still runs");
    assert_eq!(heap.reclaim(&gfx(3)).slots, 1);
    assert_eq!(owned.words(n), Some(&[word(b)][..]));
}

#[test]
fn pc_bindless_packed_counts_refuse_a_field_leaving_its_range_whole() {
    use super::heap::{PackedCounts, Shift};
    let counts = PackedCounts::default();
    let start = counts.try_shift(Shift { live: 1, in_magazines: 2, retired: 0 }).unwrap();
    assert_eq!((start.live, start.in_magazines, start.retired), (1, 2, 0));
    let underflow = Shift { live: -2, retired: 1, ..Shift::default() };
    assert_eq!(counts.try_shift(underflow).err(), Some(HeapError::AccountingMismatch));
    let held = counts.load();
    assert_eq!((held.live, held.in_magazines, held.retired), (1, 2, 0), "a refused shift changes no field");
    let overflow = Shift { in_magazines: (1 << 21) - 2, ..Shift::default() };
    assert_eq!(counts.try_shift(overflow).err(), Some(HeapError::AccountingMismatch), "no carry into the next field");
    assert_eq!(counts.shift(Shift { retired: -1, ..Shift::default() }), None);
    assert_eq!(counts.faults(), 3);
    let top = counts.try_shift(Shift { in_magazines: (1 << 21) - 3, ..Shift::default() }).unwrap();
    assert_eq!((top.live, top.in_magazines, top.retired), (1, (1 << 21) - 1, 0));
}

#[test]
fn pc_bindless_cut_mode_comes_from_the_environment_value() {
    for (value, mode) in [
        (None, Some(PcCutMode::Identity { title_records: 0 })),
        (Some("0"), None),
        (Some(" OFF "), None),
        (Some("false"), None),
        (Some("no"), None),
        (Some(""), Some(PcCutMode::Identity { title_records: 0 })),
        (Some("cut4"), Some(PcCutMode::Identity { title_records: 0 })),
        (Some("1"), Some(PcCutMode::Identity { title_records: 0 })),
        (Some("cut1"), Some(PcCutMode::Cuts1To2)),
        (Some("cut2"), Some(PcCutMode::Cuts1To2)),
        (Some(" cut3 "), Some(PcCutMode::Cut3Final)),
        (Some("identity"), Some(PcCutMode::Identity { title_records: 0 })),
    ] {
        assert_eq!(parse_cut_mode(value), mode, "{value:?}");
    }
}


#[test]
fn pc_bindless_transient_ring_8t_concurrent_alloc_is_live_lease_and_end_frame() {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};

    const WORKERS: usize = 8;
    const ITERS_PER_WORKER: usize = 1200;
    let heap = Arc::new(heap(64, 512));
    let done = Arc::new(AtomicBool::new(false));
    let in_init = Arc::new(AtomicU32::new(0));
    let end_saw_active = Arc::new(AtomicBool::new(false));
    let frame_busy_hits = Arc::new(AtomicU64::new(0));
    let frames_advanced = Arc::new(AtomicU64::new(0));
    let next_fence = Arc::new(AtomicU64::new(1));
    let completed = Arc::new(AtomicU64::new(0));

    let all_handles: Vec<Vec<PcViewHandle>> = thread::scope(|scope| {
        let ender = {
            let heap = heap.clone();
            let done = done.clone();
            let in_init = in_init.clone();
            let end_saw_active = end_saw_active.clone();
            let frame_busy_hits = frame_busy_hits.clone();
            let frames_advanced = frames_advanced.clone();
            let next_fence = next_fence.clone();
            let completed = completed.clone();
            scope.spawn(move || {
                let mut step = 0u64;
                while !done.load(Acquire) {
                    let f = next_fence.fetch_add(1, SeqCst);
                    // Periodically hold completed behind to exercise FrameBusy preservation.
                    if step % 5 != 0 {
                        completed.store(f.saturating_sub(1), SeqCst);
                    }
                    let c = completed.load(SeqCst);
                    match heap.end_frame(gfx(f), &gfx(c)) {
                        Ok(()) => {
                            frames_advanced.fetch_add(1, Relaxed);
                        }
                        Err(HeapError::FrameBusy) => {
                            frame_busy_hits.fetch_add(1, Relaxed);
                            // Advance completion so we make forward progress.
                            completed.store(f, SeqCst);
                        }
                        Err(other) => panic!("unexpected end_frame error: {other:?}"),
                    }
                    // Sanity: in_init may be non-zero after end_frame unseals, which is fine;
                    // the hard invariant is checked inside init below and via uniqueness of (epoch, index).
                    let _ = in_init.load(Relaxed);
                    step += 1;
                    thread::yield_now();
                }
                let _ = end_saw_active.load(Relaxed);
            })
        };

        let workers: Vec<_> = (0..WORKERS)
            .map(|tid| {
                let heap = heap.clone();
                let in_init = in_init.clone();
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(ITERS_PER_WORKER);
                    let mut recent: Option<PcViewHandle> = None;
                    for i in 0..ITERS_PER_WORKER {
                        if i % 17 == 0 {
                            match heap.begin_batch_lease(3) {
                                Ok(mut lease) => {
                                    // Consume 1 or 2 slots and strand the rest.
                                    let take = ((tid + i) % 3) as u32;
                                    for _ in 0..take.min(lease.len()) {
                                        if let Ok(h) = lease.alloc(ViewKind::RawBuffer, 1, |_slot| {
                                            in_init.fetch_add(1, SeqCst);
                                            in_init.fetch_sub(1, SeqCst);
                                        }) {
                                            assert!(heap.transient().is_live(h), "handle must stay live while lease is open");
                                            out.push(h);
                                            recent = Some(h);
                                        }
                                    }
                                }
                                Err(HeapError::TransientExhausted) => {}
                                Err(other) => panic!("unexpected batch lease error: {other:?}"),
                            }
                        } else {
                            let h = loop {
                                match heap.alloc_transient(ViewKind::Tex2D, 0, |slot| {
                                    in_init.fetch_add(1, SeqCst);
                                    assert!(heap.transient().range().contains(&slot), "slot out of transient range: {slot}");
                                    in_init.fetch_sub(1, SeqCst);
                                }) {
                                    Ok(h) => break h,
                                    Err(HeapError::TransientExhausted) => thread::yield_now(),
                                    Err(other) => panic!("unexpected alloc_transient error: {other:?}"),
                                }
                            };
                            out.push(h);
                            recent = Some(h);
                        }
                        if let Some(prev) = recent {
                            // Exercise lock-free is_live concurrently with alloc + end_frame.
                            let _ = heap.transient().is_live(prev);
                        }
                    }
                    out
                })
            })
            .collect();

        let collected: Vec<Vec<PcViewHandle>> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        done.store(true, Release);
        ender.join().unwrap();
        collected
    });

    // Verify ZERO duplicate (generation, index) pairs across all 8 threads and all frames!
    let mut seen = HashSet::new();
    let mut max_epoch = 0u32;
    let mut total = 0usize;
    for batch in &all_handles {
        for &h in batch {
            assert!(heap.transient().range().contains(&h.index()));
            assert!(
                seen.insert((h.generation(), h.index())),
                "duplicate transient handle issued: epoch={} index={}",
                h.generation(),
                h.index()
            );
            max_epoch = max_epoch.max(h.generation());
            total += 1;
        }
    }
    assert!(total > 1000, "expected substantial transient throughput, got {total}");
    assert!(frames_advanced.load(Relaxed) > 0, "expected end_frame to advance at least once");

    // Advance one more frame so every earlier epoch handle is guaranteed dead.
    let final_f = next_fence.fetch_add(1, SeqCst);
    heap.end_frame(gfx(final_f), &gfx(final_f)).unwrap();
    for batch in &all_handles {
        for &h in batch {
            if h.generation() <= max_epoch {
                assert!(!heap.transient().is_live(h), "handle from completed epoch must not be live");
            }
        }
    }

    let stats = heap.transient().lease_stats();
    assert_eq!(stats.open_leases, 0);
    assert!(!stats.ending);
    assert_eq!(stats.reserved, stats.consumed + stats.stranded, "lease stats conservation failed: {stats:?}");
    assert_eq!(heap.transient().used(), 0);
}

#[test]
fn pc_bindless_alloc_owned_published_matches_four_step_lifecycle_and_rollback() {
    let heap = heap(4, 4);
    let mut mag = heap.magazine();

    // 1. Invalid prefix fails before allocating any resource or slot.
    let bad = mag.alloc_owned_published(ViewKind::Tex2D, 1, noop);
    assert_eq!(
        bad,
        Err(HeapError::Handle(HandleError::PrefixOnNonRaw { prefix: 1, class: PcViewClass::TextureSrv }))
    );
    let stats_empty = assert_conserved(&heap);
    assert_eq!(stats_empty.live, 0);

    // 2. Panic inside init rolls back the popped slot without leaking any resource ID or slot.
    let panicked = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = mag.alloc_owned_published(ViewKind::RawBuffer, 2, |_| panic!("boom"));
    }));
    assert!(panicked.is_err());
    let stats_after_panic = assert_conserved(&heap);
    assert_eq!(stats_after_panic.live, 0);

    // 3. Successful fused allocations match create_resource + alloc + mark_published state.
    let mut written = Vec::new();
    let (id1, h1) = mag.alloc_owned_published(ViewKind::RawBuffer, 2, |slot| written.push(slot)).unwrap();
    let (id2, h2) = heap.alloc_owned_published(&mut mag, ViewKind::Tex2D, 0, |slot| written.push(slot)).unwrap();
    assert_eq!(written, vec![h1.index(), h2.index()]);
    assert_eq!(heap.resource_state(id1), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert_eq!(heap.resource_state(id2), Some(ResourceState::Live { in_flight_ops: 0 }));
    assert!(heap.is_live(h1) && heap.is_live(h2));
    assert_eq!(heap.deps(h1), Some(ResourceDeps::of(id1)));
    assert_eq!(heap.deps(h2), Some(ResourceDeps::of(id2)));
    assert_eq!(heap.view_meta(h1).map(|m| m.kind), Some(ViewKind::RawBuffer));
    assert_eq!(h1.raw_prefix_dwords(), 2);
    assert!(heap.mark_published(h1));

    // 4. Exhaust remaining persistent slots and verify HeapExhausted leaves accounting conserved.
    let (id3, h3) = mag.alloc_owned_published(ViewKind::Tex2D, 0, noop).unwrap();
    let (id4, h4) = mag.alloc_owned_published(ViewKind::Tex2D, 0, noop).unwrap();
    assert_eq!(mag.alloc_owned_published(ViewKind::Tex2D, 0, noop), Err(HeapError::HeapExhausted));
    assert_eq!(assert_conserved(&heap).live, 4);

    // 5. Release and reclaim every owned resource cleanly.
    for (id, h) in [(id1, h1), (id2, h2), (id3, h3), (id4, h4)] {
        let retired = heap.release_resource(id, |doomed| assert_eq!(doomed, &[h]), gfx(5)).unwrap();
        assert_eq!(retired, vec![h]);
        assert!(!heap.is_live(h));
        assert_eq!(heap.resource_state(id), Some(ResourceState::Released));
    }
    let reclaimed = heap.reclaim(&gfx(5));
    assert_eq!(reclaimed.slots, 4);
    assert_eq!(reclaimed.released.len(), 4);
    for id in [id1, id2, id3, id4] {
        assert_eq!(heap.resource_state(id), None);
    }
    let final_stats = assert_conserved(&heap);
    assert_eq!((final_stats.live, final_stats.retired_pending), (0, 0));
}

#[test]
fn pc_bindless_direct_slot_lifecycle_is_exact_and_single_use() {
    let heap = heap(4, 4);
    let mut mag = heap.magazine();
    assert_eq!(
        heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 1, noop),
        Err(HeapError::Handle(HandleError::PrefixOnNonRaw { prefix: 1, class: PcViewClass::TextureSrv }))
    );
    let panicked = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = heap.alloc_direct_published(&mut mag, ViewKind::RawBuffer, 2, |_| panic!("boom"));
    }));
    assert!(panicked.is_err());
    assert_eq!(assert_conserved(&heap).live, 0);

    let mut written = None;
    let old = heap.alloc_direct_published(&mut mag, ViewKind::RawBuffer, 2, |slot| written = Some(slot)).unwrap();
    assert_eq!(written, Some(old.index()));
    assert_eq!((old.class(), old.raw_prefix_dwords()), (ViewKind::RawBuffer.class(), 2));
    assert!(heap.is_live(old) && heap.slots().is_live(old.index(), old.generation()));
    assert_eq!(heap.view_meta(old), None);
    let other = |prefix, class, generation| PcViewHandle::new(old.index(), prefix, class, generation).unwrap();
    for wrong in [
        other(1, old.class(), old.generation()),
        other(0, PcViewClass::TextureSrv, old.generation()),
        other(2, old.class(), old.generation() + 1),
    ] {
        assert!(!heap.is_live(wrong));
        assert_eq!(heap.retire_direct_slot(wrong, QueueFences::NONE), Err(HeapError::StaleHandle));
    }
    let stats = assert_conserved(&heap);
    assert_eq!((stats.live, stats.in_magazines, stats.retired_pending), (1, 3, 0));

    heap.retire_direct_slot(old, QueueFences::NONE).unwrap();
    assert!(!heap.is_live(old) && !heap.slots().is_live(old.index(), old.generation()));
    assert_eq!(heap.retire_direct_slot(old, QueueFences::NONE), Err(HeapError::StaleHandle));
    let stats = assert_conserved(&heap);
    assert_eq!((stats.live, stats.in_magazines, stats.retired_pending), (0, 3, 1));
    let reclaimed = heap.reclaim(&QueueFences::NONE);
    assert_eq!((reclaimed.slots, reclaimed.burned, reclaimed.released.len()), (1, 0, 0));
    assert_eq!(heap.retire_direct_slot(old, QueueFences::NONE), Err(HeapError::StaleHandle));

    let views: Vec<_> =
        (0..4).map(|_| heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap()).collect();
    assert_eq!(heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop), Err(HeapError::HeapExhausted));
    let reused = views.iter().find(|view| view.index() == old.index()).unwrap();
    assert_eq!(reused.generation(), old.generation() + 1);
    assert_ne!(ResourceId::of_view(*reused), ResourceId::of_view(old));
    assert!(!heap.is_live(old));
    views.into_iter().for_each(|view| heap.retire_direct_slot(view, QueueFences::NONE).unwrap());
    drop(mag);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 4);
    let stats = assert_conserved(&heap);
    assert_eq!((stats.live, stats.in_magazines, stats.retired_pending, stats.free_global), (0, 0, 0, 4));
}

#[test]
fn pc_bindless_exact_raw_batch_reclaims_on_refill_after_the_reader_ends() {
    let heap = Arc::new(heap(2, 2));
    let mut batch = super::DirectSlotBatch::new(Arc::clone(&heap));
    let first = batch.alloc_raw(noop).unwrap();
    batch.retire(first).unwrap();
    let second = batch.alloc_raw(noop).unwrap();
    assert_eq!(assert_conserved(&heap).retired_pending, 1, "an available batch slot avoids collecting an eligible retirement");
    batch.retire(second).unwrap();
    drop(batch);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 2);

    let mut batch = super::DirectSlotBatch::new(Arc::clone(&heap));
    let list = heap.tracker().begin();
    let first = batch.alloc_raw(noop).unwrap();
    batch.retire(first).unwrap();
    let second = batch.alloc_raw(noop).unwrap();
    let stats = assert_conserved(&heap);
    assert_eq!((stats.live, stats.retired_pending), (1, 1));
    assert_eq!(batch.alloc_raw(noop), Err(HeapError::HeapExhausted));
    batch.retire(second).unwrap();
    drop(list);

    let mut wrote = None;
    let recycled = batch.alloc_raw(|slot| wrote = Some(slot)).unwrap();
    assert_eq!(wrote, Some(recycled.index()));
    assert_eq!(recycled.generation(), first.generation() + 1);
    assert!(!heap.is_live(first) && !heap.is_live(second));
    assert_eq!(assert_conserved(&heap).in_magazines, 1);
    batch.retire(recycled).unwrap();
    drop(batch);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 1);
    assert_eq!(assert_conserved(&heap).free_global, 2);
}

#[test]
fn pc_bindless_exact_raw_batches_never_fail_while_another_thread_reclaims() {
    const THREADS: u32 = 8;
    const BATCH: u32 = 4;
    let heap = Arc::new(heap(THREADS * BATCH, BATCH));
    let refused = std::sync::atomic::AtomicU64::new(0);
    thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                let mut batch = super::DirectSlotBatch::new(Arc::clone(&heap));
                for _ in 0..20_000 {
                    match batch.alloc_raw(noop) {
                        Ok(view) => heap.retire_direct_slot(view, QueueFences::NONE).unwrap(),
                        Err(error) => {
                            assert_eq!(error, HeapError::HeapExhausted);
                            refused.fetch_add(1, SeqCst);
                        }
                    }
                }
            });
        }
    });
    assert_eq!(refused.load(SeqCst), 0);
    heap.reclaim(&QueueFences::NONE);
    assert_eq!(assert_conserved(&heap).free_global, THREADS * BATCH);
}

#[test]
fn pc_bindless_exact_raw_batches_reclaim_before_the_pool_is_empty() {
    let heap = Arc::new(heap(64, 4));
    let mut batch = super::DirectSlotBatch::new(Arc::clone(&heap));
    let list = heap.tracker().begin();
    let views: Vec<_> = (0..56).map(|_| batch.alloc_raw(noop).unwrap()).collect();
    views.into_iter().for_each(|view| heap.retire_direct_slot(view, QueueFences::NONE).unwrap());
    drop(list);
    let views: Vec<_> = (0..64).map(|_| batch.alloc_raw(noop).unwrap()).collect();
    let stats = assert_conserved(&heap);
    assert_eq!((stats.live, stats.retired_pending, stats.exhaustion_events), (64, 0, 0));
    assert_eq!(batch.alloc_raw(noop), Err(HeapError::HeapExhausted));
    views.into_iter().for_each(|view| heap.retire_direct_slot(view, QueueFences::NONE).unwrap());
    drop(batch);
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 64);
}

#[test]
fn pc_bindless_direct_slots_wait_for_their_lists_and_fences() {
    let heap = heap(4, 1);
    let mut mag = heap.magazine();
    let [early, late] = [0; 2].map(|_| heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap());
    let list = heap.tracker().begin();
    heap.retire_direct_slot(early, QueueFences::NONE).unwrap();
    heap.retire_direct_slot(late, compute(4)).unwrap();
    assert_eq!(slot_tickets(&heap, early), [RetireTicket { serial: list.serial(), fences: QueueFences::NONE }]);
    assert_eq!(heap.reclaim(&all(9)).slots, 0, "the list is still recording");
    list.submit(gfx(3));
    assert_eq!(heap.reclaim(&gfx(2)).slots, 0, "the list is still running");
    assert_eq!(heap.reclaim(&gfx(3)).slots, 1);
    assert!(slot_tickets(&heap, early).is_empty());
    assert_eq!(heap.reclaim(&QueueFences { gfx: 3, compute: 3, copy: 0 }).slots, 0);
    assert_eq!(heap.reclaim(&all(4)).slots, 1);
    assert_conserved(&heap);
}

#[test]
fn pc_bindless_direct_and_indexed_views_refuse_each_others_calls() {
    let heap = heap(8, 4);
    let mut mag = heap.magazine();
    let resource = heap.create_resource().unwrap();
    let indexed = mag.alloc(ViewKind::Tex2D, 0, ResourceDeps::of(resource), noop).unwrap();
    let direct = heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap();

    assert_eq!(heap.retire_direct_slot(indexed, QueueFences::NONE), Err(HeapError::StaleHandle));
    assert!(heap.is_live(indexed));
    assert_eq!(heap.retire(direct, QueueFences::NONE), Err(HeapError::StaleHandle));
    assert_eq!(mag.rotate_infallibly(direct, noop, |_| {}, QueueFences::NONE), Err(HeapError::StaleHandle));
    assert!(!heap.mark_published(direct));
    let refused = heap.admit_views(&[ViewUse { handle: direct, kept: false }]).err();
    assert_eq!(refused, Some((direct, HeapError::StaleHandle)));
    assert!(heap.is_live(direct));

    heap.retire_direct_slot(direct, QueueFences::NONE).unwrap();
    assert_eq!(heap.release_resource(resource, |_| {}, QueueFences::NONE).unwrap(), [indexed]);
    let reclaimed = heap.reclaim(&QueueFences::NONE);
    assert_eq!((reclaimed.slots, reclaimed.released), (2, vec![resource]));
    drop(mag);
    assert_eq!(assert_conserved(&heap).free_global, 8);
}

#[test]
fn pc_bindless_direct_slots_burn_at_the_generation_limit() {
    let heap = PcDescriptorHeap::new(HeapConfig { generation_limit: 2, ..config(1, 1) }).unwrap();
    let mut mag = heap.magazine();
    for (generation, burned) in [(1, 0), (2, 1)] {
        let view = heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap();
        assert_eq!(view.generation(), generation);
        heap.retire_direct_slot(view, QueueFences::NONE).unwrap();
        assert_eq!(heap.reclaim(&QueueFences::NONE).burned, burned);
    }
    assert_eq!(heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop), Err(HeapError::HeapExhausted));
    let stats = assert_conserved(&heap);
    assert_eq!((stats.persistent_capacity, stats.burned), (0, 1));
}

#[test]
fn pc_bindless_direct_slots_take_no_shared_lock_between_refills() {
    const VIEWS: usize = 32;
    let heap = heap(128, 128);
    let heap = &heap;
    let (direct_done, direct) = mpsc::channel();
    let (indexed_done, indexed) = mpsc::channel();
    let (warm, warmed) = mpsc::channel();
    let start = std::sync::Barrier::new(3);
    let start = &start;
    thread::scope(|scope| {
        let warmed_sender = warm.clone();
        scope.spawn(move || {
            let mut mag = heap.magazine();
            let first = heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap();
            warmed_sender.send(()).unwrap();
            start.wait();
            for _ in 0..VIEWS {
                let view = heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap();
                assert!(heap.is_live(view));
                heap.retire_direct_slot(view, QueueFences::NONE).unwrap();
            }
            heap.retire_direct_slot(first, QueueFences::NONE).unwrap();
            direct_done.send(()).unwrap();
        });
        warmed.recv().unwrap();
        let (go, gone) = mpsc::channel();
        scope.spawn(move || {
            start.wait();
            gone.recv().unwrap();
            let id = heap.create_resource().unwrap();
            indexed_done.send(id).unwrap();
        });
        let mut lock_free = false;
        let mut indexed_blocked = false;
        heap.with_every_lock_held(|| {
            start.wait();
            go.send(()).unwrap();
            lock_free = direct.recv_timeout(Duration::from_secs(10)).is_ok();
            indexed_blocked = indexed.recv_timeout(Duration::from_millis(100)).is_err();
        });
        assert!(lock_free, "a direct view waited for the pool, index or tracker lock");
        assert!(indexed_blocked, "the held locks block nothing, so the test proves nothing");
        indexed.recv_timeout(Duration::from_secs(10)).unwrap();
    });
    assert_eq!(heap.reclaim(&QueueFences::NONE).slots as usize, VIEWS + 1);
    assert_eq!(assert_conserved(heap).free_global, 128);
}

#[test]
fn pc_bindless_direct_retirements_of_idle_and_finished_threads_are_reclaimed() {
    let heap = heap(64, 8);
    let heap = &heap;
    let (idle, parked) = mpsc::channel();
    let (wake, woken) = mpsc::channel::<()>();
    let retire_ten = move || {
        let mut mag = heap.magazine();
        for _ in 0..10 {
            let view = heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap();
            heap.retire_direct_slot(view, QueueFences::NONE).unwrap();
        }
    };
    thread::scope(|scope| {
        scope.spawn(retire_ten).join().unwrap();
        scope.spawn(move || {
            retire_ten();
            idle.send(()).unwrap();
            let _ = woken.recv();
        });
        parked.recv().unwrap();
        assert_eq!(heap.stats().retired_pending, 20);
        assert_eq!(heap.reclaim(&QueueFences::NONE).slots, 20);
        assert_eq!(assert_conserved(heap).free_global, 64);
        drop(wake);
    });
}

#[test]
fn pc_bindless_direct_slots_survive_eight_threads_retiring_each_others_views() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 20_000;
    const CAPACITY: u32 = 4_096;
    let heap = heap(CAPACITY, 32);
    let heap = &heap;
    let base = heap.layout().persistent.start;
    let owners: Vec<AtomicU64> = (0..CAPACITY).map(|_| AtomicU64::new(0)).collect();
    let owners = &owners;
    let retired = AtomicU64::new(0);
    let retired = &retired;
    let running = AtomicU32::new(THREADS as u32);
    let running = &running;
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..THREADS).map(|_| mpsc::channel::<PcViewHandle>()).unzip();
    let end = move |view: PcViewHandle| {
        assert!(heap.is_live(view));
        assert_eq!(owners[(view.index() - base) as usize].swap(0, SeqCst), view.bits(), "a slot changed hands while live");
        heap.retire_direct_slot(view, QueueFences::NONE).unwrap();
        assert!(!heap.is_live(view));
        assert_eq!(heap.retire_direct_slot(view, QueueFences::NONE), Err(HeapError::StaleHandle));
        retired.fetch_add(1, SeqCst);
    };
    let mut reclaimed = 0;
    thread::scope(|scope| {
        for (at, inbox) in receivers.into_iter().enumerate() {
            let next = senders[(at + 1) % THREADS].clone();
            scope.spawn(move || {
                let mut mag = heap.magazine();
                for round in 0..ROUNDS {
                    let made = loop {
                        match heap.alloc_direct_published(&mut mag, ViewKind::RawBuffer, (round % 4) as u8, noop) {
                            Ok(view) => break view,
                            Err(HeapError::HeapExhausted) => {
                                inbox.try_iter().for_each(end);
                                thread::yield_now();
                            }
                            Err(error) => panic!("{error}"),
                        }
                    };
                    let slot = &owners[(made.index() - base) as usize];
                    assert_eq!(slot.swap(made.bits(), SeqCst), 0, "a live slot was handed out twice");
                    if round % 3 == 0 {
                        end(made);
                    } else {
                        next.send(made).unwrap();
                    }
                    inbox.try_iter().take(4).for_each(end);
                }
                drop(next);
                running.fetch_sub(1, SeqCst);
                inbox.iter().for_each(end);
            });
        }
        drop(senders);
        while running.load(SeqCst) > 0 {
            reclaimed += u64::from(heap.reclaim(&QueueFences::NONE).slots);
            let stats = heap.stats();
            assert!(stats.conserved(), "{stats:?}");
            assert!(stats.live <= CAPACITY && stats.retired_pending <= CAPACITY, "{stats:?}");
        }
    });
    reclaimed += u64::from(heap.reclaim(&QueueFences::NONE).slots);
    assert_eq!((reclaimed, retired.load(SeqCst)), ((THREADS * ROUNDS) as u64, (THREADS * ROUNDS) as u64));
    let stats = assert_conserved(heap);
    assert_eq!((stats.live, stats.in_magazines, stats.retired_pending, stats.free_global), (0, 0, 0, CAPACITY));
    let generations: u64 = {
        let mut mag = heap.magazine();
        let views: Vec<_> =
            (0..CAPACITY).map(|_| heap.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, noop).unwrap()).collect();
        views.iter().map(|view| u64::from(view.generation() - 1)).sum()
    };
    assert_eq!(generations, (THREADS * ROUNDS) as u64, "every reuse of a slot has its own generation");
}

#[test]
fn pc_bindless_retire_serial_covers_every_list_that_could_still_see_the_view() {
    const ROUNDS: u32 = 50_000;
    let tracker = LiveTracker::new();
    let tracker = &tracker;
    let shown = AtomicBool::new(false);
    let shown = &shown;
    let turn = std::sync::Barrier::new(2);
    let turn = &turn;
    let (seen, reads) = mpsc::channel();
    thread::scope(|scope| {
        scope.spawn(move || {
            for _ in 0..ROUNDS {
                turn.wait();
                let list = tracker.begin();
                let saw = shown.load(std::sync::atomic::Ordering::Acquire);
                seen.send((list.serial(), saw)).unwrap();
                turn.wait();
            }
        });
        for round in 0..ROUNDS {
            shown.store(true, SeqCst);
            turn.wait();
            shown.store(false, std::sync::atomic::Ordering::Release);
            let ticket = tracker.ticket(QueueFences::NONE);
            let (serial, saw) = reads.recv().unwrap();
            assert!(!saw || ticket.serial >= serial, "round {round}: list {serial} read a view retired at {ticket:?}");
            turn.wait();
        }
    });
}

fn records(dwords: u32) -> (Arc<PcMaterialRecords>, *const u32) {
    let mut memory = vec![0u32; dwords as usize].into_boxed_slice();
    let card = memory.as_mut_ptr();
    (unsafe { PcMaterialRecords::over(card, dwords, Box::new(memory)) }, card)
}

fn on_card(card: *const u32, record: &PcMaterialRecord) -> Vec<u32> {
    let at = record.material_id() as usize;
    unsafe { std::slice::from_raw_parts(card.add(at), record.words().len()) }.to_vec()
}

#[test]
fn pc_bindless_records_stay_put_until_their_last_owner_drops_them() {
    let (records, card) = records(256);
    let first = records.publish((1..=9).collect()).unwrap();
    let second = records.publish(Box::new([20, 21])).unwrap();
    assert!(first.material_id() >= 64, "material ID 0 names no record");
    assert_eq!(on_card(card, &first), (1..=9).collect::<Vec<u32>>());
    assert_eq!(records.live_dwords(), 128);
    let held = Arc::clone(&first);
    let at = first.material_id();
    drop(first);
    let third = records.publish(vec![7; 16].into()).unwrap();
    assert_ne!(third.material_id(), at, "a record a list still owns is not reused");
    assert_eq!(on_card(card, &held), (1..=9).collect::<Vec<u32>>());
    drop(held);
    let reused = records.publish(vec![3; 10].into()).unwrap();
    assert_eq!(reused.material_id(), at);
    assert_eq!(on_card(card, &second), [20, 21]);
    assert!(records.publish(vec![0; 64].into()).is_none(), "a full buffer refuses a record");
    drop((second, third, reused));
    assert_eq!(records.live_dwords(), 0);
}

#[test]
fn pc_bindless_list_pages_take_a_larger_free_room_once_their_share_is_full() {
    const LARGE: u32 = 4096;
    let (records, _card) = records(4 * LARGE);
    let large: Vec<_> = (0..2).map(|_| records.reserve_list(LARGE).expect("a page").0).collect();
    let small = records.reserve_list(LARGE / 2).expect("a page").0;
    assert!(records.reserve_list(LARGE).is_none(), "pages keep to their share of the buffer");
    assert!(records.reserve_list(LARGE / 2).is_none());
    drop(large);
    let live = records.live_dwords();
    let (room, mut page) = records.reserve_list(LARGE / 2).expect("the room of a page given back");
    assert_eq!((page.left(), records.live_dwords() - live), (LARGE, LARGE), "taken whole");
    let (at, _) = page.take_cbv(LARGE).expect("all of it");
    assert!(room.contains(at, LARGE) && !small.contains(at, 1));
    let (other, _) = records.reserve_list(LARGE).expect("the other one, of its own size");
    assert!(records.reserve_list(LARGE / 2).is_none(), "each is taken once");
    drop((room, other, small));
    assert_eq!(records.live_dwords(), 0);
    assert!(records.reserve_list(LARGE).is_some() && records.reserve_list(LARGE / 2).is_some(), "rooms go back to their own sizes");
}

#[test]
fn pc_bindless_lists_fill_rooms_of_their_own_and_give_them_back_with_their_last_record() {
    const LIST_ROOM: u32 = 4_096;
    let (records, _card) = records(64 + 2 * LIST_ROOM + 64);
    let mut lists = [PcListRecords::default(), PcListRecords::default()];
    let mut owned = Vec::new();
    let words = |tag: u32| -> [u32; 12] { std::array::from_fn(|at| tag << 8 | at as u32) };
    let mut made: Vec<_> = (0..2)
        .map(|at| lists[at].publish_slice(&records, &words(at as u32), |room| owned.push(room)).expect("a room"))
        .collect();
    assert_eq!((owned.len(), records.live_dwords()), (2, 2 * LIST_ROOM));
    crate::descriptor::host::rig::unblocked_by(
        || records.hold_space(),
        || {
            for tag in 2..LIST_ROOM / 64 * 2 {
                let record = lists[tag as usize % 2].publish_slice(&records, &words(tag), |_| panic!("the room has space left"));
                made.push(record.expect("a record"));
            }
        },
    );
    let mut places: Vec<u32> = made.clone();
    places.sort_unstable();
    assert!(places.windows(2).all(|pair| pair[1] - pair[0] >= 64) && places[0] >= 64, "records overlap");
    for (tag, &dword) in made.iter().enumerate() {
        assert_eq!(*records.live_words_at(dword, 12), words(tag as u32));
    }
    let alone = lists[0].publish_slice(&records, &words(900), |room| owned.push(room)).expect("the last room of its own");
    assert_eq!(*records.live_words_at(alone, 12), words(900));
    assert_eq!((owned.len(), records.live_dwords()), (3, 2 * LIST_ROOM + 64));
    assert!(lists[1].publish_slice(&records, &words(901), |_| panic!("no room is left")).is_none());
    drop(lists);
    assert_eq!(records.live_dwords(), 2 * LIST_ROOM + 64, "a command list still to run owns its rooms");
    drop(owned);
    assert_eq!(records.live_dwords(), 0);
}

#[test]
fn pc_bindless_title_materials_publish_one_immutable_record_a_version() {
    let heap = Arc::new(PcDescriptorHeap::new(HeapConfig::identity(1_000).unwrap()).unwrap());
    let (records, card) = records(256);
    let mut table = PcMaterialTable::with_records(heap.clone(), records.clone());
    let title = |index, kind| heap.title_view(index, kind).unwrap();
    assert!(heap.title_view(1_000, ViewKind::Tex2D).is_err());
    let (albedo, normal, block) = (ViewId(1), ViewId(2), ViewId(3));
    table.register_view(albedo, ViewKind::Tex2D, Some(title(40, ViewKind::Tex2D))).unwrap();
    table.register_view(normal, ViewKind::Tex2D, None).unwrap();
    table.register_view(block, ViewKind::RawBuffer, Some(title(77, ViewKind::RawBuffer))).unwrap();
    let bindings = [bind(0, albedo, ViewKind::Tex2D), bind(1, normal, ViewKind::Tex2D), bind(2, block, ViewKind::RawBuffer)];
    let shape = MaterialBlock { words: Box::new([0xAA, 0xBB]), cbv_biases: Box::new([12]), flags: 5 };
    let refused = MaterialBlock { cbv_biases: Box::new([0; 4]), ..shape.clone() };
    assert_eq!(table.create_material_record(&bindings, refused), Err(MaterialError::BadBlock));
    let id = table.create_material_record(&bindings, shape).unwrap();

    let null = heap.nulls().null(ViewKind::Tex2D);
    let header = |version| [version, 2 | 2 << 16, 1 | 5 << 16];
    let expected = |version, normal| {
        let mut words = header(version).to_vec();
        words.extend([0xAA, 0xBB, 40, normal, 77, 12]);
        words
    };
    let live = heap.tracker().begin();
    let pinned = table.pin_for_list(&live).unwrap();
    let old = table.current(id).unwrap().record.clone().unwrap();
    assert_eq!(on_card(card, &old), expected(1, null));

    let streamed = title(41, ViewKind::Tex2D);
    assert_eq!(table.update_views(&[(normal, None, Some(streamed))], QueueFences::NONE).unwrap().bumped, [id]);
    let new = table.current(id).unwrap().record.clone().unwrap();
    assert_ne!(new.material_id(), old.material_id());
    assert_eq!(on_card(card, &new), expected(2, 41));
    let old_id = old.material_id();
    drop(old);
    assert_eq!(table.reclaim(&QueueFences::NONE), 0, "the recording list may still read the first version");
    let read = pinned.version(id).unwrap().record.clone().unwrap();
    assert_eq!((read.material_id(), on_card(card, &read)), (old_id, expected(1, null)));
    drop((read, pinned));
    live.submit(QueueFences::NONE);

    assert_eq!(table.unregister_view(normal), Err(MaterialError::ViewInUse(normal)));
    table.destroy_material(id, QueueFences::NONE).unwrap();
    assert!(table.current(id).is_none());
    assert_eq!(table.destroy_material(id, QueueFences::NONE), Err(MaterialError::UnknownMaterial(id)));
    table.unregister_view(normal).unwrap();
    assert_eq!(table.unregister_view(normal), Err(MaterialError::UnknownView(normal)));
    assert_eq!(table.reclaim(&QueueFences::NONE), 2);
    assert_eq!(on_card(card, &new), expected(2, 41), "an owner outlives the material");
    drop(new);
    assert_eq!(records.live_dwords(), 0);
    assert_eq!(table.create_material(&[bind(0, albedo, ViewKind::Tex2D)]).unwrap(), id, "an ended material's ID is free");
}
