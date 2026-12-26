use super::rig::{Elements, TitleWorld, in_child};
use super::*;
use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};

const R32_FLOAT: u32 = 41;
const R32_UINT: u32 = 42;
const R32_SINT: u32 = 43;
const RECORDS: u32 = 64;
const RING: u32 = 16;
const NULL_CONSTANT: u32 = 7;
const OFF_GRID: u64 = 0x1000 + 2044 + 4;

struct ListViews {
    list: crate::host::HostList,
    slots: ListSlots,
}

impl ListViews {
    fn new() -> Self {
        Self { list: crate::host::host().unwrap().new_list().unwrap(), slots: ListSlots::default() }
    }

    fn view(&mut self, world: &TitleWorld, handle: u64) -> Option<PcView> {
        let host = world.heap.host()?;
        let pc = host.identity()?;
        match world.heap.index(handle).filter(|&index| pc.holds(index)) {
            Some(index) => host.title_pc_view(index, crate::descriptor::view_key(crate::descriptor::read_record(handle)), &mut RecordRead::default()),
            None => pc.transient(&self.list, &mut self.slots, &title_view(handle)?, None),
        }
    }
}

fn words(pc: &IdentityHeap) -> Vec<(u32, u32)> {
    (0..RECORDS).map(|slot| (pc.stride_word(slot), pc.shift(slot))).collect()
}

#[test]
fn pc_identity_heap_keeps_every_title_record_at_its_index_and_other_records_out_of_it() {
    if in_child("descriptor::host::identity::tests::pc_identity_heap_keeps_every_title_record_at_its_index_and_other_records_out_of_it").is_some() {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host_heap = world.heap.host().expect("the title heap's mirror");
    let pc = host_heap.identity().expect("an identity heap for the counted title heap");
    assert_eq!(pc.title_records(), RECORDS);
    assert_eq!(crate::pc_bindless::cut_mode(), Some(pc::PcCutMode::Identity { title_records: RECORDS }));
    assert!(crate::perf_flags::pc_bindless_mode());

    let typed = |format| Elements::Typed { format, bytes: 4 };
    world.buffer(world.handle(3), false, world.memory + 0x100, 16, typed(R32_UINT));
    world.buffer(world.handle(4), false, world.memory + 0x100, 16, typed(R32_SINT));
    world.buffer(world.handle(5), false, world.memory + OFF_GRID, 5, Elements::Structured { stride: 2044 });
    world.buffer(world.handle(6), false, world.memory + 0x20c, 16, Elements::Raw);
    world.buffer(world.handle(8), false, world.memory + 0x300, 4, Elements::Structured { stride: 16 });
    world.buffer(world.handle(9), true, world.memory + 0x400, 16, typed(R32_UINT));
    world.buffer(world.handle(10), false, world.memory + 0x100, 16, typed(R32_FLOAT));
    world.constants(world.handle(11), world.memory + 0x500, 256);
    world.buffer(world.handle(RECORDS - 1), true, world.memory + 0x604, 8, Elements::Raw);

    let mut expected = vec![(0, 0); RECORDS as usize];
    expected[3] = (4 | VIEW_INTEGER, 0);
    expected[4] = (4 | VIEW_INTEGER | VIEW_SIGNED, 0);
    expected[5] = (2044, (OFF_GRID % 16) as u32);
    expected[6] = (1, 0xc);
    expected[8] = (16, 0);
    expected[9] = (4 | VIEW_INTEGER, 0);
    expected[10] = (4, 0);
    expected[RECORDS as usize - 1] = (1, 4);
    let lengths = [(3, 64), (4, 64), (5, 5 * 2044), (6, 64), (8, 64), (9, 64), (10, 64), (RECORDS - 1, 32)];
    let mut views = ListViews::new();
    for index in 0..RECORDS {
        let view = views.view(&world, world.handle(index)).expect("a view record of the title heap");
        assert_eq!(view.id, index);
        let length = lengths.iter().find(|(at, _)| *at == index).map_or(0, |&(_, bytes)| bytes);
        assert_eq!(view.byte_length, length, "record {index}");
        assert_eq!(view.raw_bias, expected[index as usize].1, "record {index}");
    }
    assert_eq!(words(pc), expected);
    assert!(views.view(&world, world.handle(NULL_CONSTANT)).unwrap().view.is_none(), "the raw null record names no view");
    assert_eq!(super::super::super::read_record::<4>(world.handle(NULL_CONSTANT)), {
        let [a, b] = super::rig::NULL_CONSTANT_WORDS;
        [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
    });

    let transient = pc.pool().layout().transient.clone();
    let mut command_buffer = Box::new([[0u32; 8]; 3128 + 1]);
    let elsewhere = (command_buffer.as_mut_ptr() as u64).next_multiple_of(32);
    let mut ids = std::collections::BTreeSet::new();
    for (place, handle) in [world.handle(RECORDS), world.handle(RECORDS + RING - 1), elsewhere, elsewhere + 3127 * 32].into_iter().enumerate() {
        world.buffer(handle, false, world.memory + OFF_GRID, 5, Elements::Structured { stride: 2044 });
        let view = views.view(&world, handle).expect("a view of this frame");
        assert!(transient.contains(&view.id), "place {place}: slot {} is not the frame's", view.id);
        assert!(ids.insert(view.id), "place {place}: slot {} was handed out twice", view.id);
        assert_eq!((pc.stride_word(view.id), pc.shift(view.id)), (2044, (OFF_GRID % 16) as u32));
        assert_eq!((view.raw_bias, view.byte_length, view.stride), ((OFF_GRID % 16) as u32, 5 * 2044, 2044));
    }
    unsafe { (world.handle(RECORDS + 1) as *mut [u64; 2]).write(super::rig::NULL_CONSTANT_WORDS) };
    assert!(views.view(&world, world.handle(RECORDS + 1)).is_none(), "a raw null record outside the view records");
    assert_eq!(words(pc), expected, "records outside the view heap leave its slots alone");

    assert_eq!(pc.disagreements(), 0);
    pc.verify(3, world.handle(4));
    assert_eq!(pc.disagreements(), 1, "the check sees a record at another index");

    world.buffer(world.handle(10), false, world.memory + 0x100, 16, typed(R32_UINT));
    expected[10] = (4 | VIEW_INTEGER, 0);
    assert_eq!(words(pc), expected, "a rewritten record changes its own slot alone");
    assert_eq!(crate::host::host().unwrap().log_messages(), None);
}

#[test]
fn pc_texture_slots_republish_srv_and_uav_on_in_place_rewrite() {
    let test = "descriptor::host::identity::tests::pc_texture_slots_republish_srv_and_uav_on_in_place_rewrite";
    if rig::in_child_with(test, &[("LARP_PC_NATIVE_EMIT", "1")]).is_some() {
        return;
    }
    use crate::descriptor::{create_srv, create_uav, read_record, view_key};
    use crate::pc_bindless::emit::Fact;

    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host_heap = world.heap.host().unwrap();
    let pc = host_heap.identity().unwrap();
    let slots = [3, 4];
    let key = |slot| view_key(read_record(world.handle(slot)));
    let write = |name: &windows::core::IUnknown| {
        let resource = name.as_raw().cast_const().cast();
        create_srv(std::ptr::null(), resource, std::ptr::null(), world.handle(slots[0]));
        create_uav(std::ptr::null(), resource, std::ptr::null(), std::ptr::null(), world.handle(slots[1]));
    };
    let make = || crate::barriers::title_texture(
        windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );

    for drop_before in [true, false] {
        let (original, old) = make();
        let (replacement, new) = make();
        assert_ne!(old.texture.as_raw(), new.texture.as_raw());
        write(&original);
        let old_keys = slots.map(key);
        for (slot, old_key) in slots.into_iter().zip(old_keys) {
            assert!(pc.published().versioned(slot, old_key).is_some());
            assert_eq!(host_heap.shows(slot, &old.texture), Some(true));
        }
        let mut original = Some(original);
        if drop_before {
            drop(original.take());
        }
        write(&replacement);
        drop(original);

        for (slot, old_key) in slots.into_iter().zip(old_keys) {
            let new_key = key(slot);
            assert_ne!(old_key, new_key);
            assert!(pc.published().get(slot, old_key).is_none());
            let fact = pc.published().get(slot, new_key).expect("replacement publication");
            assert_eq!(fact.has(Fact::UNORDERED), slot == slots[1]);
            assert!(host_heap.shows_record(slot, new_key));
            assert_eq!(host_heap.shows(slot, &new.texture), Some(true));
            assert_eq!(host_heap.shows(slot, &old.texture), Some(false));
        }
    }
}

#[test]
fn pc_identity_heap_sizes_its_records_and_their_window_alike() {
    const TEST: &str = "descriptor::host::identity::tests::pc_identity_heap_sizes_its_records_and_their_window_alike";
    if super::rig::in_child_with(TEST, &[("LARP_PC_NATIVE_EMIT", "1"), ("LARP_PC_RECORD_MIB", "16")]).is_some() {
        return;
    }
    const BYTES: u64 = 16 << 20;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let pc = world.heap.host().expect("the title heap's mirror").identity().expect("an identity heap");
    assert_eq!((pc.records.capacity_bytes(), pc.records_window.expect("a window of the records").bytes), (BYTES, BYTES));
    let start = pc.material_va(0);
    let last = pc.records_place(start + BYTES - 256).expect("the last record is in the window");
    assert_eq!(u64::from(last.1), BYTES - 256);
    assert!(pc.records_place(start + BYTES).is_none() && pc.records_place(start - 256).is_none());

    let rest = (BYTES / 4) as usize - 64;
    let whole = pc.records.publish(vec![0x5a5a_5a5a; rest].into()).expect("everything after the null record");
    assert_eq!(pc.records.live_words_at((BYTES / 4) as u32 - 1, 1)[0], 0x5a5a_5a5a);
    assert!(pc.records.publish(Box::new([1])).is_none());
    let shown = crate::pc_bindless::records::vram_snapshot();
    assert_eq!((shown.live, shown.peak, shown.cap, shown.refused), (BYTES - 256, BYTES, BYTES, 1));
    drop(whole);
    assert_eq!(crate::pc_bindless::records::vram_snapshot().live, 0);
}

#[test]
fn pc_identity_heap_is_not_made_for_a_heap_the_census_did_not_count() {
    if in_child("descriptor::host::identity::tests::pc_identity_heap_is_not_made_for_a_heap_the_census_did_not_count").is_some() {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let mut counted = HostHeap::new(false, RECORDS).expect("a host heap");
    counted.attach_identity(world.heap.start);
    assert!(counted.identity().is_some());
    let mut other = HostHeap::new(false, RECORDS).expect("a host heap");
    other.attach_identity(world.heap.start + 32);
    assert!(other.identity().is_none());
    let mut short = HostHeap::new(false, RECORDS - 1).expect("a host heap");
    short.attach_identity(world.heap.start);
    assert!(short.identity().is_none(), "a mirror that misses a title record");
}

#[test]
fn pc_title_cbv_sizes_come_in_the_title_units_and_round_to_registers_then_views() {
    let sizes = |cbv: Option<TitleCbv>| cbv.map(|cbv| (cbv.bytes(), cbv.view_bytes()));
    for (bytes, expected) in [(1, (16, 256)), (16, (16, 256)), (17, (32, 256)), (178, (192, 256)), (256, (256, 256)), (260, (272, 512)), (u16::MAX, (65_536, 65_536))] {
        assert_eq!(sizes(TitleCbv::material_block(0x1000, bytes)), Some(expected), "{bytes} bytes");
    }
    for (dwords, expected) in [(1, (16, 256)), (4, (16, 256)), (5, (32, 256)), (64, (256, 256)), (65, (272, 512)), (u8::MAX, (1024, 1024))] {
        assert_eq!(sizes(TitleCbv::effect_words(0x1000, dwords)), Some(expected), "{dwords} dwords");
    }
    assert_eq!(TitleCbv::material_block(0, 16), None);
    assert_eq!(TitleCbv::material_block(0x1000, 0), None);
    assert_eq!(TitleCbv::effect_words(0x1000, 0), None);
    assert_eq!(TitleCbv::new(0x1000, 65_537), None);
    assert_eq!(TitleCbv::new(0x1000, 65_536).map(TitleCbv::va), Some(0x1000));
}

#[test]
fn pc_mirror_never_shows_a_ring_named_view_decoded_before_its_slot_was_taken_again() {
    if in_child("descriptor::host::identity::tests::pc_mirror_never_shows_a_ring_named_view_decoded_before_its_slot_was_taken_again").is_some() {
        return;
    }
    use crate::descriptor::{Lifetime, lifetime, read_record, setnames, view_key};
    const FRAMED: u32 = 10;
    const NUMBERED: u32 = 11;
    const RGBA8: u32 = 28;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = world.heap.host().unwrap();
    world.buffer(world.handle(FRAMED), true, world.memory + 0x100, 16, Elements::Raw);
    let texture = super::rig::title_buffer(2);
    crate::resource::texture_at_address_for_test(texture, RGBA8, 4, [16, 16]);
    let resource = [3, 0, 0, 0, 16, 0, 16, 1 | 1 << 16, RGBA8, 1, 0, 0, 4, 0];
    let desc = [RGBA8, 4, 0, 0, 0, 0, 0, 0, 0, 0, texture as u32, (texture >> 32) as u32, 0, 0, 0, 0];
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &desc, world.handle(NUMBERED));
    let named = |index: u32| {
        let record = view_key(read_record(world.handle(index)));
        (record, lifetime(record as u32, (record >> 32) as u32), title_view(world.handle(index)).unwrap())
    };

    let (record, lasts, view) = named(NUMBERED);
    assert_eq!(lasts, Lifetime::Record);
    let mut read = RecordRead::decoded(record, &view);
    assert_eq!(host.title_pc_view(NUMBERED, record, &mut read).unwrap().view, Some(view.clone()));
    assert!(read.reused, "a record that holds its view whole is decoded once");

    let (record, lasts, view) = named(FRAMED);
    assert_eq!(lasts, Lifetime::Reads);
    let touch = || crate::descriptor::touch_ring_view(record as u32, (record >> 32) as u32);
    assert!(touch(), "the cached view still owns its ring epoch");
    assert_eq!(host.title_pc_view(FRAMED, record, &mut RecordRead::default()).unwrap().view, Some(view.clone()));
    assert!(host.shows_record(FRAMED, record));

    let mut read = RecordRead::decoded(record, &view);
    let View::Placed(unordered, resource, mut desc) = view.clone() else { panic!("a placed view") };
    desc[10] += 0x1000;
    setnames::test_take_again(record & ((1 << 40) - 1), &View::Placed(unordered, resource, desc));
    assert!(!touch(), "a cached recipe cannot renew the next occupant of its old slot");
    assert_eq!(view_key(read_record(world.handle(FRAMED))), record, "the title's record did not change");
    let shown = host.title_pc_view(FRAMED, record, &mut read);
    assert!(shown.is_none_or(|shown| shown.view.is_none()), "the epoch it names is over");
    assert!(!read.reused && !host.shows_record(FRAMED, record));
}

#[test]
fn pc_windows_of_a_heap_hold_every_byte_at_the_index_its_offset_names() {
    const MIB: u64 = 1 << 20;
    let spans = |width| window_spans(width).collect::<Vec<_>>();
    assert_eq!(spans(200 * MIB), [(0, 128 * MIB), (64 * MIB, 128 * MIB), (128 * MIB, 72 * MIB), (192 * MIB, 8 * MIB)]);
    assert_eq!(spans(128 * MIB), [(0, 128 * MIB), (64 * MIB, 64 * MIB)]);
    assert_eq!(spans(0), []);
    let spans = spans(200 * MIB);
    for offset in [0, 4, 64 * MIB - 4, 64 * MIB, 128 * MIB + 16, 200 * MIB - 4] {
        let (at, bias) = IdentityHeap::window_at(offset);
        let (start, bytes) = spans[at];
        assert_eq!(start + u64::from(bias), offset);
        assert!(u64::from(bias) + 4 <= bytes);
    }
}


#[test]
fn pc_static_table_slices_are_disjoint_and_a_list_holds_them_until_it_is_released() {
    let test = "descriptor::host::identity::tests::pc_static_table_slices_are_disjoint_and_a_list_holds_them_until_it_is_released";
    if in_child(test).is_some() {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let pc = world.heap.host().and_then(HostHeap::identity).unwrap();
    let list = crate::host::host().unwrap().new_list().unwrap();
    let mut slices: Vec<_> = (0..STATIC_SLICES).map(|_| pc.alloc_static_slice().unwrap()).collect();
    for pair in slices.windows(2) {
        assert_eq!(pair[0].start() + STATIC_LEN, pair[1].start());
    }
    assert_eq!(slices[0].start(), pc.pool().layout().persistent.end);
    assert!(slices.last().unwrap().start() + STATIC_LEN <= pc.pool().layout().transient.start);
    let borrowed = slices.pop().unwrap();
    let start = borrowed.start();
    list.hold(Box::new(borrowed));
    assert!(pc.alloc_static_slice().is_none());
    list.close();
    drop(list);
    assert_eq!(pc.alloc_static_slice().unwrap().start(), start);
}

#[test]
fn pt_slot_metadata_started_late_matches_the_views_made_before_it() {
    let test = "descriptor::host::identity::tests::pt_slot_metadata_started_late_matches_the_views_made_before_it";
    let unset = [("LARP_PT_HIT_PROBE", "0"), ("LARP_PT_REAL_BOUNCE", "0"), ("LARP_PT_GI_ONLY", "0")];
    if super::rig::in_child_with(test, &unset).is_some() {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host_heap = world.heap.host().unwrap();
    let pc = host_heap.identity().unwrap();
    let write = |shift: u64| {
        world.buffer(world.handle(3), false, world.memory + 0x100 + shift, 16, Elements::Typed { format: R32_UINT, bytes: 4 });
        world.buffer(world.handle(5), false, world.memory + OFF_GRID + shift, 5, Elements::Structured { stride: 2044 });
        world.buffer(world.handle(6), false, world.memory + 0x20c + shift, 16, Elements::Raw);
        world.constants(world.handle(11), world.memory + 0x500 + shift, 256);
        world.buffer(world.handle(RECORDS - 1), true, world.memory + 0x604 + shift, 8, Elements::Raw);
        let mut views = ListViews::new();
        for index in 0..RECORDS {
            views.view(&world, world.handle(index)).expect("a view record of the title heap");
        }
    };
    let metadata = || (0..RECORDS).map(|slot| pc.read_pt_slot_meta(slot)).collect::<Option<Vec<_>>>();

    write(0);
    assert!(!pc.has_pt_slot_meta() && metadata().is_none(), "nothing is kept until path tracing asks");
    crate::descriptor::record_pt_slot_meta();
    let late = metadata().expect("the metadata of every title record");
    let resident: Vec<_> = (0..RECORDS).filter(|&slot| late[slot as usize].is_resident()).collect();
    assert_eq!(resident, [3, 5, 6, RECORDS - 1]);
    assert_eq!(late[11], crate::pt::PtSlotMeta::invalid(), "a constant view is never offered as raw bytes");
    assert_eq!((late[6].kind(), late[6].raw_bias, late[6].byte_length), (crate::pt::scene::PT_SLOT_KIND_RAW_BUFFER, 0xc, 64));
    assert_eq!(
        (late[3].kind(), late[3].raw_bias, late[3].byte_length),
        (crate::pt::scene::PT_SLOT_KIND_TYPED_UINT, 4, 64 + VIEW_SLACK as u32),
        "a typed view is never offered as raw bytes"
    );

    write(0x100);
    assert_eq!(metadata().unwrap().iter().filter(|meta| meta.is_resident()).count(), resident.len());
    write(0);
    assert_eq!(metadata().unwrap(), late, "views made after it are kept the same way");
    crate::descriptor::record_pt_slot_meta();
    assert_eq!(metadata().unwrap(), late);
}

#[test]
fn pt_material_binding_keeps_buffer_alive_and_rotates_slot_on_new_buffer() {
    if super::rig::in_child_with(
        "descriptor::host::identity::tests::pt_material_binding_keeps_buffer_alive_and_rotates_slot_on_new_buffer",
        &[("LARP_PT_HIT_PROBE", "1")],
    )
    .is_some()
    {
        return;
    }
    assert_eq!(PT_MATERIAL_RAW_MAX, 512 << 20);

    let com_refcount = |res: &ID3D12Resource| -> u32 {
        unsafe {
            let vtbl = *(res.as_raw() as *const *const *const std::ffi::c_void);
            let add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
                std::mem::transmute(*vtbl.add(1));
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            let _ = add_ref(res.as_raw());
            release(res.as_raw())
        }
    };

    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host_heap = world.heap.host().expect("the title heap mirror");
    let pc = host_heap.identity().expect("an identity heap for the counted title heap");
    assert!(pc.has_pt_slot_meta(), "PtSlotMetaTable must be allocated when LARP_PT_HIT_PROBE=1");

    let addr1 = super::rig::title_buffer(101);
    let addr2 = super::rig::title_buffer(102);
    let shadow1 = crate::shadow::find(addr1, 4096).expect("shadow 1");
    let buf1_probe = shadow1.buffer.clone();
    let list1 = crate::host::host().unwrap().new_list().unwrap();

    // Publish first material view and verify cache hit on identical shadow/span.
    let (slot1, meta_gpu, meta_count) = pc
        .ensure_pt_material_view(&list1, &shadow1, addr1, 4096)
        .expect("publish first material view");
    assert_ne!(meta_gpu, 0);
    assert!(meta_count > slot1);
    let (slot1_again, _, _) = pc
        .ensure_pt_material_view(&list1, &shadow1, addr1, 4096)
        .expect("reuse first material view");
    assert_eq!(slot1_again, slot1, "identical resource/span must hit cache");

    let meta1 = pc.read_pt_slot_meta(slot1).expect("meta for slot1");
    assert_eq!(meta1.byte_length, 4096);
    assert_eq!(meta1.word0 >> 24, u32::from(crate::pt::scene::PT_SLOT_KIND_RAW_BUFFER));
    assert_ne!((meta1.word0 >> 16) & 0xFF, 0, "slot1 must be resident");

    // Drop the command list, drop shadow1, and unregister shadow1 so only buf1_probe
    // and PtMaterialBinding hold buf1. COM refcount MUST remain >= 2.
    drop(list1);
    drop(shadow1);
    crate::shadow::unregister(101, addr1);
    let rc_while_cached = com_refcount(&buf1_probe);
    assert!(
        rc_while_cached >= 2,
        "PtMaterialBinding must keep ID3D12Resource alive after shadow drop (refcount={rc_while_cached})"
    );

    // Resolve a second buffer: must allocate a new slot, invalidate slot1, and release buf1.
    let shadow2 = crate::shadow::find(addr2, 8192).expect("shadow 2");
    let list2 = crate::host::host().unwrap().new_list().unwrap();
    let (slot2, _, _) = pc
        .ensure_pt_material_view(&list2, &shadow2, addr2, 8192)
        .expect("publish second material view");
    assert_ne!(slot2, slot1, "second buffer must write a fresh descriptor slot");

    let meta1_after = pc.read_pt_slot_meta(slot1).expect("invalidated meta for slot1");
    assert_eq!(meta1_after.word0, 0, "replaced slot1 must be invalidated");
    let meta2 = pc.read_pt_slot_meta(slot2).expect("meta for slot2");
    assert_eq!(meta2.byte_length, 8192);
    assert_eq!(meta2.word0 >> 24, u32::from(crate::pt::scene::PT_SLOT_KIND_RAW_BUFFER));
    assert_ne!((meta2.word0 >> 16) & 0xFF, 0, "slot2 must be resident");

    let rc_after_replace = com_refcount(&buf1_probe);
    assert!(
        rc_after_replace < rc_while_cached,
        "replacing PtMaterialBinding must release the old ID3D12Resource ({rc_after_replace} < {rc_while_cached})"
    );
    drop(list2);
    drop(shadow2);
    crate::shadow::unregister(102, addr2);
}

#[test]
fn a_path_tracing_list_lets_freed_slots_go_once_it_has_landed() {
    if in_child("descriptor::host::identity::tests::a_path_tracing_list_lets_freed_slots_go_once_it_has_landed").is_some() {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    world.heap.host().and_then(HostHeap::identity).unwrap().bind_pt_heap(&list);
    let ticket = crate::draw::native_free_ticket();
    assert!(crate::draw::native_free_horizon() <= ticket);
    list.close();
    assert!(crate::draw::native_free_horizon() <= ticket);
    host.wait_for_t4_test(&[&list]);
    list.release();
    assert!(crate::draw::native_free_horizon() > ticket);
}
