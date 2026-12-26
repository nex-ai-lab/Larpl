use super::*;

const SPAN: u32 = 1 << 16;

fn checks(state: &State) -> [u64; 2] {
    [CHECKED, MISMATCHES].map(|count| mat(state)[count])
}

#[test]
fn pc_list_records_dedupe_by_whole_words_and_verify_reads_back_every_dword() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_list_records_dedupe_by_whole_words_and_verify_reads_back_every_dword";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let tables = [0, 1].map(|block| scene.material(TYPED[0], block));
    let (list, mut state) = scene.list();
    for block in [0, 0, 1, 1] {
        scene.draw(&list, &mut state, &tables[block]);
    }
    assert_eq!(checks(&state), [3, 0]);
    let (id, words) = {
        let rec = state.pc.as_deref().unwrap();
        let used = rec.directs[0].as_ref().unwrap();
        assert!(used.active_live && rec.work[LIST_RECORD_NEW] == 1);
        (used.material_id().unwrap(), used.record_words(rec).unwrap().to_vec())
    };
    let records = scene.identity().records();
    assert_eq!(*records.live_words_at(id, words.len()), *words);
    for dword in 0..words.len() as u32 {
        let [checked, mismatches] = checks(&state);
        records.test_flip(id + dword);
        assert!(state.bind(&list, &scene.pipeline, false));
        records.test_flip(id + dword);
        assert_eq!(checks(&state), [checked + 1, mismatches + 1], "dword {dword}");
    }
    let [checked, mismatches] = checks(&state);
    assert!(state.bind(&list, &scene.pipeline, false));
    assert_eq!(checks(&state), [checked + 1, mismatches]);

    let pass = scene.pass(&list);
    let rec = state.pc.as_deref_mut().unwrap();
    let [one, two] = [[0x51, 1, 2, 3], [0x51, 4, 5, 6]];
    let first = rec.list_record(&pass, &one).unwrap();
    rec.list_record_index.insert(crate::host::FastHash::default().hash_one(two.as_slice()), first);
    let second = rec.list_record(&pass, &two).unwrap();
    assert_ne!(first.dword, second.dword, "two records of one hash");
    for (span, words) in [(first, one), (second, two)] {
        assert_eq!(rec.list_words(span), Some(words.as_slice()));
        assert_eq!(*records.live_words_at(span.dword, words.len()), words);
        assert!(list.holds(|room: &Arc<RecordRoom>| room.contains(span.dword, 4)));
    }
    assert_eq!(rec.list_record(&pass, &one), Some(first));
    println!("PASS SM 6.6 list records read back");
}

#[test]
fn pc_known_direct_bindings_cross_lists_until_what_they_watch_changes() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_known_direct_bindings_cross_lists_until_what_they_watch_changes";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    const KNOWN: [usize; 3] = [KNOWN_DIRECT_HIT, KNOWN_DIRECT_STALE, KNOWN_DIRECT_MISS];
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let mut rec = PcRecorder::default();
    let mut lists = Vec::new();
    let mut pack = |scene: &mut Scene, rec: &mut PcRecorder| {
        let (list, mut state) = scene.list();
        scene.set_tables(&mut state, &table);
        let pass = scene.pass(&list);
        rec.begin(&list, pass.pc);
        state.pack_pc(rec, &pass).unwrap();
        state.pack_pc(rec, &pass).unwrap();
        let known = KNOWN.map(|count| rec.work[count]);
        let mats = [HITS, PUBLISHES, MISMATCHES, FALLBACKS + Fallback::Invalidated as usize].map(|count| rec.mat[count]);
        let binding = Arc::clone(&rec.directs.iter().flatten().last().unwrap().binding);
        lists.push((list, state));
        (known, mats, binding)
    };
    let (known, mats, first) = pack(&mut scene, &mut rec);
    assert_eq!((known, mats), ([0, 0, 2], [1, 1, 0, 0]));
    let (known, mats, second) = pack(&mut scene, &mut rec);
    assert_eq!((known, mats), ([1, 0, 0], [2, 0, 0, 0]));
    assert!(Arc::ptr_eq(&first, &second));

    scene.world.buffer(scene.world.handle(TYPED[0]), false, scene.typed_at[1], 16, UINT);
    assert!(!first.stands());
    let (known, mats, third) = pack(&mut scene, &mut rec);
    assert_eq!((known, mats), ([0, 1, 1], [1, 1, 0, 1]));
    assert!(!Arc::ptr_eq(&first, &third) && third.stands());
    let (known, mats, fourth) = pack(&mut scene, &mut rec);
    assert_eq!((known, mats), ([1, 0, 0], [2, 0, 0, 0]));
    assert!(Arc::ptr_eq(&third, &fourth));

    rec.leave_list();
    let held: Vec<_> = rec.known_directs.values().cloned().collect();
    assert_eq!(held.len(), 1);
    assert!(held[0].upgrade().is_some());
    scene.identity().book().direct().invalidate(&fourth);
    drop((third, fourth));
    assert!(held[0].upgrade().is_none(), "a recorder between lists keeps no material record alive");
    println!("PASS SM 6.6 known direct bindings");
}

#[test]
fn pc_unsized_root_constants_near_a_buffers_end_read_it_in_place() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_unsized_root_constants_near_a_buffers_end_read_it_in_place";
    if relay(in_child(test)) {
        return;
    }
    const WORD: u32 = 0x11;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = title_buffer(2);
    write_title(fed, &[WORD; TITLE_BUFFER_BYTES as usize / 4]);
    feed(fed);
    let results = title_buffer(3);
    world.buffer(world.handle(50), true, results, 8, Elements::Raw);
    let pipeline = compute_pipeline(MOVING_ROOTS_CS);
    let meta = pipeline.pc_meta().unwrap();
    let needs: Vec<_> = meta.cbv_bank_sources.iter().zip(&meta.cbv_banks)
        .filter_map(|(source, span)| match *source {
            PcCbvBankSource::RootCbv { slot } => Some((slot, span.byte_len)),
            _ => None,
        })
        .collect();
    let most = needs.iter().map(|&(_, bytes)| bytes).max().unwrap();
    assert!(most < SPAN / 2, "{needs:?}");
    let left = u64::from(most.next_multiple_of(256));
    let at = fed + TITLE_BUFFER_BYTES - left;
    assert!(crate::heapfeed::copy_holding(at, u64::from(SPAN)).is_none(), "64 KiB from there leave the buffer");
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    for slot in 0..=MovingRoots::DEMOTED_SLOT {
        state.set_view(true, slot, at, 0);
    }
    state.set_constants(true, 4, &[0], 0);
    state.set_table(true, MovingRoots::TABLE_SLOT, world.handle(50));
    for &(slot, _) in &needs {
        let block = state.pc_root_block(true, slot).unwrap();
        assert_eq!((block.va(), u64::from(block.bytes())), (at, left));
        assert!(state.fed_owner(at, left).is_some());
    }
    assert!(state.bind(&list, &pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    let rec = state.pc.as_deref().unwrap();
    assert!(rec.blocks.now.is_empty() && rec.filled.now.is_empty(), "nothing was copied");
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None);
    assert_eq!(stored(host, &[(results, 1)]), [[5 * WORD]]);
    drop(state);
    println!("PASS SM 6.6 unsized root constants");
}

fn computed_root_pipeline() -> HostPipeline {
    const FIRST_LOAD: usize = 27;
    const NO_OFFSET: u32 = 125 << 25;
    const MOVED_SGPR: u32 = 8 << 25;
    let mut code = code_of(MOVING_ROOTS_CS);
    assert_eq!(code[FIRST_LOAD..FIRST_LOAD + 2], [0xF420_0308, NO_OFFSET]);
    code[FIRST_LOAD + 1] = MOVED_SGPR;
    let pipeline = compute_pipeline(Box::leak(with_code(MOVING_ROOTS_CS, &code).into_boxed_slice()));
    let meta = pipeline.pc_meta().unwrap();
    assert!(!meta.cbv_bank_sources.contains(&PcCbvBankSource::RootCbv { slot: 0 }));
    let (binding, _) = meta.bindings.iter().zip(&meta.routes)
        .find(|(_, (source, _))| *source == PcBindingSourceDesc::DemotedRootCbv { slot: 0 })
        .expect("computed root reads use a logical extent");
    assert!(binding.metadata.byte_length.is_some());
    pipeline
}

#[test]
fn pc_unsized_root_constants_reach_what_a_computed_offset_reads() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_unsized_root_constants_reach_what_a_computed_offset_reads";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    const FIRST: u32 = 0x11;
    const FAR: u32 = 0x0100_0000;
    const REWRITTEN: u32 = 0x0200_0000;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let pipeline = computed_root_pipeline();
    let (plain, fed, results) = (title_buffer(2), title_buffer(3), title_buffer(4));
    let end = TITLE_BUFFER_BYTES;
    let reads = [(plain, 0x100), (plain + 0x1000, 0x400), (plain + end - 0x800, 0x7fc), (fed + end - 0x800, 0x400), (fed + end - 0x100, 0xfc)];
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for (word, reads) in [(FAR, &reads[..]), (REWRITTEN, &reads[..3])] {
        for &(at, offset) in reads {
            write_title(at, &[FIRST; 32]);
            write_title(at + u64::from(offset), &[word + offset]);
        }
        if word == FAR {
            feed(fed);
        }
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        for &(at, offset) in reads {
            let out = results + 0x40 * places.len() as u64;
            let output = 40 + places.len() as u32;
            world.buffer(world.handle(output), true, out, 8, Elements::Raw);
            for slot in 0..=MovingRoots::DEMOTED_SLOT {
                state.set_view(true, slot, at, 0);
            }
            state.set_constants(true, 4, &[offset], 0);
            state.set_table(true, MovingRoots::TABLE_SLOT, world.handle(output));
            assert!(state.bind(&list, &pipeline, true));
            unsafe { list.list().Dispatch(1, 1, 1) };
            let block = state.pc_root_block(true, 0).unwrap();
            let buffer = if at < fed { plain } else { fed };
            assert_eq!(u64::from(block.bytes()), buffer + end - at, "to the end of its buffer and no farther");
            places.push((out, 1));
            expected.push(vec![2 * (word + offset) + 3 * FIRST]);
        }
        list.mark_work();
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "the dispatches are valid");
    }
    assert_eq!(stored(host, &places), expected);
    println!("PASS SM 6.6 computed root constants");
}

pub(in crate::draw::pc_pass::tests) fn owned_neighbors(resource: usize, words: [&[u32]; 2]) -> [Arc<Shadow>; 2] {
    let pool = title_buffer(resource);
    let bytes = TITLE_BUFFER_BYTES / 2;
    let (kind, flags, protect) = crate::regions::POOL;
    crate::regions::reserved(pool as usize, TITLE_BUFFER_BYTES as usize, kind, flags, protect, true);
    crate::shadow::unregister(resource, pool);
    let places = [pool, pool + bytes];
    for (buffer, at) in places.into_iter().enumerate() {
        crate::shadow::register(resource + 7 + buffer, at, bytes);
    }
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let copies = std::array::from_fn(|buffer| {
        let (at, words) = (places[buffer], words[buffer]);
        let copy = crate::shadow::find(at, bytes).unwrap();
        assert!(copy.owned() && !copy.fed() && copy.span() == (at, bytes));
        let (from, data) = host.upload_buffer(Pool::Bind, bytes).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast(), words.len()) };
        list.keep(&from);
        unsafe { list.list().CopyBufferRegion(&copy.buffer, copy.buffer_offset(at), &from, 0, bytes) };
        copy
    });
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    copies
}

#[test]
fn pc_table_constants_outside_the_fed_heap_read_zero_past_a_short_block() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_table_constants_outside_the_fed_heap_read_zero_past_a_short_block";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    const OFFSET_SGPR: u32 = 6;
    const CONSTANTS: u32 = 8;
    const OUTPUT: u32 = 20;
    const LOADED: u32 = 24;
    const READ: u32 = 0x180;
    const FIXED: u32 = READ + 16;
    const BYTES: u64 = TITLE_BUFFER_BYTES / 2;
    const WORDS: usize = BYTES as usize / 4;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1), 0xBE80_03FF | OFFSET_SGPR << 16, READ];
    code.extend(s_load_entry(CONSTANTS, 0));
    code.extend(s_load_entry(OUTPUT, WRITTEN_ENTRY));
    code.extend([LGKMCNT_0, 0x3D << 26 | 8 << 18 | LOADED << 6 | CONSTANTS >> 1, OFFSET_SGPR << 25, LGKMCNT_0]);
    code.push(0x7E00_0200 | 1 << 17 | LOADED);
    code.extend(buffer_op(BufferOp::LoadDword, Addressing::Offset, [2, 0, CONSTANTS], FIXED));
    code.push(VMCNT_0);
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [1, 0, OUTPUT], 0));
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [2, 0, OUTPUT], 4));
    code.push(S_ENDPGM);
    let pipeline = compute_pipeline(Box::leak(with_code(CS, &code).into_boxed_slice()));
    let meta = pipeline.pc_meta().unwrap();
    assert!(meta.cbv_bank_sources.iter().all(|source| !matches!(source, PcCbvBankSource::TableCbv { .. })), "read through a raw view");
    assert!(meta.plan.raw_cbv_min.contains(&(FIXED + 16)), "the fixed row has a host footprint");

    let word = |at: u64| 0x5000_0000 | at as u32;
    let words: [u32; WORDS] = std::array::from_fn(|index| word(4 * index as u64));
    let [copy, neighbor] = owned_neighbors(2, [&words, &[0x7777_7777; WORDS]]);
    let in_one_buffer = copy.buffer.as_raw() == neighbor.buffer.as_raw();
    let (own, end) = (copy.span().0, BYTES);
    let results = title_buffer(4);
    let fed = fed_buffer(5);
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut dispatch = |state: &mut State, offset: u64, bytes: u64| {
        let step = places.len() as u32;
        let (table, out) = (TABLE + 4 * step, results + 0x40 * u64::from(step));
        world.constants(world.handle(table), own + offset, bytes as u32);
        world.buffer(world.handle(table + WRITTEN_ENTRY), true, out, 8, Elements::Raw);
        state.set_table(true, 2, world.handle(table));
        assert!(state.bind(&list, &pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        places.push((out, 2));
        expected.push([READ, FIXED].into_iter().map(|read| {
            let read = u64::from(read);
            if read < bytes { word(offset + read) } else { 0 }
        }).collect::<Vec<_>>());
        if bytes < u64::from(FIXED + 16) {
            let rec = state.pc.as_deref().unwrap();
            let block = rec.blocks.get(&(own + offset, bytes as u32)).expect("the fixed row was padded");
            assert!(block.padded >= FIXED + 16);
        }
    };
    let to_the_end = [0x100, 0x2300, 0x4000, end - 0x200, end - 0x100].map(|offset| (offset, end - offset));
    for (offset, bytes) in to_the_end.into_iter().chain([(0x100, 0x100), (0x100, u64::from(FIXED)), (0x100, 0x200), (end - 0x400, 0x100)]) {
        dispatch(&mut state, offset, bytes);
    }
    // The same short binding can hold a plain SRV. Put the read just
    // past its end over a nonzero word visible through the fed window.
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
    let binding = meta.plan.raw_cbv_min.iter().position(|&n| n == FIXED + 16).unwrap();
    let source = fed + 0x100;
    let mut checked = Vec::new();
    for slotted in [false, true] {
        let step = places.len() as u32;
        let (table, out) = (TABLE + 4 * step, results + 0x40 * u64::from(step));
        if slotted {
            use crate::pc_bindless::{SLOT_RAW, SLOT_TEXEL_SHIFT};
            let kind = 1 << 31 | SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R32_TYPELESS.0 as u32;
            write_title(world.handle(table), &[SLOT_TAG, kind, 0, 0x100, FIXED, 0, source as u32, (source >> 32) as u32]);
        } else {
            world.buffer(world.handle(table), false, source, FIXED / 4, Elements::Raw);
        }
        world.buffer(world.handle(table + WRITTEN_ENTRY), true, out, 8, Elements::Raw);
        state.set_table(true, 2, world.handle(table));
        assert!(state.bind(&list, &pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        places.push((out, 2));
        expected.push(vec![0x0101 * (0x100 + READ) / 4 + 7, 0]);
        let rec = state.pc.as_deref().unwrap();
        checked.push(state.packed_entry_again(rec, &pass, binding));
    }
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatches are valid");
    assert_eq!(stored(host, &places), expected, "the title's bytes inside a block and zero past it");
    let window = pc.fed_window(0).unwrap().handle.index();
    for (emitted, resolved) in checked {
        let resolved = resolved.expect("VERIFY resolves the short exact view");
        assert_ne!(emitted, window);
        assert_eq!((resolved.id, resolved.byte_length), (emitted, FIXED));
    }
    drop(state);
    println!("PASS SM 6.6 short table constants one_buffer={in_one_buffer}, raw views read zero with zero VERIFY mismatches");
}

fn upload_bytes(host: &crate::host::Host, list: &HostList, places: &[(u64, u64)]) -> Vec<Vec<u8>> {
    let copies = host.new_list().unwrap();
    let made: Vec<_> = places.iter().map(|&(gpu, bytes)| {
        let (buffer, offset) = list.upload_at(gpu).expect("the list's own memory");
        let read_back = host.read_back_buffer(Pool::ReadBack, bytes).unwrap();
        copies.keep(&buffer);
        unsafe { copies.list().CopyBufferRegion(&read_back, 0, &buffer, offset, bytes) };
        (read_back, bytes)
    }).collect();
    copies.mark_work();
    copies.close();
    host.execute(&[&copies]);
    made.iter().map(|(buffer, bytes)| read(buffer, *bytes as usize / 4).into_iter().flat_map(u32::to_le_bytes).collect()).collect()
}

fn on_the_card(at: u64, words: &[u32]) {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let copy = crate::shadow::find(at, size_of_val(words) as u64).unwrap();
    let (from, data) = host.upload_buffer(Pool::Bind, size_of_val(words) as u64).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast(), words.len()) };
    list.keep(&from);
    unsafe { list.list().CopyBufferRegion(&copy.buffer, copy.buffer_offset(at), &from, 0, size_of_val(words) as u64) };
    list.mark_work();
    list.close();
    host.execute(&[&list]);
}

#[test]
fn pc_padded_constants_copy_on_the_card_only_what_the_card_alone_holds() {
    use crate::mini_pix::OpKind;
    let test = "draw::pc_pass::tests::direct::reuse::pc_padded_constants_copy_on_the_card_only_what_the_card_alone_holds";
    if relay(in_child_with(test, &[("LARP_PC_NATIVE_EMIT", "0"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    const WORDS: usize = TITLE_BUFFER_BYTES as usize / 8;
    const SOURCE: PcCbvBankSource = PcCbvBankSource::TableCbv { table_slot: 2, entry_idx: 0 };
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let fed = title_buffer(4);
    let titled: [u32; 2 * WORDS] = std::array::from_fn(|index| 0x5000_0000 | index as u32);
    write_title(fed, &titled);
    feed(fed);
    let carded: [u32; WORDS] = std::array::from_fn(|index| 0x6000_0000 | index as u32);
    let [owned, _] = owned_neighbors(2, [&carded, &[0x7777_7777; WORDS]]);
    let owned = owned.span().0;
    const WRITTEN: u64 = 0x8000;
    on_the_card(fed + WRITTEN, &carded[..0x100]);
    let (from, to) = ((fed + WRITTEN) as usize, (fed + WRITTEN + 0x400) as usize);
    let _write = crate::heapfeed::p3::gpu_write(from, to).expect("a tracked store");
    assert!(crate::heapfeed::p3::overlaps_gpu_write(from, to));

    let pipeline = compute_pipeline(CS);
    let meta = pipeline.pc_meta().unwrap();
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
    let mut rec = Box::<PcRecorder>::default();
    rec.begin(&list, pc);

    let end = TITLE_BUFFER_BYTES;
    let title = |offset: u64, bytes: u64| (fed + offset, &titled[offset as usize / 4..][..bytes as usize / 4]);
    let card = |at: u64, offset: u64, bytes: u64| (at + offset, &carded[offset as usize / 4..][..bytes as usize / 4]);
    let banks = [
        (title(0x310, 16), 256, 16, false, 0),
        (title(0x1010, 0x130), 512, 0x130, false, 0),
        (title(0x400, 16), 256, 32, false, 1),
        (title(end - 0x100, 0x100), 512, 256, false, 2),
        (card(owned, 0x500, 0x20), 256, 0x40, true, 1),
        (card(fed + WRITTEN, 0x10, 0x20), 256, 0x20, true, 0),
    ];
    let padded = [(title(0x210, 0x40), 0x190, false, 1), (card(owned, 0x610, 0x40), 0x190, true, 1), (card(fed + WRITTEN, 0x110, 0x40), 0x190, true, 1)];

    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut check = |state: &mut State, rec: &mut PcRecorder, words: &[u32], on_card: bool, miss: usize,
        make: &mut dyn FnMut(&mut State, &mut PcRecorder) -> (u64, u64)| {
        let counts = |rec: &PcRecorder| -> [u64; 5] { std::array::from_fn(|at| rec.work[PADDED_CPU + at]) };
        let (before, fills) = (counts(rec), list.fills_deferred());
        let mut made = (0, 0);
        let ops = crate::mini_pix::list_ops_during(list.id(), || made = make(state, rec));
        let (gpu, room) = made;
        let after = counts(rec);
        let mut wanted = [u64::from(!on_card), u64::from(on_card), 0, 0, 0];
        wanted[2 + miss] = 1;
        assert_eq!(std::array::from_fn::<_, 5, _>(|at| after[at] - before[at]), wanted);
        assert_eq!(list.fills_deferred() - fills, usize::from(!on_card));
        let copied: Vec<_> = ops.iter().filter_map(|op| if let OpKind::Copy { len, .. } = op { Some(*len) } else { None }).collect();
        let sites: Vec<_> = ops.iter().filter_map(|op| if let OpKind::Barrier { site, .. } = op { Some(*site) } else { None }).collect();
        let bytes = size_of_val(words) as u64;
        if on_card {
            assert_eq!(copied, [bytes, room - bytes]);
            assert!(sites.contains(&"card_copy_before") && sites.contains(&"card_copy_after"));
        } else {
            assert_eq!((copied, sites), (vec![], vec![]), "no card copy and no barrier");
        }
        assert!(gpu.is_multiple_of(256) && room.is_multiple_of(256));
        places.push((gpu, room));
        let mut wanted: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        wanted.resize(room as usize, 0);
        expected.push(wanted);
    };
    for ((at, words), reach, needed, on_card, miss) in banks {
        let block = TitleCbv::new(at, size_of_val(words) as u32).unwrap();
        check(&mut state, &mut rec, words, on_card, miss, &mut |state, rec| {
            let gpu = state.pc_bank(rec, &pass, block, reach, needed, &SOURCE, PcCbvBank::FrameB0).unwrap();
            (gpu, rec.filled.get(&(block.va(), block.bytes())).unwrap().1)
        });
    }
    for ((at, words), min, on_card, miss) in padded {
        let block = TitleCbv::new(at, size_of_val(words) as u32).unwrap();
        check(&mut state, &mut rec, words, on_card, miss, &mut |state, rec| {
            let made = state.pc_padded_constant(rec, &pass, block, min).unwrap();
            (made.gpu, u64::from(made.padded))
        });
    }
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the copies are valid");
    let made = upload_bytes(host, &list, &places);
    assert_eq!(made, expected, "every byte of each block and zero to the end of its room");
    drop(rec);
    drop(state);
    drop(tracked);
    println!("PASS SM 6.6 padded constants {} copies", places.len());
}

#[test]
fn pc_known_direct_bindings_end_when_a_recorder_moves_to_another_heap() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_known_direct_bindings_end_when_a_recorder_moves_to_another_heap";
    if relay(in_child(test)) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let other = scene.identity().another().expect("a second identity heap");
    let mut rec = PcRecorder::default();
    let mut lists = Vec::new();
    let mut pack = |scene: &mut Scene, rec: &mut PcRecorder, moved: bool| {
        let (list, mut state) = scene.list();
        scene.set_tables(&mut state, &table);
        let own = scene.pass(&list);
        let pass = Pass { pc: if moved { &other } else { own.pc }, ..own };
        list.keep(&pass.pc.heap);
        rec.begin(&list, pass.pc);
        let known = rec.known_directs.len();
        state.pack_pc(rec, &pass).unwrap();
        state.pack_pc(rec, &pass).unwrap();
        let binding = Arc::clone(&rec.directs.iter().flatten().last().unwrap().binding);
        let hits = rec.work[KNOWN_DIRECT_HIT];
        lists.push((list, state));
        (known, hits, binding)
    };
    let (known, hits, first) = pack(&mut scene, &mut rec, false);
    assert_eq!((known, hits), (0, 0));
    let (known, hits, again) = pack(&mut scene, &mut rec, false);
    assert_eq!((known, hits), (1, 1), "a new list on the same heap keeps them");
    assert!(Arc::ptr_eq(&first, &again));
    let (known, hits, moved) = pack(&mut scene, &mut rec, true);
    assert!(first.stands(), "the first heap and its binding are alive");
    assert_eq!((known, hits), (0, 0), "another heap starts with none");
    assert!(!Arc::ptr_eq(&first, &moved));
    let (known, hits, back) = pack(&mut scene, &mut rec, false);
    assert_eq!((known, hits), (0, 0));
    assert!(Arc::ptr_eq(&first, &back), "the first heap's own book still has it");
    println!("PASS SM 6.6 known direct bindings of two heaps");
}

#[test]
fn pc_unsized_roots_resolve_again_to_the_views_their_draws_used() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_unsized_roots_resolve_again_to_the_views_their_draws_used";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let own = title_buffer(2);
    let (kind, flags, protect) = crate::regions::POOL;
    crate::regions::reserved(own as usize, TITLE_BUFFER_BYTES as usize, kind, flags, protect, true);
    crate::shadow::register(9, own, TITLE_BUFFER_BYTES);
    assert!(crate::shadow::find(own, TITLE_BUFFER_BYTES).unwrap().owned());
    let pipeline = compute_pipeline(FAR_ROOT_VIEW_CS);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta: pipeline.pc_meta().unwrap(), compute: true };
    let mut rec = PcRecorder::default();
    rec.begin(&list, pc);
    let packet = Packet { banks: [0; PcCbvBank::COUNT], inline: [0; INLINE_WORDS], pass_block: 0, material_va: 0, layer: 0, static_slice: 0 };
    let mut biased = pass.meta.bindings[0].clone();
    biased.metadata.raw_bias = Some(PcBindingLocation::InlineRoot { dword: 0 });
    let mut plain = biased.clone();
    plain.metadata.raw_bias = None;
    let (view, constants) =
        (PcBindingSourceDesc::RootDescriptor { slot: 1, is_uav: false }, PcBindingSourceDesc::DemotedRootCbv { slot: 1 });
    for offset in [0, 0x100, TITLE_BUFFER_BYTES - 0x100] {
        state.set_view(true, 1, own + offset, 0);
        for source in [view, constants] {
            for binding in [&plain, &biased, &plain, &biased] {
                let kind = ViewKind::RawBuffer;
                rec.stamps.views += 1;
                let bound = state.pc_loose_view(&mut rec, &pass, source, binding, kind, 0).unwrap();
                let fields = |bound: Bound| (bound.id, bound.raw_bias, bound.byte_length, bound.stride, bound.valid);
                let again = state.resolved_again(&rec, &pass, &packet, (source, kind), binding, bound.id).unwrap();
                assert_eq!(fields(bound), fields(again), "{source:?} at {offset:#x}");
                assert_eq!(u64::from(bound.byte_length), TITLE_BUFFER_BYTES - offset);
                let wrong = state.resolved_again(&rec, &pass, &packet, (source, kind), binding, bound.id + 1);
                assert!(wrong.is_none_or(|wrong| wrong.id != bound.id + 1), "an ID nothing made is not confirmed");
            }
        }
    }
    list.close();
    drop((rec, state));
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 unsized roots resolve again");
}

#[test]
fn pc_placed_buffers_bind_the_same_whether_or_not_their_view_is_built() {
    let test = "draw::pc_pass::tests::direct::reuse::pc_placed_buffers_bind_the_same_whether_or_not_their_view_is_built";
    let modes = ["0", "1"].map(|ring_names| relay(in_child_with(test, &[("LARP_VIEW_SHAPES", ring_names)])));
    if modes[0] {
        return;
    }
    let shaped = std::env::var("LARP_VIEW_SHAPES").as_deref() == Ok("0");
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let (memory, fed) = (world.memory, fed_buffer(2));
    let slot = world.handle(RECORDS);
    let offset_view = |at: u64, first: u32, count: u32, [format, stride, raw]: [u32; 3]| {
        let width = 0x4000;
        let resource = [1, 0, 0, 0, width, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let desc = [format, 1, 0x1688, 0, first, 0, count, stride, raw, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &desc, slot);
    };
    let uint = DXGI_FORMAT_R32_UINT.0 as u32;
    let shapes = [
        [uint, 0, 0], [DXGI_FORMAT_R16_UINT.0 as u32, 0, 0], [DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32, 0, 0],
        [0, 16, 0], [0, 20, 0], [0, 104, 0], [DXGI_FORMAT_R32_TYPELESS.0 as u32, 0, 1],
    ];
    let pipeline = compute_pipeline(CS);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta: pipeline.pc_meta().unwrap(), compute: true };
    let mut binding = pass.meta.bindings[0].clone();
    (binding.key.shape, binding.key.comp_type) = (PcResourceShape::BufferRaw, PcComponentType::None);
    let source = PcBindingSourceDesc::RtasPositionPool;
    let (mut fast, mut slow) = (PcRecorder::default(), PcRecorder::default());
    let mut compared = 0;
    for base in [memory, memory + 0x104, fed, fed + 0x204] {
        for shape in shapes {
            for (first, count) in [(0, 16), (3, 5), (4, 0)] {
                offset_view(base, first, count, shape);
                let head = Head { record: identity_of(record_at(&world, RECORDS)), ..Head::default() };
                let view = head.resolve().unwrap();
                for kind in [ViewKind::RawBuffer, ViewKind::TypedBufferUint] {
                    let mut bind = |rec: &mut PcRecorder, decoded: Option<&View>| {
                        rec.begin(&list, pc);
                        rec.stamps.views += 1;
                        rec.needs = 0;
                        let bound = state.pc_entry_from(rec, &pass, head, kind, &binding, source, decoded, RawReadPolicy::default()).unwrap();
                        let lasting = match bound.lasting {
                            Lasting::Null => None,
                            Lasting::View(_) => Some(None),
                            Lasting::List(listed) => Some(Some(listed)),
                        };
                        (bound.raw_bias, bound.byte_length, bound.stride, bound.word, bound.valid, rec.needs, lasting)
                    };
                    let hits = fast.work[PLACED_SRV_HIT];
                    let shown = bind(&mut fast, None);
                    assert_eq!(shown, bind(&mut slow, Some(&view)), "{base:#x} {shape:?} {first}+{count} {kind:?}");
                    assert!(!shaped || count == 0 || fast.work[PLACED_SRV_HIT] == hits + 1, "{shape:?} {first}+{count} {kind:?}");
                    compared += 1;
                }
            }
        }
    }
    assert_eq!((compared, slow.work[PLACED_SRV_HIT]), (4 * 7 * 3 * 2, 0));
    list.close();
    drop((fast, slow, state));
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 placed buffers");
}
