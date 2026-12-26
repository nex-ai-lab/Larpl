use super::*;
use crate::descriptor::{copy_references, copy_simple, create_cbv, create_placed_srv, view_safe};
use crate::pc_bindless::direct::DirectLiveBlock;
use crate::pc_bindless::{SLOT_CONSTANT, SLOT_RAW, SLOT_TEXEL_SHIFT};

const FLAGS: [(&str, &str); 3] = [("LARP_PC_DYNSLOTS", "1"), ("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")];
const PRESENT: u32 = 1 << 31;
const DRAWS: usize = 20;
const STEP: u64 = 0x100;
const ROWS: u64 = 0x2000;
const ROW_BYTES: u32 = 4 * TITLE_STRIDE;
const PICKED_WORD: u64 = PICKED_ELEMENT * TITLE_STRIDE as u64 + 8;

fn slot(at: u64, kind: u32, bytes: u32, stride: u32, heap: Option<u64>) -> Record {
    let (window, offset) = heap.map_or((SLOT_NO_WINDOW, 0), |start| {
        let [step, _] = SLOT_WINDOWS;
        (((at - start) / step) as u32, ((at - start) % step) as u32)
    });
    Record([SLOT_TAG, PRESENT | kind, window, offset, bytes, stride, at as u32, (at >> 32) as u32])
}

fn block_word(step: usize) -> u32 {
    0x5151_0001 + step as u32
}

fn row_word(step: usize) -> u32 {
    0x6262_0001 + step as u32
}

fn write_steps(at: u64) {
    for step in 0..=DRAWS {
        let past = STEP * step as u64;
        write_title(at + 0x500 + past, &[!block_word(step), 0, !block_word(step), block_word(step)]);
        write_title(at + ROWS + past + PICKED_WORD, &[row_word(step)]);
    }
}

fn slotted(scene: &Scene, buffer: u64, step: usize, heap: Option<u64>) -> [Record; 3] {
    let past = STEP * step as u64;
    let [mut typed, _, _] = scene.material(TYPED[0], 0);
    typed.0[5..].copy_from_slice(&[TYPED[0], heap.map_or(step as u32 + 2, |_| 1), 1]);
    [typed, slot(buffer + ROWS + past, 0, ROW_BYTES, TITLE_STRIDE, heap), slot(buffer + 0x500 + past, SLOT_CONSTANT, 16, 0, heap)]
}

fn work(state: &State) -> [u64; 5] {
    let rec = state.pc.as_deref().unwrap();
    [SLOT_FED, SLOT_NONFED, SLOT_BIASED, SLOT_EXACT, SLOT_MEASURED].map(|count| rec.work[count])
}

fn scene(buffer: impl FnOnce(u64)) -> Option<(Scene, u64)> {
    let scene = Scene::with_fed(buffer)?;
    let fed = scene.blocks[0] - 0x300;
    Some((scene, fed))
}

#[test]
fn pc_slots_that_move_keep_one_direct_binding() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_that_move_keep_one_direct_binding";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let Some((mut scene, fed)) = scene(write_steps) else { return };
    let mut drawn = Vec::new();
    for rows_move in [false, true] {
        material_destroyed(ALLOCATION);
        let (list, mut state) = scene.list();
        for step in 0..=DRAWS {
            let mut table = slotted(&scene, fed, step, Some(fed));
            if !rows_move {
                table[1] = scene.material(TYPED[0], 0)[1];
            }
            let before = state.pc.as_deref().map(|rec| (rec.slots.raw_creates, rec.slots.words_written, rec.work[LIST_RECORD_NEW]));
            let rows = if rows_move { row_word(step) } else { Instance::STRIDED };
            drawn.push((scene.draw(&list, &mut state, &table), [TYPED_WORDS[0], rows, block_word(step)]));
            let rec = state.pc.as_deref().unwrap();
            if let Some(before) = before.filter(|_| step > 1) {
                let now = (rec.slots.raw_creates, rec.slots.words_written, rec.work[LIST_RECORD_NEW]);
                assert_eq!(now, (before.0, before.1, before.2 + 1), "draw {step} makes one list record without views");
            }
        }
        let counts = mat(&state);
        assert_eq!([PUBLISHES, HITS, CHECKED, MISMATCHES].map(|count| counts[count]), [1, DRAWS as u64, DRAWS as u64, 0]);
        let refusals = counts[FALLBACKS..].iter().sum::<u64>();
        assert_eq!((refusals, fell_back(&state, Fallback::FirstPublish)), (1, 1), "only the draw that publishes is refused");
        let [fed_hits, unfed, biased, exact, measured] = work(&state);
        let rec = state.pc.as_deref().unwrap();
        assert_eq!((unfed, measured, exact, rec.work[SLOT_UNCLAMPED]), (0, 0, 0, 0));
        assert_eq!(fed_hits, biased);
        assert_eq!(rec.work[SLOT_WINDOW_SRV] > 0, rows_move);
        assert!(biased > DRAWS as u64);
        assert_eq!(rec.directs.iter().flatten().count(), 1);
        scene.run(list, state);
    }
    scene.expect_words(&drawn);
    println!("PASS SM 6.6 slots that move");
}

#[test]
fn pc_slots_outside_the_fed_heap_bind_exact_views_of_the_same_bytes() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_outside_the_fed_heap_bind_exact_views_of_the_same_bytes";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let Some((mut scene, _)) = scene(|_| ()) else { return };
    let memory = title_buffer(5);
    write_steps(memory);
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    for step in [0, 0, 1, 2, 1] {
        let table = slotted(&scene, memory, step, None);
        drawn.push((scene.draw(&list, &mut state, &table), [TYPED_WORDS[0], row_word(step), block_word(step)]));
    }
    let [fed_hits, unfed, biased, exact, _] = work(&state);
    assert_eq!((fed_hits, biased), (0, 0));
    assert!(exact > 0 && unfed >= 2 * exact, "{unfed} {exact}");
    assert!(mat(&state)[HITS] > 0);
    assert_eq!(mat(&state)[MISMATCHES], 0);
    scene.run(list, state);
    scene.expect_words(&drawn);
    println!("PASS SM 6.6 slots outside the fed heap");
}

#[test]
fn pc_slots_with_room_after_the_view_share_the_fed_window() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_with_room_after_the_view_share_the_fed_window";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let Some((mut scene, fed)) = scene(write_steps) else { return };
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    for step in 0..4 {
        let table = slotted(&scene, fed, step, Some(fed));
        drawn.push((scene.draw(&list, &mut state, &table), [TYPED_WORDS[0], row_word(step), block_word(step)]));
    }
    let [fed_hits, unfed, biased, exact, measured] = work(&state);
    assert_eq!((unfed, exact, measured, biased), (0, 0, 0, fed_hits));
    assert!(state.pc.as_deref().unwrap().work[SLOT_WINDOW_SRV] >= 4);
    assert_eq!(mat(&state)[MISMATCHES], 0);
    scene.run(list, state);
    scene.expect_words(&drawn);
    println!("PASS SM 6.6 short logical views share the fed window");
}

fn checks(state: &State) -> [u64; 2] {
    [CHECKED, MISMATCHES].map(|count| mat(state)[count])
}

fn slot_words(scene: &Scene, state: &State, entry: u32) -> ([usize; 2], Vec<u32>) {
    let meta = scene.pipeline.pc_meta().unwrap();
    let rec = state.pc.as_deref().unwrap();
    let used = rec.directs[0].as_ref().unwrap();
    let of_entry = |block: &&DirectLiveBlock| {
        let read = meta.plan.reads[block.read as usize];
        (read.table_slot, read.entry) == (1, entry)
    };
    let binding = &meta.bindings[used.binding.live_blocks.iter().find(of_entry).unwrap().binding as usize];
    let at = [Some(binding.location), binding.metadata.raw_bias].map(|at| match at {
        Some(PcBindingLocation::MaterialRow { dword }) => dword as usize,
        at => panic!("{at:?}"),
    });
    (at, used.record_words(rec).unwrap().to_vec())
}

fn rebind_over(scene: &Scene, list: &HostList, state: &mut State, words: &[u32]) -> [u64; 2] {
    let before = checks(state);
    let rec = state.pc.as_deref_mut().unwrap();
    let forged = rec.live_list_record(&scene.pass(list), words).unwrap();
    let own = rec.directs[0].as_mut().unwrap().live_record.replace(forged);
    assert!(state.bind(list, &scene.pipeline, false));
    let after = checks(state);
    let used = state.pc.as_deref_mut().unwrap().directs[0].as_mut().unwrap();
    assert_eq!(used.live_record, Some(forged), "the draw reads the record it was given");
    used.live_record = own;
    assert!(state.bind(list, &scene.pipeline, false));
    assert_eq!(checks(state), [after[0] + 1, after[1]], "its own record stands");
    [after[0] - before[0], after[1] - before[1]]
}

#[test]
fn pc_slots_that_shrink_in_place_read_zero_past_their_end() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_that_shrink_in_place_read_zero_past_their_end";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    const AT: u64 = ROWS + 12;
    const NEXT: u32 = 0x7373_0001;
    let written = |fed| {
        write_steps(fed);
        write_title(fed + AT + PICKED_WORD, &[NEXT]);
    };
    let Some(mut scene) = Scene::with_fed_size(SLOT_WINDOWS[1], true, written) else { return };
    let fed = scene.blocks[0] - 0x300;
    assert_eq!(scene.identity().fed_window(0).unwrap().bytes, 128 << 20);
    let window_id = scene.identity().fed_window(0).unwrap().handle.index();
    let exact = larp_shader_abi::pc::pc_exact_raw_dword_bounds();
    let mut drawn = Vec::new();
    for lengths in [[4, 3, 4, 3, 3, 4, 4], [3, 4, 3, 4, 4, 3, 3]] {
        material_destroyed(ALLOCATION);
        let (list, mut state) = scene.list();
        let costs = |state: &State| {
            state.pc.as_deref().map_or([0; 3], |rec| [rec.slots.raw_creates, rec.work[SLOT_EXACT], rec.work[SHORT_SRV_EXACT]])
        };
        for elements in lengths {
            let before = costs(&state);
            let mut table = slotted(&scene, fed, 0, Some(fed));
            table[1] = slot(fed + AT, 0, elements * TITLE_STRIDE, TITLE_STRIDE, Some(fed));
            let read = if u64::from(elements) > PICKED_ELEMENT { NEXT } else { 0 };
            drawn.push((scene.draw(&list, &mut state, &table), [TYPED_WORDS[0], read, block_word(0)]));
            if mat(&state)[HITS] > 0 {
                let ([id, bias], words) = slot_words(&scene, &state, 1);
                if !exact || read != 0 {
                    assert_eq!((words[id], words[bias]), (window_id, AT as u32));
                } else {
                    assert_ne!(words[id], window_id, "short view must use its exact endpoint");
                    assert_eq!(words[bias], (AT % 16) as u32);
                }
            }
            let after = costs(&state);
            if !exact || read != 0 {
                assert_eq!(after, before);
            }
        }
        let hits = lengths.len() as u64 - 1;
        assert_eq!([PUBLISHES, HITS, CHECKED, MISMATCHES].map(|count| mat(&state)[count]), [1, hits, hits, 0]);
        assert_eq!(fell_back(&state, Fallback::BookRefused), 0);
        let rec = state.pc.as_deref().unwrap();
        assert!(rec.work[SLOT_WINDOW_SRV] >= if exact { 1 } else { 5 });
        assert_eq!(rec.work[SHORT_SRV_EXACT] > 0, exact);
        assert_eq!((rec.work[SLOT_UNCLAMPED], rec.work[SLOT_MEASURED]), (0, 0));
        scene.run(list, state);
    }
    scene.expect_words(&drawn);
    println!("PASS SM 6.6 128 MiB fed window, 4/3/4 sentinel, exact endpoints on short SRVs and zero VERIFY mismatches");
}

#[test]
fn pc_vector_straddles_keep_the_live_prefix_of_the_fed_window() {
    let test = "draw::pc_pass::tests::direct::slots::pc_vector_straddles_keep_the_live_prefix_of_the_fed_window";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    const AT: u64 = ROWS + 12;
    const WORDS: [u32; 4] = [0x7373_0111, 0x7373_0222, 0x7373_0333, 0x7373_0444];
    let Some(mut scene) = Scene::with_fed_size(SLOT_WINDOWS[1], true, |fed| {
        write_steps(fed);
        write_title(fed + AT + PICKED_WORD, &WORDS);
    }) else { return };
    scene.pipeline = graphics_pipeline(include_bytes!(
        "../../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc"
    ));
    let fed = scene.blocks[0] - 0x300;
    let window = scene.identity().fed_window(0).unwrap();
    assert_eq!(window.bytes, 128 << 20);
    let window_id = window.handle.index();
    let exact = larp_shader_abi::pc::pc_exact_raw_dword_bounds();
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let raw = SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R32_TYPELESS.0 as u32;
    let costs = |state: &State| {
        state.pc.as_deref().map_or([0; 3], |rec| [rec.slots.raw_creates, rec.work[SLOT_EXACT], rec.work[SHORT_SRV_EXACT]])
    };
    for live in [4, 1, 2, 0, 3, 4] {
        let before = costs(&state);
        let mut table = slotted(&scene, fed, 0, Some(fed));
        table[1] = slot(fed + AT, raw, PICKED_WORD as u32 + live * 4, 0, Some(fed));
        let out = scene.set_tables_with_words(&mut state, &table, 9);
        assert!(state.bind(&list, &scene.pipeline, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        places.push((out, 9));
        let words: [u32; 4] = std::array::from_fn(|k| if k < live as usize { WORDS[k] } else { 0 });
        expected.push(vec![
            TYPED_WORDS[0] + 1, words[0], block_word(0), EnginePass::RAW, EnginePass::DIRECT,
            EnginePass::BYTES, words[1], words[2], words[3],
        ]);
        if mat(&state)[HITS] > 0 {
            let ([id, bias], packet) = slot_words(&scene, &state, 1);
            if !exact || live == 4 {
                assert_eq!((packet[id], packet[bias]), (window_id, AT as u32));
            } else {
                assert_ne!(packet[id], window_id);
                assert_eq!(packet[bias], (AT % 16) as u32);
            }
        }
        let after = costs(&state);
        if !exact || live == 4 {
            assert_eq!(after, before);
        }
    }
    assert_eq!([PUBLISHES, HITS, CHECKED, MISMATCHES].map(|count| mat(&state)[count]), [1, 5, 5, 0]);
    let rec = state.pc.as_deref().unwrap();
    assert!(rec.work[SLOT_WINDOW_SRV] > 0);
    assert_eq!(rec.work[SHORT_SRV_EXACT] > 0, exact);
    assert_eq!((rec.work[SLOT_UNCLAMPED], rec.work[SLOT_MEASURED]), (0, 0));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    println!("PASS SM 6.6 128 MiB vector prefix with exact endpoints and zero VERIFY mismatches");
}

#[test]
fn pc_slots_find_their_window_on_a_new_list_without_a_lock_or_a_view() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_find_their_window_on_a_new_list_without_a_lock_or_a_view";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = fed_buffer(2);
    let pipeline = compute_pipeline(CS);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let meta = HostPipeline::pc_meta(&pipeline).unwrap();
    let mut raw = meta.bindings[0].clone();
    (raw.key.shape, raw.key.comp_type) = (PcResourceShape::BufferRaw, PcComponentType::None);
    raw.metadata.raw_bias = Some(PcBindingLocation::InlineRoot { dword: 0 });
    raw.metadata.byte_length = Some(PcBindingLocation::PassIdBlock(larp_shader_abi::pc::PcPassBlockAddr::from_index(0).unwrap()));
    let constant = Slot::of(slot(fed + 0x300, SLOT_CONSTANT, 256, 0, Some(fed)).0).unwrap();
    let mut ids = Vec::new();
    for _ in 0..2 {
        let list = host.new_list().unwrap();
        let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
        let mut rec = PcRecorder::default();
        rec.begin(&list, pc);
        let views = pc.pool().stats();
        let bound = unblocked_by(
            || pc.hold_shared_locks(),
            || State::pc_slot(&mut rec, &pass, constant, ViewKind::RawBuffer, &raw, RawReadPolicy::default()).unwrap(),
        );
        let (window, allocations) = crate::pacing::counting::allocations(|| pc.fed_window(0));
        assert_eq!((window.map(|window| window.handle.index()), allocations), (Some(bound.id), 0));
        assert_eq!(pc.pool().stats(), views, "the list makes no view");
        assert_eq!((bound.raw_bias, bound.valid), (0x300, true));
        ids.push(bound.id);
        list.close();
    }
    assert_eq!(ids[0], ids[1]);
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 windows of a new list");
}

#[test]
fn pc_slots_that_move_without_direct_bindings_allocate_nothing_a_draw() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_that_move_without_direct_bindings_allocate_nothing_a_draw";
    let flags = [("LARP_PC_DYNSLOTS", "1"), ("LARP_PC_MATERIAL_CUT3", "0"), ("LARP_TEST_REQUIRE_GPU", "1")];
    if relay(in_child_with(test, &flags)) {
        return;
    }
    let Some((mut scene, fed)) = scene(write_steps) else { return };
    let mut rec = PcRecorder::default();
    let mut lists = Vec::new();
    for warm in [true, false] {
        let (list, mut state) = scene.list();
        let mut ids = Vec::new();
        for step in 0..=DRAWS {
            let mut table = scene.material(TYPED[0], 0);
            table[2] = slotted(&scene, fed, step, Some(fed))[2];
            scene.set_tables(&mut state, &table);
            let pass = scene.pass(&list);
            rec.begin(&list, pass.pc);
            state.pc_heads(&mut rec, &pass);
            let creates = rec.slots.raw_creates;
            let packet = state.pack_heads(&mut rec, &pass).unwrap();
            let id = ((packet.material_va - scene.identity().material_va(0)) / 4) as u32;
            let record = pass.pc.records().live_words_at(id, material_dwords(pass.meta));
            assert!(record.contains(&(0x500 + STEP as u32 * step as u32)), "{record:x?}");
            assert!(list.holds(|room: &Arc<RecordRoom>| room.contains(id, record.len() as u32)));
            ids.push(id);
            assert!(step < 2 || rec.slots.raw_creates == creates, "draw {step} makes a view");
        }
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), DRAWS + 1, "every draw reads a record of its own");
        assert_eq!(rec.mat[HITS], 0);
        let pass = scene.pass(&list);
        let mut row = rec.rows[rec.last_row].take().unwrap();
        let bias = row.record.iter().position(|&word| word == 0x500 + (STEP * DRAWS as u64) as u32).unwrap();
        for draw in 0..DRAWS as u32 {
            row.record[bias] += STEP as u32;
            let (id, allocations) = crate::pacing::counting::allocations(|| State::draw_record(&mut rec, &pass, &row).unwrap());
            assert_eq!(*pass.pc.records().live_words_at(id, row.record.len()), *row.record);
            assert!(warm || allocations == 0, "record {draw} is allocated {allocations} times");
        }
        list.close();
        lists.push((list, state));
    }
    println!("PASS SM 6.6 slots that move without direct bindings");
}

#[test]
fn pc_slots_whose_window_is_not_where_they_are_read_the_bytes_they_name() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_whose_window_is_not_where_they_are_read_the_bytes_they_name";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let Some((mut scene, fed)) = scene(write_steps) else { return };
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    let mut draw = |scene: &mut Scene, state: &mut State, table: [Record; 3], step: usize| {
        drawn.push((scene.draw(&list, state, &table), [TYPED_WORDS[0], row_word(step), block_word(step)]));
    };
    let [first, moved] = [0, 1].map(|step| slotted(&scene, fed, step, Some(fed)));
    draw(&mut scene, &mut state, first, 0);
    for (word, by) in [(3, 16), (3, STEP as u32), (3, u32::MAX - 0x4000), (2, 1), (2, u32::MAX - 1)] {
        for entry in [1, 2] {
            let mut wrong = slotted(&scene, fed, 2, Some(fed));
            wrong[entry].0[word] = wrong[entry].0[word].wrapping_add(by);
            draw(&mut scene, &mut state, wrong, 2);
            draw(&mut scene, &mut state, moved, 1);
        }
    }
    assert_eq!(checks(&state), [20, 0]);
    scene.run(list, state);
    scene.expect_words(&drawn);
    println!("PASS SM 6.6 slots with a window that is not theirs");
}

#[test]
fn pc_slots_bound_with_a_wrong_bias_are_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slots_bound_with_a_wrong_bias_are_a_verify_mismatch";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let Some((mut scene, fed)) = scene(write_steps) else { return };
    let (list, mut state) = scene.list();
    for step in [0, 1] {
        scene.draw(&list, &mut state, &slotted(&scene, fed, step, Some(fed)));
    }
    assert_eq!(checks(&state), [1, 0]);
    for entry in [1, 2] {
        let ([_, bias], mut words) = slot_words(&scene, &state, entry);
        words[bias] += 16;
        assert_eq!(rebind_over(&scene, &list, &mut state, &words), [1, 1], "entry {entry}");
    }
    scene.run(list, state);
    println!("PASS SM 6.6 slots with a wrong bias");
}

#[test]
fn pc_verify_takes_a_window_only_for_a_slot_the_draw_may_bind_by_one() {
    let test = "draw::pc_pass::tests::direct::slots::pc_verify_takes_a_window_only_for_a_slot_the_draw_may_bind_by_one";
    if relay(in_child_with(test, &FLAGS)) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = fed_buffer(2);
    let windowed = compute_pipeline(CS);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let list = host.new_list().unwrap();
    let state = state_over(&world);
    let pass = |pipeline| Pass { list: &list, host: heap, pc, pipeline, meta: HostPipeline::pc_meta(pipeline).unwrap(), compute: true };
    let mut rec = PcRecorder::default();
    rec.begin(&list, pc);
    let packet = Packet { banks: [0; PcCbvBank::COUNT], inline: [0; INLINE_WORDS], pass_block: 0, material_va: 0, layer: 0, static_slice: 0 };
    let mut raw = pass(&windowed).meta.bindings[0].clone();
    (raw.key.shape, raw.key.comp_type) = (PcResourceShape::BufferRaw, PcComponentType::None);
    raw.metadata.raw_bias = Some(PcBindingLocation::InlineRoot { dword: 0 });
    raw.metadata.byte_length = Some(PcBindingLocation::PassIdBlock(larp_shader_abi::pc::PcPassBlockAddr::from_index(0).unwrap()));
    let (mut typed, mut plain) = (raw.clone(), raw.clone());
    typed.key.shape = PcResourceShape::BufferTyped;
    plain.metadata.raw_bias = None;
    let of = |at: u64, kind: u32, bytes: u32, stride: u32| Slot::of(slot(fed + at, kind, bytes, stride, Some(fed)).0).unwrap();
    let half = 2 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R16_UINT.0 as u32;
    let (strided, constant) = (of(0xfe20, 0, 480, 48), of(0x300, SLOT_CONSTANT, 256, 0));
    let window = State::pc_slot(&mut rec, &pass(&windowed), strided, ViewKind::RawBuffer, &raw, RawReadPolicy::default()).unwrap().id;
    let cases = [
        ("a strided view to the heap's end", &windowed, strided, ViewKind::RawBuffer, &raw, true),
        ("a strided view that ends before its window", &windowed, of(0xfdf0, 0, 480, 48), ViewKind::RawBuffer, &raw, true),
        ("constants", &windowed, constant, ViewKind::RawBuffer, &raw, true),
        ("a typed kind", &windowed, strided, ViewKind::TypedBufferUint, &raw, false),
        ("a typed shape", &windowed, strided, ViewKind::RawBuffer, &typed, false),
        ("no bias", &windowed, strided, ViewKind::RawBuffer, &plain, false),
        ("bytes between two dwords", &windowed, of(0xfe22, 0, 478, 2), ViewKind::RawBuffer, &raw, false),
        ("halfword inside a physical DWORD", &windowed, of(0xfffc, half, 2, 0), ViewKind::RawBuffer, &raw, true),
    ];
    for (name, pipeline, slot, kind, binding, takes) in cases {
        let pass = pass(pipeline);
        let fields = |bound: Bound| (bound.id, bound.raw_bias, bound.byte_length, bound.stride, bound.valid);
        let drawn = State::pc_slot(&mut rec, &pass, slot, kind, binding, RawReadPolicy::default()).map(fields);
        let checked = state.slot_again(&rec, &pass, &packet, (slot, kind), binding, window).map(fields);
        assert_eq!((drawn.is_some(), drawn), (takes, checked), "{name}");
    }
    list.close();
    drop((rec, state));
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 windows that verify takes");
}

#[test]
fn pc_slot_records_read_everywhere_else_as_the_view_the_title_would_have_made() {
    let test = "draw::pc_pass::tests::direct::slots::pc_slot_records_read_everywhere_else_as_the_view_the_title_would_have_made";
    let modes = ["0", "1"].map(|ring_names| relay(in_child_with(test, &[("LARP_PC_DYNSLOTS", "1"), ("LARP_VIEW_SHAPES", ring_names)])));
    if modes[0] {
        return;
    }
    let one_name = std::env::var("LARP_VIEW_SHAPES").as_deref() == Ok("0");
    let same = |read: Record, title: Record| {
        let [read_view, title_view] = [read, title].map(|record| Head { record: identity_of(record), ..Head::default() }.resolve());
        assert!(title_view.is_some() && read_view == title_view, "{read_view:?} {title_view:?}");
        assert!(!one_name || read.0 == title.0, "{:x?} {:x?}", read.0, title.0);
    };
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let (at, fed) = (world.memory + 0x240, title_buffer(2));
    feed(fed);
    let uint = DXGI_FORMAT_R32_UINT.0 as u32;
    let raw = DXGI_FORMAT_R32_TYPELESS.0 as u32;
    let handle = |place: u32| world.handle(RECORDS + place);
    const ONE_VIEW: u32 = 1 | 1 << 24;
    let layout = [0, 0, ONE_VIEW, 0, 0, 0, 0u32];
    let mut entries = Vec::new();
    let (title, copied, slotted) = (handle(0), handle(1), handle(2));
    for (base, heap) in [(at, None), (fed + 0x240, Some(fed))] {
        for (kind, bytes, stride) in [
            (SLOT_CONSTANT, 256, 0), (SLOT_CONSTANT, 0x1230, 0), (0, 480, 48), (0, 500, 48),
            (4 << SLOT_TEXEL_SHIFT | uint, 256, 0), (SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | raw, 256, 0),
        ] {
            let record = slot(base, kind, bytes, stride, heap);
            write_title(slotted, &record.0);
            if kind == SLOT_CONSTANT {
                create_cbv(std::ptr::null_mut(), &[base as u32, (base >> 32) as u32, bytes, 0], title);
            } else {
                let element = if stride == 0 { 4 } else { stride };
                let resource = [1, 0, 0, 0, bytes, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
                let desc = [
                    kind & 0xff, 1, 0x1688, 0, 0, 0, bytes / element, stride, u32::from(kind & SLOT_RAW != 0), 0,
                    base as u32, (base >> 32) as u32, 0, 0, 0, 0,
                ];
                create_placed_srv(std::ptr::null_mut(), &resource, &desc, title);
            }
            let whole = Record(read_record::<8>(title));
            let mut read = Record(read_record::<8>(slotted));
            assert_eq!((whole.0[0], read.0[0]), (u32::from_le_bytes(*b"vVIE"), u32::from_le_bytes(*b"vVIE")));
            read.0[3..].copy_from_slice(&whole.0[3..]);
            same(read, whole);
            assert_eq!(crate::descriptor::read_filled_record::<8>(slotted), record.0);
            assert_eq!(view_safe(slotted, true), view_safe(title, true));
            copy_simple(std::ptr::null_mut(), 1, copied, slotted, 0);
            same(Record(read_record::<8>(copied)), whole);
            copy_references(slotted, Described::Transient(layout.as_ptr() as u64), &mut entries);
            same(Record(crate::descriptor::read_filled_record::<8>(slotted)), whole);
        }
    }
    println!("PASS SM 6.6 slot records elsewhere");
}
