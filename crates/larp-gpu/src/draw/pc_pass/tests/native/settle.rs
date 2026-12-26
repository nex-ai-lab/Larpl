use super::*;

mod static_raw;
use crate::descriptor::{VIEW_TAG, create_srv, create_uav, view_slot_freeing};
use crate::pc_bindless::emit::Fact;
use crate::draw::pc_pass::native::{Confirmed, ConfirmedCopies};
use super::super::direct::reuse::owned_neighbors;

const NULL_LOAD: u32 = 4;
const NULL_WHOLE: u32 = 6;
const NULL_STORE: usize = 1;
const NULL_RAW: u32 = 999_754;
const NULL_UAV_RAW: u32 = 999_759;
const TYPED_FORMAT: u32 = DXGI_FORMAT_R32_UINT.0 as u32;

fn binding_of(pipeline: &HostPipeline, (table, entry): (u8, u32), kind: ViewKind) -> &PcPassBinding {
    let meta = pipeline.pc_meta().unwrap();
    let read = read_at(pipeline, table, entry) as u32;
    let at = (0..meta.bindings.len()).find(|&at| meta.plan.binding_reads[at] == read && meta.routes[at].1 == Some(kind));
    &meta.bindings[at.expect("a binding of the entry")]
}

pub(super) fn fact_of(rig: &Rig, index: u32) -> Option<Fact> {
    rig.identity().published().get(index, identity_of(record_at(&rig.world, index)))
}

fn drawn_with(rig: &Rig, places: &[(usize, [u32; 6])]) {
    let host = crate::host::host().unwrap();
    let outs: Vec<_> = places.iter().map(|&(out, _)| (out_at(rig.fed, out), RESULTS)).collect();
    assert_eq!(stored(host, &outs), places.iter().map(|(_, words)| words.to_vec()).collect::<Vec<_>>());
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
}

fn settles() -> [u64; Settled::COUNT] {
    use Settled::*;
    [Made, Republished, Ended, Unsettled, AliasLearned, AliasListed, Unpublished].map(settled)
}

#[test]
fn pc_native_null_typed_views_read_raw_name_the_pools_null_and_not_their_own_slot() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_null_typed_views_read_raw_name_the_pools_null_and_not_their_own_slot";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    assert_eq!(out_index(NULL_STORE), 9);
    create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &[TYPED_FORMAT, 1, 0x1688, 0, 0, 0, 16, 0, 0, 0], rig.world.handle(NULL_LOAD));
    create_uav(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &[TYPED_FORMAT, 1, 0, 0, 16, 0, 0, 0, 0, 0], rig.world.handle(9));
    let raw = DXGI_FORMAT_R32_TYPELESS.0 as u32;
    create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &[raw, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0], rig.world.handle(NULL_WHOLE));
    let (list, mut state) = rig.list();
    let views = |rig: &Rig, out| Views { raw: From::Index(NULL_LOAD), ..rig.views(0, out) };
    let [load, store] = [((0, 1), ViewKind::RawBuffer), ((0, 2), ViewKind::UavRawBuffer)]
        .map(|(entry, kind)| binding_of(rig.pipeline, entry, kind).location);
    for (out, stored) in [(0, out_index(0)), (NULL_STORE, NULL_UAV_RAW)] {
        let views = views(&rig, out);
        rig.draw(&list, &mut state, &views);
        assert_eq!([load, store].map(|at| state.native_id_for_test(false, at)), [NULL_RAW, stored]);
    }
    let views = Views { raw: From::Index(NULL_WHOLE), ..rig.views(0, 2) };
    rig.draw(&list, &mut state, &views);
    assert_eq!([load, store].map(|at| state.native_id_for_test(false, at)), [NULL_WHOLE, out_index(2)], "a null raw view is raw in its own slot");
    let nulls = rig.identity().pool().nulls();
    assert_eq!([ViewKind::RawBuffer, ViewKind::UavRawBuffer].map(|kind| nulls.null(kind)), [NULL_RAW, NULL_UAV_RAW]);
    for index in [NULL_LOAD, 9] {
        let fact = fact_of(&rig, index).expect("a null view is published");
        assert!([Fact::BUFFER, Fact::NULL, Fact::TYPED].into_iter().all(|flag| fact.has(flag)), "{index}");
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![3, 0]));
    assert_eq!(checks(&state), checked(3));
    rig.run(list, state);
    let words = [TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], 0, EnginePass::DIRECT, EnginePass::BYTES];
    drawn_with(&rig, &[(0, words), (2, words)]);
    println!("PASS SM 6.6 null typed views read raw");
}

#[test]
fn pc_native_views_withdrawn_or_ended_are_settled_at_their_next_draw_and_then_stand() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_views_withdrawn_or_ended_are_settled_at_their_next_draw_and_then_stand";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let views = rig.views(0, 0);
    rig.draw(&list, &mut state, &views);
    assert_eq!(settles(), [0; Settled::COUNT], "views made as the title writes them wait for no draw");

    const SPARE: u32 = 5;
    crate::descriptor::copy_simple(std::ptr::null_mut(), 1, rig.world.handle(SPARE), rig.world.handle(TYPED[0]), 0);
    view_slot_freeing(rig.world.handle(TYPED[0]));
    assert_eq!(fact_of(&rig, TYPED[0]), None);
    for out in 1..3 {
        let views = rig.views(0, out);
        rig.draw(&list, &mut state, &views);
        assert_eq!(settles(), [0, 1, 0, 0, 0, 0, 0], "published once, at the first draw");
    }
    assert!(fact_of(&rig, TYPED[0]).is_some_and(|fact| fact.has(Fact::FED)));

    view_slot_freeing(rig.world.handle(TYPED[0]));
    assert_eq!(fact_of(&rig, TYPED[0]), None);
    crate::descriptor::copy_simple(std::ptr::null_mut(), 1, rig.world.handle(TYPED[0]), rig.world.handle(SPARE), 0);
    assert_eq!(identity_of(record_at(&rig.world, TYPED[0])), identity_of(record_at(&rig.world, SPARE)), "the same record written again");
    assert!(fact_of(&rig, TYPED[0]).is_some(), "is published again as it is written");

    write_title(rig.world.handle(RAW), &[VIEW_TAG, 0x00FF_FFF0, 1, 0, 0, 0, 0, 0]);
    let raw = binding_of(rig.pipeline, (0, 1), ViewKind::RawBuffer).location;
    for out in 3..5 {
        let views = rig.views(0, out);
        rig.marked = USED;
        rig.draw(&list, &mut state, &views);
        assert_eq!(state.native_id_for_test(false, raw), NULL_RAW);
        assert_eq!(settles(), [0, 1, 1, 0, 0, 0, 0], "a view that has ended is published as such once");
    }
    rig.world.buffer(rig.world.handle(RAW), false, rig.fed + RAW_AT, 4, Elements::Raw);
    let views = rig.views(0, 5);
    rig.marked = USED;
    rig.draw(&list, &mut state, &views);
    assert_ne!(state.native_id_for_test(false, raw), NULL_RAW, "a live view written over it is read");

    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![6, 0]));
    assert_eq!(checks(&state), checked(6));
    rig.run(list, state);
    let words = |raw| [TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], raw, EnginePass::DIRECT, EnginePass::BYTES];
    let live = EnginePass::RAW;
    drawn_with(&rig, &[(0, words(live)), (1, words(live)), (2, words(live)), (3, words(0)), (4, words(0)), (5, words(live))]);
    println!("PASS SM 6.6 views settled at their draw");
}

const SHORT: u32 = 0x100;
const INSIDE: u32 = 0x10;
const PAST: u32 = 0x110;

pub(super) fn constants_code_for_test(viewed: bool) -> Vec<u32> {
    constants_code(viewed)
}

fn constants_code(viewed: bool) -> Vec<u32> {
    const CONSTANTS: u32 = 8;
    const OUTPUT: u32 = 20;
    const LOADED: u32 = 24;
    const OFFSET: u32 = 6;
    let load = |to: u32, at: u32| [0x3D << 26 | 8 << 18 | to << 6 | CONSTANTS >> 1, 125 << 25 | at];
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1)];
    code.extend(s_load_entry(CONSTANTS, 0));
    code.extend(s_load_entry(OUTPUT, WRITTEN_ENTRY));
    code.push(LGKMCNT_0);
    if viewed {
        code.extend([0xBE80_03FF | OFFSET << 16, INSIDE, load(LOADED, 0)[0], OFFSET << 25]);
    } else {
        code.extend(load(LOADED, INSIDE).into_iter().chain(load(LOADED + 1, PAST)));
    }
    code.extend([LGKMCNT_0, 0x7E00_0200 | 1 << 17 | LOADED]);
    if viewed {
        code.extend(buffer_op(BufferOp::LoadDword, Addressing::Offset, [2, 0, CONSTANTS], PAST));
        code.push(VMCNT_0);
    } else {
        code.push(0x7E00_0200 | 2 << 17 | (LOADED + 1));
    }
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [1, 0, OUTPUT], 0));
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [2, 0, OUTPUT], 4));
    code.push(S_ENDPGM);
    code
}

#[test]
fn pc_native_short_constants_only_the_card_wrote_are_padded_with_zeros_once_a_list() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_short_constants_only_the_card_wrote_are_padded_with_zeros_once_a_list";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    const WORDS: usize = TITLE_BUFFER_BYTES as usize / 8;
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(false)).into_boxed_slice());
    let Some((mut scene, pipeline)) = Dispatches::new(code, |_| ()) else { return };
    let meta = pipeline.pc_meta().unwrap();
    let bank = meta.cbv_bank_sources.iter().position(|source| matches!(source, PcCbvBankSource::TableCbv { .. })).expect("a bank of the table");
    assert!(meta.cbv_banks[bank].byte_len > PAST);
    let word = |at: u64| 0x5000_0000 | at as u32;
    let words: [u32; WORDS] = std::array::from_fn(|index| word(4 * index as u64));
    let [copy, _neighbor] = owned_neighbors(4, [&words, &[0x7777_7777; WORDS]]);
    let own = copy.span().0;
    let native = crate::pc_bindless::native_emit();
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut banks = Vec::new();
    for (step, (at, bytes)) in [(0x1000, SHORT), (0x1000, SHORT), (0x2000, 2 * SHORT), (0x1000, SHORT)].into_iter().enumerate() {
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let constants = scene.constant(step as u32, own + at, bytes);
        let entries = [(UAV, WRITTEN_ENTRY, From::Index(index)), (CBV, 0, constants)];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        places.push((out, 2));
        let past = if PAST < bytes { word(at + u64::from(PAST)) } else { 0 };
        expected.push(vec![word(at + u64::from(INSIDE)), past]);
        if native {
            banks.push(state.native_bank_for_test(true, bank));
        }
    }
    if native {
        assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![4, 0]));
        assert_eq!(checks(&state), checked(4));
        assert_eq!(state.pc.as_deref().unwrap().work[PADDED_GPU], 1, "one copy of the short block a list");
        assert_eq!((banks[1], banks[3]), (banks[0], banks[0]));
        assert_ne!(banks[0], copy.gpu(own + 0x1000), "the neighbour's words are out of the shader's reach");
        assert_eq!(banks[2], copy.gpu(own + 0x2000), "a whole block is bound where it is");
    }
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected, "the card's words inside a block and zero past it");
    println!("PASS SM 6.6 short constants on the card");
}

#[test]
fn pc_native_typed_views_past_the_windows_reach_are_read_raw_through_views_of_their_own() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_typed_views_past_the_windows_reach_are_read_raw_through_views_of_their_own";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const RAW_WORD: u32 = 0x3737_0001;
    const AT: u64 = 60 << 20;
    const BYTES: u64 = 80 << 20;
    let Some(mut rig) = Rig::with_fed(SLOT_WINDOWS[0] + SLOT_WINDOWS[1], |fed| {
        write_fed(fed);
        write_title(fed + AT, &[RAW_WORD; 16]);
    }, MATERIAL_PS, RESULTS as u32) else { return };
    assert_eq!(IdentityHeap::window_at(AT), (0, AT as u32));
    assert!(AT + BYTES > rig.identity().fed_window(0).unwrap().bytes, "no one window holds the view");
    rig.world.buffer(rig.world.handle(RAW), false, rig.fed + AT, BYTES as u32 / 4, UINT);
    let (list, mut state) = rig.list();
    for out in 0..2 {
        let views = rig.views(0, out);
        rig.draw(&list, &mut state, &views);
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![2, 0]));
    assert_eq!(checks(&state), checked(2));
    let meta = rig.pipeline.pc_meta().unwrap();
    let read = read_at(rig.pipeline, 0, 1);
    let raw = meta.routes.iter().enumerate().position(|(at, (_, kind))| {
        *kind == Some(ViewKind::RawBuffer) && meta.plan.binding_reads[at] as usize == read
    }).expect("the raw buffer read");
    if meta.raw_read_policy(raw).zero_tail {
        assert_eq!(settled(Settled::AliasLearned), 0, "the view was published before either draw");
        let rec = state.pc.as_deref().unwrap();
        assert!(rec.work[Z1_PUBLISHED_EXACT] > 0);
        assert_eq!(rec.work[Z1_TRANSIENT_CREATES], 0);
    } else {
        assert_eq!(settles(), [0, 0, 0, 0, 1, 0, 0], "its raw views are made once, at the first draw");
    }
    assert!(fact_of(&rig, RAW).is_some_and(|fact| fact.raw.known()), "and stay with what is published of it");
    rig.run(list, state);
    let words = [TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], RAW_WORD, EnginePass::DIRECT, EnginePass::BYTES];
    drawn_with(&rig, &[(0, words), (1, words)]);
    println!("PASS SM 6.6 typed views past a window");
}

#[test]
fn pc_native_constant_slots_shorter_than_the_shader_reads_are_copied_with_zeros_past_them() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_constant_slots_shorter_than_the_shader_reads_are_copied_with_zeros_past_them";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const AT: u64 = 0x1000;
    let word = |at: u64| 0x5000_0000 | at as u32;
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let write = |fed: u64| write_title(fed + AT, &std::array::from_fn::<_, 0x100, _>(|index| word(AT + 4 * index as u64)));
    let Some((mut scene, pipeline)) = Dispatches::new(code, write) else { return };
    certify_below_outputs(scene.fed);
    let least = *pipeline.pc_meta().unwrap().plan.raw_cbv_min.iter().max().unwrap();
    assert!(least > PAST, "the row past the short slot has a host footprint");
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for (step, bytes) in [2 * SHORT, SHORT, SHORT, 2 * SHORT].into_iter().enumerate() {
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let constants = From::Held(slot(scene.fed + AT, SLOT_CONSTANT, bytes, 0, scene.fed));
        scene.dispatch(&list, &mut state, pipeline, (2, &[(UAV, WRITTEN_ENTRY, From::Index(index)), (CBV, 0, constants)]), Runs::default());
        places.push((out, 2));
        expected.push(vec![word(AT + u64::from(INSIDE)), if PAST < bytes { word(AT + u64::from(PAST)) } else { 0 }]);
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![4, 0]));
    assert_eq!(checks(&state), checked(4));
    let zero_tail = pipeline.pc_meta().unwrap().plan.raw_srv_zero_tail.contains(&true);
    let copied = if zero_tail { 3 * SHORT } else { SHORT };
    assert_eq!(counted(&state, &[Count::CbvCopyBytes]), [u64::from(copied)], "each required block is copied once a list");
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    println!("PASS SM 6.6 short constant slots");
}

const LISTED: u32 = 40;
const LISTED_BYTES: u32 = 0x4010;

#[test]
fn pc_native_constants_too_wide_for_their_record_words_are_published_and_read_without_a_lock() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_constants_too_wide_for_their_record_words_are_published_and_read_without_a_lock";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const AT: [u64; 2] = [0x1000, 0x1400];
    const DRAWS: usize = 6;
    let word = |at: u64| 0x5000_0000 | at as u32;
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let write = |fed: u64| write_title(fed + AT[0], &std::array::from_fn::<_, 0x200, _>(|index| word(AT[0] + 4 * index as u64)));
    let Some((mut scene, pipeline)) = Dispatches::new(code, write) else { return };
    let handle = scene.world.handle(LISTED);
    scene.world.constants(handle, scene.fed + AT[0], LISTED_BYTES);
    let [tag, entry, generation, ..] = record_at(&scene.world, LISTED).0;
    assert!(tag == VIEW_TAG && !crate::descriptor::holds_constant([tag, entry, generation]), "the view is an entry of the table");
    let fact = |world: &TitleWorld| {
        let pc = world.heap.host().and_then(HostHeap::identity).unwrap();
        pc.published().get(LISTED, identity_of(record_at(world, LISTED)))
    };
    let written = fact(&scene.world).expect("published as the title writes it");
    assert!(written.has(Fact::CONSTANT) && (written.address, written.byte_length) == (scene.fed + AT[0], LISTED_BYTES));

    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for step in 0..DRAWS {
        let at = AT[usize::from(step >= DRAWS / 2)];
        if step == DRAWS / 2 {
            scene.world.constants(handle, scene.fed + at, LISTED_BYTES);
        }
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let out_entry = (UAV, WRITTEN_ENTRY, From::Index(index));
        let entries = if step % 3 == 2 {
            [out_entry, (CBV, 0, From::Held(record_at(&scene.world, LISTED)))]
        } else {
            [(SRV, 0, From::Index(LISTED)), out_entry]
        };
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        places.push((out, 2));
        expected.push(vec![word(at + u64::from(INSIDE)), word(at + u64::from(PAST))]);
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![DRAWS as u64, 0]));
    assert_eq!(checks(&state), checked(DRAWS as u64));
    assert_eq!(settles(), [0; Settled::COUNT], "no draw takes the slot's lock");
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    println!("PASS SM 6.6 constants listed in the view table");
}

#[test]
fn pc_native_views_shorter_than_the_shader_reads_are_bound_by_their_own_slot_and_never_looked_up() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_views_shorter_than_the_shader_reads_are_bound_by_their_own_slot_and_never_looked_up";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const AT: u64 = 0x1000;
    const DRAWS: usize = 6;
    let word = |at: u64| 0x5000_0000 | at as u32;
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let write = |fed: u64| write_title(fed + AT, &std::array::from_fn::<_, 0x100, _>(|index| word(AT + 4 * index as u64)));
    let Some((mut scene, _)) = Dispatches::new(code, write) else { return };
    let mut pipeline = compute_pipeline(code);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    for least in meta.plan.raw_srv_min.iter_mut() {
        *least = (*least).max(4 * SHORT);
    }
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));
    scene.world.buffer(scene.world.handle(LISTED), false, scene.fed + AT, 2 * SHORT / 4, Elements::Raw);

    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    for step in 0..DRAWS {
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let entries = [(SRV, 0, From::Index(LISTED)), (UAV, WRITTEN_ENTRY, From::Index(index))];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        places.push((out, 2));
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![DRAWS as u64, 0]));
    assert_eq!(checks(&state), checked(DRAWS as u64));
    assert_eq!(settles(), [0; Settled::COUNT]);
    let rec = state.pc.as_deref().unwrap();
    assert_eq!((rec.work[SHORT_SRV_KEPT], rec.work[SHORT_SRV_EXACT]), (DRAWS as u64, 0));
    assert_eq!((rec.slots.raw_hits, rec.slots.raw_creates), (0, 0), "no view is looked up or made for a draw");
    scene.run(list, state);
    let read = vec![word(AT + u64::from(INSIDE)), word(AT + u64::from(PAST))];
    assert_eq!(stored(crate::host::host().unwrap(), &places), vec![read; DRAWS]);
    println!("PASS SM 6.6 short views by their own slot");
}

#[test]
fn pc_native_copies_outside_the_fed_heap_are_confirmed_once_until_a_change() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_copies_outside_the_fed_heap_are_confirmed_once_until_a_change";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let confirmed = |state: &State| state.pc.as_deref().unwrap().work[COPY_CONFIRMED];
    let (list, mut state) = rig.list();
    let mut seen = Vec::new();
    for out in 0..4 {
        if out == 3 {
            crate::descriptor::stage::changed(rig.world.memory + 0x100, rig.world.memory + 0x140);
        }
        let views = Views {
            typed: From::Index(UNFED),
            block: From::Held(rig.blocks[usize::from(out >= 2)]),
            ..rig.views(0, out)
        };
        rig.draw(&list, &mut state, &views);
        seen.push(confirmed(&state));
    }
    assert_eq!(counted(&state, &[Count::PartialTableReuses]), [1]);
    let each = seen[2];
    assert!(each > 0, "a full resolve reuses the confirmed copy: {seen:?}");
    assert_eq!(seen, [0, 0, each, each], "the partial resolve skips it, then a view change invalidates it");
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![4, 0]));
    assert_eq!(checks(&state), checked(4));
    rig.run(list, state);
    let words = BLOCKS.map(|block| [UNFED_WORD + 1, STRIDED_WORD, block, EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES]);
    drawn_with(&rig, &[(0, words[0]), (1, words[0]), (2, words[1]), (3, words[1])]);
    println!("PASS SM 6.6 copies confirmed once");
}

#[test]
fn pc_native_stores_and_copies_without_raw_views_of_their_own_are_never_taken_as_confirmed() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_stores_and_copies_without_raw_views_of_their_own_are_never_taken_as_confirmed";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const RAW_WORD: u32 = 0x3737_0001;
    const VIEWED: u64 = 0x8000;
    let Some(mut rig) = Rig::new() else { return };
    let confirmed = |state: &State| state.pc.as_deref().unwrap().work[COPY_CONFIRMED];
    let results = title_buffer(5);
    write_title(results, &[0x7777_7777; RESULTS]);
    write_title(results + VIEWED, &[RAW_WORD; 16]);
    rig.world.buffer(rig.world.handle(out_index(0)), true, results, RESULTS as u32, UINT);
    let copy = crate::shadow::find(results, TITLE_BUFFER_BYTES).expect("a copy outside the fed heap");
    let full = (0..VIEWED / 4).any(|at| !rig.identity().raw_siblings(&copy, results + 4 * at, 4).known());
    assert!(full, "the copy has no room for more raw views");
    rig.world.buffer(rig.world.handle(RAW), false, results + VIEWED, 16, UINT);

    let (list, mut state) = rig.list();
    for draws in 1..4 {
        let views = rig.views(0, 0);
        rig.marked = USED;
        rig.draw(&list, &mut state, &views);
        assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![draws, 0]));
        rig.identity().published().touch();
    }
    assert_eq!(confirmed(&state), 0, "neither a store nor a view that needs its copy is spared the question");
    assert_eq!(settled(Settled::AliasListed), 3);
    assert_eq!(checks(&state), checked(3));
    rig.run(list, state);
    let words = [TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], RAW_WORD, EnginePass::DIRECT, EnginePass::BYTES];
    assert_eq!(seen_by_the_title(results, RESULTS), words);
    println!("PASS SM 6.6 copies asked for at every plan");
}

#[test]
fn pc_native_confirmed_copies_answer_only_for_what_was_confirmed() {
    let mut copies = ConfirmedCopies::default();
    let copy = Confirmed { record: 7 << 32 | 5, owner: 91, list: 3, views: 4 };
    assert!(!copies.holds(copy));
    copies.note(copy);
    assert!(copies.holds(copy));
    for other in [
        Confirmed { record: 8 << 32 | 5, ..copy },
        Confirmed { owner: 92, ..copy },
        Confirmed { list: 4, ..copy },
        Confirmed { views: 5, ..copy },
    ] {
        assert!(!copies.holds(other), "{:?}", (other.record, other.owner, other.list, other.views));
    }
}

#[test]
fn pc_native_settles_that_publish_nothing_are_counted_apart_from_those_that_do() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_settles_that_publish_nothing_are_counted_apart_from_those_that_do";
    if relayed(test, &[&STAGED]) {
        return;
    }
    const STRUCTURE: u32 = 11;
    let Some(rig) = Rig::new() else { return };
    let handle = rig.world.handle(RAW);
    let (lo, hi) = (rig.fed as u32, (rig.fed >> 32) as u32);
    create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &[0, STRUCTURE, 0x1688, 0, lo, hi, 0, 0, 0, 0], handle);
    let host = rig.world.heap.host().unwrap();
    let record = identity_of(record_at(&rig.world, RAW));
    assert!(host.settle_for_draw(RAW, record).is_none(), "a structure is published by no fact");
    let [_, republished, .., unpublished] = settles();
    assert_eq!((republished, unpublished), (0, 1));

    view_slot_freeing(rig.world.handle(TYPED[0]));
    let record = identity_of(record_at(&rig.world, TYPED[0]));
    assert!(host.settle_for_draw(TYPED[0], record).is_some_and(|(fact, settled)| settled && fact.has(Fact::FED)));
    let [_, republished, .., unpublished] = settles();
    assert_eq!((republished, unpublished), (1, 1));
    println!("PASS SM 6.6 settles that publish nothing");
}

#[test]
fn pc_native_promoted_cbv_binds_direct_or_zero_padded_and_detects_a_wrong_va() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_promoted_cbv_binds_direct_or_zero_padded_and_detects_a_wrong_va";
    if relayed(test, &[&VERIFIED, &SAMPLED]) {
        return;
    }
    // One table entry has a computed first read and a fixed second read.
    // They must coexist on the checked raw route and a promoted root CBV.
    let mut words = constants_code(false);
    let pos = words.iter().position(|&word| word == (125 << 25 | INSIDE)).unwrap();
    words[pos] = 6 << 25;
    words.splice(pos - 1..pos - 1, [0xBE80_03FF | 6 << 16, INSIDE]);
    let code = Box::leak(with_code(CS, &words).into_boxed_slice());
    const AT: u64 = 0x1000;
    let word = |at: u64| 0x6000_0000 | at as u32;
    let scene = larp_shader::emit::with_promo_cbv_uldc(true, || Dispatches::new(code, |fed| {
        write_title(fed + AT, &std::array::from_fn::<_, 0x200, _>(|i| word(4 * i as u64)));
    }));
    let Some((mut scene, pipeline)) = scene else { return };
    let meta = pipeline.pc_meta().unwrap();
    let bank = meta.cbv_banks.iter().position(|span| span.promotion.is_some()).expect("fixed read promoted");
    assert_eq!(meta.plan.bank_min[bank], (PAST + 4).next_multiple_of(16));
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let stride = crate::perf_flags::pc_material_verify_stride();
    let cases = [(0, 512), (0, SHORT), (16, 512), (0, 0), (0, 512)];
    for (step, (offset, bytes)) in cases.into_iter().enumerate() {
        let at = scene.fed + AT + offset;
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let constants = From::Held(slot(at, SLOT_CONSTANT, bytes, 0, scene.fed));
        if step == 4 && stride == 1 {
            BREAK.set(Break::PromoBank);
        }
        let entries = [(UAV, WRITTEN_ENTRY, From::Index(index)), (CBV, 0, constants)];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        BREAK.set(Break::None);
        let gpu = state.native_bank_for_test(true, bank);
        assert!(gpu != 0 && gpu.is_multiple_of(256));
        if bytes == 0 {
            assert_eq!(gpu, zero_cb().unwrap().1);
        } else {
            let fed = crate::heapfeed::copy_holding(at, u64::from(bytes)).unwrap();
            assert_eq!(gpu == fed.gpu(at), offset == 0 && bytes > PAST);
        }
        places.push((out, 2));
        expected.push([INSIDE, PAST].map(|at| if at < bytes { word(offset + u64::from(at)) } else { 0 }).to_vec());
    }
    assert_eq!(checks(&state), [checked(5)[0], u64::from(stride == 1)]);
    assert_eq!(state.native_tally().fallbacks(), 0);
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    println!("PASS SM 6.6 promoted CBV stride={stride}");
}


#[test]
fn pc_native_fixed_table_bank_checks_the_544_byte_logical_end() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_fixed_table_bank_checks_the_544_byte_logical_end";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const LAST: u32 = 540;
    const AT: u64 = 0x1000;
    let mut words = constants_code(false);
    let last = words.iter_mut().find(|word| **word == (125 << 25 | PAST)).unwrap();
    *last = 125 << 25 | LAST;
    let code = Box::leak(with_code(CS, &words).into_boxed_slice());
    let scene = larp_shader::emit::with_promo_cbv_uldc(false, || Dispatches::new(code, |fed| {
        let mut words = [0x7171_7171; 192];
        words[INSIDE as usize / 4] = 0x8181_8181;
        words[LAST as usize / 4] = 0x9191_9191;
        write_title(fed + AT, &words);
    }));
    let Some((mut scene, pipeline)) = scene else { return };
    let meta = pipeline.pc_meta().unwrap();
    let bank = meta.cbv_bank_sources.iter().position(|source| matches!(source, PcCbvBankSource::TableCbv { .. }))
        .expect("linked direct bank");
    assert!(meta.cbv_banks[bank].promotion.is_none());
    assert_eq!(meta.plan.bank_min[bank], 544);
    certify_below_outputs(scene.fed);
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for (step, bytes) in [543, 544, 545].into_iter().enumerate() {
        let at = scene.fed + AT;
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
        let constants = From::Held(slot(at, SLOT_CONSTANT, bytes, 0, scene.fed));
        let entries = [(UAV, WRITTEN_ENTRY, From::Index(index)), (CBV, 0, constants)];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        let fed = crate::heapfeed::copy_holding(at, u64::from(bytes)).unwrap();
        assert_eq!(state.native_bank_for_test(true, bank) == fed.gpu(at), bytes >= 544);
        places.push((out, 2));
        expected.push(vec![0x8181_8181, if bytes == 543 { 0x0091_9191 } else { 0x9191_9191 }]);
    }
    assert_eq!(checks(&state), checked(3));
    assert_eq!(state.native_tally().fallbacks(), 0);
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
}


#[test]
fn pc_native_published_exact_z1_buffer_is_reused_across_draws_and_lists() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_published_exact_z1_buffer_is_reused_across_draws_and_lists";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const AT: u64 = 0x1000;
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        let mut words = [0xa1a1_a1a1; 128];
        words[INSIDE as usize / 4] = 0xb2b2_b2b2;
        write_title(fed + AT, &words);
    }) else { return };
    let mut pipeline = compute_pipeline(code);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let read = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::RawBuffer)).unwrap();
    meta.plan.raw_srv_zero_tail[read] = true;
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));

    let address = scene.fed + AT;
    scene.world.buffer(scene.world.handle(LISTED), false, address, SHORT / 4, UINT);
    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    let owner = crate::heapfeed::copy_holding(address, u64::from(SHORT)).unwrap();
    let exact = pc.exact_raw_srv(owner, address, u64::from(SHORT));
    let record = identity_of(record_at(&scene.world, LISTED));
    // Exercise the published binding contract while Wine emits its checked G1
    // instruction sequence. The exact SRV is prepared before recording.
    let generation = pc.published().checked_generation(LISTED).unwrap();
    pc.published().learn_raw(LISTED, record, generation, exact);
    let (id, bias) = exact.at(false).unwrap();
    assert_eq!(bias, 0);
    assert_ne!(id, LISTED);

    let mut places = Vec::new();
    for nth in 0..2 {
        let (list, mut state) = scene.list();
        for step in 0..3 {
            let out = scene.fed + OUT_AT + OUT_STEP * (3 * nth + step);
            let index = 20 + (3 * nth + step) as u32;
            scene.world.buffer(scene.world.handle(index), true, out, 8, Elements::Raw);
            scene.dispatch(&list, &mut state, pipeline,
                (2, &[(SRV, 0, From::Index(LISTED)), (UAV, WRITTEN_ENTRY, From::Index(index))]), Runs::default());
            places.push((out, 2));
        }
        assert_eq!(checks(&state), checked(3));
        assert_eq!(state.native_tally().fallbacks(), 0);
        let rec = state.pc.as_deref().unwrap();
        assert_eq!(rec.slots.raw_creates, 0);
        assert_eq!(rec.work[Z1_TRANSIENT_CREATES], 0);
        assert!(rec.work[Z1_PUBLISHED_EXACT] > 0);
        scene.run(list, state);
    }
    assert_eq!(stored(crate::host::host().unwrap(), &places), vec![vec![0xb2b2_b2b2, 0]; 6]);
}


#[test]
fn pc_raw_record_eviction_is_fence_retired_and_copied_record_cannot_alias() {
    let test = "draw::pc_pass::tests::native::settle::pc_raw_record_eviction_is_fence_retired_and_copied_record_cannot_alias";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, pipeline, inputs)) = compute_scene() else { return };
    let (list, mut state) = scene.list();
    let (entries, _) = compute_entries(&scene, &inputs[0], 0);
    let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
    assert_eq!(scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs), VERIFIED_FLUSH);
    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    let [copy, _neighbor] = owned_neighbors(62, [&[], &[]]);
    let address = copy.span().0;
    let distinct = |offset| pc.exact_raw_record_with_cap(&copy, address + offset, 4, 1).unwrap();
    let (first, bias, tag) = distinct(0);
    let owner = copy.id();
    let mut words = [VIEW_TAG, 1, 1, 0, 0, 0, 0, 0];
    words[3..].copy_from_slice(&crate::descriptor::raw_record_words(
        first, bias, owner, tag, crate::descriptor::EXACT_RAW_RECORD, pc.raw_identity(),
    ).unwrap());
    let mut foreign = words;
    foreign[3] ^= 1 << 24;
    assert!(Head::of_row(pc, 0, foreign).exact_raw(pc).is_none());
    let copied = Head::of_row(pc, 0, words);
    assert_eq!(copied.exact_raw(pc).map(|exact| exact.id), Some(first));
    let (second, _, _) = distinct(4);
    assert_ne!(first, second, "cannot overwrite a descriptor used by a live recording");
    assert!(copied.exact_raw(pc).is_none());
    assert_eq!(pc.pool().reclaim(&crate::pc_bindless::QueueFences::NONE).slots, 0);
    scene.run(list, state);
    assert_eq!(pc.pool().reclaim(&crate::pc_bindless::QueueFences::NONE).slots, 1);
    for step in 0..=256 {
        let (id, _, token) = distinct((step % 2) * 4);
        assert!(pc.shows_raw_record(id, token));
        assert!(copied.exact_raw(pc).is_none());
    }
    assert!(crate::descriptor::host::raw_record_counts()[2] > 0);
}

#[test]
fn pc_ring_exact_records_retire_with_their_page_and_keep_live_lists_safe() {
    use crate::pc_bindless::QueueFences;

    let test = "draw::pc_pass::tests::native::settle::pc_ring_exact_records_retire_with_their_page_and_keep_live_lists_safe";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(rig) = Rig::new() else { return };
    let pc = rig.identity();
    let [copy, neighbor] = owned_neighbors(62, [&[], &[]]);
    let address = copy.span().0;
    let page = std::sync::atomic::AtomicU64::new(0);
    let live = pc.pool().tracker().begin();
    let (id, bias, first_tag) = pc.exact_raw_for_page(&copy, address, 4, &page).unwrap();
    let (second, _, second_tag) = pc.exact_raw_for_page(&copy, address + 4, 4, &page).unwrap();
    let owner = copy.id();
    let mut words = [VIEW_TAG, 1, 1, 0, 0, 0, 0, 0];
    words[3..].copy_from_slice(&crate::descriptor::raw_record_words(
        id, bias, owner, first_tag, crate::descriptor::RING_RAW_RECORD, pc.raw_identity(),
    ).unwrap());
    let head = Head::of_row(pc, 0, words);
    assert!(head.exact_raw(pc).is_some_and(|exact| exact.id == id && exact.matches_owner(owner)));
    assert!(!head.exact_raw(pc).unwrap().matches_owner(neighbor.id()));
    assert!(pc.exact_raw_for_page(&copy, address - 4, 4, &page).is_none());
    assert!(pc.exact_raw_for_page(&copy, address + copy.span().1 - 4, 8, &page).is_none());
    assert_ne!(id, second);
    pc.retire_page_raw(page.swap(0, Ordering::AcqRel));
    assert!(head.exact_raw(pc).is_none());
    assert!(!pc.shows_raw_record(second, second_tag));
    assert_eq!(pc.pool().reclaim(&QueueFences::NONE).slots, 0);
    let submitted = QueueFences { gfx: 9, ..QueueFences::NONE };
    live.submit(submitted);
    assert_eq!(pc.pool().reclaim(&QueueFences::NONE).slots, 0);
    assert_eq!(pc.pool().reclaim(&submitted).slots, 2);
    let (next, _, tag) = pc.exact_raw_for_page(&copy, address, 4, &page).unwrap();
    assert_ne!((next, tag), (id, first_tag));
    assert!(pc.shows_raw_record(next, tag));
    assert!(head.exact_raw(pc).is_none());
    pc.retire_page_raw(page.swap(0, Ordering::AcqRel));
    let writers = std::sync::Barrier::new(4);
    let write = || {
        writers.wait();
        std::array::from_fn::<_, 16, _>(|i| pc.exact_raw_for_page(&copy, address + i as u64 * 4, 4, &page).unwrap())
    };
    let records = std::thread::scope(|scope| {
        std::array::from_fn::<_, 4, _>(|_| scope.spawn(write)).map(|job| job.join().unwrap())
    });
    assert!(records.iter().flatten().all(|&(id, _, tag)| pc.shows_raw_record(id, tag)));
    pc.retire_page_raw(page.swap(0, Ordering::AcqRel));
    assert!(records.iter().flatten().all(|&(id, _, tag)| !pc.shows_raw_record(id, tag)));
}

#[test]
fn pc_native_evicted_exact_constant_reads_the_authoritative_copy() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_evicted_exact_constant_reads_the_authoritative_copy";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |_| {}) else { return };
    let mut pipeline = compute_pipeline(code);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.plan.raw_cbv_min.iter().position(|&min| min > PAST).expect("a raw constant binding");
    meta.plan.raw_srv_zero_tail[at] = true;
    let pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));

    let mut bytes = [0u32; 128];
    bytes[INSIDE as usize / 4] = 0x12ab_3456;
    bytes[PAST as usize / 4] = 0x78cd_90ef;
    let [copy, _neighbor] = owned_neighbors(61, [&bytes, &[]]);
    let address = copy.span().0;
    let len = 2 * SHORT;
    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    let (id, bias, tag) = pc.exact_raw_record_with_cap(&copy, address, u64::from(len), 1).unwrap();
    let epoch = pc.raw_identity();
    let From::Held(mut constants) = scene.constant(0, address, len) else { unreachable!() };
    let owner = copy.id();
    constants.0[3..].copy_from_slice(&crate::descriptor::raw_record_words(
        id, bias, owner, tag, crate::descriptor::EXACT_RAW_RECORD, epoch,
    ).unwrap());
    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    pc.exact_raw_record_with_cap(&copy, address + 16, 4, 1).unwrap();
    assert!(!pc.shows_raw_record(id, tag));
    let out = scene.fed + OUT_AT;
    scene.world.buffer(scene.world.handle(20), true, out, 8, Elements::Raw);

    let (list, mut state) = scene.list();
    scene.dispatch(&list, &mut state, pipeline,
        (2, &[(UAV, WRITTEN_ENTRY, From::Index(20)), (CBV, 0, From::Held(constants))]), Runs::default());
    assert_ne!(state.native_id_for_test(true, pipeline.pc_meta().unwrap().bindings[at].location), id);
    assert_eq!(state.pc.as_deref().unwrap().work[Z1_TRANSIENT_CREATES], 1);
    assert_eq!(pc_counts()[2], 0);
    assert_eq!(checks(&state), [1, 0]);
    assert_eq!(state.native_tally().fallbacks(), 0);
    assert!(!list.hold_copy(&copy));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, 2)]), vec![vec![0x12ab_3456, 0x78cd_90ef]]);
}

#[test]
fn pc_native_evicted_exact_record_falls_back_without_rejects_or_overread() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_evicted_exact_record_falls_back_without_rejects_or_overread";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let code = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        let mut words = [0xdead_beef; 256];
        words[INSIDE as usize / 4] = 0x1234_abcd;
        write_title(fed + 0x1000, &words);
    }) else { return };
    let mut pipeline = compute_pipeline(code);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::RawBuffer)).unwrap();
    meta.plan.raw_srv_zero_tail[at] = true;
    let location = meta.bindings[at].location;
    let pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));
    let address = scene.fed + 0x1000;
    let bytes = u64::from(SHORT);
    let fed = crate::heapfeed::copy_holding(address, bytes).unwrap();
    scene.world.buffer(scene.world.handle(PASS_RING), false, address, SHORT / 4, UINT);
    let mut record = record_at(&scene.world, PASS_RING);
    fn identity(world: &TitleWorld) -> &IdentityHeap { world.heap.host().and_then(HostHeap::identity).unwrap() }
    let pc = identity(&scene.world);
    let (id, bias, tag) = pc.exact_raw_record_with_cap(fed, address, bytes, 1).unwrap();
    record.0[3..].copy_from_slice(&crate::descriptor::raw_record_words(
        id, bias, fed.id(), tag, crate::descriptor::EXACT_RAW_RECORD, pc.raw_identity(),
    ).unwrap());
    let mut places = Vec::new();
    for step in 0..2 {
        let out = scene.fed + OUT_AT + step * OUT_STEP;
        scene.world.buffer(scene.world.handle(20), true, out, 8, Elements::Raw);
        let (list, mut state) = scene.list();
        scene.dispatch(&list, &mut state, pipeline,
            (2, &[(SRV, 0, From::Held(record)), (UAV, WRITTEN_ENTRY, From::Index(20))]), Runs::default());
        let emitted = state.native_id_for_test(true, location);
        assert_eq!(reasons(&state), vec![]);
        if step == 0 {
            assert_eq!(emitted, id);
            let pc = identity(&scene.world);
            for n in 0..=767 {
                let (next, _, _) = pc.exact_raw_record_with_cap(fed, address + 0x200 + 16 * (n % 2), bytes, 1).unwrap();
                assert_ne!(next, id, "live slot reissued at eviction {n}");
            }
            assert!(!pc.shows_raw_record(id, tag));
            assert!(state.bind(&list, pipeline, true));
            assert_eq!(state.native_id_for_test(true, location), id);
            assert_eq!(checks(&state), [2, 0]);
        } else {
            assert_ne!(emitted, id);
            assert_eq!(state.pc.as_deref().unwrap().work[Z1_TRANSIENT_CREATES], 1);
            assert_eq!(checks(&state), [1, 0]);
        }
        assert_eq!(state.native_tally().fallbacks(), 0);
        scene.run(list, state);
        places.push((out, 2));
    }
    assert_eq!(pc_counts()[2], 0);
    assert_eq!(stored(crate::host::host().unwrap(), &places), vec![vec![0x1234_abcd, 0]; 2]);
    println!("PASS evicted exact record rejects=0 verify_mismatches=0");
}

const STATIC_INPUT: u64 = 0x1000;

fn static_table_scene() -> Option<(Dispatches, &'static HostPipeline)> {
    use larp_shader_abi::pc::{PC_STATIC_VIEW_COUNT, PC_STATIC_VIEW_SRVS};
    let code: &'static [u8] = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let (scene, _) = Dispatches::new(code, |fed| {
        for (step, word) in [17, 25, 33].into_iter().enumerate() {
            write_title(fed + STATIC_INPUT + 0x100 * step as u64, &[word]);
        }
    })?;
    let host = crate::host::host().unwrap();
    let mut pipeline = compute_pipeline(code);
    const SOURCE: &str = "Buffer<uint> src : register(t0, space4);
         Texture2D<float> hole : register(t45, space4);
         RWBuffer<uint> dst : register(u10, space4);
         [numthreads(1,1,1)] void main() { dst[0] = src[0] + uint(hole.Load(int3(0,0,0))); }";
    // The offline DXC gate supplies this same fixture compiled at SM 6.6.
    // Keep ordinary test runs independent of DXC availability.
    let shader = match std::fs::read("pc-static-table-readback.dxil") {
        Ok(shader) => {
            let audit = crate::pipeline::pc_root::verify_pc_dxil_bindings_abi(&shader).unwrap();
            assert_eq!((audit.shader_model_major, audit.shader_model_minor), (6, 6));
            assert_eq!(audit.bindings.iter().filter(|b| b.space == 4).count(), 3);
            println!("PASS SM 6.6 static table readback fixture loaded");
            shader
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => crate::host::compile(
            SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"),
        ).unwrap(),
        Err(error) => panic!("could not load static table fixture: {error}"),
    };
    use windows::Win32::Graphics::Direct3D12::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&pipeline.root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
        ..Default::default()
    };
    pipeline.pso = unsafe { host.device.CreateComputePipelineState(&desc) }.unwrap();
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let mut slots = [None; PC_STATIC_VIEW_COUNT];
    let srv = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::RawBuffer)).unwrap();
    let uav = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::UavRawBuffer)).unwrap();
    slots[0] = Some((srv, ViewKind::TypedBufferUint));
    slots[PC_STATIC_VIEW_SRVS as usize + 10] = Some((uav, ViewKind::UavTypedBufferUint));
    meta.plan.static_table = Some(Box::new(crate::pipeline::pc_root::PcStaticTablePlan { slots }));
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));
    Some((scene, pipeline))
}

#[test]
fn pc_native_static_table_copies_changed_sources_and_keeps_old_slices_live() {
    let test = "draw::pc_pass::tests::native::settle::pc_native_static_table_copies_changed_sources_and_keeps_old_slices_live";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, pipeline)) = static_table_scene() else { return };
    let host = crate::host::host().unwrap();
    let (list, mut state) = scene.list();
    let mut old = None;
    let mut places = Vec::new();
    for step in 0..2 {
        let from = scene.fed + STATIC_INPUT + 0x100 * step;
        let out = scene.fed + OUT_AT + OUT_STEP * step;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(LISTED), false, from, 4, UINT);
        scene.world.buffer(scene.world.handle(index), true, out, 4, UINT);
        let entries = [(SRV, 0, From::Index(LISTED)), (UAV, WRITTEN_ENTRY, From::Index(index))];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        let slice = state.native_static_slice_for_test(pipeline.pc_meta().unwrap()).unwrap();
        assert_ne!(old, Some(slice));
        old = Some(slice);

        if step == 1 {
            BREAK.set(Break::StaticTable);
        }
        assert!(state.bind(&list, pipeline, true));
        BREAK.set(Break::None);
        assert_eq!(state.native_static_slice_for_test(pipeline.pc_meta().unwrap()), Some(slice));
        places.push((out, 1));
    }
    assert_eq!(checks(&state), [4, 1]);
    assert_eq!(state.native_tally().fallbacks(), 0);
    scene.run(list, state);
    assert_eq!(stored(host, &places), vec![vec![17], vec![25]]);
}

#[test]
fn pc_static_table_retries_revision_and_draws_legacy_or_counts_a_reject() {
    let test = "draw::pc_pass::tests::native::settle::pc_static_table_retries_revision_and_draws_legacy_or_counts_a_reject";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, pipeline)) = static_table_scene() else { return };
    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    let first = pc.alloc_static_slice().unwrap().start();
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    for (step, fault) in [Break::StaticRevisionOnce, Break::StaticRefusal, Break::None].into_iter().enumerate() {
        let from = scene.fed + STATIC_INPUT + 0x100 * step as u64;
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let index = 20 + step as u32;
        scene.world.buffer(scene.world.handle(LISTED), false, from, 4, UINT);
        scene.world.buffer(scene.world.handle(index), true, out, 4, UINT);
        let source = if step == 2 {
            From::Held(slot(from, TYPED_FORMAT | (4 << SLOT_TEXEL_SHIFT), 16, 0, scene.fed))
        } else {
            From::Index(LISTED)
        };
        let entries = [(SRV, 0, source), (UAV, WRITTEN_ENTRY, From::Index(index))];
        BREAK.set(fault);
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        if step == 0 {
            assert_eq!(BREAK.get(), Break::None, "the revision changed during the first copy");
            assert_eq!(state.native_static_slice_for_test(pipeline.pc_meta().unwrap()), Some(first), "the retry reused the discarded slice");
            assert_eq!(counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks]), [1, 0]);
        }
        BREAK.set(Break::None);
        places.push((out, 1));
    }
    assert_eq!(counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks]), [1, 2]);
    assert_eq!(state.pc.as_deref().unwrap().counts, [3, 0, 0]);
    BREAK.set(Break::MissingStaticSlice);
    assert!(!state.bind(&list, pipeline, true));
    BREAK.set(Break::None);
    assert_eq!(state.pc.as_deref().unwrap().counts, [3, 0, 1]);

    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), vec![vec![17], vec![25], vec![33]]);
}

#[test]
fn pc_list_slices_take_new_views_every_frame_without_evictions_locks_or_allocations() {
    use crate::pc_bindless::QueueFences;

    let test = "draw::pc_pass::tests::native::settle::pc_list_slices_take_new_views_every_frame_without_evictions_locks_or_allocations";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const SLICES: u64 = 255;
    let Some(rig) = Rig::new() else { return };
    let pc = rig.identity();
    let fed = crate::heapfeed::copy_holding(rig.fed, 8 * SLICES + 64).unwrap();
    let counts = || (crate::descriptor::host::exact_producer_counts(), crate::descriptor::host::raw_record_counts());
    let heads = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let frame = |n: u64| {
        let head = &heads[n as usize & 1];
        pc.retire_page_raw(head.swap(0, Ordering::AcqRel));
        pc.pool().reclaim(&QueueFences::NONE);
        crate::pacing::counting::allocations(|| for slice in 0..SLICES {
            let address = rig.fed + 4 * (n % 8) + 8 * slice;
            let (id, _, tag) = pc.exact_raw_for_page(fed, address, 16, head).unwrap();
            assert!(pc.shows_raw_record(id, tag));
        }).1
    };
    let locked = pc.with_records_locked(fed, || {
        (0..8).for_each(|n| { frame(n); });
        let before = counts();
        (before, (8..72).map(frame).sum::<u64>())
    });
    let ([paged, stable], records) = locked.0;
    assert_eq!(counts(), ([paged + 64 * SLICES, stable], records));
    assert_eq!(locked.1, 0);
    for head in &heads {
        pc.retire_page_raw(head.swap(0, Ordering::AcqRel));
    }
}

#[test]
fn pc_fixed_ranges_keep_one_pinned_view_that_needs_no_lock_and_is_never_evicted() {
    let test = "draw::pc_pass::tests::native::settle::pc_fixed_ranges_keep_one_pinned_view_that_needs_no_lock_and_is_never_evicted";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const POOLS: u64 = 24;
    const BYTES: u64 = 20;
    let Some(rig) = Rig::new() else { return };
    let pc = rig.identity();
    let fed = crate::heapfeed::copy_holding(rig.fed, TITLE_BUFFER_BYTES).unwrap();
    let show = |address, bytes| pc.exact_raw_record_with_cap(fed, address, bytes, 2).unwrap();
    let pool = |n: u64| rig.fed + 32 * n;
    let creates = || crate::descriptor::host::exact_producer_counts()[1];
    let evictions = || crate::descriptor::host::raw_record_counts()[1];

    let start = evictions();
    for n in 0..4 {
        show(pool(n), BYTES);
    }
    assert_eq!(evictions(), start + 2, "a range no source is known for is not pinned");

    crate::descriptor::use_range_sources(|_, bytes| if bytes == BYTES { 0 } else { 4 });
    let first: Vec<_> = (4..4 + POOLS).map(|n| show(pool(n), BYTES)).collect();
    let (made, evicted) = (creates(), evictions());
    assert_eq!(evicted, start + 2);
    let hits = crate::descriptor::host::stable_hits();
    let ((), allocations) = pc.with_records_locked(fed, || crate::pacing::counting::allocations(|| {
        for _ in 0..68 {
            for (n, pinned) in first.iter().enumerate() {
                assert_eq!(show(pool(4 + n as u64), BYTES), *pinned);
            }
        }
    }));
    assert_eq!((allocations, creates()), (0, made));
    assert_eq!(crate::descriptor::host::stable_hits(), [hits[0], hits[1] + 68 * POOLS]);

    for n in 0..32 {
        show(rig.fed + 16 * n, 12);
    }
    assert!(evictions() >= evicted + 30);
    for (n, &pinned) in first.iter().enumerate() {
        assert!(pc.shows_raw_record(pinned.0, pinned.2));
        assert_eq!(show(pool(4 + n as u64), BYTES), pinned);
    }
    assert_eq!(show(pool(4), BYTES - 4).0 == first[0].0, false);

    let many = (TITLE_BUFFER_BYTES / 4 - 8).min(1024);
    for n in 0..many {
        let (id, _, tag) = show(rig.fed + 4 * n, BYTES);
        assert!(pc.shows_raw_record(id, tag), "a full table still gives a live view");
    }
    for (n, &pinned) in first.iter().enumerate() {
        assert_eq!(show(pool(4 + n as u64), BYTES), pinned);
    }
}
