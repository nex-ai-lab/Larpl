use super::*;

fn select(rig: &mut Rig, pipeline: &'static HostPipeline) {
    rig.pipeline = pipeline;
    BOUND.set(Some(pipeline));
}

fn pack(rig: &Rig, list: &HostList, state: &mut State, rec: &mut PcRecorder, pipeline: &HostPipeline) -> Packet {
    let pass = Pass { pipeline, compute: pipeline.compute, meta: pipeline.pc_meta().unwrap(), ..rig.pass(list) };
    rec.begin(list, pass.pc);
    state.pack_native(rec, &pass).expect("native packet").expect("admitted")
}

#[test]
fn pc_native_shared_holds_survive_pipeline_and_publication_changes_until_list_exit() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_shared_holds_survive_pipeline_and_publication_changes_until_list_exit";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (a, b) = (rig.pipeline, fresh_pipeline());
    let compute = Box::leak(Box::new(compute_pipeline(CS)));
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let views = Views { typed: From::Index(UNFED), ..rig.views(0, 0) };
    rig.flush(&mut state, &views);
    pack(&rig, &list, &mut state, &mut rec, a);
    assert_eq!(state.native_holds(UNFED), (true, true));
    pack(&rig, &list, &mut state, &mut rec, b);
    assert!(rec.work[COPY_CONFIRMED] > 0);
    let entries = [
        (SRV, 1, From::Index(TYPED[0])), (SRV, 2, From::Index(STRIDED)),
        (UAV, 3, From::Index(out_index(9))), (CBV, 0, From::Held(rig.constants)),
    ];
    BOUND.set(Some(compute));
    let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
    rig.title.flush(&rig.world, &mut state, true, [Some((2, &entries)), None, None, None], runs);
    rig.identity().published().touch();
    pack(&rig, &list, &mut state, &mut rec, compute);
    assert_eq!(state.native_holds(UNFED), (true, true));
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(3)));
    list.close();

    let (next, _) = rig.list();
    select(&mut rig, a);
    rig.flush(&mut state, &rig.views(0, 0));
    pack(&rig, &next, &mut state, &mut rec, a);
    assert_eq!(state.native_holds(UNFED), (false, false));
    rig.flush(&mut state, &views);
    pack(&rig, &next, &mut state, &mut rec, a);
    assert_eq!(state.native_holds(UNFED), (true, true));
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(2)));
    state.clear();
    assert_eq!(state.native_holds(UNFED), (false, false));
    next.close();
}

pub(super) fn texture_pipeline(mut pipeline: HostPipeline, slot: u8, entry: u32, kind: ViewKind) -> &'static HostPipeline {
    let read = read_at(&pipeline, slot, entry);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.plan.binding_reads.iter().position(|&index| index == read as u32).unwrap();
    meta.routes[at].1 = Some(kind);
    if slot == 0 {
        remap_test_tables(&mut pipeline, |slot| slot + 2);
    }
    Box::leak(Box::new(pipeline))
}

#[test]
fn pc_native_shared_texture_transitions_across_graphics_pipelines() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_shared_texture_transitions_across_graphics_pipelines";
    if !relayed(test, &[&VERIFIED, &STAGED]) {
        transition(false);
    }
}

#[test]
fn pc_native_shared_texture_transitions_across_lanes() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_shared_texture_transitions_across_lanes";
    if !relayed(test, &[&VERIFIED, &STAGED]) {
        transition(true);
    }
}

const READ: u32 = 0x40 | 0x80;
const WRITE: u32 = 0x8;
const SRV_INDEX: u32 = 5;
const UAV_INDEX: u32 = 6;

fn texture_resting(resource: usize, rest: u32) -> (crate::object::This, Arc<crate::resource::HostTexture>) {
    let device = &crate::host::host().unwrap().device;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 8, Height: 8, DepthOrArraySize: 1, MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut texture = None;
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATES(rest as i32), None, &mut texture)
    }.unwrap();
    let object = crate::resource::owned_uav_for_test(title_buffer(resource), texture.unwrap(), rest);
    (object, crate::resource::host_copy(object).unwrap())
}

fn show_texture(rig: &Rig, object: crate::object::This) {
    let srv = [DXGI_FORMAT_R32_UINT.0 as u32, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null(), object, &srv, rig.world.handle(SRV_INDEX));
}

fn transition(compute: bool) {
    use crate::host::LAST_OWN_BARRIER;
    let mut rig = Rig::new().unwrap();
    let device = &crate::host::host().unwrap().device;
    let (object, copy) = texture_resting(4, READ);
    let uav = [DXGI_FORMAT_R32_UINT.0 as u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    let null = std::ptr::null();
    show_texture(&rig, object);
    crate::descriptor::create_uav(null, object, null, &uav, rig.world.handle(UAV_INDEX));
    let a = texture_pipeline(graphics_pipeline(MATERIAL_PS), 1, 0, ViewKind::Tex2D);
    let (list, mut state) = rig.list();
    let [pass, material] = Rig::tables(&Views { typed: From::Index(SRV_INDEX), ..rig.views(0, 0) });
    select(&mut rig, a);
    let b = if compute {
        let b = texture_pipeline(compute_pipeline(CS), 2, 3, ViewKind::UavTex2D);
        rig.title.flush(&rig.world, &mut state, false, [Some((0, &pass)), Some((1, &material)), None, None], Runs::default());
        let entries = [
            (SRV, 1, From::Index(TYPED[0])), (SRV, 2, From::Index(STRIDED)),
            (UAV, 3, From::Index(UAV_INDEX)), (CBV, 0, From::Held(rig.constants)),
        ];
        BOUND.set(Some(b));
        let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
        rig.title.flush(&rig.world, &mut state, true, [Some((2, &entries)), None, None, None], runs);
        b
    } else {
        let [mut writer, other] = Rig::tables(&rig.views(0, 1));
        writer[1].2 = From::Index(UAV_INDEX);
        rig.title.flush(&rig.world, &mut state, false, [
            Some((0, &pass)), Some((1, &material)), Some((2, &writer)), Some((3, &other)),
        ], Runs::default());
        texture_pipeline(graphics_pipeline(MATERIAL_PS), 0, 2, ViewKind::UavTex2D)
    };
    let mut rec = PcRecorder::default();
    let first = pack(&rig, &list, &mut state, &mut rec, a);
    assert!(state.native_holds(SRV_INDEX).0, "A must actually establish a dense read hold");
    let before = list.texture_writes();
    let expected = |from, to| Some((list.id(), Arc::as_ptr(&copy) as usize, from, to));
    LAST_OWN_BARRIER.set(None);
    pack(&rig, &list, &mut state, &mut rec, b);
    assert_eq!(LAST_OWN_BARRIER.take(), expected(READ, WRITE));
    assert_eq!(list.texture_writes(), before + 1);

    let cpu = heap_of(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
    let index = rig.identity().pool().title_view(UAV_INDEX, ViewKind::UavTex2D).unwrap().index();
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: rig.identity().gpu_handle(index) };
    unsafe {
        let handle = cpu.GetCPUDescriptorHandleForHeapStart();
        device.CreateUnorderedAccessView(&copy.texture, None, None, handle);
        list.list().SetDescriptorHeaps(&[Some(rig.identity().heap.clone())]);
        list.list().ClearUnorderedAccessViewUint(gpu, handle, &copy.texture, &[0x1234; 4], &[]);
    }
    let returned = pack(&rig, &list, &mut state, &mut rec, a);
    if compute {
        assert_eq!(returned, first);
    }
    assert_eq!(LAST_OWN_BARRIER.take(), expected(WRITE, READ));
    assert!(state.native_holds(SRV_INDEX).0);
    assert_eq!(counted(&state, &[Count::PipelineKey, Count::CleanReuses]), if compute { [0, 1] } else { [2, 0] });
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(3)));
    rig.run(list, state);
    crate::host::test_finish_in_flight(crate::host::started());
    crate::resource::release_paging_test_texture(object);
}

#[test]
fn pc_native_table_reads_are_asked_before_root_stores_held_ahead_of_them() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_table_reads_are_asked_before_root_stores_held_ahead_of_them";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, _) = rig.list();
    let mut rec = PcRecorder::default();
    rec.begin(&list, rig.identity());
    let read = rig.world.memory + 0x100;
    let copy = crate::shadow::find(read, 0x40).expect("a mirrored copy outside the fed heap");
    let (table, root) = ((read, 0x40), (read + 0x20, 0x40));
    let before = list.copy_steps_for_test().len();
    crate::draw::pc_pass::native::ask_a_table_read_held_after_a_root_store(&rig.pass(&list), &mut rec.slots, &copy, [table, root]);
    let place = |(address, len): (u64, u64)| (address as usize, len as usize);
    let ((table, table_len), (root, root_len)) = (place(table), place(root));
    assert_eq!(list.copy_steps_for_test()[before..], [(false, table, table_len), (false, root, root_len), (true, root, root_len)]);
    list.close();
}

fn moving_roots(uav: bool) -> &'static HostPipeline {
    with_moving_root(graphics_pipeline(MATERIAL_PS), if uav {
        (PcBindingSourceDesc::RootDescriptor { slot: 2, is_uav: true }, Some(ViewKind::UavRawBuffer))
    } else {
        (PcBindingSourceDesc::DemotedRootCbv { slot: 2 }, Some(ViewKind::RawBuffer))
    })
}

pub(super) fn with_moving_root(
    mut pipeline: HostPipeline, route: (PcBindingSourceDesc, Option<ViewKind>),
) -> &'static HostPipeline {
    let read = read_at(&pipeline, 0, 1) as u32;
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.plan.binding_reads.iter().position(|&r| r == read).unwrap();
    assert!(meta.bindings[at].metadata.raw_bias.is_some());
    meta.routes[at] = route;
    meta.plan.raw_srv_zero_tail[at] = false;
    meta.plan.raw_srv_min[at] = 0;
    meta.plan.binding_reads[at] = PcPackPlan::NO_READ;
    assert!(meta.plan.loose.is_empty());
    meta.plan.loose = Box::new([at as u32]);
    remap_test_tables(&mut pipeline, |slot| slot ^ 1);
    assert!(pipeline.native_plan.partial);
    assert_eq!(pipeline.native_plan.reads_tables_mask, 3);
    Box::leak(Box::new(pipeline))
}

fn move_both(rig: &mut Rig, state: &mut State, output: usize, root: u64, size: u64) {
    let [pass, material] = Rig::tables(&Views { typed: From::Index(UNFED), ..rig.views(0, output) });
    let tables = [(output == 0).then_some((0, &material[..])), Some((1, &pass[..])), None, None];
    assert_ne!(rig.title.flush(&rig.world, state, false, tables, Runs::default()), REFUSED);
    state.set_view(false, 2, root, size);
}

#[test]
fn pc_native_combined_cbv_keeps_table_zero_and_rejects_shared_words() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_combined_cbv_keeps_table_zero_and_rejects_shared_words";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let a = moving_roots(false);
    select(&mut rig, a);
    let mut meta = a.pc_meta().unwrap().clone();
    let loose = meta.plan.loose[0] as usize;
    let table = a.native_plan.tables[0].bindings[0].0;
    for location in [
        PcBindingLocation::InlineRoot { dword: 1 },
        PcBindingLocation::PassIdBlock(larp_shader_abi::pc::PcPassBlockAddr::from_index(1).unwrap()),
        PcBindingLocation::MaterialRow { dword: 1 },
    ] {
        meta.bindings[table].location = location;
        meta.bindings[loose].metadata.raw_bias = Some(location);
        assert!(!crate::pipeline::native_plan::NativePlan::new(&meta).partial);
    }
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let fed = rig.fed;
    move_both(&mut rig, &mut state, 0, fed + BLOCKS_AT[0], 16);
    let first = pack(&rig, &list, &mut state, &mut rec, a);
    let spans = state.group_spans(0);
    assert!(!spans.is_empty() && state.native_holds(UNFED).0);
    let bias = a.pc_meta().unwrap().bindings[loose].metadata.raw_bias.unwrap();
    let old = state.native_id_for_test(false, bias);
    move_both(&mut rig, &mut state, 1, fed + BLOCKS_AT[1], 16);
    let second = pack(&rig, &list, &mut state, &mut rec, a);
    assert_ne!(state.native_id_for_test(false, bias), old);
    assert_eq!(first.material_va, second.material_va);
    assert_eq!(state.group_spans(0), spans);
    assert!(state.native_holds(UNFED).0);
    assert_eq!(rec.work[COPY_CONFIRMED], 0);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(2)));
    assert_eq!(counted(&state, &[Count::PartialTableReuses, Count::PartialWithLooseReuses]), [1, 1]);
    list.close();
}

#[test]
fn pc_native_combined_uav_declares_both_groups() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_combined_uav_declares_both_groups";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let a = moving_roots(true);
    select(&mut rig, a);
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let fed = rig.fed;
    for step in 0..2 {
        move_both(&mut rig, &mut state, step, out_at(fed, 10 + step), 16);
        pack(&rig, &list, &mut state, &mut rec, a);
        assert_eq!(state.group_spans(crate::pipeline::native_plan::LOOSE as u8), [(out_at(fed, 10 + step), 1)]);
    }
    let expected = [0, 1, 10, 11].map(|i| {
        let start = out_at(fed, i) as usize;
        (start, start + if i < 10 { 4 * RESULTS } else { 16 })
    });
    assert_eq!(tracked.tracked_spans(fed as usize, (fed + TITLE_BUFFER_BYTES) as usize), expected);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(2)));
    assert_eq!(counted(&state, &[Count::StoreSpans, Count::PartialWithLooseReuses]), [4, 1]);
    list.close();
}

#[test]
fn pc_native_combined_failed_loose_cannot_emit_or_declare() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_combined_failed_loose_cannot_emit_or_declare";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let a = moving_roots(true);
    select(&mut rig, a);
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let fed = rig.fed;
    let stores = || tracked.tracked_spans(fed as usize, (fed + TITLE_BUFFER_BYTES) as usize);
    move_both(&mut rig, &mut state, 0, out_at(fed, 10), 16);
    pack(&rig, &list, &mut state, &mut rec, a);
    let before = stores();
    move_both(&mut rig, &mut state, 1, out_at(fed, 11), 0);
    for _ in 0..2 {
        rec.begin(&list, rig.identity());
        assert_eq!(state.native_refusal_for_test(&mut rec, &rig.pass(&list)), Fallback::P3Store);
        state.assert_native_rollback();
        assert_eq!(stores(), before);
    }
    move_both(&mut rig, &mut state, 2, out_at(fed, 12), 16);
    let packet = pack(&rig, &list, &mut state, &mut rec, a);
    assert!(state.native_differences(&rec, &rig.pass(&list), &packet, &|_, _, _, _| false).is_empty());
    assert_eq!(stores().len(), 4);
    assert!(stores().iter().all(|&(start, _)| ![out_at(fed, 1), out_at(fed, 11)].contains(&(start as u64))));
    assert!(!state.group_spans(1).iter().any(|&(at, _)| at == out_at(fed, 1)));
    assert_eq!(checks(&state), checked(2));
    assert_eq!(counted(&state, &[Count::StoreSpans, Count::RasterAdmitted, Count::WholePartialFailed, Count::WholePlanIneligible]), [4, 2, 1, 1]);
    list.close();
}

#[test]
fn pc_native_combined_warmed_replans_are_allocation_free() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_combined_warmed_replans_are_allocation_free";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let a = moving_roots(false);
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let fed = rig.fed;
    select(&mut rig, a);
    move_both(&mut rig, &mut state, 0, fed + BLOCKS_AT[0], 16);
    pack(&rig, &list, &mut state, &mut rec, a);
    move_both(&mut rig, &mut state, 1, fed + BLOCKS_AT[1], 16);
    pack(&rig, &list, &mut state, &mut rec, a);
    let views = rig.identity().pool().stats();
    let raw = rec.slots.raw_creates;
    let held = std::ptr::from_ref(rig.identity()) as usize;
    let mut repeat = || {
        for i in 2..18 {
            move_both(&mut rig, &mut state, i, fed + STEP_BLOCKS + STEP * i as u64, 16);
            pack(&rig, &list, &mut state, &mut rec, a);
        }
    };
    if crate::perf_flags::pc_material_verify() {
        repeat();
    } else {
        let ((), allocations) = unblocked_by(
            move || unsafe { &*(held as *const IdentityHeap) }.hold_shared_locks(),
            || crate::pacing::counting::allocations(repeat),
        );
        assert_eq!(allocations, 0);
    }
    assert_eq!(rig.identity().pool().stats(), views);
    assert_eq!(rec.slots.raw_creates, raw);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(18)));
    assert_eq!(counted(&state, &[Count::PartialTableReuses, Count::PartialWithLooseReuses, Count::WholePartialFailed]), [17, 17, 0]);
    list.close();
}

const OTHER_SLOT: u32 = 5;
pub(super) const RESCUES: [Count; 7] = [
    Count::CleanReuses, Count::PartialTableReuses, Count::Revision, Count::WholeNotStanding,
    Count::RevisionRescuedClean, Count::RevisionRescuedPartial, Count::RevisionRealChange,
];

pub(super) fn overwrite_other(rig: &Rig) {
    let before = rig.identity().published().revision();
    rig.world.buffer(rig.world.handle(OTHER_SLOT), false, rig.fed + TYPED_AT[1], 16, UINT);
    rig.world.buffer(rig.world.handle(OTHER_SLOT), false, rig.fed + TYPED_AT[2], 16, UINT);
    assert!(rig.identity().published().revision() > before);
}

fn overwrite_strided(rig: &Rig, step: usize) {
    let (at, bytes) = rows(rig.fed, step);
    rig.world.buffer(rig.world.handle(STRIDED), false, at, bytes / TITLE_STRIDE, Elements::Structured { stride: TITLE_STRIDE });
}

fn outs(rig: &Rig, words: &[[u32; 4]]) {
    let host = crate::host::host().unwrap();
    let places: Vec<_> = (0..words.len()).map(|out| (out_at(rig.fed, out), RESULTS)).collect();
    let expected: Vec<_> = words.iter().map(|&[typed, strided, block, raw]| {
        vec![typed + 1, strided, block, raw, EnginePass::DIRECT, EnginePass::BYTES]
    }).collect();
    assert_eq!(stored(host, &places), expected);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
}

#[test]
fn pc_native_packets_outlive_changes_to_slots_they_do_not_read() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_packets_outlive_changes_to_slots_they_do_not_read";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    let views = |rig: &Rig, out| Views { typed: From::Index(UNFED), ..rig.views(0, out) };
    let first = views(&rig, 0);
    rig.draw(&list, &mut state, &first);
    assert_eq!(counted(&state, &RESCUES), [0; 7]);
    overwrite_other(&rig);
    rig.draw(&list, &mut state, &first);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0]);
    rig.draw(&list, &mut state, &first);
    assert_eq!(counted(&state, &RESCUES), [2, 0, 0, 0, 1, 0, 0], "the revision is taken once");
    for out in 1..3 {
        overwrite_other(&rig);
        let next = views(&rig, out);
        rig.draw(&list, &mut state, &next);
        assert_eq!(counted(&state, &RESCUES), [2, out as u64, 0, 0, 1, out as u64, 0]);
    }
    let last = views(&rig, 2);
    rig.draw(&list, &mut state, &last);
    assert_eq!(counted(&state, &RESCUES), [3, 2, 0, 0, 1, 2, 0]);
    assert!(state.native_holds(UNFED).0);
    assert_eq!(counted(&state, &[Count::HoldsRenewed]), [0], "no read is asked for again");
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(6)));
    rig.run(list, state);
    outs(&rig, &[[UNFED_WORD, STRIDED_WORD, BLOCKS[0], EnginePass::RAW]; 3]);
}

#[test]
fn pc_native_packets_follow_a_slot_written_over_under_a_table_that_stands() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_packets_follow_a_slot_written_over_under_a_table_that_stands";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    let views = rig.views(0, 0);
    rig.draw(&list, &mut state, &views);
    let old = state.native_record_words(false);

    overwrite_strided(&rig, 0);
    let views = rig.views(0, 1);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 0, 0, 1, 0, 0, 1], "the other table moved and this one names a new view");
    let new = state.native_record_words(false);
    assert_ne!(new, old);

    rig.world.buffer(rig.world.handle(RAW), false, rig.fed + BLOCKS_AT[1], 4, Elements::Raw);
    let views = rig.views(0, 2);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 1, 0, 1, 0, 1, 1], "a slot of the table that moved is read again with it");
    assert_eq!(state.native_record_words(false), new);

    overwrite_strided(&rig, 1);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 1, 1, 1, 0, 1, 2], "no table moved");
    assert_ne!(state.native_record_words(false), new);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(4)));
    rig.run(list, state);
    let words = |strided, raw| [TYPED_WORDS[0], strided, BLOCKS[0], raw];
    outs(&rig, &[
        words(STRIDED_WORD, EnginePass::RAW), words(row_word(0), EnginePass::RAW),
        words(row_word(1), BLOCKS[1]),
    ]);
}

#[test]
fn pc_native_packets_see_a_view_written_into_a_slot_that_named_none() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_packets_see_a_view_written_into_a_slot_that_named_none";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const EMPTY: u32 = 6;
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    assert_eq!(identity_of(record_at(&rig.world, EMPTY)), 0);
    assert_eq!(rig.identity().published().generation(EMPTY), 0);
    let views = Views { raw: From::Index(EMPTY), ..rig.views(0, 0) };
    rig.draw(&list, &mut state, &views);
    let (cap, gens) = state.native_point_generations(false).unwrap();
    assert!(cap >= 128);
    assert_eq!(gens[read_at(rig.pipeline, 0, 1)], 0, "generation 0 is valid, never a missing sentinel");
    overwrite_other(&rig);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0], "still none");

    rig.world.buffer(rig.world.handle(EMPTY), false, rig.fed + RAW_AT, 4, Elements::Raw);
    overwrite_other(&rig);
    let views = Views { typed: From::Index(TYPED[1]), ..views };
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 1, 1, 0, 1]);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(3)));
    rig.run(list, state);
    outs(&rig, &[[TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0], EnginePass::RAW]]);
}

#[test]
fn pc_native_rescued_packets_allocate_nothing() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_rescued_packets_allocate_nothing";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let a = rig.pipeline;
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    for out in 0..2 {
        let views = rig.views(0, out);
        rig.flush(&mut state, &views);
        pack(&rig, &list, &mut state, &mut rec, a);
    }
    let mut packed = |rig: &Rig, state: &mut State| {
        let ((), allocations) = crate::pacing::counting::allocations(|| { pack(rig, &list, state, &mut rec, a); });
        assert!(allocations == 0 || crate::perf_flags::pc_material_verify(), "{allocations}");
    };
    for out in 2..6 {
        overwrite_other(&rig);
        packed(&rig, &mut state);
        overwrite_other(&rig);
        let views = rig.views(0, out);
        rig.flush(&mut state, &views);
        packed(&rig, &mut state);
    }
    assert_eq!(counted(&state, &RESCUES), [4, 5, 0, 0, 4, 4, 0]);
    list.close();
}

#[test]
fn pc_native_read_holds_end_when_their_slot_is_written_over_in_place() {
    use crate::host::LAST_OWN_BARRIER;
    let test = "draw::pc_pass::tests::native::shared::pc_native_read_holds_end_when_their_slot_is_written_over_in_place";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let textures = [(4, READ), (5, WRITE), (6, WRITE)].map(|(resource, rest)| texture_resting(resource, rest));
    show_texture(&rig, textures[0].0);
    let pipelines = [(); 2].map(|()| texture_pipeline(graphics_pipeline(MATERIAL_PS), 1, 0, ViewKind::Tex2D));
    select(&mut rig, pipelines[0]);
    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let [pass, material] = Rig::tables(&Views { typed: From::Index(SRV_INDEX), ..rig.views(0, 0) });
    rig.title.flush(&rig.world, &mut state, false, [Some((0, &pass)), Some((1, &material)), None, None], Runs::default());
    pack(&rig, &list, &mut state, &mut rec, pipelines[0]);
    assert!(state.native_holds(SRV_INDEX).0);
    for (nth, (pipeline, (object, copy))) in pipelines.into_iter().zip(&textures[1..]).enumerate() {
        let stamps = rec.stamps;
        show_texture(&rig, *object);
        LAST_OWN_BARRIER.set(None);
        select(&mut rig, pipeline);
        rec.begin(&list, rig.identity());
        assert!(rec.stamps == stamps, "nothing but the slot's own publication tells of the new view");
        pack(&rig, &list, &mut state, &mut rec, pipeline);
        assert_eq!(LAST_OWN_BARRIER.take(), Some((list.id(), Arc::as_ptr(copy) as usize, WRITE, READ)));
        assert_eq!(counted(&state, &[Count::HoldsRenewed]), [nth as u64 + 1]);
        pack(&rig, &list, &mut state, &mut rec, pipeline);
        assert_eq!(LAST_OWN_BARRIER.take(), None);
        assert_eq!(counted(&state, &[Count::HoldsRenewed]), [nth as u64 + 1], "the new view is held in its turn");
    }
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(5)));
    rig.run(list, state);
    crate::host::test_finish_in_flight(crate::host::started());
    for (object, _) in textures {
        crate::resource::release_paging_test_texture(object);
    }
}

#[test]
fn pc_native_aliased_bindings_share_one_capture_and_rescue_whole_and_partial() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_aliased_bindings_share_one_capture_and_rescue_whole_and_partial";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let mut pipeline = graphics_pipeline(MATERIAL_PS);
    let read = read_at(&pipeline, 1, 1) as u32;
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let first = meta.plan.binding_reads.iter().position(|&r| r == read).unwrap();
    let extra_dword = meta.pass_block_dwords;
    meta.pass_block_dwords += 1;
    meta.pass_block_rows = meta.pass_block_dwords.div_ceil(4);
    let mut dup = meta.bindings[first].clone();
    dup.location = PcBindingLocation::PassIdBlock(larp_shader_abi::pc::PcPassBlockAddr::from_index(extra_dword).unwrap());
    dup.metadata = larp_shader_abi::pc::PcBindingMetadata::EMPTY;
    meta.bindings.push(dup);
    let mut routes = meta.routes.to_vec();
    routes.push(meta.routes[first]);
    meta.routes = routes.into();
    let mut binding_reads = meta.plan.binding_reads.to_vec();
    binding_reads.push(read);
    meta.plan.binding_reads = binding_reads.into();
    let mut ranks = meta.plan.material_ranks.to_vec();
    ranks.push(crate::pipeline::pc_root::PcPackPlan::NO_READ);
    meta.plan.material_ranks = ranks.into();
    for list in [&mut meta.plan.raw_cbv_min, &mut meta.plan.raw_srv_min] {
        let mut v = list.to_vec();
        v.push(0);
        *list = v.into();
    }
    for list in [&mut meta.plan.raw_srv_zero_tail, &mut meta.plan.raw_cbv_fixed] {
        let mut v = list.to_vec();
        v.push(false);
        *list = v.into();
    }
    pipeline.native_plan = crate::pipeline::native_plan::NativePlan::new(meta);
    assert!(pipeline.native_plan.partial);
    let dup_at = meta.bindings.len() - 1;
    assert!(pipeline.native_plan.binding_captures[first]);
    assert!(!pipeline.native_plan.binding_captures[dup_at]);
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    select(&mut rig, pipeline);

    let (list, mut state) = rig.list();
    let mut rec = PcRecorder::default();
    let first_views = rig.views(0, 0);
    rig.flush(&mut state, &first_views);
    pack(&rig, &list, &mut state, &mut rec, pipeline);
    overwrite_other(&rig);
    pack(&rig, &list, &mut state, &mut rec, pipeline);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0], "aliased read rescues clean");

    overwrite_other(&rig);
    let next_views = rig.views(0, 1);
    rig.flush(&mut state, &next_views);
    pack(&rig, &list, &mut state, &mut rec, pipeline);
    assert_eq!(counted(&state, &RESCUES), [1, 1, 0, 0, 1, 1, 0], "aliased read rescues partial");

    overwrite_strided(&rig, 0);
    pack(&rig, &list, &mut state, &mut rec, pipeline);
    assert_eq!(counted(&state, &RESCUES), [1, 1, 1, 0, 1, 1, 1], "overwrite of aliased slot invalidates");
    assert_eq!(reasons(&state), vec![]);
    list.close();
}

#[test]
fn pc_native_bank_only_cbv_rescues_and_invalidates_across_published_ended_and_fallback() {
    use crate::descriptor::{VIEW_TAG, view_slot_freeing};
    use crate::pc_bindless::emit::Fact;
    let test = "draw::pc_pass::tests::native::shared::pc_native_bank_only_cbv_rescues_and_invalidates_across_published_ended_and_fallback";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const TABLE_BASE: u32 = 40;
    const OTHER: u32 = 50;
    const LISTED_BYTES: u32 = 0x4010;
    const AT: [u64; 2] = [0x1000, 0x1400];
    const INSIDE: u32 = 0x10;
    const PAST: u32 = 0x110;
    let word = |at: u64| 0x5200_0000 | at as u32;
    let code: &'static [u8] = Box::leak(with_code(CS, &super::settle::constants_code_for_test(false)).into_boxed_slice());
    let write = |fed: u64| {
        for at in AT {
            write_title(fed + at, &std::array::from_fn::<_, 0x100, _>(|i| word(at + 4 * i as u64)));
        }
    };
    let Some((mut scene, pipeline)) = Dispatches::new(code, write) else { return };
    let meta = pipeline.pc_meta().unwrap();
    let (bank, bank_read) = meta.plan.table_banks[0];
    assert!(pipeline.native_plan.bank_captures[bank], "bank-only CBV owns its read capture");
    assert!(!meta.plan.binding_reads.contains(&(bank_read as u32)));

    fn pc_of(world: &TitleWorld) -> &IdentityHeap { world.heap.host().and_then(HostHeap::identity).unwrap() }
    let bump_other = |scene: &Dispatches| {
        let pc = pc_of(&scene.world);
        let before = pc.published().revision();
        scene.world.buffer(scene.world.handle(OTHER), false, scene.fed + 0x2000, 16, UINT);
        scene.world.buffer(scene.world.handle(OTHER), false, scene.fed + 0x2100, 16, UINT);
        assert!(pc.published().revision() > before);
    };

    let (list, mut state) = scene.list();
    let dispatch_same = |list: &HostList, state: &mut State| {
        assert!(state.bind(list, pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
    };
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let out_at_step = |scene: &Dispatches, step: u32| scene.fed + OUT_AT + OUT_STEP * u64::from(step);

    let out0 = out_at_step(&scene, 0);
    scene.world.buffer(scene.world.handle(TABLE_BASE + WRITTEN_ENTRY), true, out0, 8, Elements::Raw);
    scene.world.constants(scene.world.handle(TABLE_BASE), scene.fed + AT[0], LISTED_BYTES);
    assert!(pc_of(&scene.world).published().get(TABLE_BASE, identity_of(record_at(&scene.world, TABLE_BASE))).is_some_and(|f| f.has(Fact::CONSTANT)));
    state.set_table_noted(true, 2, scene.world.handle(TABLE_BASE), Some(1));
    dispatch_same(&list, &mut state);
    let bank_at0 = state.native_bank_for_test(true, bank);
    let (_, gens) = state.native_point_generations(true).unwrap();
    assert_eq!(gens[bank_read], 0, "first published bank-only CBV captures generation 0");
    bump_other(&scene);
    dispatch_same(&list, &mut state);
    assert_eq!(state.native_bank_for_test(true, bank), bank_at0);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0], "published bank-only CBV rescues");
    scene.world.constants(scene.world.handle(TABLE_BASE), scene.fed + AT[1], LISTED_BYTES);
    dispatch_same(&list, &mut state);
    let bank_at1 = state.native_bank_for_test(true, bank);
    assert_ne!(bank_at1, bank_at0);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 1, 0, 1, 0, 1], "overwriting bank-only CBV invalidates");

    view_slot_freeing(scene.world.handle(TABLE_BASE));
    assert_eq!(pc_of(&scene.world).published().get(TABLE_BASE, identity_of(record_at(&scene.world, TABLE_BASE))), None);
    dispatch_same(&list, &mut state);
    assert_eq!(state.native_bank_for_test(true, bank), bank_at1);
    bump_other(&scene);
    dispatch_same(&list, &mut state);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [2, 2], "fallback bank-only CBV rescues");
    scene.world.constants(scene.world.handle(TABLE_BASE), scene.fed + AT[0], LISTED_BYTES);
    bump_other(&scene);
    dispatch_same(&list, &mut state);
    assert_eq!(state.native_bank_for_test(true, bank), bank_at0);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [2, 3], "fallback bank-only CBV invalidates on overwrite");

    write_title(scene.world.handle(TABLE_BASE), &[VIEW_TAG, 0x00FF_FFF0, 1, 0, 0, 0, 0, 0]);
    let key = identity_of(record_at(&scene.world, TABLE_BASE));
    pc_of(&scene.world).published().publish(TABLE_BASE, key, Fact::bare(Fact::CONSTANT | Fact::ENDED));
    dispatch_same(&list, &mut state);
    let bank_zero = state.native_bank_for_test(true, bank);
    assert_ne!(bank_zero, bank_at0);
    assert_ne!(bank_zero, bank_at1);
    bump_other(&scene);
    dispatch_same(&list, &mut state);
    assert_eq!(state.native_bank_for_test(true, bank), bank_zero);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [3, 4], "ended bank-only CBV rescues");
    scene.world.constants(scene.world.handle(TABLE_BASE), scene.fed + AT[1], LISTED_BYTES);
    dispatch_same(&list, &mut state);
    assert_eq!(state.native_bank_for_test(true, bank), bank_at1);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [3, 5], "ended bank-only CBV invalidates when overwritten");
    places.push((out0, 2));
    expected.push(vec![word(AT[1] + u64::from(INSIDE)), word(AT[1] + u64::from(PAST))]);

    let out4 = out_at_step(&scene, 4);
    scene.world.buffer(scene.world.handle(24), true, out4, 8, Elements::Raw);
    let non_indexed = From::Held(slot(scene.fed + AT[0], SLOT_CONSTANT, 0x400, 0, scene.fed));
    scene.dispatch(&list, &mut state, pipeline, (2, &[(UAV, WRITTEN_ENTRY, From::Index(24)), (CBV, 0, non_indexed)]), Runs::default());
    let (_, gens) = state.native_point_generations(true).unwrap();
    assert_eq!(gens[bank_read], u64::MAX, "non-indexed bank-only CBV skips publication capture");
    bump_other(&scene);
    dispatch_same(&list, &mut state);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [4, 5], "non-indexed bank-only CBV rescues");
    places.push((out4, 2));
    expected.push(vec![word(AT[0] + u64::from(INSIDE)), word(AT[0] + u64::from(PAST))]);

    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(11)));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
}

#[test]
fn pc_native_indexed_ended_and_constant_early_returns_capture_generation() {
    use crate::descriptor::VIEW_TAG;
    let test = "draw::pc_pass::tests::native::shared::pc_native_indexed_ended_and_constant_early_returns_capture_generation";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const ENDED_SLOT: u32 = 4;
    const SMALL_CBV: u32 = 7;
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();

    write_title(rig.world.handle(ENDED_SLOT), &[VIEW_TAG, 0x00FF_FFF0, 1, 0, 0, 0, 0, 0]);
    let ended_views = Views { raw: From::Index(ENDED_SLOT), ..rig.views(0, 0) };
    rig.draw(&list, &mut state, &ended_views);
    overwrite_other(&rig);
    rig.draw(&list, &mut state, &ended_views);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0], "indexed ENDED rescues");

    rig.world.buffer(rig.world.handle(ENDED_SLOT), false, rig.fed + RAW_AT, 4, Elements::Raw);
    rig.draw(&list, &mut state, &ended_views);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 1, 0, 1, 0, 1], "overwriting indexed ENDED invalidates");

    rig.world.constants(rig.world.handle(SMALL_CBV), rig.fed + RAW_AT, 16);
    let cbv_views = Views { raw: From::Index(SMALL_CBV), ..rig.views(0, 1) };
    rig.draw(&list, &mut state, &cbv_views);
    let (_, gens) = state.native_point_generations(false).unwrap();
    assert_ne!(gens[read_at(rig.pipeline, 0, 1)], u64::MAX, "indexed holds_constant captures generation");
    overwrite_other(&rig);
    rig.draw(&list, &mut state, &cbv_views);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [2, 1], "indexed holds_constant rescues");

    rig.world.constants(rig.world.handle(SMALL_CBV), rig.fed + BLOCKS_AT[1], 16);
    overwrite_other(&rig);
    rig.draw(&list, &mut state, &cbv_views);
    assert_eq!(counted(&state, &[Count::RevisionRescuedClean, Count::RevisionRealChange]), [2, 2], "overwriting indexed holds_constant invalidates");
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(6)));
    rig.run(list, state);
    outs(&rig, &[[TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0], EnginePass::RAW], [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0], BLOCKS[1]]]);
}

#[test]
fn pc_native_same_key_republish_aba_and_stride_shift_invalidate_packet() {
    use crate::descriptor::view_slot_freeing;
    let test = "draw::pc_pass::tests::native::shared::pc_native_same_key_republish_aba_and_stride_shift_invalidate_packet";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const SPARE: u32 = 6;
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    let views = rig.views(0, 0);
    rig.draw(&list, &mut state, &views);

    crate::descriptor::copy_simple(std::ptr::null_mut(), 1, rig.world.handle(SPARE), rig.world.handle(TYPED[0]), 0);
    view_slot_freeing(rig.world.handle(TYPED[0]));
    crate::descriptor::copy_simple(std::ptr::null_mut(), 1, rig.world.handle(TYPED[0]), rig.world.handle(SPARE), 0);
    assert_eq!(identity_of(record_at(&rig.world, TYPED[0])), identity_of(record_at(&rig.world, SPARE)));
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 0, 1, 0, 0, 0, 1], "same-key republish ABA must invalidate");

    rig.world.heap.host().unwrap().set_shift(STRIDED, 4);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 0, 2, 0, 0, 0, 2], "set_shift must invalidate");
    rig.world.heap.host().unwrap().set_shift(STRIDED, 0);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 0, 3, 0, 0, 0, 3], "restoring shift must invalidate");

    let (at, bytes) = rows(rig.fed, 0);
    rig.world.buffer(rig.world.handle(STRIDED), false, at, bytes / TITLE_STRIDE, Elements::Structured { stride: TITLE_STRIDE });
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [0, 0, 4, 0, 0, 0, 4], "stride/buffer update must invalidate");
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(5)));
    rig.run(list, state);
    outs(&rig, &[[TYPED_WORDS[0], row_word(0), BLOCKS[0], EnginePass::RAW]]);
}

#[test]
fn pc_native_unsettled_view_leaves_generation_uncaptured_and_retries() {
    let test = "draw::pc_pass::tests::native::shared::pc_native_unsettled_view_leaves_generation_uncaptured_and_retries";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    let views = rig.views(0, 0);
    BREAK.set(Break::UnsettledOnce);
    rig.draw(&list, &mut state, &views);
    let raw_read = read_at(rig.pipeline, 0, 1);
    let (_, gens) = state.native_point_generations(false).unwrap();
    assert_eq!(gens[raw_read], u64::MAX, "unsettled read must never write 0 as a generation");

    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &[Count::CleanReuses, Count::Stamp]), [0, 1]);
    let (_, gens) = state.native_point_generations(false).unwrap();
    assert_ne!(gens[raw_read], u64::MAX);

    overwrite_other(&rig);
    rig.draw(&list, &mut state, &views);
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0]);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(3)));
    rig.run(list, state);
    outs(&rig, &[[TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0], EnginePass::RAW]]);
}

#[test]
fn pc_native_wide_published_constant_early_return_captures_generation() {
    use crate::descriptor::VIEW_TAG;
    let test = "draw::pc_pass::tests::native::shared::pc_native_wide_published_constant_early_return_captures_generation";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const WIDE_SLOT: u32 = 40;
    const OTHER: u32 = 41;
    const LISTED_BYTES: u32 = 0x4010;
    const AT: [u64; 2] = [0x1000, 0x1400];
    const INSIDE: u32 = 0x10;
    const PAST: u32 = 0x110;
    let word = |at: u64| 0x5300_0000 | at as u32;
    let code: &'static [u8] = Box::leak(with_code(CS, &super::settle::constants_code_for_test(true)).into_boxed_slice());
    let write = |fed: u64| {
        for at in AT {
            write_title(fed + at, &std::array::from_fn::<_, 0x100, _>(|i| word(at + 4 * i as u64)));
        }
    };
    let Some((mut scene, pipeline)) = Dispatches::new(code, write) else { return };
    scene.world.constants(scene.world.handle(WIDE_SLOT), scene.fed + AT[0], LISTED_BYTES);
    let [tag, entry, generation, ..] = record_at(&scene.world, WIDE_SLOT).0;
    assert!(tag == VIEW_TAG && !crate::descriptor::holds_constant([tag, entry, generation]));

    let (list, mut state) = scene.list();
    let out = scene.fed + OUT_AT;
    scene.world.buffer(scene.world.handle(20), true, out, 8, Elements::Raw);
    scene.dispatch(&list, &mut state, pipeline, (2, &[(SRV, 0, From::Index(WIDE_SLOT)), (UAV, WRITTEN_ENTRY, From::Index(20))]), Runs::default());

    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    let before = pc.published().revision();
    scene.world.buffer(scene.world.handle(OTHER), false, scene.fed + 0x2000, 16, UINT);
    scene.world.buffer(scene.world.handle(OTHER), false, scene.fed + 0x2100, 16, UINT);
    assert!(pc.published().revision() > before);
    assert!(state.bind(&list, pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    assert_eq!(counted(&state, &RESCUES), [1, 0, 0, 0, 1, 0, 0], "wide published Fact::CONSTANT rescues");

    scene.world.constants(scene.world.handle(WIDE_SLOT), scene.fed + AT[1], LISTED_BYTES);
    assert!(state.bind(&list, pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    assert_eq!(counted(&state, &RESCUES), [1, 0, 1, 0, 1, 0, 1], "overwriting wide published Fact::CONSTANT invalidates");
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(3)));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, 2)]), [vec![word(AT[1] + u64::from(INSIDE)), word(AT[1] + u64::from(PAST))]]);
}

#[test]
fn pc_native_dense_leaves_skip_clean_late_clears_and_clear_on_dirty() {
    use crate::pc_bindless::emit::total;
    let test = "draw::pc_pass::tests::native::shared::pc_native_dense_leaves_skip_clean_late_clears_and_clear_on_dirty";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list1, mut state) = rig.list();
    let views = Views { typed: From::Index(UNFED), ..rig.views(0, 0) };
    rig.draw(&list1, &mut state, &views);
    let leaves0 = total(Count::DenseLeaves);
    let clears0 = total(Count::DenseLateClears);
    list1.close();
    state.clear();
    assert_eq!((total(Count::DenseLeaves) - leaves0, total(Count::DenseLateClears) - clears0), (1, 0), "clean list skips 4 KiB clear");

    let (list2, _) = rig.list();
    let heap: &crate::descriptor::Heap = &rig.world.heap;
    state.set_heaps(&[std::ptr::from_ref(heap).cast_mut().cast()]);
    rig.draw(&list2, &mut state, &views);
    rig.world.buffer(rig.world.handle(UNFED), false, rig.world.memory + 0x100, 16, UINT);
    rig.draw(&list2, &mut state, &views);
    assert_eq!(counted(&state, &[Count::HoldsRenewed]), [1]);
    let leaves1 = total(Count::DenseLeaves);
    let clears1 = total(Count::DenseLateClears);
    list2.close();
    state.clear();
    assert_eq!((total(Count::DenseLeaves) - leaves1, total(Count::DenseLateClears) - clears1), (1, 1), "dirty list clears 4 KiB late table");
}

#[test]
fn pc_native_plan_ownership_and_heads_stand_gen_zero_and_uncaptured() {
    use crate::pc_bindless::emit::Fact;
    use crate::pipeline::native_plan::NativePlan;
    use crate::pipeline::pc_root::{PcPackPlan, PcTableRead};
    let test = "draw::pc_pass::tests::native::shared::pc_native_plan_ownership_and_heads_stand_gen_zero_and_uncaptured";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, _) = rig.list();
    let base = rig.pipeline.pc_meta().unwrap().clone();
    let mut meta = base.clone();
    let mut b = base.bindings[0].clone();
    b.metadata = larp_shader_abi::pc::PcBindingMetadata::EMPTY;
    meta.bindings = (0..3).map(|dword| {
        b.location = PcBindingLocation::InlineRoot { dword };
        b.clone()
    }).collect();
    meta.routes = meta.routes[..3].to_vec().into();
    meta.plan = PcPackPlan::default();
    meta.plan.reads = Box::new([
        PcTableRead { table_slot: 0, entry: 0 },
        PcTableRead { table_slot: 0, entry: 1 },
        PcTableRead { table_slot: 1, entry: 0 },
    ]);
    meta.plan.binding_reads = Box::new([0, 0, 1]);
    meta.plan.table_banks = Box::new([(0, 1), (1, 2), (2, 2)]);
    let plan = NativePlan::new(&meta);
    assert_eq!(&*plan.binding_captures, &[true, false, true]);
    assert_eq!(plan.bank_captures[..3], [false, true, false]);
    assert_eq!(plan.tables[0].bindings, vec![(0, 0, true), (1, 0, false), (2, 1, true)]);
    assert_eq!(plan.tables[0].banks, vec![(0, 1, false)]);
    assert_eq!(plan.tables[1].bindings, vec![]);
    assert_eq!(plan.tables[1].banks, vec![(1, 2, true), (2, 2, false)]);

    const FRESH: u32 = 4;
    let pc = rig.identity();
    let published = pc.published();
    published.publish(FRESH, 99, Fact::bare(Fact::CONSTANT));
    assert_eq!(published.checked_generation(FRESH), Some(0));
    let pass = Pass { meta: &meta, ..rig.pass(&list) };
    let heads = vec![(99, FRESH + 1), (0, 0), (0, 0)];
    assert!(crate::draw::pc_pass::native::check_heads_stand_for_test(&pass, heads.clone(), vec![0, u64::MAX, u64::MAX], 0));
    assert!(!crate::draw::pc_pass::native::check_heads_stand_for_test(&pass, heads.clone(), vec![u64::MAX, u64::MAX, u64::MAX], 0));
    assert!(crate::draw::pc_pass::native::check_heads_stand_for_test(&pass, heads.clone(), vec![u64::MAX, u64::MAX, u64::MAX], 1 << 0));
    published.altered(FRESH);
    assert!(!crate::draw::pc_pass::native::check_heads_stand_for_test(&pass, heads, vec![0, u64::MAX, u64::MAX], 0));
    list.close();
}
