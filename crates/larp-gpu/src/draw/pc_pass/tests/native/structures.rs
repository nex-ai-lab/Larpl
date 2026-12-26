use super::*;

#[test]
fn pc_native_structures_follow_refit_rebuild_pool_and_list() {
    let test = "draw::pc_pass::tests::native::structures::pc_native_structures_follow_refit_rebuild_pool_and_list";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((scene, pipeline)) = root_scene() else { return };
    let (list, mut state) = scene.list();
    let host = crate::host::host().unwrap();
    let (heap, pc) = state.pc_heap().unwrap();
    let mut meta = pipeline.pc_meta().unwrap().clone();
    let mut rec = PcRecorder::default();
    let mut binding = meta.bindings[0].clone();
    binding.metadata = larp_shader_abi::pc::PcBindingMetadata::EMPTY;
    meta.bindings = (0..4).map(|dword| {
        binding.location = PcBindingLocation::InlineRoot { dword };
        binding.clone()
    }).collect();
    meta.routes = Box::new([
        (PcBindingSourceDesc::RtasView { table_slot: 0, table_dword: 0 }, Some(ViewKind::Rtas)),
        (PcBindingSourceDesc::RtasInstances { table_slot: 0, table_dword: 0 }, Some(ViewKind::RawBuffer)),
        (PcBindingSourceDesc::RtasPositionPool, Some(ViewKind::RawBuffer)),
        (PcBindingSourceDesc::RtasDiagCounts, Some(ViewKind::UavRawBuffer)),
    ]);
    meta.cbv_bank_sources.fill(PcCbvBankSource::Unused);
    meta.plan = PcPackPlan::default();
    meta.plan.loose = Box::new([0, 1, 2, 3]);
    meta.plan.binding_reads = Box::new([PcPackPlan::NO_READ; 4]);
    meta.plan.material_ranks = Box::new([PcPackPlan::NO_READ; 4]);
    meta.plan.raw_cbv_fixed = Box::new([false; 4]);
    meta.plan.raw_cbv_min = Box::new([0; 4]);
    meta.plan.raw_srv_min = Box::new([0; 4]);
    meta.plan.raw_srv_zero_tail = Box::new([false; 4]);
    let pack = |state: &mut State, rec: &mut PcRecorder, list: &HostList| {
        rec.begin(list, pc);
        let pass = Pass { list, host: heap, pc, pipeline, meta: &meta, compute: true };
        let packet = state.pack_native(rec, &pass).expect("native").expect("packet");
        assert!(state.native_differences(rec, &pass, &packet, &|_, _, _, _| false).is_empty());
        assert_eq!(packet.inline[3], pass.null(ViewKind::UavRawBuffer).id);
        packet.inline
    };
    let [a, b] = [0, 1].map(|_| host.uav_buffer(Pool::Bind, 4096).unwrap());
    let gpu = unsafe { a.GetGPUVirtualAddress() };
    crate::rt::test_top(Some((a.clone(), gpu, 256)));
    let first = pack(&mut state, &mut rec, &list);
    assert_eq!(first, pack(&mut state, &mut rec, &list));
    list.note_rt_write();
    assert_eq!(first, pack(&mut state, &mut rec, &list));
    assert_eq!(counted(&state, &[Count::CleanReuses, Count::LooseEmits]), [1, 1]);
    crate::rt::test_top(Some((a.clone(), gpu, 512)));
    let refit = pack(&mut state, &mut rec, &list);
    assert_eq!(first[0], refit[0]);
    assert_ne!(first[1], refit[1]);
    crate::rt::test_top(Some((b.clone(), unsafe { b.GetGPUVirtualAddress() }, 512)));
    let rebuilt = pack(&mut state, &mut rec, &list);
    assert!(list.keeps(&a) && list.keeps(&b));
    for at in 0..3 {
        assert_ne!(rebuilt[at], refit[at]);
    }
    assert_eq!(checks(&state), [5, 0]);
    assert!(reasons(&state).is_empty());
    let next = host.new_list().unwrap();
    let split = pack(&mut state, &mut rec, &next);
    assert_ne!(split[0], rebuilt[0]);
    assert_eq!(rec.structures.len(), 1);
    assert_eq!(checks(&state), [1, 0]);
    assert!(reasons(&state).is_empty());
    crate::rt::test_top(None);
}
