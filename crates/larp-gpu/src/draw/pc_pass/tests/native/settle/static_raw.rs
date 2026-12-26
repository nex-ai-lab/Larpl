use super::*;

fn static_raw_pipeline(code: &'static [u8], zero_tail: bool) -> &'static HostPipeline {
    use larp_shader_abi::pc::{PC_STATIC_VIEW_COUNT, PC_STATIC_VIEW_SRVS};
    use windows::Win32::Graphics::Direct3D12::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

    let mut pipeline = compute_pipeline(code);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let srv = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::RawBuffer)).unwrap();
    let uav = meta.routes.iter().position(|(_, kind)| *kind == Some(ViewKind::UavRawBuffer)).unwrap();
    let mut slots = [None; PC_STATIC_VIEW_COUNT];
    slots[0] = Some((srv, ViewKind::RawBuffer));
    slots[PC_STATIC_VIEW_SRVS as usize] = Some((uav, ViewKind::UavTypedBufferUint));
    meta.plan.static_table = Some(Box::new(crate::pipeline::pc_root::PcStaticTablePlan { slots }));
    meta.plan.raw_srv_zero_tail[srv] = zero_tail;
    meta.plan.raw_srv_min[srv] = 0;

    let field = |loc: Option<PcBindingLocation>| {
        let (words, index) = match loc.expect("raw binding metadata") {
            PcBindingLocation::InlineRoot { dword } => ("inlineWords", u32::from(dword)),
            PcBindingLocation::PassIdBlock(at) => ("passWords", at.index),
            PcBindingLocation::MaterialRow { dword } => ("materialWords", dword),
        };
        format!("{words}[{}][{}]", index / 4, index % 4)
    };
    let bias = field(meta.bindings[srv].metadata.raw_bias);
    let length = field(meta.bindings[srv].metadata.byte_length);
    let shader_uses_zero_tail = zero_tail && larp_shader_abi::pc::pc_exact_raw_dword_bounds();
    let load = if shader_uses_zero_tail {
        "return src.Load(bias + (addr < len && (addr & 3) == 0 ? addr : len));"
    } else {
        "bool live = addr < len && (addr & 3) == 0;
         uint value = src.Load(live ? bias + addr : 0);
         return live ? value : 0;"
    };
    let vector = if shader_uses_zero_tail {
        "return src.Load4(bias);"
    } else {
        "uint4 value = src.Load4(len != 0 ? bias : 0);
         for (uint lane = 0; lane < 4; ++lane) value[lane] = 4 * lane < len ? value[lane] : 0;
         return value;"
    };
    let source = format!("
        ByteAddressBuffer src : register(t0, space4);
        RWBuffer<uint> dst : register(u0, space4);
        cbuffer Inline : register(b4) {{ uint4 inlineWords[3]; }}
        cbuffer PassBlock : register(b5) {{ uint4 passWords[4096]; }}
        cbuffer Material : register(b6) {{ uint4 materialWords[4096]; }}
        uint read(uint addr, uint bias, uint len) {{ {load} }}
        uint4 read4(uint bias, uint len) {{ {vector} }}
        [numthreads(1,1,1)] void main() {{
            uint bias = {bias};
            uint len = {length} & ~3u;
            dst[0] = read(0, bias, len);
            dst[1] = read(4, bias, len);
            dst[2] = read(8, bias, len);
            dst[3] = read(2, bias, len);
            uint4 value = read4(bias, len);
            for (uint lane = 0; lane < 4; ++lane) dst[4 + lane] = value[lane];
        }}");
    let host = crate::host::host().unwrap();
    let shader = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&pipeline.root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
        ..Default::default()
    };
    pipeline.pso = unsafe { host.device.CreateComputePipelineState(&desc) }.unwrap();
    Box::leak(Box::new(pipeline))
}

#[test]
fn pc_static_raw_reads_exact_and_wide_slices_with_the_packed_bounds() {
    let test = "draw::pc_pass::tests::native::settle::static_raw::pc_static_raw_reads_exact_and_wide_slices_with_the_packed_bounds";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let code = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let live = [0x1234_abcd, 0x7654_3210, 0, 0];
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        write_title(fed + STATIC_INPUT, &[0xdead_beef, live[0], live[1], 0xbad0_cafe, 0xface_feed]);
    }) else { return };
    let address = scene.fed + STATIC_INPUT + 4;
    scene.world.buffer(scene.world.handle(LISTED), false, address, 2, Elements::Raw);
    let raw = SLOT_RAW | (4 << SLOT_TEXEL_SHIFT) | DXGI_FORMAT_R32_TYPELESS.0 as u32;
    let partial = From::Held(slot(address, raw, 10, 0, scene.fed));
    let null = From::Held(Record([0; 8]));
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for zero_tail in [true, false] {
        let pipeline = static_raw_pipeline(code, zero_tail);
        BOUND.set(Some(pipeline));
        let (list, mut state) = scene.list();
        for (source, fault, words) in [
            (From::Index(LISTED), Break::None, live),
            (partial, Break::None, live),
            (partial, Break::StaticRefusal, live),
            (null, Break::None, [0; 4]),
        ] {
            let out = scene.fed + OUT_AT + OUT_STEP * places.len() as u64;
            let index = 20 + places.len() as u32;
            scene.world.buffer(scene.world.handle(index), true, out, 8, UINT);
            BREAK.set(fault);
            let entries = [(SRV, 0, source), (UAV, WRITTEN_ENTRY, From::Index(index))];
            scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
            BREAK.set(Break::None);
            if places.len() == 1 {
                assert_eq!(counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks]), [2, 0],
                    "the fixed raw slot must admit a live interior slice in the native packer");
                let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
                let location = binding_of(pipeline, (2, 0), ViewKind::RawBuffer).location;
                let emitted = state.native_id_for_test(true, location);
                let window = pc.fed_window(0).unwrap().handle.index();
                assert!(pc.pool().layout().transient.contains(&emitted));
                assert_ne!(emitted, window, "the live interior tail requires an exact producer");
            }
            places.push((out, 8));
            expected.push([words, words].concat());
        }
        let native = if zero_tail { 3 } else { 2 };
        assert_eq!(counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks]), [native, 4 - native]);
        assert_eq!(checks(&state), checked(native));
        assert_eq!(state.pc.as_deref().unwrap().counts, [4, 0, 0]);
        scene.run(list, state);
    }
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
}

#[test]
fn pc_static_raw_legacy_mismatched_view_reads_null() {
    let test = "draw::pc_pass::tests::native::settle::static_raw::pc_static_raw_legacy_mismatched_view_reads_null";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    let code = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        write_title(fed + STATIC_INPUT, &[0xdead_beef, 17, 19, 0xbad0_cafe]);
    }) else { return };
    let pipeline = static_raw_pipeline(code, true);
    BOUND.set(Some(pipeline));
    let (list, mut state) = scene.list();
    let out = scene.fed + OUT_AT;
    scene.world.buffer(scene.world.handle(PASS_RING), true, scene.fed + STATIC_INPUT + 4, 2, Elements::Raw);
    scene.world.buffer(scene.world.handle(20), true, out, 8, UINT);
    let entries = [(SRV, 0, From::Held(record_at(&scene.world, PASS_RING))),
        (UAV, WRITTEN_ENTRY, From::Index(20))];
    BREAK.set(Break::StaticRefusal);
    scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
    BREAK.set(Break::None);
    let pc = state.pc.as_deref().unwrap();
    assert_eq!((pc.counts, pc.work[RAW_NULL]), ([1, 0, 0], 1));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, 8)]), vec![vec![0; 8]]);
}

#[test]
fn pc_static_raw_mirror_rewrite_keeps_old_slices_live() {
    let test = "draw::pc_pass::tests::native::settle::static_raw::pc_static_raw_mirror_rewrite_keeps_old_slices_live";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    let code = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        write_title(fed + STATIC_INPUT, &[17, 19, 0xdead_beef]);
        write_title(fed + STATIC_INPUT + 0x100, &[0xdead_beef, 25, 29, 0xbad0_cafe]);
    }) else { return };
    let pipeline = static_raw_pipeline(code, true);
    BOUND.set(Some(pipeline));
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut old = None;
    for (step, offset) in [0, 0x104].into_iter().enumerate() {
        let out = scene.fed + OUT_AT + OUT_STEP * step as u64;
        let output = 20 + step as u32;
        scene.world.buffer(scene.world.handle(LISTED), false, scene.fed + STATIC_INPUT + offset, 2, Elements::Raw);
        scene.world.buffer(scene.world.handle(output), true, out, 8, UINT);
        let entries = [(SRV, 0, From::Index(LISTED)), (UAV, WRITTEN_ENTRY, From::Index(output))];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
        if crate::pc_bindless::native_emit() {
            let slice = state.native_static_slice_for_test(pipeline.pc_meta().unwrap()).unwrap();
            let location = binding_of(pipeline, (2, 0), ViewKind::RawBuffer).location;
            assert_eq!(state.native_id_for_test(true, location), LISTED);
            assert_ne!(old, Some(slice));
            old = Some(slice);
        }
        places.push((out, 8));
    }
    assert_eq!(checks(&state), checked(if crate::pc_bindless::native_emit() { 2 } else { 0 }));
    assert_eq!(state.pc.as_deref().unwrap().counts, [2, 0, 0]);
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places),
        vec![vec![17, 19, 0, 0, 17, 19, 0, 0], vec![25, 29, 0, 0, 25, 29, 0, 0]]);
}

#[test]
fn pc_static_raw_recycles_exact_records_after_the_list_retires() {
    let test = "draw::pc_pass::tests::native::settle::static_raw::pc_static_raw_recycles_exact_records_after_the_list_retires";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let code = Box::leak(with_code(CS, &constants_code(true)).into_boxed_slice());
    let Some((mut scene, _)) = Dispatches::new(code, |fed| {
        write_title(fed + STATIC_INPUT, &[0xdead_beef, 17, 19, 0xbad0_cafe]);
        write_title(fed + STATIC_INPUT + 0x100, &[25, 29, 0xface_feed]);
    }) else { return };
    let pipeline = static_raw_pipeline(code, true);
    BOUND.set(Some(pipeline));
    let location = binding_of(pipeline, (2, 0), ViewKind::RawBuffer).location;
    let address = scene.fed + STATIC_INPUT + 4;
    let fed = crate::heapfeed::copy_holding(address, 8).unwrap();
    let make = |world: &TitleWorld, address| {
        let pc = world.heap.host().and_then(HostHeap::identity).unwrap();
        let (id, bias, tag) = pc.exact_raw_record_with_cap(fed, address, 8, 1).unwrap();
        let mut record = record_at(world, PASS_RING);
        record.0[3..].copy_from_slice(&crate::descriptor::raw_record_words(
            id, bias, fed.id(), tag, crate::descriptor::EXACT_RAW_RECORD, pc.raw_identity(),
        ).unwrap());
        (id, tag, record)
    };
    scene.world.buffer(scene.world.handle(PASS_RING), false, address, 2, Elements::Raw);
    let (id, tag, record) = make(&scene.world, address);
    let (list, mut state) = scene.list();
    let out = scene.fed + OUT_AT;
    scene.world.buffer(scene.world.handle(20), true, out, 8, UINT);
    let entries = [(SRV, 0, From::Held(record)), (UAV, WRITTEN_ENTRY, From::Index(20))];
    scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
    assert_eq!(state.native_id_for_test(true, location), id);
    assert!(state.native_static_slice_for_test(pipeline.pc_meta().unwrap()).is_some());
    let next_address = scene.fed + STATIC_INPUT + 0x100;
    scene.world.buffer(scene.world.handle(PASS_RING), false, next_address, 2, Elements::Raw);
    let (next, _, _) = make(&scene.world, next_address);
    assert_ne!(id, next);
    assert_eq!(checks(&state), checked(1));
    scene.run(list, state);

    let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
    assert!(!pc.shows_raw_record(id, tag));
    let recycled = (0..=768).find_map(|n| {
        let at = next_address + 0x100 + 16 * u64::from(n % 2u32);
        let (slot, _, generation) = pc.exact_raw_record_with_cap(fed, at, 8, 1).unwrap();
        (slot == id).then_some(generation)
    }).expect("the retired descriptor slot should return to the pool");
    assert_ne!(tag, recycled);

    let (list, mut state) = scene.list();
    let out2 = out + OUT_STEP;
    scene.world.buffer(scene.world.handle(20), true, out2, 8, UINT);
    scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
    assert_ne!(state.native_id_for_test(true, location), id);
    assert_eq!(checks(&state), checked(1));
    assert_eq!(state.pc.as_deref().unwrap().counts, [1, 0, 0]);
    scene.run(list, state);
    let want = vec![17, 19, 0, 0, 17, 19, 0, 0];
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, 8), (out2, 8)]), vec![want.clone(), want]);
}
