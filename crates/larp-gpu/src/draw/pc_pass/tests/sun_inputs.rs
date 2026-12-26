use super::*;
use crate::pt::sun;

const TEST: &str = "draw::pc_pass::tests::sun_inputs::pt_sun_live_bias_and_parallax_inputs_reach_the_trace_from_the_title_tables";
const TITLE_RECORDS: u32 = 160;
const INPUTS: u32 = 20;
const TARGETS: u32 = 100;
const DEPTH: u32 = INPUTS + 37;
const TRACE: &str = "a1b20bc47e3c9597";
const BIAS_WORD: usize = 52;
const HEIGHT_WORD: usize = 77;
const SIDE: u32 = 16;
const DRAWN: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;

const READ_INPUTS: &str = r#"
ByteAddressBuffer constants : register(t0);
ByteAddressBuffer material : register(t1);
ByteAddressBuffer instances : register(t2);
ByteAddressBuffer projections : register(t3);
RWByteAddressBuffer seen : register(u0);
[RootSignature("SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0)")]
[numthreads(1, 1, 1)]
void read_inputs() {
    seen.Store4(0, uint4(constants.Load(208), material.Load(308), instances.Load(64), projections.Load(28)));
}
"#;

fn placed(at: u64, format: DXGI_FORMAT, size: [u32; 2], handle: u64) {
    let format = format.0 as u32;
    crate::resource::texture_at_address_for_test(at, format, DRAWN, size);
    let resource = [3, 0, 0, 0, size[0], 0, size[1], 1 | 1 << 16, format, 1, 0, 0, DRAWN, 0];
    let desc = [format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0];
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &desc, handle);
}

fn texture_at(pc: &IdentityHeap, handle: u64) -> Arc<crate::resource::HostTexture> {
    let view = Head::of_row(pc, handle, read_record(handle)).peek().unwrap();
    crate::descriptor::host::texture_use(&view).unwrap().side.copy.unwrap()
}

fn read_by_the_title(list: &HostList, buffers: [(u64, u64); 3]) {
    for (at, bytes) in buffers {
        crate::shadow::find(at, bytes).unwrap().refresh(list, at, bytes, Ask::sized(Who::RootSrvSized, bytes));
    }
}

fn read_by_the_card(host: &crate::host::Host, list: &HostList, inputs: [u64; 4], out: u64) -> [u32; 4] {
    let code = crate::host::compile(READ_INPUTS, windows::core::s!("read_inputs"), windows::core::s!("cs_5_1")).unwrap();
    let shadow = crate::shadow::find(out, 16).unwrap();
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = host.device.CreateComputePipelineState(&desc).unwrap();
        std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
        let cmd = list.list();
        cmd.SetComputeRootSignature(&root);
        cmd.SetPipelineState(&pipeline);
        for (slot, gpu) in (0..).zip(inputs) {
            cmd.SetComputeRootShaderResourceView(slot, gpu);
        }
        cmd.SetComputeRootUnorderedAccessView(4, shadow.gpu(out));
        cmd.Dispatch(1, 1, 1);
        list.mark_work();
        list.close();
        host.execute(&[list]);
    }
    stored(host, &[(out, 4)]).remove(0).try_into().unwrap()
}

#[test]
fn pt_sun_live_bias_and_parallax_inputs_reach_the_trace_from_the_title_tables() {
    if relay(in_child(TEST)) {
        return;
    }
    let world = TitleWorld::new(TITLE_RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::descriptor::record_pt_slot_meta();
    let host_heap = world.heap.host().expect("a host heap");
    let pc = host_heap.identity().expect("an identity heap");
    let [bias, height, last_row, last_scale] = [0.025f32, 0.4, 7.0, 0.5].map(f32::to_bits);
    let mut constants = [0; 64];
    constants[BIAS_WORD] = bias;
    let mut material = [0; HEIGHT_WORD + 1];
    material[HEIGHT_WORD] = height;
    let mut instances = [0; 17];
    instances[16] = last_row;
    let mut projections = [0; 8];
    projections[7] = last_scale;

    let memory = world.memory;
    let written = memory + 0x1000;
    let fed = title_buffer(2);
    for at in [written, fed + 0x300] {
        write_title(at, &constants);
    }
    feed(fed);
    let raw = |entry: u32, at: u64, words: &[u32]| {
        write_title(at, words);
        world.buffer(world.handle(INPUTS + entry), false, at, words.len() as u32, Elements::Raw);
    };
    raw(10, memory + 0x2000, &material);
    raw(1, memory + 0x3000, &instances);
    raw(21, memory + 0x4000, &projections);
    let pictures = crate::descriptor::host::rig::title_buffer_sized(3, 0x4_0000);
    let picture = |n: u64| pictures + 0x1_0000 * n;
    placed(picture(0), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(DEPTH));
    placed(picture(1), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(INPUTS + 45));
    placed(picture(2), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(INPUTS + 43));
    placed(picture(3), DXGI_FORMAT_R8G8B8A8_UINT, [SIDE; 2], world.handle(INPUTS + 25));
    let depth = texture_at(pc, world.handle(DEPTH));
    let mut state = state_over(&world);
    state.set_table(true, 0, world.handle(INPUTS));
    state.set_table(true, 1, world.handle(TARGETS));

    for (owner, at) in [("title memory", written), ("the fed heap", fed + 0x300)] {
        world.constants(world.handle(INPUTS + 70), at, 256);
        state.capture_sun_inputs(host_heap, pc, TRACE);
        let list = host.new_list().unwrap();
        read_by_the_title(&list, [(memory + 0x2000, 312), (memory + 0x3000, 68), (memory + 0x4000, 32)]);
        let bound = sun::bind(pc, &list, &depth.texture);
        assert_eq!(bound.textures, [45, 43, 25].map(|entry| INPUTS + entry), "{owner}");
        assert!(bound.buffers.iter().all(|&gpu| gpu != 0), "{owner}: {:x?}", bound.buffers);
        assert!(bound.planar_bytes[0] >= 68 && bound.planar_bytes[1] >= 32, "{owner}: {:?}", bound.planar_bytes);
        let seen = read_by_the_card(host, &list, bound.buffers, memory + 0x6000);
        assert_eq!(seen, [bias, height, last_row, last_scale], "{owner}");
    }

    let bound_after = |texture: &ID3D12Resource| {
        let list = host.new_list().unwrap();
        let bound = sun::bind(pc, &list, texture);
        list.close();
        (bound.buffers.map(|gpu| gpu != 0), bound.textures.map(|index| index != 0))
    };
    let (all, none) = (([true; 4], [true; 3]), ([false; 4], [false; 3]));
    let other = texture_at(pc, world.handle(INPUTS + 45));
    assert_eq!(bound_after(&other.texture), none, "another view's depth takes nothing");
    crate::frame::begin_next();
    assert_eq!(bound_after(&depth.texture), all, "a frame wait may end between the title's pass and the trace");
    crate::frame::begin_next();
    assert_eq!(bound_after(&depth.texture), none, "older inputs are not used");

    world.constants(world.handle(INPUTS + 70), written, 208);
    state.capture_sun_inputs(host_heap, pc, TRACE);
    assert_eq!(bound_after(&depth.texture), ([false, true, true, true], [true; 3]), "constants that stop before the bias");
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 PT sun live inputs");
}

const BIND_TEST: &str = "draw::pc_pass::tests::sun_inputs::pt_sun_inputs_publish_from_distant_and_nontiled_shadow_binds";

#[test]
fn pt_sun_traces_cover_every_tiled_and_nontiled_sun_and_distant_shader() {
    let tiled = [
        "1250dc0656b3c091", "17829ac71aab4e8d", "221925bf9ed4e06e", "22f3f0f74693bff9",
        "534b3645dd344ab2", "693d1d787d4a22eb", "7ec122fc9eedf367", "813783478ebb80e6",
        "a1b20bc47e3c9597", "a41f0b553a07e79d", "afeea48bbb9913ad", "e8c962358d862e3f",
        "fb515ca95d694c18", "ffd9788ba9fec033",
    ];
    let nontiled = [
        "43ce3255529b200a", "881646f629ed5b13", "9701445db7a7e2f9", "9ad3577822ed8af2",
        "a0544eac81df1fc8", "a96bb7e19625fc8d", "b1e1f8b58b12a8bb", "ba263b6ab4b6d619",
        "c2d3fdeffa839418", "d4c32d1ea3b676be", "d50c03da6d935d87", "e9c39e7efe3c508d",
        "f656e96a62bb116b", "ff6a098566877642",
    ];
    for hash in tiled.into_iter().chain(nontiled) {
        assert_eq!(sun::trace(hash), Some(hash));
    }
    for other in ["", "0000000000000000", "9991e29feaa26e3e", "191ecaed66eea3b1"] {
        assert_eq!(sun::trace(other), None, "{other}");
    }
}

#[test]
fn pt_sun_inputs_publish_from_distant_and_nontiled_shadow_binds() {
    if relay(in_child(BIND_TEST)) {
        return;
    }
    fn dummy_view() -> Option<(u32, u64)> {
        Some((0, 1))
    }
    let _ = crate::pt::install(dummy_view);
    crate::pt::publish();
    crate::pt::ask_mode(2).expect("full path tracing");
    crate::pt::on_frame_reset(true);
    assert!(sun::needed());

    let world = TitleWorld::new(TITLE_RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::descriptor::record_pt_slot_meta();
    crate::shader_replace::open().unwrap();
    let host_heap = world.heap.host().expect("a host heap");
    let pc = host_heap.identity().expect("an identity heap");

    let [bias, height, last_row, last_scale] = [0.025f32, 0.4, 7.0, 0.5].map(f32::to_bits);
    let mut constants = [0u32; 64];
    constants[BIAS_WORD] = bias;
    let mut material = [0u32; HEIGHT_WORD + 1];
    material[HEIGHT_WORD] = height;
    let mut instances = [0u32; 17];
    instances[16] = last_row;
    let mut projections = [0u32; 8];
    projections[7] = last_scale;

    let memory = world.memory;
    let written = memory + 0x1000;
    write_title(written, &constants);
    world.constants(world.handle(INPUTS + 70), written, 256);
    let raw = |entry: u32, at: u64, words: &[u32]| {
        write_title(at, words);
        world.buffer(world.handle(INPUTS + entry), false, at, words.len() as u32, Elements::Raw);
    };
    raw(10, memory + 0x2000, &material);
    raw(1, memory + 0x3000, &instances);
    raw(21, memory + 0x4000, &projections);

    let pictures = crate::descriptor::host::rig::title_buffer_sized(3, 0x6_0000);
    let picture = |n: u64| pictures + 0x1_0000 * n;
    placed(picture(0), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(DEPTH));
    placed(picture(4), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(TARGETS + 7));
    placed(picture(5), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(TARGETS + 6));
    placed(picture(1), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(INPUTS + 45));
    placed(picture(2), DXGI_FORMAT_R32_FLOAT, [SIDE; 2], world.handle(INPUTS + 43));
    placed(picture(3), DXGI_FORMAT_R8G8B8A8_UINT, [SIDE; 2], world.handle(INPUTS + 25));
    let main_depth = texture_at(pc, world.handle(DEPTH));
    let shadow_depths = [7, 6].map(|entry| texture_at(pc, world.handle(TARGETS + entry)));

    let scratch = 120u32;
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    world.buffer(world.handle(scratch + READ_ENTRY), false, title_buffer(4), 16, uint);
    world.buffer(world.handle(scratch + WRITTEN_ENTRY), true, title_buffer(5), 16, uint);

    let code: &'static [u8] = Box::leak(with_code(CS, &typed_and_raw_code()).into_boxed_slice());
    let make_pipeline = |hash: &str| {
        let mut p = compute_pipeline(code);
        p.stages[0].shader = crate::pipeline::Shader::named_for_test("compute", hash);
        p
    };

    let mut state = state_over(&world);
    state.set_table(true, 0, world.handle(INPUTS));
    state.set_table(true, 1, world.handle(TARGETS));
    state.set_table(true, 2, world.handle(scratch));

    let unrelated = make_pipeline("0000000000000000");
    let before = sun::published_count();
    let list = host.new_list().unwrap();
    assert!(state.bind(&list, &unrelated, true));
    list.close();
    assert_eq!(sun::published_count(), before);

    let distant = ["a1b20bc47e3c9597", "17829ac71aab4e8d", "e8c962358d862e3f", "afeea48bbb9913ad"];
    for hash in distant.into_iter().chain(["43ce3255529b200a"]) {
        let pipeline = make_pipeline(hash);
        let before = sun::published_count();
        let list = host.new_list().unwrap();
        assert!(state.bind(&list, &pipeline, true));
        assert_eq!(sun::published_count(), before + 1, "{hash}");
        read_by_the_title(&list, [(memory + 0x2000, 312), (memory + 0x3000, 68), (memory + 0x4000, 32)]);
        let bound = sun::bind(pc, &list, &main_depth.texture);
        assert_eq!(sun::other_depth_count(), 0, "{hash}: {:?}", sun::first_other_depth());
        assert_eq!(bound.textures, [45, 43, 25].map(|entry| INPUTS + entry), "{hash}");
        assert!(bound.buffers.iter().all(|&gpu| gpu != 0), "{hash}: {:x?}", bound.buffers);
        let seen = read_by_the_card(host, &list, bound.buffers, memory + 0x6000);
        assert_eq!(seen, [bias, height, last_row, last_scale], "{hash}");
    }

    for (missed, shadow_depth) in (1..).zip(&shadow_depths) {
        let list = host.new_list().unwrap();
        let bound = sun::bind(pc, &list, &shadow_depth.texture);
        list.close();
        assert_eq!((bound.buffers, bound.textures), ([0; 4], [0; 3]));
        assert_eq!(sun::other_depth_count(), missed);
    }
    let note = sun::first_other_depth().expect("the first other depth is described");
    let described = |at: u64, texture: &crate::resource::HostTexture| {
        format!(
            "{SIDE}x{SIDE} format {} flags {:#x} va {at:#x} resource {:p}",
            texture.desc().Format.0, texture.flags(), texture.texture.as_raw()
        )
    };
    let [traced, published] = [(picture(4), &shadow_depths[0]), (picture(0), &main_depth)].map(|(at, texture)| described(at, texture));
    assert!(note.contains(&format!("depth {traced}; published ")), "{note}");
    assert!(note.contains(&format!("43ce3255529b200a frame {} T0[37] {published} id {}", crate::frame::current(), main_depth.id)), "{note}");
    assert_eq!(host.log_messages(), None);
    println!("PASS SM 6.6 PT sun distant and nontiled publish");
}
