use super::*;
use crate::descriptor::read_record;
use crate::descriptor::host::rig::{
    Elements, TITLE_BUFFER_BYTES, TitleWorld, in_child, in_child_with, title_buffer, unblocked_by, write_title,
};
use crate::hostmem::Pool;
use crate::pc_bindless::{TABLE_REFERENCE_TAG, bound_material, material_bound, material_destroyed};
use crate::pipeline::host::GraphicsState;
use windows::Win32::Graphics::Dxgi::Common::*;

mod direct;
mod inline_views;
mod lighting;
mod native;
mod sun_inputs;

const CS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/identity-heap-cs.dxbc");
const VS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/identity-heap-vs.dxbc");
const ROOT_VIEWS_CS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/sm66-seam-cs.dxbc");
const FAR_ROOT_VIEW_CS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/sm66-seam-stride104-cs.dxbc");
const PS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/identity-heap-ps.dxbc");
const MATERIAL_PS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/material-ps.dxbc");

const RECORDS: u32 = 64;
const RING: u32 = 16;
const NULL_CONSTANT: u32 = 7;
const TABLE: u32 = 20;
const PICKED: [u32; 2] = [40, 41];
const TITLE_STRIDE: u32 = 2044;
const PICKED_ELEMENT: u64 = 3;
const TARGET: u32 = 8;
const ROW_BYTES: u32 = 256;
const COLOUR: [f32; 4] = [0.25, -3.5, 1024.0, 1.0e-3];
const RESULTS: usize = 6;

struct Inputs {
    typed: [u64; 2],
    strided: [u64; 2],
    constants: u64,
    seed: u32,
}

impl Inputs {
    fn at(memory: u64, seed: u32) -> Self {
        Self {
            typed: [memory + 0x100, memory + 0x200],
            strided: [memory + 0x1000 + 2044 + 4, memory + 0x5000 + 2044 * 3 + 8],
            constants: memory + 0x310,
            seed,
        }
    }

    fn words(&self) -> [u32; RESULTS] {
        [0xA000_0000, 0xB000_0000, 0xC000_0000, 0xD000_0000, 0xE000_0000, 0xF000_0000].map(|tag| tag | self.seed)
    }

    fn write(&self) {
        let [typed, strided, picked_typed, picked_strided, ..] = self.words();
        for (at, word) in self.typed.into_iter().zip([typed, picked_typed]) {
            write_title(at, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { word } else { !word }));
        }
        for (at, word) in self.strided.into_iter().zip([strided, picked_strided]) {
            write_title(at, &[!word; TITLE_STRIDE as usize]);
            write_title(at + PICKED_ELEMENT * u64::from(TITLE_STRIDE) + 8, &[word]);
        }
        let [.., direct, raw] = self.words();
        write_title(self.constants, &[!direct, direct, !raw, raw]);
    }

    const UINT: Elements = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    const STRIDED: Elements = Elements::Structured { stride: TITLE_STRIDE };

    fn table(&self, world: &TitleWorld, table: u32, out: u64) {
        world.constants(world.handle(table), self.constants, 16);
        world.buffer(world.handle(table + 1), false, self.typed[0], 16, Self::UINT);
        world.buffer(world.handle(table + 2), false, self.strided[0], 4, Self::STRIDED);
        world.buffer(world.handle(table + 3), true, out, RESULTS as u32, Elements::Raw);
    }

    fn records(&self, world: &TitleWorld, table: u32, picked: [u32; 2], out: u64) {
        self.table(world, table, out);
        world.buffer(world.handle(picked[0]), false, self.typed[1], 16, Self::UINT);
        world.buffer(world.handle(picked[1]), false, self.strided[1], 4, Self::STRIDED);
    }

    fn expected(&self) -> [u32; RESULTS] {
        let mut words = self.words();
        words[0] += 1;
        words
    }
}

fn barrier(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: 0,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn heap_of(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, flags: D3D12_DESCRIPTOR_HEAP_FLAGS) -> ID3D12DescriptorHeap {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: 1, Flags: flags, NodeMask: 0 };
    unsafe { device.CreateDescriptorHeap(&desc) }.expect("a descriptor heap")
}

fn colour_target(device: &ID3D12Device) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(TARGET),
        Height: TARGET,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut target = None;
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut target)
    }
    .expect("a colour target");
    target.unwrap()
}

fn read(buffer: &ID3D12Resource, words: usize) -> Vec<u32> {
    let mut data = std::ptr::null_mut();
    unsafe {
        buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: words * 4 }), Some(&mut data)).expect("read back memory");
        let read = std::slice::from_raw_parts(data.cast::<u32>(), words).to_vec();
        buffer.Unmap(0, Some(&D3D12_RANGE::default()));
        read
    }
}

struct Target {
    texture: ID3D12Resource,
    _heap: ID3D12DescriptorHeap,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl Target {
    fn new(device: &ID3D12Device) -> Self {
        let heap = heap_of(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
        let texture = colour_target(device);
        let view = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe { device.CreateRenderTargetView(&texture, None, view) };
        Self { texture, _heap: heap, view }
    }

    fn bind(&self, list: &HostList) {
        let size = TARGET as i32;
        let to = list.list();
        unsafe {
            to.OMSetRenderTargets(1, Some(&self.view), false, None);
            to.ClearRenderTargetView(self.view, &[7.0; 4], None);
            to.RSSetViewports(&[D3D12_VIEWPORT { Width: size as f32, Height: size as f32, MaxDepth: 1.0, ..Default::default() }]);
            to.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size, bottom: size }]);
            to.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
        list.keep(&self.texture);
    }

    fn copy(&self, list: &HostList, pixels: &ID3D12Resource) {
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                Width: TARGET,
                Height: TARGET,
                Depth: 1,
                RowPitch: ROW_BYTES,
            },
        };
        list.keep(pixels);
        unsafe {
            list.list().ResourceBarrier(&[barrier(&self.texture, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let into = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(pixels),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            list.list().CopyTextureRegion(&into, 0, 0, 0, &from, None);
        }
    }
}

fn expect_pixels(pixels: &ID3D12Resource, colour: [f32; 4]) {
    let row = colour.map(f32::to_bits).repeat(TARGET as usize);
    for (y, read) in read(pixels, (ROW_BYTES * TARGET / 4) as usize).chunks(ROW_BYTES as usize / 4).enumerate() {
        assert_eq!(read[..row.len()], row, "row {y}");
    }
}

fn stored(host: &crate::host::Host, places: &[(u64, usize)]) -> Vec<Vec<u32>> {
    let copies = host.new_list().unwrap();
    let total: usize = places.iter().map(|(_, words)| words * 4).sum();
    let read_back = host.read_back_buffer(Pool::ReadBack, total as u64).unwrap();
    let mut offset = 0;
    for &(at, words) in places {
        let bytes = (words * 4) as u64;
        let shadow = crate::shadow::find(at, bytes).unwrap();
        unsafe { copies.list().CopyBufferRegion(&read_back, offset, &shadow.buffer, shadow.buffer_offset(at), bytes) };
        offset += bytes;
    }
    copies.mark_work();
    copies.close();
    host.execute(&[&copies]);
    let mut all = read(&read_back, total / 4).into_iter();
    places.iter().map(|&(_, words)| all.by_ref().take(words).collect()).collect()
}

fn admitted(host: &crate::host::Host) -> bool {
    let Err(why) = crate::pipeline::pc_root::check_pc_bindless_admission(&host.device) else { return true };
    assert!(std::env::var_os("LARP_TEST_REQUIRE_GPU").is_none(), "{why:?}");
    println!("SKIP SM 6.6: {why:?}");
    false
}

fn state_over(world: &TitleWorld) -> Box<State> {
    let mut state = Box::<State>::default();
    let heap: &crate::descriptor::Heap = &world.heap;
    state.set_heaps(&[std::ptr::from_ref(heap).cast_mut().cast()]);
    state
}

fn compute_pipeline(code: &'static [u8]) -> HostPipeline {
    HostPipeline::new(&[crate::pipeline::shader("compute", code)], None, false).expect("a PC compute pipeline")
}

fn graphics_pipeline(ps: &'static [u8]) -> HostPipeline {
    let state = GraphicsState::single_target(DXGI_FORMAT_R32G32B32A32_FLOAT);
    let stages = [crate::pipeline::shader("vertex", VS), crate::pipeline::shader("pixel", ps)];
    HostPipeline::new(&stages, Some(&state), false).expect("a PC graphics pipeline")
}

#[test]
fn pc_rebuilt_pipelines_share_one_name_and_lists_report_it_once() {
    if relay(in_child("draw::pc_pass::tests::pc_rebuilt_pipelines_share_one_name_and_lists_report_it_once")) {
        return;
    }
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let first = compute_pipeline(CS);
    let shaders: Vec<_> = first.stages.iter().map(|stage| (stage.shader.stage, stage.shader.hash.clone())).collect();
    let name = first.name;
    assert!(shaders.iter().all(|(_, hash)| name.contains(&hash.to_string())), "{name}");
    let names = crate::pipeline::host::interned_pipeline_names();
    drop(first);
    let again = compute_pipeline(CS);
    assert!(std::ptr::eq(again.name, name));
    assert_eq!(crate::pipeline::host::interned_pipeline_names(), names);

    let list = host.new_list().unwrap();
    for _ in 0..3 {
        list.keep_pipeline(&again.pso, &again.root, again.name);
        list.used_pipeline("[layer: position copies]");
    }
    let expected = std::collections::BTreeSet::from([name, "[layer: position copies]"]);
    assert_eq!(list.reported_pipelines_for_test(), (expected.iter().map(|name| (*name).to_owned()).collect(), format!("{expected:?}"), 2));
    println!("PASS SM 6.6 pipeline names");
}

#[test]
fn pc_pipelines_made_on_draw_threads_take_no_name_lock() {
    use crate::pipeline::host::intern_counts;
    use crate::pipeline::make::Pending;
    if relay(in_child("draw::pc_pass::tests::pc_pipelines_made_on_draw_threads_take_no_name_lock")) {
        return;
    }
    if !admitted(crate::host::host().unwrap()) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let state = Arc::new(GraphicsState::single_target(DXGI_FORMAT_R32G32B32A32_FLOAT));
    let shaders = vec![crate::pipeline::shader("vertex", VS), crate::pipeline::shader("pixel", PS)];
    let registered = Arc::new(Pending::new(shaders.clone(), Some(state.clone())));
    let quad = Pending::quad_of(&registered);
    let compute = Pending::new(vec![crate::pipeline::shader("compute", CS)], None);
    let title = crate::pipeline::test_pipeline_with(shaders, Some(state), graphics_pipeline(PS));
    let before = intern_counts();
    assert!(before.calls >= 4 && before.unique == 2 && before.while_drawing == 0, "{before:?}");

    let name = registered.made_by_its_waiting_draw_for_test().name;
    assert!(std::ptr::eq(quad.made_by_its_waiting_draw_for_test().name, name));
    assert_ne!(compute.made_by_its_waiting_draw_for_test().name, name);
    let cold = crate::pipeline::rect_gs_pipeline(title.as_this()).expect("the rectangle fallback");
    assert!(std::ptr::eq(cold.name, name));
    let warm = crate::pipeline::rect_gs_pipeline(title.as_this()).unwrap();
    assert!(std::ptr::eq(warm, cold));
    assert_eq!(intern_counts(), before, "four pipelines made on a drawing thread, cold and warm");
    println!("PASS SM 6.6 pipelines made on draw threads take no name lock");
}

fn relay(output: Option<String>) -> bool {
    let Some(log) = output else { return false };
    log.lines().filter(|line| line.contains("SM 6.6")).for_each(|line| println!("{line}"));
    true
}

#[test]
fn pc_identity_heap_draws_read_title_records_at_their_own_index() {
    if relay(in_child("draw::pc_pass::tests::pc_identity_heap_draws_read_title_records_at_their_own_index")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let identity = world.heap.host().and_then(HostHeap::identity).expect("an identity heap");

    let out = title_buffer(2);
    let kept = Inputs::at(world.memory, 0x11);
    let framed = Inputs::at(title_buffer(3), 0x22);
    let results = [out + 0x40, out + 0x84];
    kept.write();
    framed.write();
    kept.records(&world, TABLE, PICKED, results[0]);
    let ring = RECORDS + 4;
    framed.records(&world, ring, [PICKED[0] + 2, PICKED[1] + 2], results[1]);
    let colour = world.memory + 0x410;
    write_title(colour, &[4.0f32, -1.0, 9.0, 9.0].map(f32::to_bits));
    write_title(colour + 16, &COLOUR.map(f32::to_bits));
    world.constants(world.handle(TABLE + 8), colour, 32);

    let compute = compute_pipeline(CS);
    let graphics = graphics_pipeline(PS);
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    for (table, picked) in [(TABLE, PICKED), (ring, [PICKED[0] + 2, PICKED[1] + 2])] {
        state.set_constants(true, 1, &picked, 0);
        state.set_table(true, 2, world.handle(table));
        assert!(state.bind(&list, &compute, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
    }
    let recorder = state.pc.as_deref().unwrap();
    let title: Vec<u32> = recorder.seen.values().map(|seen| seen.bound.id).filter(|id| identity.holds(*id)).collect();
    assert_eq!(title.iter().copied().collect::<std::collections::BTreeSet<_>>(), (TABLE + 1..TABLE + 4).collect());

    state.set_table(false, 0, world.handle(TABLE + 8));
    let meta = graphics.pc_meta().unwrap();
    let shared = PcCbvBankSource::TableCbv { table_slot: 0, entry_idx: 0 };
    assert_eq!(meta.cbv_bank_sources.iter().filter(|source| **source == shared).count(), 1, "both stages read one direct bank");
    assert_eq!(meta.stages, [larp_shader_abi::pc::PcStage::Vs, larp_shader_abi::pc::PcStage::Ps]);
    let target = Target::new(&host.device);
    target.bind(&list);
    assert!(state.bind(&list, &graphics, false));
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    let before = state.pc.as_ref().unwrap().work;
    let bindings = (state.host_pipeline, state.host_roots, state.host_heaps);
    assert!(state.bind(&list, &graphics, false));
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    let mut recorder = state.pc.take().unwrap();
    assert_eq!((state.host_pipeline, state.host_roots, state.host_heaps), bindings);
    assert_eq!(recorder.work[PACK_HIT], before[PACK_HIT] + 1, "a direct bank can replay its row");
    assert!(recorder.work[ROOT_SKIP] >= before[ROOT_SKIP] + 2, "same inline constants and bank");
    let pass = Pass { list: &list, host: world.heap.host().unwrap(), pc: identity, pipeline: &graphics, meta, compute: false };
    let start = std::time::Instant::now();
    let (_, allocations) = crate::pacing::counting::allocations(|| {
        for _ in 0..2000 {
            std::hint::black_box(state.pack_pc(&mut recorder, &pass).unwrap());
        }
    });
    let hits = start.elapsed();
    assert_eq!((allocations, recorder.work[PACK_HIT]), (0, before[PACK_HIT] + 2001));
    let start = std::time::Instant::now();
    for _ in 0..2000 {
        recorder.forget_rows();
        std::hint::black_box(state.pack_pc(&mut recorder, &pass).unwrap());
    }
    println!("SM 6.6 pc pack 2000 repacks={:?} hits={hits:?} hit_allocations={allocations}", start.elapsed());
    let counts = recorder.work;
    world.constants(world.handle(TABLE + 8), colour + 16, 16);
    state.pack_pc(&mut recorder, &pass).unwrap();
    assert_eq!(recorder.work[PACK_MISS], counts[PACK_MISS] + 1);
    assert_eq!(recorder.work[ROW_MISS + RowMiss::Table as usize], counts[ROW_MISS + RowMiss::Table as usize] + 1);
    world.constants(world.handle(TABLE + 8), colour, 32);
    state.pc = Some(recorder);
    assert!(state.bind(&list, &graphics, false));
    assert_eq!(state.pc.as_ref().unwrap().work[PACK_MISS], counts[PACK_MISS] + 1, "the first contents still have their row");
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    let pixels = host.read_back_buffer(Pool::ReadBack, u64::from(ROW_BYTES * TARGET)).unwrap();
    target.copy(&list, &pixels);
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the draws are valid");

    let read = stored(host, &results.map(|at| (at, RESULTS)));
    assert_eq!(read, [kept.expected(), framed.expected()].map(Vec::from));
    expect_pixels(&pixels, COLOUR);
    drop(state);
    assert_eq!(identity.disagreements(), 0);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [5, 0, 0]);
    println!("PASS SM 6.6 identity-heap draws={draws} rejects={rejects}");
}

const TABLE_SGPR: u8 = 4;
const S_ENDPGM: u32 = 0xBF81_0000;
const LGKMCNT_0: u32 = 0xBF8C_C07F;
const VMCNT_0: u32 = 0xBF8C_3F70;
const INLINE_ZERO: u32 = 128;

#[derive(Clone, Copy)]
enum BufferOp {
    LoadFormatX = 0x00,
    LoadDword = 0x0C,
    StoreDword = 0x1C,
    AtomicAdd = 0x32,
}

#[derive(Clone, Copy)]
enum Addressing {
    Offset = 0,
    ByteInVgpr = 1,
    IndexInVgpr = 2,
}

fn s_zero(sgpr: u32) -> u32 {
    0xBE80_0300 | sgpr << 16 | INLINE_ZERO
}

fn s_load_entry(first_sgpr: u32, entry: u32) -> [u32; 2] {
    [0x3D << 26 | 2 << 18 | first_sgpr << 6 | u32::from(TABLE_SGPR) >> 1, 125 << 25 | entry * TITLE_RECORD_BYTES as u32]
}

fn v_set(vgpr: u32, value: u32) -> u32 {
    0x7E00_0200 | vgpr << 17 | INLINE_ZERO + value
}

fn v_add_uint(vgpr: u32, value: u32) -> u32 {
    0x25 << 25 | vgpr << 17 | vgpr << 9 | INLINE_ZERO + value
}

fn buffer_op(op: BufferOp, addressing: Addressing, [data, at, view]: [u32; 3], offset: u32) -> [u32; 2] {
    [0x38 << 26 | (op as u32) << 18 | (addressing as u32) << 12 | offset, INLINE_ZERO << 24 | view / 4 << 16 | data << 8 | at]
}

const PART: usize = 44;
const NATIVE_SIZE: usize = PART + 44;
const PACKED: usize = NATIVE_SIZE + 28;
const HEADER: usize = 16;

fn long(bytes: &[u8], at: usize) -> usize {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize
}

fn native_half(container: &[u8]) -> (Vec<u8>, usize) {
    const COMPUTE_RECORD: usize = HEADER + 0x60;
    let packed_bytes = long(container, PACKED - 16);
    let mut native = vec![0; long(container, PACKED - 8)];
    let packed = &container[PACKED..PACKED + packed_bytes];
    let (_, unpacked) = zlib_rs::decompress_slice(&mut native, packed, Default::default());
    assert_eq!(unpacked, zlib_rs::ReturnCode::Ok);
    let record = HEADER + long(&native, COMPUTE_RECORD);
    (native, record)
}

fn code_of(container: &[u8]) -> Vec<u32> {
    let (native, record) = native_half(container);
    let start = HEADER + long(&native, record);
    let bytes = u32::from_le_bytes(native[record + 8..record + 12].try_into().unwrap()) as usize;
    native[start..start + bytes].chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect()
}

fn with_code(container: &[u8], code: &[u32]) -> Vec<u8> {
    fn put(bytes: &mut [u8], at: usize, value: usize) {
        bytes[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes());
    }
    let (mut native, record) = native_half(container);
    native.truncate(HEADER + long(&native, record));
    native.extend(code.iter().flat_map(|word| word.to_le_bytes()));
    let payload = native.len() - HEADER;
    put(&mut native, 8, payload);
    put(&mut native, record + 8, size_of_val(code));
    let mut room = vec![0; zlib_rs::compress_bound(native.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut room, &native, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);
    let mut made = container[..PACKED].to_vec();
    put(&mut made, NATIVE_SIZE, 24 + packed.len());
    put(&mut made, PACKED - 16, packed.len());
    put(&mut made, PACKED - 8, native.len());
    made.extend_from_slice(packed);
    made.resize(made.len().next_multiple_of(4), 0);
    let size = made.len();
    put(&mut made, 24, size);
    put(&mut made, PART - 4, size - PART);
    put(&mut made, PART + 4, (size - PART) / 4);
    made
}

const READ_ENTRY: u32 = 1;
const WRITTEN_ENTRY: u32 = 3;
const ADDED: u32 = 5;

fn typed_and_raw_code() -> Vec<u32> {
    use Addressing::*;
    use BufferOp::*;
    const READ: u32 = 12;
    const WRITTEN: u32 = 20;
    const INDEX: u32 = 0;
    const BYTE: u32 = 7;
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1)];
    code.extend(s_load_entry(READ, READ_ENTRY));
    code.extend(s_load_entry(WRITTEN, WRITTEN_ENTRY));
    code.extend([LGKMCNT_0, v_set(INDEX, PICKED_ELEMENT as u32), v_set(BYTE, 4 * PICKED_ELEMENT as u32), v_set(5, ADDED)]);
    code.extend(buffer_op(LoadFormatX, IndexInVgpr, [1, INDEX, READ], 0));
    code.extend(buffer_op(LoadDword, ByteInVgpr, [2, BYTE, READ], 0));
    code.extend(buffer_op(LoadFormatX, IndexInVgpr, [3, INDEX, WRITTEN], 0));
    code.extend(buffer_op(LoadDword, ByteInVgpr, [4, BYTE, WRITTEN], 0));
    code.extend([VMCNT_0, v_add_uint(1, 1), v_add_uint(3, 1)]);
    code.extend(buffer_op(AtomicAdd, Offset, [5, 0, WRITTEN], 4));
    for (data, element) in [(1, 4), (2, 5), (3, 6), (4, 7)] {
        code.extend(buffer_op(StoreDword, Offset, [data, 0, WRITTEN], 4 * element));
    }
    code.push(S_ENDPGM);
    code
}

#[test]
fn pc_typed_entries_a_shader_also_reads_raw_get_a_raw_view_of_the_same_bytes() {
    if relay(in_child("draw::pc_pass::tests::pc_typed_entries_a_shader_also_reads_raw_get_a_raw_view_of_the_same_bytes")) {
        return;
    }
    const ELEMENTS: usize = 16;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let identity = world.heap.host().and_then(HostHeap::identity).expect("an identity heap");
    let (read_at, written_at) = (world.memory + 0x10c, title_buffer(2) + 0x44);
    let read_words: [u32; ELEMENTS] = std::array::from_fn(|i| 0xAA00_0000 | i as u32);
    let written_words: [u32; ELEMENTS] = std::array::from_fn(|i| 0xBB00_0100 | i as u32);
    write_title(read_at, &read_words);
    write_title(written_at, &written_words);
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    world.buffer(world.handle(TABLE + READ_ENTRY), false, read_at, ELEMENTS as u32, uint);
    world.buffer(world.handle(TABLE + WRITTEN_ENTRY), true, written_at, ELEMENTS as u32, uint);

    let pipeline = compute_pipeline(Box::leak(with_code(CS, &typed_and_raw_code()).into_boxed_slice()));
    let sources: Vec<_> = pipeline.pc_meta().unwrap().binding_sources.iter().map(|(_, source)| *source).collect();
    for entry in [READ_ENTRY, WRITTEN_ENTRY] {
        let (table_slot, entry_idx) = (2, entry as u16);
        assert!(sources.contains(&PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false }));
        assert!(sources.contains(&PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx }));
    }
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    state.set_table(true, 2, world.handle(TABLE));
    assert!(state.bind(&list, &pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    let recorder = state.pc.as_deref().unwrap();
    let shown = |entry: u32, kind: ViewKind| {
        let bound = recorder.seen[&(u64::from(TABLE + entry), kind as u8)].bound;
        assert!(bound.valid);
        (bound.id, bound.raw_bias, bound.byte_length)
    };
    let bytes = 4 * ELEMENTS as u32;
    let transient = identity.pool().layout().transient.clone();
    for (entry, typed, raw, bias) in [
        (READ_ENTRY, ViewKind::TypedBufferUint, ViewKind::RawBuffer, 0xc),
        (WRITTEN_ENTRY, ViewKind::UavTypedBufferUint, ViewKind::UavRawBuffer, 4),
    ] {
        assert_eq!(shown(entry, typed), (TABLE + entry, 0, bytes));
        let (id, raw_bias, length) = shown(entry, raw);
        assert!(transient.contains(&id));
        assert_eq!((raw_bias, length), (bias, bytes));
    }
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatch is valid");

    let picked = PICKED_ELEMENT as usize;
    let mut expected = written_words;
    expected[1] += ADDED;
    expected[4] = read_words[picked] + 1;
    expected[5] = read_words[picked];
    expected[6] = written_words[picked] + 1;
    expected[7] = written_words[picked];
    assert_eq!(stored(host, &[(written_at, ELEMENTS)]), [Vec::from(expected)]);
    drop(state);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [1, 0, 0]);
    println!("PASS SM 6.6 typed-and-raw-entry draws={draws} rejects={rejects}");
}

fn doubling_code() -> Vec<u32> {
    const VIEW: u32 = 20;
    const PLACE: u32 = 4 * PICKED_ELEMENT as u32;
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1)];
    code.extend(s_load_entry(VIEW, WRITTEN_ENTRY));
    code.extend([LGKMCNT_0, v_set(0, PICKED_ELEMENT as u32)]);
    code.extend(buffer_op(BufferOp::LoadFormatX, Addressing::IndexInVgpr, [1, 0, VIEW], 0));
    code.extend([VMCNT_0, v_add_uint(1, 1)]);
    code.extend(buffer_op(BufferOp::AtomicAdd, Addressing::Offset, [1, 0, VIEW], PLACE));
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [1, 0, VIEW], PLACE + 4));
    code.push(S_ENDPGM);
    code
}

fn uploaded_object(resource: usize) -> u64 {
    use crate::bufobj::{Heap, Object};
    let at = title_buffer(resource);
    let object = Object::new(at as usize, TITLE_BUFFER_BYTES as usize, 8, 1, Heap::WcHeap, false, false, false, true);
    crate::shadow::register_object(object);
    at
}

#[test]
fn pc_first_write_to_an_uploaded_buffer_loads_typed_and_adds_raw_in_one_buffer() {
    if relay(in_child("draw::pc_pass::tests::pc_first_write_to_an_uploaded_buffer_loads_typed_and_adds_raw_in_one_buffer")) {
        return;
    }
    const ELEMENTS: usize = 16;
    const SHOWN_BEFORE: u32 = TABLE + 8;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let heap = world.heap.host().unwrap();
    let identity = heap.identity().expect("an identity heap");
    let transient = identity.pool().layout().transient.clone();
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    let tables = [(TABLE, uploaded_object(2) + 0x44, 0x0100_0001), (SHOWN_BEFORE, uploaded_object(3) + 0x84, 0x0200_0001)];
    let title = |seed: u32| -> [u32; ELEMENTS] { std::array::from_fn(|i| seed + i as u32) };
    let uploaded = |at| crate::shadow::find(at, 4 * ELEMENTS as u64).unwrap().uploaded();
    for (table, at, seed) in tables {
        write_title(at, &title(seed));
        world.buffer(world.handle(table + WRITTEN_ENTRY), true, at, ELEMENTS as u32, uint);
    }
    heap.title_pc_view(SHOWN_BEFORE + WRITTEN_ENTRY, identity_of(record_at(&world, SHOWN_BEFORE + WRITTEN_ENTRY)), &mut RecordRead::default()).unwrap();
    assert!(tables.iter().all(|&(_, at, _)| uploaded(at)));

    let pipeline = compute_pipeline(Box::leak(with_code(CS, &doubling_code()).into_boxed_slice()));
    let sources: Vec<_> = pipeline.pc_meta().unwrap().binding_sources.iter().map(|(_, source)| *source).collect();
    let (table_slot, entry_idx) = (2, WRITTEN_ENTRY as u16);
    assert!(sources.contains(&PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false }));
    assert!(sources.contains(&PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx }));
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let stores_end = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    for (table, at, _) in tables {
        for _ in 0..2 {
            state.set_table(true, 2, world.handle(table));
            assert!(state.bind(&list, &pipeline, true));
            unsafe { list.list().Dispatch(1, 1, 1) };
            unsafe { list.list().ResourceBarrier(&[stores_end.clone()]) };
            assert!(!uploaded(at), "a buffer shaders write leaves the uploaded ones");
            let seen = &state.pc.as_deref().unwrap().seen;
            let views = [ViewKind::UavTypedBufferUint, ViewKind::UavRawBuffer];
            let [typed, raw] = views.map(|kind| &seen[&(u64::from(table + WRITTEN_ENTRY), kind as u8)]);
            let copy = crate::shadow::find(at, 4).unwrap();
            assert_eq!([typed.buffer, raw.buffer], [copy.buffer.as_raw() as usize; 2]);
            assert!(typed.bound.valid && raw.bound.valid && transient.contains(&raw.bound.id));
            if table == SHOWN_BEFORE {
                assert!(transient.contains(&typed.bound.id), "the title's slot still shows the buffer it was made over");
            } else {
                assert_eq!(typed.bound.id, table + WRITTEN_ENTRY);
            }
        }
    }
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatches are valid");

    let expected = tables.map(|(_, _, seed)| {
        let mut words = title(seed);
        let picked = PICKED_ELEMENT as usize;
        words[picked + 1] = 2 * words[picked] + 2;
        words[picked] = 4 * words[picked] + 3;
        Vec::from(words)
    });
    assert_eq!(stored(host, &tables.map(|(_, at, _)| (at, ELEMENTS))), expected);
    drop(state);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [4, 0, 0]);
    println!("PASS SM 6.6 first-write-one-buffer draws={draws} rejects={rejects}");
}

#[test]
fn pc_only_list_in_flight_keeps_the_released_view_it_reads_until_its_fence() {
    if relay(in_child("draw::pc_pass::tests::pc_only_list_in_flight_keeps_the_released_view_it_reads_until_its_fence")) {
        return;
    }
    use crate::queues::{COMPUTE, GRAPHICS};
    const READ: u32 = TABLE + READ_ENTRY;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let heap = world.heap.host().unwrap();
    let out = title_buffer(2);
    let results = [out + 0x40, out + 0x80];
    let inputs = Inputs::at(world.memory, 0x33);
    inputs.write();
    inputs.records(&world, TABLE, PICKED, results[0]);
    let width = TITLE_BUFFER_BYTES as u32;
    let object = crate::resource::addressed_for_paging_test(world.memory, &[1, 0, 0, 0, width, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0]);
    let first = ((inputs.typed[0] - world.memory) / 4) as u32;
    let uint = [DXGI_FORMAT_R32_UINT.0 as u32, 1, 0x1688, 0, first, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), object, &uint, world.handle(READ));

    let pipeline = compute_pipeline(CS);
    let dispatch = |table: u32, picked: [u32; 2]| {
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        state.set_constants(true, 1, &picked, 0);
        state.set_table(true, 2, world.handle(table));
        assert!(state.bind(&list, &pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        list.mark_work();
        list.close();
        list
    };
    let empty = || {
        let list = host.new_list().unwrap();
        list.close();
        list
    };
    let reader = dispatch(TABLE, PICKED);
    assert!(!reader.keeps_view_heap(&heap.heap), "the list reads the identity heap alone");
    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    host.with_queue(GRAPHICS, |queue| unsafe { queue.Wait(&gate, 1) }).unwrap();
    let (q_read, read, _) = host.submit_t4_cross_test(&[&reader], GRAPHICS, false);
    crate::resource::release_paging_test_texture(object);
    assert!(crate::descriptor::view(world.handle(READ)).is_none(), "the title released the view's buffer");

    let beside = empty();
    let (q_other, other, _) = host.submit_t4_cross_test(&[&beside], COMPUTE, false);
    let kept_in_flight = heap.keeps(READ);
    unsafe { gate.Signal(1) }.unwrap();
    host.wait_for_fence_test(q_read, read, 0);
    host.wait_for_fence_test(q_other, other, 0);
    assert_eq!(stored(host, &[(results[0], RESULTS)]), [Vec::from(inputs.expected())], "the list read the slot as it was");
    assert!(kept_in_flight, "the slot keeps its buffer while the list may read it");

    crate::host::test_finish_in_flight(crate::host::started());
    let after = empty();
    let (q_swept, swept, _) = host.submit_t4_cross_test(&[&after], COMPUTE, false);
    host.wait_for_fence_test(q_swept, swept, 0);
    crate::host::test_finish_in_flight(crate::host::started());
    assert!(!heap.keeps(READ), "the slot lets its buffer go once the list has run");
    inputs.table(&world, RECORDS, results[1]);
    let raw_nulls_read_zero = !crate::host::on_wine();
    let pick = usize::from(raw_nulls_read_zero);
    let mut picked = PICKED;
    picked[pick] = READ;
    host.execute(&[&dispatch(RECORDS, picked)]);
    let mut nulled = inputs.expected();
    nulled[2 + pick] = 0;
    assert_eq!(stored(host, &[(results[1], RESULTS)]), [Vec::from(nulled)], "the identity slot shows nothing");
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [2, 0, 0]);
    println!("PASS SM 6.6 released-view-in-flight draws={draws} rejects={rejects}");
}

struct Instance {
    allocation: u64,
    block: u64,
    typed: [u64; 2],
    strided: u64,
}

impl Instance {
    const TYPED: [u32; 2] = [0x1111_0001, 0x2222_0001];
    const STRIDED: u32 = 0x3333_0001;
    const BLOCK: u32 = 0x4444_0001;

    fn write(&self) {
        for (at, word) in self.typed.into_iter().zip(Self::TYPED) {
            write_title(at, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { word } else { !word }));
        }
        write_title(self.strided, &[!Self::STRIDED; TITLE_STRIDE as usize]);
        write_title(self.strided + PICKED_ELEMENT * u64::from(TITLE_STRIDE) + 8, &[Self::STRIDED]);
        write_title(self.block, &[!Self::BLOCK, 0, !Self::BLOCK, Self::BLOCK]);
    }

    fn table(&self, world: &TitleWorld, table: u32, [typed, strided]: [u32; 2]) {
        material_bound(self.allocation);
        for (entry, index) in [typed, strided].into_iter().enumerate() {
            refer(world.handle(table + entry as u32), index);
        }
        world.constants(world.handle(table + 2), self.block, 16);
    }
}

fn refer(at: u64, index: u32) {
    let key = bound_material().expect("a bound material");
    let (low, high) = (key.allocation as u32, (key.allocation >> 32) as u32);
    write_title(at, &[TABLE_REFERENCE_TAG, index, low, high, key.generation, 0, 0, 0]);
}

struct EnginePass {
    constants: u64,
    raw: u64,
    out: u64,
}

impl EnginePass {
    const RAW: u32 = 0x5555_0001;
    const DIRECT: u32 = 0x6666_0001;
    const BYTES: u32 = 0x7777_0001;

    fn write(&self) {
        write_title(self.constants, &[4.0f32.to_bits(), (-1.0f32).to_bits(), 0, Self::BYTES, Self::DIRECT, 0, 0, 0]);
        write_title(self.raw, &[0, 0, 0, Self::RAW]);
    }

    fn table(&self, world: &TitleWorld, table: u32, raw: u32) {
        self.table_with_words(world, table, raw, RESULTS as u32);
    }

    fn table_with_words(&self, world: &TitleWorld, table: u32, raw: u32, words: u32) {
        world.constants(world.handle(table), self.constants, 32);
        refer(world.handle(table + 1), raw);
        world.buffer(world.handle(table + 2), true, self.out, words, Elements::Raw);
    }
}

#[test]
fn pc_material_draws_read_ids_from_the_selected_pass_layout() {
    const CASE: &str = "draw::pc_pass::tests::pc_material_draws_read_ids_from_the_selected_pass_layout";
    if relay(in_child_with(CASE, &[("LARP_PC_HYBRID_B4B5", "selective")])) {
        for mode in ["0", "all", "nonmat"] {
            relay(in_child_with(CASE, &[("LARP_PC_HYBRID_B4B5", mode)]));
        }
        return;
    }
    const TYPED: [u32; 2] = [30, 31];
    const STRIDED: u32 = 32;
    const RAW: u32 = 33;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let identity = world.heap.host().and_then(HostHeap::identity).expect("an identity heap");
    let memory = world.memory;
    let fed = title_buffer(2);
    let out = title_buffer(3);
    let instance = Instance {
        allocation: 0x7000_1000,
        block: fed + 0x340,
        typed: [memory + 0x100, memory + 0x200],
        strided: memory + 0x1000 + 2044 + 4,
    };
    let rotated = EnginePass { constants: memory + 0x410, raw: memory + 0x500, out: out + 0x40 };
    let settled = EnginePass { out: out + 0x80, ..rotated };
    instance.write();
    rotated.write();
    let card = Shadow::fed_copy_for_test(fed, TITLE_BUFFER_BYTES).expect("a fed heap");
    assert!(crate::heapfeed::fill(&card));
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    for (index, at) in TYPED.into_iter().zip(instance.typed) {
        world.buffer(world.handle(index), false, at, 16, uint);
    }
    world.buffer(world.handle(STRIDED), false, instance.strided, 4, Elements::Structured { stride: TITLE_STRIDE });
    world.buffer(world.handle(RAW), false, rotated.raw, 4, Elements::Raw);

    let material = graphics_pipeline(MATERIAL_PS);
    let hybrid = larp_shader_abi::pc::pc_hybrid_b4b5() == larp_shader_abi::pc::PcHybridB4B5::All;
    assert_eq!(material.pc_meta().unwrap().material == Default::default(), hybrid);
    let pass = compute_pipeline(ROOT_VIEWS_CS);
    let target = Target::new(&host.device);
    let list = host.new_list().unwrap();
    target.bind(&list);
    let mut state = state_over(&world);
    let mut draw = |tables: [u32; 2], engine: &EnginePass, typed: u32| {
        instance.table(&world, tables[1], [typed, STRIDED]);
        engine.table(&world, tables[0], RAW);
        for (slot, table) in tables.into_iter().enumerate() {
            state.set_table(false, slot as u32, world.handle(table));
        }
        assert!(state.bind(&list, &material, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        let recorder = state.pc.as_deref().unwrap();
        recorder.last_record.as_ref().map(|record| (record.material_id(), record.words(recorder).unwrap().to_vec()))
    };
    let book = identity.book();
    let ring = RECORDS;
    let first = draw([ring, ring + 3], &rotated, TYPED[0]);
    assert_eq!((book.len(), book.published()), (usize::from(!hybrid), u64::from(!hybrid)));
    let again = draw([ring, ring + 3], &rotated, TYPED[0]);
    assert_eq!(again, first, "a material nothing moved under keeps its record");
    let unlocked = unblocked_by(|| identity.hold_shared_locks(), || draw([ring, ring + 3], &rotated, TYPED[0]));
    assert_eq!(unlocked, first);
    assert_eq!(book.published(), u64::from(!hybrid));
    let streamed = draw([ring + 6, ring + 9], &settled, TYPED[1]);
    if hybrid {
        assert_eq!((book.len(), book.published()), (0, 0));
        assert_eq!((first, streamed), (None, None));
    } else {
        let (first, streamed) = (first.unwrap(), streamed.unwrap());
        assert_eq!((book.len(), book.published()), (1, 2), "a streamed view publishes the material's next version");
        assert_ne!(streamed.0, first.0, "the first version remains available to the earlier draws");
        let moved: Vec<_> = first.1.iter().zip(&streamed.1).map(|(a, b)| (*a, *b)).filter(|(a, b)| a != b).collect();
        assert_eq!(moved, [(1, 2), (TYPED[0], TYPED[1])], "the version and the streamed row changed");
        assert!(first.0 != 0 && first.1.contains(&STRIDED));
    }

    let shared = out + 0x100;
    let words = memory + 0x600;
    write_title(shared, &[0x0100_0000, 0, 0, 0]);
    write_title(words, &[0x0020_0000, 0, 0, 0]);
    state.set_view(true, 0, shared, 256);
    state.set_view(true, 1, words, 256);
    assert!(state.bind(&list, &pass, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    assert!(pass.pc_meta().unwrap().material == Default::default(), "an engine pass reads no material record");

    let pixels = host.read_back_buffer(Pool::ReadBack, u64::from(ROW_BYTES * TARGET)).unwrap();
    target.copy(&list, &pixels);
    list.mark_work();
    list.close();
    material_destroyed(instance.allocation);
    assert_eq!(book.len(), 0);
    let live = identity.records().live_dwords();
    assert_eq!(live > 0, !hybrid, "the legacy layout holds its material records until the list runs");
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the draws are valid");

    let expected = |typed: u32| {
        vec![typed + 1, Instance::STRIDED, Instance::BLOCK, EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES]
    };
    let read = stored(host, &[(rotated.out, RESULTS), (settled.out, RESULTS), (shared, 1)]);
    assert_eq!(read, [expected(Instance::TYPED[0]), expected(Instance::TYPED[1]), vec![0x0220_0000]]);
    expect_pixels(&pixels, [1.0; 4]);
    drop(state);
    drop(list);
    assert_eq!(identity.disagreements(), 0);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [5, 0, 0]);
    println!("PASS SM 6.6 material-dispatcher draws={draws} rejects={rejects}");
}

#[test]
fn pc_reference_tables_hold_whole_records_again_for_a_legacy_draw() {
    if relay(in_child("draw::pc_pass::tests::pc_reference_tables_hold_whole_records_again_for_a_legacy_draw")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    world.buffer(world.handle(30), false, world.memory + 0x100, 16, uint);
    world.buffer(world.handle(31), true, world.memory + 0x200, 16, Elements::Raw);
    let table = RECORDS + 2;
    material_bound(0x7000_1000);
    refer(world.handle(table), 30);
    world.constants(world.handle(table + 1), world.memory, 16);
    refer(world.handle(table + 2), 31);
    refer(world.handle(table + 3), 30);
    let records = |at: u32| -> [[u32; 8]; 4] { std::array::from_fn(|i| read_record::<8>(world.handle(at + i as u32))) };
    let before = records(table);
    let whole = |index: u32| read_record::<8>(world.handle(index));

    let mut layout = [0u32; 9];
    layout[2] = 4 | 1 << 24;
    layout[3] = 1 << 8 | 1 << 24;
    layout[6..].copy_from_slice(&[0, 2 << 16, 1 << 16]);
    let mut state = state_over(&world);
    crate::tablefill::filled(world.handle(table), layout.as_ptr() as u64);
    state.set_table(false, 0, world.handle(table));
    state.bind_legacy_fallback(false);
    assert_eq!(records(table), [whole(30), before[1], whole(31), before[3]], "the entries its layout names, and no other");
    assert_eq!(whole(30)[0], VIEW_TAG);
    drop(state);
    assert_eq!(pc_counts(), [0, 1, 0]);
}

#[test]
fn pc_draw_without_an_identity_heap_is_refused_and_counted() {
    if relay(in_child("draw::pc_pass::tests::pc_draw_without_an_identity_heap_is_refused_and_counted")) {
        return;
    }
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let pipeline = compute_pipeline(ROOT_VIEWS_CS);
    let list = host.new_list().unwrap();
    let mut state = Box::<State>::default();
    assert!(!state.bind(&list, &pipeline, true));
    drop(state);
    list.close();
    assert_eq!(pc_counts(), [0, 0, 1]);
}

#[test]
fn pc_open_textures_follow_what_a_legacy_mirror_shader_can_reach() {
    if relay(in_child("draw::pc_pass::tests::pc_open_textures_follow_what_a_legacy_mirror_shader_can_reach")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let inputs = Inputs::at(world.memory, 0x11);
    inputs.write();
    inputs.records(&world, TABLE, PICKED, title_buffer(2));
    let mut pipeline = compute_pipeline(CS);
    let access = pipeline.pc_meta().unwrap().access_summary;
    assert!(access.uses_side_shift && access.uses_legacy_mirror, "the fixture picks by index");
    let bound = |pipeline: &HostPipeline| {
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        state.set_constants(true, 1, &PICKED, 0);
        state.set_table(true, 2, world.handle(TABLE));
        assert!(state.bind(&list, pipeline, true));
        list.close();
        list.texture_touch_for_test()
    };
    assert!(!pipeline.stages[0].plan.picks_textures, "it only touches buffers");
    assert_eq!(bound(&pipeline), (false, vec![]));
    pipeline.stages[0].plan.picks_textures = true;
    assert_eq!(bound(&pipeline), (true, vec![]));
}

#[test]
fn pc_first_draw_after_a_cut_sets_the_fixed_state_and_a_dispatch_does_not() {
    if relay(in_child("draw::pc_pass::tests::pc_first_draw_after_a_cut_sets_the_fixed_state_and_a_dispatch_does_not")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let inputs = Inputs::at(world.memory, 0x11);
    inputs.write();
    inputs.records(&world, TABLE, PICKED, title_buffer(2));
    world.constants(world.handle(TABLE + 8), world.memory + 0x410, 32);
    let (compute, graphics) = (compute_pipeline(CS), graphics_pipeline(PS));
    let list = host.new_closed_list().unwrap();
    list.begin_title();
    let mut state = state_over(&world);
    state.set_constants(true, 1, &PICKED, 0);
    state.set_table(true, 2, world.handle(TABLE));
    state.set_table(false, 0, world.handle(TABLE + 8));
    state.replay(&list);
    state.set_topology(&list, 4);
    assert!(list.unopened());
    assert!(state.bind(&list, &compute, true));
    assert!(state.fixed_state_owed);
    assert!(state.bind(&list, &graphics, false));
    assert!(!state.fixed_state_owed);
    list.close();
}

#[repr(align(32))]
#[derive(Clone, Copy)]
struct Record([u32; 8]);

struct FreshTables {
    memory: Box<[Record]>,
    next: usize,
    layout: Box<[u32; 9]>,
}

impl FreshTables {
    fn new(records: usize) -> Self {
        Self { memory: vec![Record([0; 8]); records].into(), next: 0, layout: Box::new([0; 9]) }
    }

    fn room(&mut self, records: usize) -> u64 {
        if self.next + records > self.memory.len() {
            self.next = 0;
        }
        let at = self.memory[self.next..].as_mut_ptr() as u64;
        self.next += records;
        at
    }

    fn fill(&mut self, records: &[Record]) -> u64 {
        let at = self.room(records.len());
        unsafe { std::ptr::copy_nonoverlapping(records.as_ptr(), at as *mut Record, records.len()) };
        crate::tablefill::filled(at, self.layout.as_ptr() as u64);
        at
    }
}

fn record_at(world: &TitleWorld, index: u32) -> Record {
    Record(read_record::<8>(world.handle(index)))
}

fn identity_of(record: Record) -> u64 {
    Head::view(record.0[..5].try_into().unwrap())
}

fn feed(at: u64) {
    let card = Shadow::fed_copy_for_test(at, TITLE_BUFFER_BYTES).expect("a fed heap");
    assert!(crate::heapfeed::fill(&card));
}

fn fed_buffer(resource: usize) -> u64 {
    let at = title_buffer(resource);
    write_title(at, &std::array::from_fn::<_, 0x1200, _>(|i| 0x0101 * i as u32 + 7));
    feed(at);
    at
}

const MOVING_ROOTS_CS: &[u8] = include_bytes!("../../../../larp-shader/tests/pc-fixtures/root-cbv-overflow-cs.dxbc");

struct MovingRoots {
    roots: u64,
    step: u64,
}

impl MovingRoots {
    const TABLE_SLOT: u32 = 5;
    const DEMOTED_SLOT: u32 = 3;

    fn bind(&mut self, state: &mut State, list: &HostList, pipeline: &HostPipeline, table: u64) -> [u64; WORK_COUNTS] {
        let before = state.pc.as_ref().map_or([0; WORK_COUNTS], |rec| rec.work.0);
        self.step += 1;
        for slot in 0..Self::DEMOTED_SLOT {
            state.set_view(true, slot, self.roots + 0x100 * (1 + (self.step * 3 + u64::from(slot)) % 64), 256);
        }
        state.set_view(true, Self::DEMOTED_SLOT, self.roots, 256);
        state.set_constants(true, 4, &[self.step as u32], 0);
        state.set_table(true, Self::TABLE_SLOT, table);
        assert!(state.bind(list, pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        let after = state.pc.as_ref().unwrap().work.0;
        std::array::from_fn(|at| after[at] - before[at])
    }
}

fn missed(work: &[u64; WORK_COUNTS], why: RowMiss) -> bool {
    (work[PACK_HIT], work[PACK_MISS], work[ROW_MISS + why as usize]) == (0, 1, 1)
}

fn hit(work: &[u64; WORK_COUNTS]) -> bool {
    (work[PACK_HIT], work[PACK_MISS], work[SEEN_MISS]) == (1, 0, 0)
}

#[test]
fn pc_rows_hit_by_content_at_fresh_addresses_under_moving_roots_and_miss_any_changed_word() {
    if relay(in_child("draw::pc_pass::tests::pc_rows_hit_by_content_at_fresh_addresses_under_moving_roots_and_miss_any_changed_word")) {
        return;
    }
    const VIEWS: [u32; 3] = [30, 31, 32];
    const WORDS: usize = 64;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = fed_buffer(2);
    let mut roots = MovingRoots { roots: fed, step: 0 };
    let outs = [fed + 0x8040, fed + 0x9084, fed + 0xa0c4];
    for (index, out) in VIEWS.into_iter().zip(outs) {
        world.buffer(world.handle(index), true, out, WORDS as u32, Elements::Raw);
    }
    material_bound(0x7000_1000);
    refer(world.handle(RECORDS), VIEWS[0]);
    let referred = record_at(&world, RECORDS);
    let [first, second, _] = VIEWS.map(|index| record_at(&world, index));
    let pipeline = compute_pipeline(MOVING_ROOTS_CS);
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let mut tables = FreshTables::new(256);
    let mut draw = |state: &mut State, record: Record| {
        let table = tables.fill(&[record]);
        roots.bind(state, &list, &pipeline, table)
    };

    assert!(missed(&draw(&mut state, first), RowMiss::NoRow));
    let again = draw(&mut state, first);
    assert!(hit(&again), "the same contents at a new address, under moved roots: {again:?}");
    assert_eq!((again[RAW_CREATE], again[WORDS_WRITTEN], again[HOLD_ADDREF]), (0, 0, 0));
    assert!(missed(&draw(&mut state, second), RowMiss::Table));
    for record in [first, second, first, first, second] {
        let work = draw(&mut state, record);
        assert!(hit(&work), "interleaved contents keep a row each: {work:?}");
    }

    for word in 0..3 {
        let mut changed = first;
        changed.0[word] ^= 0x40;
        let work = draw(&mut state, changed);
        assert!(missed(&work, RowMiss::Table), "word {word}: {work:?}");
        assert_eq!(work[SEEN_HIT], 0, "nothing of the old contents is used");
        draw(&mut state, first);
    }
    draw(&mut state, referred);
    assert!(hit(&draw(&mut state, referred)), "a record named by reference");
    for word in 0..5 {
        let mut changed = referred;
        changed.0[word] ^= 1;
        let work = draw(&mut state, changed);
        assert!(missed(&work, RowMiss::Table), "reference word {word}: {work:?}");
        draw(&mut state, referred);
    }

    let heap = world.heap.host().unwrap();
    let kept_first = Box::new(first);
    assert!(hit(&draw(&mut state, referred)));
    assert!(heap.shows_record(VIEWS[0], identity_of(first)));
    world.buffer(world.handle(VIEWS[0]), true, outs[2], WORDS as u32, Elements::Raw);
    assert!(missed(&draw(&mut state, referred), RowMiss::Table), "the record behind the reference changed");
    let moved = identity_of(record_at(&world, VIEWS[0]));
    assert!(moved != identity_of(first) && heap.shows_record(VIEWS[0], moved));
    crate::descriptor::copy_simple(std::ptr::null(), 1, world.handle(VIEWS[0]), kept_first.0.as_ptr() as u64, 0);
    assert_eq!(record_at(&world, VIEWS[0]).0, first.0);
    let back = draw(&mut state, referred);
    assert_eq!((back[PACK_HIT], back[PACK_MISS]), (0, 1), "the slot last showed the other view");
    assert!(heap.shows_record(VIEWS[0], identity_of(first)));
    assert!(hit(&draw(&mut state, referred)));
    state.pc.as_mut().unwrap().leave_list();
    assert!(state.pc.as_ref().unwrap().row_for(&RowKey::default()).1 == RowFound::New(RowMiss::NoRow));

    list.mark_work();
    list.close();
    host.execute(&[&list]);
    drop(state);
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([fallback, rejects], [0, 0]);
    println!("PASS SM 6.6 content-rows draws={draws} rejects={rejects}");
}

#[test]
fn pc_replayed_rows_store_what_whole_packs_store() {
    if relay(in_child("draw::pc_pass::tests::pc_replayed_rows_store_what_whole_packs_store")) {
        return;
    }
    const WORDS: usize = 64;
    const VIEWS: u32 = 8;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = fed_buffer(2);
    let card = crate::shadow::find(fed, 4).unwrap();
    assert!(card.fed());
    let pipeline = compute_pipeline(MOVING_ROOTS_CS);
    let order = [0u32, 1, 0, 2, 1, 0, 3, 3, 2, 4, 0, 5, 6, 7, 1, 7];
    let [replayed, whole] = [true, false].map(|replays| {
        let memory = title_buffer(if replays { 3 } else { 4 });
        for view in 0..VIEWS {
            let at = memory + 0x400 * u64::from(view) + 4 * u64::from(view);
            write_title(at, &[0; WORDS]);
            world.buffer(world.handle(30 + view), true, at, WORDS as u32, Elements::Raw);
        }
        let records: Vec<_> = (0..VIEWS).map(|view| record_at(&world, 30 + view)).collect();
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        let mut tables = FreshTables::new(256);
        let mut roots = MovingRoots { roots: fed, step: 0 };
        for view in order {
            if !replays && let Some(recorder) = state.pc.as_mut() {
                recorder.forget_rows();
                recorder.seen.clear();
                recorder.backings.clear();
                recorder.raws.clear();
            }
            let table = tables.fill(&[records[view as usize]]);
            roots.bind(&mut state, &list, &pipeline, table);
        }
        list.mark_work();
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        stored(host, &[(memory, 0x400 * VIEWS as usize / 4 + WORDS)])
    });
    assert!(whole[0].iter().filter(|word| **word != 0).count() >= VIEWS as usize, "every view was written");
    assert_eq!(replayed, whole);
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([fallback, rejects], [0, 0]);
    println!("PASS SM 6.6 replayed-rows draws={draws} rejects={rejects}");
}

#[test]
fn pc_side_words_are_written_only_for_pipelines_that_read_them() {
    if relay(in_child("draw::pc_pass::tests::pc_side_words_are_written_only_for_pipelines_that_read_them")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let identity = world.heap.host().and_then(HostHeap::identity).unwrap();
    let fed = fed_buffer(2);
    let inputs = Inputs::at(world.memory, 0x44);
    inputs.write();
    inputs.records(&world, TABLE, PICKED, fed + 0x8044);
    let records: [Record; 4] = std::array::from_fn(|entry| record_at(&world, TABLE + entry as u32));
    let [silent, reader] = [MOVING_ROOTS_CS, CS].map(compute_pipeline);
    let read = |pipeline: &HostPipeline| {
        let access = pipeline.pc_meta().unwrap().access_summary;
        (access.uses_side_shift, access.uses_side_stride)
    };
    assert_eq!([read(&silent), read(&reader)], [(false, false), (true, true)]);

    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let mut tables = FreshTables::new(64);
    let mut roots = MovingRoots { roots: fed, step: 0 };
    let output = [(Head::view(records[3].0[..5].try_into().unwrap()), ViewKind::UavRawBuffer as u8)];
    let mut flushed = [0; 2];
    let mut words = |state: &mut State| {
        let recorder = state.pc.as_mut().unwrap();
        recorder.flush_counts();
        let totals = [WORDS_SKIPPED, WORDS_WRITTEN].map(|at| WORK[at].load(Ordering::Relaxed));
        let since = [totals[0] - flushed[0], totals[1] - flushed[1]];
        flushed = totals;
        since
    };
    let table = tables.fill(&records[3..]);
    roots.bind(&mut state, &list, &silent, table);
    let bound = state.pc.as_ref().unwrap().seen[&output[0]].bound;
    assert_eq!((bound.raw_bias, bound.owed), (4, SIDE_SHIFT | SIDE_STRIDE));
    assert_eq!(identity.side_words(bound.id), [0, 0], "nothing reads its words yet");
    let [skipped, written] = words(&mut state);
    assert!(skipped >= 2 && written == 0, "skipped={skipped} written={written}");

    state.set_constants(true, 1, &PICKED, 0);
    let table = tables.fill(&records);
    state.set_table(true, 2, table);
    assert!(state.bind(&list, &reader, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    let recorder = state.pc.as_ref().unwrap();
    let settled = recorder.seen[&output[0]].bound;
    assert_eq!((settled.id, settled.owed), (bound.id, 0), "the same view with its words settled");
    assert_eq!(identity.side_words(bound.id), [bound.raw_bias, bound.word]);
    for (record, kind) in [(records[1], ViewKind::TypedBufferUint), (records[2], ViewKind::RawBuffer)] {
        let bound = recorder.seen[&(Head::view(record.0[..5].try_into().unwrap()), kind as u8)].bound;
        assert_eq!(bound.owed, 0);
        assert_eq!(identity.side_words(bound.id), [bound.raw_bias, bound.word]);
        assert_ne!(bound.word, 0);
    }
    let [skipped, written] = words(&mut state);
    assert!(skipped == 0 && written >= 6, "skipped={skipped} written={written}");
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatches are valid");
    assert_eq!(stored(host, &[(fed + 0x8044, RESULTS)]), [Vec::from(inputs.expected())]);
    drop(state);
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [2, 0, 0]);
    println!("PASS SM 6.6 side-words draws={draws} rejects={rejects}");
}

#[test]
fn pc_root_views_read_zero_past_their_suballocation_and_never_its_neighbor() {
    let flags = [("LARP_FED_DIRECT", "1")];
    if relay(in_child_with("draw::pc_pass::tests::pc_root_views_read_zero_past_their_suballocation_and_never_its_neighbor", &flags)) {
        return;
    }
    const BYTES: u64 = crate::directslab::ALIGN;
    const WORDS: usize = BYTES as usize / 4;
    const LOADED_BYTE: u64 = 100;
    const LAST: u32 = 0x0300_0000;
    const NEIGHBOR: u32 = 0x4000_0000;
    const SHARED: u32 = 5;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let [slices, blocks] = [2, 3].map(|resource| {
        let first = title_buffer(resource);
        write_title(first, &std::array::from_fn::<_, WORDS, _>(|word| if word == WORDS - 1 { LAST } else { 1 }));
        write_title(first + BYTES, &[NEIGHBOR; WORDS]);
        [first, first + BYTES]
    });
    for at in slices {
        use crate::bufobj::{Heap, Object};
        let object = Object::new(at as usize, BYTES as usize, 8, 1, Heap::WcHeap, false, false, false, true);
        crate::shadow::register_object(object);
    }
    let copies = slices.map(|at| crate::shadow::find(at, BYTES).unwrap());
    let in_one_slab = copies[0].buffer.as_raw() == copies[1].buffer.as_raw();
    assert!(in_one_slab || crate::host::on_wine(), "two small uploaded buffers share a slab");
    if in_one_slab {
        assert_eq!(copies[1].buffer_offset(slices[1]) - copies[0].buffer_offset(slices[0]), BYTES);
        assert!(copies[0].resource_width() > copies[0].buffer_offset(slices[0]) + BYTES);
    }

    let pipeline = compute_pipeline(FAR_ROOT_VIEW_CS);
    let meta = pipeline.pc_meta().unwrap();
    let source = PcBindingSourceDesc::RootDescriptor { slot: 1, is_uav: false };
    let at = meta.routes.iter().position(|(route, _)| *route == source).unwrap();
    assert!(meta.bindings[at].metadata.byte_length.is_none());

    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    blocks.into_iter().for_each(|at| state.upload_block(at, BYTES));
    let [first, second] = blocks.map(|at| state.upload_view(&list, at).unwrap().1);
    assert_eq!(second - first, BYTES, "the second block follows the first in the list's scratch memory");
    let mut out = title_buffer(4);
    state.set_view(true, 0, out, 256);
    state.set_view(true, 1, slices[0], 256);
    assert!(state.bind(&list, &pipeline, true));
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for (start, bytes) in [(slices[0], 256), (blocks[0], 256), (slices[0], 0)] {
        for _ in 0..2 {
            let end = start + BYTES;
            for (view, loaded) in [(end - LOADED_BYTE - 4, LAST), (end - LOADED_BYTE, 0)] {
                out += 0x100;
                write_title(out, &[SHARED, 0, 0, 0]);
                state.set_view(true, 0, out, 256);
                state.set_view(true, 1, view, bytes);
                assert!(state.bind_pc(&list, &pipeline, meta, true));
                unsafe { list.list().Dispatch(1, 1, 1) };
                places.push((out, 1));
                expected.push(vec![2 * SHARED + loaded]);
            }
        }
    }
    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatches are valid");
    assert_eq!(stored(host, &places), expected, "the last dword, then zero for the one past it");
    drop(state);
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([fallback, rejects], [0, 0]);
    println!("PASS SM 6.6 root-view-bounds slab={in_one_slab} draws={draws} rejects={rejects}");
}

#[test]
fn pc_constants_come_from_the_buffer_that_owns_them_inside_the_fed_heap() {
    if relay(in_child("draw::pc_pass::tests::pc_constants_come_from_the_buffer_that_owns_them_inside_the_fed_heap")) {
        return;
    }
    const BYTES: u64 = 256;
    const WORDS: usize = BYTES as usize / 4;
    const FED: u32 = 0x11;
    const WRITTEN: u32 = 0x2200;
    const ROOT_OUTPUTS: u32 = 50;
    const MOVED_OUTPUT: u32 = 58;
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = title_buffer(2);
    let inner = fed + 0x5000;
    write_title(inner, &[FED; WORDS]);
    feed(fed);
    let permanent = crate::heapfeed::copy_holding(inner, BYTES).unwrap();
    let titled = Inputs::at(world.memory, 0x44);
    titled.write();
    let inputs = Inputs { constants: inner, ..titled };
    inputs.records(&world, TABLE, PICKED, world.memory);
    let results = title_buffer(3);
    let [by_root, by_table] = [MOVING_ROOTS_CS, CS].map(compute_pipeline);
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut dispatch = |state: &mut State, constant: u32| {
        let step = places.len() as u32 / 2;
        let [table_out, root_out] = [0x40, 0x80].map(|at| results + 0x100 * u64::from(step) + at);
        let table = TABLE + 4 * step;
        inputs.table(&world, table, table_out);
        state.set_constants(true, 1, &PICKED, 0);
        state.set_table(true, 2, world.handle(table));
        assert!(state.bind(&list, &by_table, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        world.buffer(world.handle(ROOT_OUTPUTS + step), true, root_out, 8, Elements::Raw);
        for slot in 0..=MovingRoots::DEMOTED_SLOT {
            state.set_view(true, slot, inner, BYTES);
        }
        state.set_constants(true, 4, &[0], 0);
        state.set_table(true, MovingRoots::TABLE_SLOT, world.handle(ROOT_OUTPUTS + step));
        assert!(state.bind(&list, &by_root, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        places.extend([(table_out, RESULTS), (root_out, 1)]);
        let mut words = inputs.expected();
        words[4..].fill(constant);
        expected.extend([Vec::from(words), vec![5 * constant]]);
    };

    dispatch(&mut state, FED);
    state.memo.clear();
    let holds = Arc::strong_count(permanent);
    world.buffer(world.handle(MOVED_OUTPUT), true, results + 0x800, 8, Elements::Raw);
    let mut roots = MovingRoots { roots: fed, step: 0 };
    for _ in 0..8 {
        roots.bind(&mut state, &list, &by_root, world.handle(MOVED_OUTPUT));
        assert!(std::ptr::eq(state.fed_owner(inner, BYTES).unwrap(), permanent));
    }
    assert_eq!(Arc::strong_count(permanent), holds, "constants the fed heap owns only borrow it");

    std::thread::spawn(move || {
        let (kind, flags, protect) = crate::regions::POOL;
        crate::regions::reserved(inner as usize, BYTES as usize, kind, flags, protect, true);
        crate::shadow::register(5, inner, BYTES);
    }).join().unwrap();
    let owner = crate::shadow::find(inner, BYTES).unwrap();
    assert!(owner.owned() && !owner.fed());
    let (words, data) = host.upload_buffer(Pool::Bind, BYTES).unwrap();
    unsafe { data.cast::<[u32; WORDS]>().write([WRITTEN; WORDS]) };
    let copies = host.new_list().unwrap();
    unsafe { copies.list().CopyBufferRegion(&owner.buffer, owner.buffer_offset(inner), &words, 0, BYTES) };
    copies.mark_work();
    copies.close();
    host.execute(&[&copies]);
    for _ in 0..2 {
        dispatch(&mut state, WRITTEN);
        assert!(state.fed_owner(inner, BYTES).is_none());
    }

    std::thread::spawn(move || crate::shadow::unregister(5, inner)).join().unwrap();
    dispatch(&mut state, FED);
    assert!(std::ptr::eq(state.fed_owner(inner, BYTES).unwrap(), permanent));

    list.mark_work();
    list.close();
    host.execute(&[&list]);
    assert_eq!(host.log_messages(), None, "the dispatches are valid");
    assert_eq!(stored(host, &places), expected, "the fed heap, the buffer inside it twice, the fed heap again");
    drop(state);
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([draws, fallback, rejects], [16, 0, 0]);
    println!("PASS SM 6.6 constant-owner draws={draws} rejects={rejects}");
}

const REFERRED_ENTRY: u32 = 1;
const COPIED_ENTRY: u32 = 2;

fn referred_and_copied_code() -> Vec<u32> {
    use Addressing::*;
    use BufferOp::*;
    const REFERRED: u32 = 12;
    const COPIED: u32 = 16;
    const OUTPUT: u32 = 20;
    const INDEX: u32 = 0;
    const BYTE: u32 = 7;
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1)];
    for (view, entry) in [(REFERRED, REFERRED_ENTRY), (COPIED, COPIED_ENTRY), (OUTPUT, WRITTEN_ENTRY)] {
        code.extend(s_load_entry(view, entry));
    }
    code.extend([LGKMCNT_0, v_set(INDEX, PICKED_ELEMENT as u32), v_set(BYTE, 4 * PICKED_ELEMENT as u32)]);
    code.extend(buffer_op(LoadFormatX, IndexInVgpr, [1, INDEX, REFERRED], 0));
    code.extend(buffer_op(LoadDword, ByteInVgpr, [2, BYTE, REFERRED], 0));
    code.extend(buffer_op(LoadFormatX, IndexInVgpr, [3, INDEX, COPIED], 0));
    code.extend(buffer_op(LoadDword, ByteInVgpr, [4, BYTE, COPIED], 0));
    code.extend([VMCNT_0, v_add_uint(1, 1), v_add_uint(3, 1)]);
    for element in 0..4 {
        code.extend(buffer_op(StoreDword, Offset, [element + 1, 0, OUTPUT], 4 * element));
    }
    code.push(S_ENDPGM);
    code
}

#[test]
fn pc_slot_rewritten_between_snapshot_and_mirror_never_lends_its_buffer_to_the_old_record() {
    if relay(in_child("draw::pc_pass::tests::pc_slot_rewritten_between_snapshot_and_mirror_never_lends_its_buffer_to_the_old_record")) {
        return;
    }
    const ELEMENTS: u32 = 16;
    const OLD: u32 = 30;
    const NEW: u32 = 31;
    const OTHER: u32 = 32;
    const TABLES: [u32; 3] = [RECORDS, RECORDS + 4, RECORDS + 8];
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let results = title_buffer(5);
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    let sources = [(OLD, world.memory + 0x10c, 0xA100_0000), (NEW, title_buffer(3) + 0x218, 0xB200_0000), (OTHER, title_buffer(4) + 0x304, 0xC300_0000)];
    let [old_word, new_word, other_word] = sources.map(|(index, at, seed)| {
        write_title(at, &std::array::from_fn::<_, { ELEMENTS as usize }, _>(|element| seed | element as u32));
        world.buffer(world.handle(index), false, at, ELEMENTS, uint);
        seed | PICKED_ELEMENT as u32
    });
    let [old, _, other] = sources.map(|(index, ..)| record_at(&world, index));
    let out = |step: usize| results + 0x40 * step as u64;
    let table = |start: u32, step: usize, referred: u32, copied: Record| {
        refer(world.handle(start + REFERRED_ENTRY), referred);
        write_title(world.handle(start + COPIED_ENTRY), &copied.0);
        world.buffer(world.handle(start + WRITTEN_ENTRY), true, out(step), 4, Elements::Raw);
        world.handle(start)
    };
    let rewrite = |from: u64| {
        let slot = world.handle(OLD);
        std::thread::spawn(move || crate::descriptor::copy_simple(std::ptr::null(), 1, slot, from, 0)).join().unwrap();
    };
    material_bound(0x7000_1000);

    let pipeline = compute_pipeline(Box::leak(with_code(CS, &referred_and_copied_code()).into_boxed_slice()));
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    state.set_table(true, 2, table(TABLES[0], 0, OTHER, other));
    assert!(state.bind(&list, &pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };

    state.set_table(true, 2, table(TABLES[1], 1, OLD, old));
    let (heap, pc) = state.pc_heap().unwrap();
    let meta = pipeline.pc_meta().unwrap();
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
    let mut recorder = state.pc.take().unwrap();
    recorder.begin(&list, pc);
    recorder.slots.unread_words = (SIDE_SHIFT | SIDE_STRIDE) & !pass.side_words();
    assert!(!recorder.backings.contains_key(&identity_of(old)));
    state.pc_heads(&mut recorder, &pass);
    rewrite(world.handle(NEW));
    let packet = state.pack_heads(&mut recorder, &pass).unwrap();
    let (_, old_at, _) = sources[0];
    let copy = crate::shadow::find(old_at, 4).unwrap();
    let backing = &recorder.backings[&identity_of(old)];
    assert!(Arc::ptr_eq(&backing.copy, &copy) && backing.address == old_at, "the old record's own buffer");
    let views = recorder.seen.values().filter(|seen| seen.record == identity_of(old));
    let buffers: Vec<_> = views.map(|seen| seen.buffer).collect();
    assert_eq!(buffers, [copy.buffer.as_raw() as usize; 4], "both entries, typed and raw");
    state.pc = Some(recorder);
    state.send_pc(&list, pc, meta, true, &packet);
    unsafe { list.list().Dispatch(1, 1, 1) };

    rewrite(world.handle(TABLES[1] + COPIED_ENTRY));
    state.set_table(true, 2, table(TABLES[2], 2, OLD, old));
    assert!(state.bind(&list, &pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    let run = |list: &HostList| {
        list.mark_work();
        list.close();
        host.execute(&[list]);
        assert_eq!(host.log_messages(), None, "the dispatches are valid");
    };
    run(&list);

    rewrite(world.handle(NEW));
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    state.set_table(true, 2, table(TABLES[2], 3, OLD, old));
    assert!(state.bind(&list, &pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    run(&list);
    let places: [_; 4] = std::array::from_fn(|step| (out(step), 4));
    let expected = [[other_word; 2], [old_word; 2], [old_word; 2], [new_word, old_word]];
    let read_twice = |[referred, copied]: [u32; 2]| vec![referred + 1, referred, copied + 1, copied];
    assert_eq!(stored(host, &places), expected.map(read_twice));
    drop(state);
    let [draws, fallback, rejects] = pc_counts();
    assert_eq!([fallback, rejects], [0, 0]);
    println!("PASS SM 6.6 rewritten-slot draws={draws} rejects={rejects}");
}

#[test]
fn pc_stamps_stand_only_while_what_a_view_needs_stands() {
    let then = Stamps { views: 3, refreshes: 5, textures: 7 };
    let refreshed = Stamps { refreshes: 6, ..then };
    let textured = Stamps { textures: 8, ..then };
    let reviewed = Stamps { views: 4, ..then };
    let stands = |needs: u8| [then, refreshed, textured, reviewed].map(|now| then.stand(needs, now));
    assert_eq!(stands(needs_of(Some(Steady::Held { writes: false }))), [true, true, true, false]);
    assert_eq!(stands(needs_of(Some(Steady::Object))), [true, true, true, false]);
    assert_eq!(stands(needs_of(Some(Steady::Read))), [true, false, true, false]);
    assert_eq!(stands(needs_of(Some(Steady::Texture))), [true, true, false, false]);
    assert_eq!(stands(needs_of(Some(Steady::Any))), [true, false, false, false]);
    assert_eq!(stands(needs_of(None)), [false; 4]);
}

#[test]
fn pc_rows_give_way_to_the_oldest_and_end_with_their_list() {
    let key = |pso: usize| RowKey { pso, ..RowKey::default() };
    let look = |recorder: &mut PcRecorder, pso: usize, record: u64| {
        recorder.heads = vec![Head { record, ..Head::default() }];
        let (at, found) = recorder.row_for(&key(pso));
        recorder.packs += 1;
        (recorder.row_tags[at], recorder.row_used[at]) = (PcRecorder::row_tag(&key(pso)), recorder.packs);
        recorder.rows[at] = Some(Box::new(Row { key: key(pso), heads: recorder.heads.clone(), ..Row::default() }));
        (at, found)
    };
    let mut recorder = PcRecorder::default();
    let (first, found) = look(&mut recorder, 1, 10);
    assert_eq!(found, RowFound::New(RowMiss::NoRow));
    let mut newest = first;
    let beside: Vec<_> = (1..ROWS_PER_KEY as u64).map(|more| {
        let (at, found) = look(&mut recorder, 1, 10 + more);
        assert_eq!(found, RowFound::Beside(std::mem::replace(&mut newest, at)));
        at
    }).collect();
    assert_eq!(look(&mut recorder, 1, 10), (first, RowFound::Same));
    assert_eq!(look(&mut recorder, 1, 90), (beside[0], RowFound::Changed), "the key's row used longest ago takes the change");
    for pso in 0..(ROWS - ROWS_PER_KEY) {
        assert_eq!(look(&mut recorder, 100 + pso, 10).1, RowFound::New(RowMiss::NoRow));
    }
    for pso in 0..(ROWS - ROWS_PER_KEY) {
        assert_eq!(look(&mut recorder, 100 + pso, 10).1, RowFound::Same, "as many keys as fit never push each other out");
    }
    assert_eq!(look(&mut recorder, 1, 10), (first, RowFound::Same));
    assert_eq!(look(&mut recorder, 7, 10), (beside[1], RowFound::New(RowMiss::Pipeline)));
    assert_eq!(look(&mut recorder, 1, 91).1, RowFound::Changed, "a full cache changes a row in place");
    recorder.leave_list();
    assert_eq!(look(&mut recorder, 1, 10).1, RowFound::New(RowMiss::NoRow));
}

struct Palette {
    pass: [Record; 3],
    materials: Vec<[Record; 3]>,
}

impl Palette {
    const MATERIALS: usize = 12;
    const DRAWS: usize = 1536;

    fn new(world: &TitleWorld, fed: u64) -> Self {
        let memory = world.memory;
        let engine = EnginePass { constants: fed + 0x400, raw: fed + 0x500, out: fed + 0xf040 };
        engine.write();
        material_bound(0x7000_1000);
        world.buffer(world.handle(8), false, engine.raw, 4, Elements::Raw);
        engine.table(world, RECORDS, 8);
        let pass = std::array::from_fn(|entry| record_at(world, RECORDS + entry as u32));
        let materials = (0..Self::MATERIALS as u32).map(|material| {
            let typed = 10 + 2 * material;
            let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
            world.buffer(world.handle(typed), false, memory + 0x100 * u64::from(material + 1), 16, uint);
            let strided = memory + 0x2000 + 0x100 * u64::from(material) + 4;
            world.buffer(world.handle(typed + 1), false, strided, 4, Elements::Structured { stride: TITLE_STRIDE });
            material_bound(0x7000_1000 + 0x1000 * u64::from(material));
            refer(world.handle(RECORDS + 4), typed);
            refer(world.handle(RECORDS + 5), typed + 1);
            world.constants(world.handle(RECORDS + 6), fed + 0x1000 + 0x100 * u64::from(material), 64);
            std::array::from_fn(|entry| record_at(world, RECORDS + 4 + entry as u32))
        });
        let materials = materials.collect();
        Self { pass, materials }
    }

    fn signed(mut self) -> Self {
        for (material, records) in self.materials.iter_mut().enumerate() {
            for record in records.iter_mut().filter(|record| record.0[0] == TABLE_REFERENCE_TAG) {
                record.0[5..].copy_from_slice(&[material as u32, 0, 1]);
            }
        }
        self
    }

    fn moving(&self, world: &TitleWorld, fed: u64) -> Vec<Record> {
        let made = (0..96).map(|step| {
            world.constants(world.handle(RECORDS + 7), fed + 0x2000 + 0x100 * step, 64);
            record_at(world, RECORDS + 7)
        });
        made.collect()
    }
}

#[test]
fn pc_pack_bench_interleaves_materials_over_fresh_tables() {
    let test = "draw::pc_pass::tests::pc_pack_bench_interleaves_materials_over_fresh_tables";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "0")])) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let fed = fed_buffer(2);
    let palette = Palette::new(&world, fed);
    let blocks = palette.moving(&world, fed);
    let palettes = [palette, Palette::new(&world, fed).signed()];
    let pipeline = graphics_pipeline(MATERIAL_PS);
    let mut tables = FreshTables::new(4096);
    for (signed, moves) in [(false, false), (false, true), (true, false), (true, true)] {
        let palette = &palettes[usize::from(signed)];
        let mut best = std::time::Duration::MAX;
        let mut allocated = 0;
        for _ in 0..6 {
            let list = host.new_list().unwrap();
            let mut state = state_over(&world);
            let mut bind = |state: &mut State, draw: usize| {
                let mut material = palette.materials[(draw * 5 + draw / 7) % Palette::MATERIALS];
                if moves {
                    material[2] = blocks[draw % blocks.len()];
                }
                for (slot, records) in [palette.pass, material].iter().enumerate() {
                    let table = tables.fill(records);
                    state.set_table(false, slot as u32, table);
                }
                assert!(state.bind(&list, &pipeline, false));
            };
            (0..256).for_each(|draw| bind(&mut state, draw));
            let start = std::time::Instant::now();
            let (_, allocations) = crate::pacing::counting::allocations(|| {
                (0..Palette::DRAWS).for_each(|draw| bind(&mut state, draw));
            });
            best = best.min(start.elapsed());
            allocated = allocations;
            drop(state);
            list.close();
        }
        println!("BENCH SM 6.6 signed_tables={signed} moving_constants={moves} ns_per_draw={} allocations={allocated}", best.as_nanos() / Palette::DRAWS as u128);
        if !moves {
            assert_eq!(allocated, 0, "a replayed row allocates nothing");
        }
    }
    for (signed, palette) in [false, true].into_iter().zip(&palettes) {
        let mut spent = std::time::Duration::MAX;
        for _ in 0..8 {
            let mut round = std::time::Duration::ZERO;
            for _ in 0..32 {
                let list = host.new_list().unwrap();
                let mut state = state_over(&world);
                let start = std::time::Instant::now();
                for material in &palette.materials {
                    for (slot, records) in [&palette.pass, material].into_iter().enumerate() {
                        state.set_table(false, slot as u32, tables.fill(records));
                    }
                    assert!(state.bind(&list, &pipeline, false));
                }
                round += start.elapsed();
                drop(state);
                list.close();
            }
            spent = spent.min(round);
        }
        let draws = 32 * Palette::MATERIALS as u128;
        println!("BENCH SM 6.6 signed_tables={signed} once_per_list=true ns_per_draw={}", spent.as_nanos() / draws);
    }
    let rows: Vec<_> = WORK.iter().map(|count| count.load(Ordering::Relaxed)).collect();
    let direct = super::direct::counts();
    println!("BENCH SM 6.6 work={rows:?} direct={direct:?}");
    assert!(direct[super::direct::HITS] >= 6 * Palette::DRAWS as u64);
    assert!(rows[PACK_HIT] >= 6 * Palette::DRAWS as u64);
    assert_eq!(host.log_messages(), None);
}

#[test]
fn pc_raw_windows_share_exact_bounds_and_one_list_hold_until_reset() {
    if relay(in_child("draw::pc_pass::tests::pc_raw_windows_share_exact_bounds_and_one_list_hold_until_reset")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let identity = world.heap.host().and_then(HostHeap::identity).unwrap();
    let host = crate::host::host().unwrap();
    let (buffer, _) = host.upload_buffer(Pool::Bind, 4096).unwrap();
    let list = host.new_list().unwrap();
    let mut slots = ListSlots::default();
    let raw = |slots: &mut ListSlots, generation, offset, bytes| {
        identity.transient_raw(&list, slots, (&buffer, offset, Some(generation)), bytes, false).unwrap()
    };
    let first = raw(&mut slots, 1, 20, 64);
    let again = raw(&mut slots, 1, 20, 64);
    assert_ne!(first.id, again.id, "immutable destination slots");
    assert_eq!((again.raw_bias, again.byte_length), (4, 64));
    assert_eq!((slots.raw_creates, slots.raw_hits, slots.addrefs, slots.dedupes), (1, 1, 1, 1));
    assert!(list.keeps(&buffer));
    raw(&mut slots, 1, 20, 32);
    raw(&mut slots, 2, 20, 32);
    raw(&mut slots, 2, 36, 32);
    assert_eq!((slots.raw_creates, slots.addrefs), (4, 1));
    let start = std::time::Instant::now();
    for _ in 0..10000 {
        std::hint::black_box(buffer.clone());
        list.keep(&buffer);
    }
    let before = start.elapsed();
    let start = std::time::Instant::now();
    for _ in 0..10000 {
        slots.keep(&list, &buffer);
    }
    println!("SM 6.6 pc hold 10000 clone+keep={before:?} dedupe={:?}", start.elapsed());
    assert_eq!(slots.addrefs, 1);
    list.close();
    list.reset();
    assert!(!list.keeps(&buffer));
    let mut next = ListSlots::default();
    raw(&mut next, 2, 36, 32);
    assert_eq!((next.raw_hits, next.raw_creates, next.addrefs), (1, 0, 1));
    let scratch = |slots: &mut ListSlots, resource: &ID3D12Resource| {
        identity.transient_raw(&list, slots, (resource, 0, None), 256, false).unwrap()
    };
    scratch(&mut next, &buffer);
    scratch(&mut next, &buffer);
    for _ in 0..16 {
        let (other, _) = host.upload_buffer(Pool::Bind, 4096).unwrap();
        scratch(&mut next, &other);
    }
    scratch(&mut next, &buffer);
    assert_eq!((next.raw_hits, next.raw_creates, next.addrefs), (2, 18, 17));
    assert_eq!(next.raw_misses.iter().sum::<u64>(), next.raw_creates);
    list.close();
    assert_eq!(host.log_messages(), None);
}

#[test]
fn raw_srv_window_policy_uses_exact_reach_and_owned_tail() {
    let base = RawReadPolicy { srv_min: 6156, ..RawReadPolicy::default() };
    assert!(base.window_fits(6156, 12, 128 << 20, false));
    assert!(!base.window_fits(6155, 12, 128 << 20, false));
    assert!(!RawReadPolicy { cbv_min: 6160, ..base }.window_fits(6156, 12, 128 << 20, false));
    assert!(!base.window_fits(u64::MAX, 12, 128 << 20, false));

    let z1 = RawReadPolicy { zero_tail: true, ..base };
    assert!(!z1.window_fits(6156, 12, 128 << 20, false));
    assert!(!z1.window_fits(6156, 12, 6183, true));
    assert!(z1.window_fits(6156, 12, 6184, true));
    assert!(!z1.window_fits(6152, 12, 128 << 20, true));
}

#[test]
fn pc_promoted_cbvs_suppress_repeats_per_bind_point_until_list_reset() {
    let mut sent = v2_bind::FastSent::new();
    for &bank in &PcCbvBank::ALL[PcCbvBank::FIRST_PROMO..] {
        let param = bank.ordinal().as_u32();
        let set = |sent: &mut v2_bind::FastSent, compute, gpu| {
            sent.check_and_update_slot(compute, param, Arg::Cbv as u8, gpu)
        };
        assert!(set(&mut sent, false, 256));
        assert!(!set(&mut sent, false, 256));
        assert!(set(&mut sent, true, 256));
        assert!(set(&mut sent, true, 512));
        assert!(!set(&mut sent, false, 256));
        sent.begin(true);
        assert!(set(&mut sent, true, 512));
        assert!(!set(&mut sent, false, 256));
        sent.invalidate_all();
        assert!(set(&mut sent, false, 256));
        assert!(set(&mut sent, true, 512));
    }
}
