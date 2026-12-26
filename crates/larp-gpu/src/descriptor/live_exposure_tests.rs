use super::*;
use crate::pt::LiveExposure;
use crate::shadow;
use windows::Win32::Graphics::Direct3D12::*;

const SIZE: u64 = 1 << 16;
const EXPOSURE_BYTES: u64 = 32;
const EXPOSURE_AT: u64 = 256;
const FROM_SHADERS: [f32; 2] = [0.25, 4.0];
const FROM_CPU: [f32; 2] = [7.0, 9.0];

struct TitleBuffer(Memory);

impl TitleBuffer {
    fn new() -> Self {
        let memory = Memory::zeroed(SIZE, SIZE).unwrap();
        shadow::register(memory.address() as usize, memory.address(), SIZE);
        Self(memory)
    }

    fn exposure(&self) -> u64 {
        self.0.address() + EXPOSURE_AT
    }
}

impl Drop for TitleBuffer {
    fn drop(&mut self) {
        shadow::unregister(self.0.address() as usize, self.0.address());
    }
}

fn views() -> Registered {
    let memory = Memory::zeroed(32 * 8, 64).unwrap();
    Registered::new(Heap {
        object: crate::object::Object::new(&FUNCTIONS),
        desc: HeapDesc::views(8),
        start: memory.address(),
        memory: Some(memory),
        host: Default::default(),
        pending: Default::default(),
    })
}

fn buffer_view(address: u64, bytes: u64) -> View {
    const BUFFER: u32 = 1;
    let mut words = [0u32; 16];
    words[1] = BUFFER;
    words[6] = (bytes / 4) as u32;
    words[8] = 1;
    words[10] = address as u32;
    words[11] = (address >> 32) as u32;
    let mut resource = [0u32; 14];
    resource[0] = BUFFER;
    resource[4] = bytes as u32;
    words[0] = 39;
    View::placed(false, resource, words)
}

struct Shaders {
    root: ID3D12RootSignature,
    write: ID3D12PipelineState,
    read: ID3D12PipelineState,
}

impl Shaders {
    fn new(device: &ID3D12Device) -> Self {
        let params = [
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_constants(0, 2),
        ];
        let root = crate::host::root_signature_from_params(device, &params).unwrap();
        let pipeline = |source: &str| -> ID3D12PipelineState {
            let code = crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_0")).unwrap();
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            unsafe { device.CreateComputePipelineState(&desc) }.unwrap()
        };
        let write = pipeline(
            "RWByteAddressBuffer exposure : register(u0);
             cbuffer Values : register(b0) { uint2 values; };
             [numthreads(1, 1, 1)] void main() { exposure.Store2(0, values); }",
        );
        let read = pipeline(
            "ByteAddressBuffer exposure : register(t0);
             RWByteAddressBuffer seen : register(u0);
             [numthreads(1, 1, 1)] void main() { seen.Store2(0, exposure.Load2(0)); }",
        );
        Self { root, write, read }
    }
}

#[test]
fn a_traced_pass_reads_the_exposure_shaders_wrote_not_the_title_memory() {
    let host = crate::host::host().expect("a D3D12 device");
    let shaders = Shaders::new(&host.device);
    let buffer = TitleBuffer::new();
    let address = buffer.exposure();
    let title = address as *mut [f32; 2];
    let heap = views();
    let handle = heap.handle(0).unwrap();
    record(handle, buffer_view(address, EXPOSURE_BYTES));
    let exposure = LiveExposure { view_handle: handle, bytes: EXPOSURE_BYTES };

    let copy = shadow::find(address, EXPOSURE_BYTES).expect("the title buffer's host copy");
    let writing = host.new_list().unwrap();
    writing.mark_work();
    let state = |before, after| crate::host::transition(&copy.buffer, before, after);
    let (common, unordered) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    unsafe {
        let commands = writing.list();
        commands.ResourceBarrier(&[state(common, unordered)]);
        commands.SetComputeRootSignature(&shaders.root);
        commands.SetPipelineState(&shaders.write);
        commands.SetComputeRootUnorderedAccessView(1, copy.gpu(address));
        commands.SetComputeRoot32BitConstants(2, 2, FROM_SHADERS.map(f32::to_bits).as_ptr().cast(), 0);
        commands.Dispatch(1, 1, 1);
        commands.ResourceBarrier(&[state(unordered, common)]);
    }
    writing.close();
    host.wait_for_t4_test(&[&writing]);
    unsafe { title.write_volatile(FROM_CPU) };

    let seen = host.uav_buffer(crate::hostmem::Pool::ReadBack, 8).unwrap();
    let (back, data) = host.shared_buffer(crate::hostmem::Pool::ReadBack, 8).unwrap();
    let reading = host.new_list().unwrap();
    reading.mark_work();
    let bound = exposure.bind(&reading).expect("the live exposure is bound");
    assert_eq!(bound, copy.gpu(address));
    unsafe {
        let commands = reading.list();
        commands.SetComputeRootSignature(&shaders.root);
        commands.SetPipelineState(&shaders.read);
        commands.SetComputeRootShaderResourceView(0, bound);
        commands.SetComputeRootUnorderedAccessView(1, seen.GetGPUVirtualAddress());
        commands.Dispatch(1, 1, 1);
        commands.ResourceBarrier(&[crate::host::transition(&seen, unordered, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        commands.CopyBufferRegion(&back, 0, &seen, 0, 8);
    }
    reading.close();
    host.wait_for_t4_test(&[&reading]);
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    let read = unsafe { data.cast::<[f32; 2]>().read_volatile() };
    assert_eq!(read, FROM_SHADERS);
    assert_eq!(unsafe { title.read_volatile() }, FROM_CPU);
}

#[test]
fn an_exposure_without_a_live_host_buffer_is_refused_and_makes_none() {
    let host = crate::host::host().expect("a D3D12 device");
    let buffer = TitleBuffer::new();
    let address = buffer.exposure();
    let heap = views();
    let handle = heap.handle(0).unwrap();
    let list = host.new_list().unwrap();
    list.mark_work();
    let bind = |bytes| LiveExposure { view_handle: handle, bytes }.bind(&list);

    assert_eq!(LiveExposure { view_handle: 0, bytes: EXPOSURE_BYTES }.bind(&list), None);
    assert!(write_record(handle, buffer_view(address, EXPOSURE_BYTES)));
    assert_eq!(bind(EXPOSURE_BYTES), None);
    assert!(shadow::peek_existing(address, EXPOSURE_BYTES).is_none(), "asking for the exposure makes no copy");

    let copy = shadow::find(address, EXPOSURE_BYTES).expect("the title buffer's host copy");
    assert_eq!(bind(EXPOSURE_BYTES), Some(copy.gpu(address)));
    assert_eq!(bind(EXPOSURE_BYTES + 4), None, "more than the view shows");
    assert_eq!(bind(4), None, "less than the shaders read");
    list.close();
}
