//! Standalone real-D3D12 hardware parity and GBV validation suite for SM 6.5
//! mesh-shader multi-draw `ExecuteIndirect` batching.

#![cfg(windows)]

use std::ffi::{CStr, c_void};
use std::mem::{ManuallyDrop, offset_of, size_of};
use std::ptr::{copy_nonoverlapping, null, null_mut};
use std::sync::Mutex;

use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory4,
};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use larp_gpu::mesh_multidraw::{RootArgument, RootParameter, SignaturePlan};
#[cfg(mesh_record_fixture)]
use larp_gpu::mesh_multidraw::{
    DirtyRootMask, MeshArgumentBuffer, MeshArgumentRings, MeshBatchBindings, MeshBatchItem, MeshEmission,
    MeshRootLayout, MeshRootSignatures, MeshRootView, MeshSignatureCache, MeshUploadPage, RootViewKind,
};

/// Agility SDK exports required by `crates/larp-gpu/build.rs` (`/EXPORT:D3D12SDK*`).
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: u32 = 621;

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: &u8 = &b".\\D3D12\\\0"[0];

const MS_DXIL: &[u8] = include_bytes!("fixtures/mesh_multidraw/mesh_multidraw_ms.dxil");
const PS_DXIL: &[u8] = include_bytes!("fixtures/mesh_multidraw/mesh_multidraw_ps.dxil");
const CULL_CS_DXIL: &[u8] = include_bytes!("fixtures/mesh_multidraw/mesh_cull_sim_cs.dxil");

const RTV_WIDTH: u32 = 16;
const RTV_HEIGHT: u32 = 4;
const RTV_PIXEL_BYTES: usize = 16; // R32G32B32A32_UINT
const RTV_TIGHT_BYTES: usize = (RTV_WIDTH as usize) * (RTV_HEIGHT as usize) * RTV_PIXEL_BYTES;

/// UAV output buffer layout:
/// - `[0..1024)`: 16 slots * 4 mesh groups * 16 bytes (`uint4` payload)
/// - `[1024..1088)`: 16 slots * 4 bytes (per-slot executed mesh-group counter)
/// - `[1088..1092)`: 4 bytes (total executed mesh-group counter)
const UAV_VERIFY_BYTES: usize = 1092;
const UAV_BUFFER_BYTES: u64 = 2048;
const CHECK_FEATURE_SUPPORT_SUPERSEDED: D3D12_MESSAGE_ID = D3D12_MESSAGE_ID(989);

const CBV_STRIDE: usize = 256;
const GPU_CULL_RECORD_STRIDE: usize = 32;
const GPU_CULL_SLOT_COUNT: usize = 9; // slot 0 unused prefix, slots 1..=8 active
const GPU_CULL_BUFFER_BYTES: u64 = (GPU_CULL_SLOT_COUNT * GPU_CULL_RECORD_STRIDE) as u64;

/// Serialize D3D12 device setup and queue submission when tests run in parallel.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// Packed Layout A indirect command: Root CBV (param 0) -> 4 Root Constants (param 1) -> `DISPATCH_MESH`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LayoutACommand {
    cbv_gpu_va: u64,
    constants: [u32; 4],
    dispatch_mesh: [u32; 3],
    _pad: u32,
}

#[derive(Clone, Copy, Debug)]
struct DrawSpec {
    slot: u32,
    cbv: [u32; 4],
    seed: u32,
    tag: u32,
    flags: u32,
    group_count_x: u32,
}

impl DrawSpec {
    fn constants(&self) -> [u32; 4] {
        [self.slot, self.seed, self.tag, self.flags]
    }
}

/// CPU oracle matching `mesh_multidraw_ms.hlsl` integer arithmetic bit-for-bit.
fn expected_payload(cbv: [u32; 4], constants: [u32; 4], gid_x: u32) -> [u32; 4] {
    let slot = constants[0] & 15;
    let x = (slot << 16) | (gid_x & 0xFFFF);
    let y = (constants[1] ^ cbv[2]).wrapping_add(cbv[0]);
    let z = constants[2].wrapping_mul(31).wrapping_add(constants[3])
        ^ cbv[1].wrapping_mul(gid_x.wrapping_add(1));
    let w = 0xA55A_0000 | (cbv[3].wrapping_add(slot).wrapping_add(gid_x) & 0xFFFF);
    [x, y, z, w]
}

/// Build the bit-exact expected UAV (`1092 B`) and tight RTV (`16 * 4 * 16 B`) buffers.
fn build_expected_outputs(draws: &[DrawSpec]) -> (Vec<u8>, Vec<u8>) {
    let mut uav = vec![0u8; UAV_VERIFY_BYTES];
    let mut rtv = vec![0u8; RTV_TIGHT_BYTES];
    let mut total_groups: u32 = 0;

    for draw in draws {
        let slot = (draw.slot & 15) as usize;
        let constants = draw.constants();
        let mut slot_groups: u32 = 0;
        for gid_x in 0..draw.group_count_x {
            let grp = (gid_x & 3) as usize;
            let value = expected_payload(draw.cbv, constants, gid_x);
            let bytes = u32x4_to_le_bytes(value);

            let uav_off = (slot * 4 + grp) * 16;
            uav[uav_off..uav_off + 16].copy_from_slice(&bytes);

            let rtv_off = (grp * (RTV_WIDTH as usize) + slot) * RTV_PIXEL_BYTES;
            rtv[rtv_off..rtv_off + 16].copy_from_slice(&bytes);

            slot_groups += 1;
            total_groups += 1;
        }
        let slot_cnt_off = 1024 + slot * 4;
        let existing = u32::from_le_bytes(uav[slot_cnt_off..slot_cnt_off + 4].try_into().unwrap());
        uav[slot_cnt_off..slot_cnt_off + 4]
            .copy_from_slice(&(existing + slot_groups).to_le_bytes());
    }
    uav[1088..1092].copy_from_slice(&total_groups.to_le_bytes());
    (uav, rtv)
}

fn u32x4_to_le_bytes(v: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, word) in v.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn env_flag_on(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn require_gpu() -> bool {
    env_flag_on("LARP_TEST_REQUIRE_GPU")
}

#[repr(C, align(8))]
struct PsoSub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

struct OutputPair {
    uav_default: ID3D12Resource,
    uav_readback: ID3D12Resource,
    rtv_default: ID3D12Resource,
    rtv_readback: ID3D12Resource,
    rtv_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rtv_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
}

struct ReadbackPair {
    uav: Vec<u8>,
    rtv: Vec<u8>,
}

struct MeshGpuHarness {
    adapter_name: String,
    device: ID3D12Device2,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList6,
    fence: ID3D12Fence,
    fence_event: HANDLE,
    fence_value: u64,
    gfx_root: ID3D12RootSignature,
    mesh_pso: ID3D12PipelineState,
    cull_root: ID3D12RootSignature,
    cull_pso: ID3D12PipelineState,
    rtv_heap: ID3D12DescriptorHeap,
    rtv_inc: usize,
    zero_upload: ID3D12Resource,
    info_queue: Option<ID3D12InfoQueue>,
    mesh_shader_tier: D3D12_MESH_SHADER_TIER,
    software: bool,
}

impl Drop for MeshGpuHarness {
    fn drop(&mut self) {
        if !self.fence_event.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.fence_event);
            }
        }
    }
}

impl MeshGpuHarness {
    /// Open a real hardware D3D12 device with SM 6.5 Mesh Shader support.
    ///
    /// Returns `None` (graceful skip) when no hardware SM 6.5 adapter exists and
    /// `LARP_TEST_REQUIRE_GPU` is not set. Panics if `LARP_TEST_REQUIRE_GPU=1`.
    fn try_new() -> Option<Self> {
        let want_debug = env_flag_on("LARP_TEST_DEBUG_LAYER")
            || env_flag_on("LARP_D3D12_DEBUG")
            || env_flag_on("LARP_D3D12_GBV");
        let want_gbv = env_flag_on("LARP_D3D12_GBV");

        if want_debug {
            let mut debug: Option<ID3D12Debug> = None;
            let got_debug = unsafe { D3D12GetDebugInterface(&mut debug) };
            match (got_debug, debug) {
                (Ok(()), Some(dbg)) => {
                    unsafe { dbg.EnableDebugLayer() };
                    if want_gbv {
                        if let Ok(dbg1) = dbg.cast::<ID3D12Debug1>() {
                            unsafe { dbg1.SetEnableGPUBasedValidation(true) };
                        } else if require_gpu() {
                            panic!("LARP_D3D12_GBV=1 requested but ID3D12Debug1 is unavailable");
                        }
                    }
                }
                (err, _) => {
                    if require_gpu() {
                        panic!(
                            "D3D12 Debug Layer requested with LARP_TEST_REQUIRE_GPU=1 but failed: {err:?}"
                        );
                    }
                }
            }
        }

        let factory: IDXGIFactory4 = match unsafe { CreateDXGIFactory1() } {
            Ok(f) => f,
            Err(e) => {
                if require_gpu() {
                    panic!("CreateDXGIFactory1 failed with LARP_TEST_REQUIRE_GPU=1: {e}");
                }
                eprintln!("SKIPPED hardware: CreateDXGIFactory1 failed ({e})");
                return None;
            }
        };

        let mut chosen: Option<(String, ID3D12Device2, D3D12_MESH_SHADER_TIER, bool)> = None;
        let mut idx = 0u32;
        while let Ok(adapter) = unsafe { factory.EnumAdapters1(idx) } {
            idx += 1;
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            let software = env_flag_on("LARP_TEST_SOFTWARE_GPU");
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 && !software {
                continue;
            }
            let name = decode_utf16_nul(&desc.Description);
            if let Some((dev2, tier)) = try_open_mesh_device(&adapter) {
                chosen = Some((name, dev2, tier, software));
                break;
            }
        }

        let Some((adapter_name, device, mesh_shader_tier, software)) = chosen else {
            if require_gpu() {
                panic!(
                    "No hardware D3D12 adapter supporting SM 6.5 MeshShaderTier >= Tier 1 found"
                );
            }
            eprintln!(
                "SKIPPED hardware: no hardware D3D12 adapter with SM 6.5 MeshShaderTier >= Tier 1"
            );
            return None;
        };

        let info_queue = device.cast::<ID3D12InfoQueue>().ok();
        assert!(
            info_queue.is_some() || !(require_gpu() && want_debug),
            "the debug layer was asked for but the device has no info queue"
        );
        if let Some(iq) = &info_queue {
            unsafe { iq.ClearStoredMessages() };
        }

        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .expect("CreateCommandQueue");

        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .expect("CreateCommandAllocator");

        let list: ID3D12GraphicsCommandList6 = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .expect("CreateCommandList");
        unsafe { list.Close() }.expect("initial Close");

        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CreateFence");
        let fence_event = unsafe { CreateEventW(None, false, false, None) }.expect("CreateEventW");

        let gfx_root = create_graphics_root_signature(&device);
        let mesh_pso = create_mesh_pipeline_state(&device, &gfx_root, MS_DXIL);
        let cull_root = create_cull_root_signature(&device);
        let cull_pso = create_cull_pipeline_state(&device, &cull_root);

        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .expect("CreateDescriptorHeap RTV");
        let rtv_inc =
            unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) }
                as usize;

        let zero_upload = create_buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            UAV_BUFFER_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        upload_bytes(&zero_upload, &vec![0u8; UAV_BUFFER_BYTES as usize]);

        let harness = Self {
            adapter_name,
            device,
            queue,
            allocator,
            list,
            fence,
            fence_event,
            fence_value: 0,
            gfx_root,
            mesh_pso,
            cull_root,
            cull_pso,
            rtv_heap,
            rtv_inc,
            zero_upload,
            info_queue,
            mesh_shader_tier,
            software,
        };
        harness.assert_info_queue_clean("device and pipeline creation");
        Some(harness)
    }

    fn create_output_pair(&self, rtv_slot: usize) -> OutputPair {
        let uav_default = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            UAV_BUFFER_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let uav_readback = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            UAV_BUFFER_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let rtv_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(RTV_WIDTH),
            Height: RTV_HEIGHT,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let clear_val = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R32G32B32A32_UINT,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut rtv_default: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &rtv_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                Some(&clear_val),
                &mut rtv_default,
            )
        }
        .expect("CreateCommittedResource RTV");
        let rtv_default = rtv_default.expect("RTV resource");

        let mut rtv_footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rtv_total_bytes = 0u64;
        unsafe {
            self.device.GetCopyableFootprints(
                &rtv_desc,
                0,
                1,
                0,
                Some(&mut rtv_footprint),
                None,
                None,
                Some(&mut rtv_total_bytes),
            );
        }
        let rtv_readback = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            rtv_total_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let rtv_base = unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        let rtv_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_base.ptr + rtv_slot * self.rtv_inc,
        };
        unsafe {
            self.device
                .CreateRenderTargetView(&rtv_default, None, rtv_handle);
        }

        OutputPair {
            uav_default,
            uav_readback,
            rtv_default,
            rtv_readback,
            rtv_footprint,
            rtv_handle,
        }
    }

    fn reset_list(&self) {
        unsafe { self.allocator.Reset() }.expect("allocator Reset");
        unsafe { self.list.Reset(&self.allocator, None) }.expect("list Reset");
    }

    fn execute_and_wait(&mut self) {
        unsafe { self.list.Close() }.expect("list Close");
        let base_list: ID3D12CommandList = self.list.cast().expect("cast ID3D12CommandList");
        unsafe { self.queue.ExecuteCommandLists(&[Some(base_list)]) };
        self.fence_value += 1;
        let target = self.fence_value;
        unsafe { self.queue.Signal(&self.fence, target) }.expect("queue Signal");
        if unsafe { self.fence.GetCompletedValue() } < target {
            unsafe { self.fence.SetEventOnCompletion(target, self.fence_event) }
                .expect("SetEventOnCompletion");
            let wait = unsafe { WaitForSingleObject(self.fence_event, INFINITE) };
            assert_eq!(wait.0, 0, "WaitForSingleObject failed with {wait:?}");
        }
    }

    fn begin_mesh_pass(&self, out: &OutputPair) {
        self.begin_pass(out, &self.mesh_pso, &self.gfx_root);
    }

    fn begin_pass(&self, out: &OutputPair, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        unsafe {
            self.list
                .CopyBufferRegion(&out.uav_default, 0, &self.zero_upload, 0, UAV_BUFFER_BYTES);
        }
        transition(
            &self.list,
            &out.uav_default,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: RTV_WIDTH as f32,
            Height: RTV_HEIGHT as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: RTV_WIDTH as i32,
            bottom: RTV_HEIGHT as i32,
        };
        unsafe {
            self.list.SetPipelineState(pso);
            self.list.SetGraphicsRootSignature(root);
            self.list.RSSetViewports(&[vp]);
            self.list.RSSetScissorRects(&[scissor]);
            self.list
                .OMSetRenderTargets(1, Some(&out.rtv_handle), false, None);
            self.list
                .ClearRenderTargetView(out.rtv_handle, &[0.0; 4], None);
            self.list
                .SetGraphicsRootUnorderedAccessView(2, out.uav_default.GetGPUVirtualAddress());
        }
    }

    fn finish_mesh_pass_and_copy(&self, out: &OutputPair) {
        transition(
            &self.list,
            &out.uav_default,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        transition(
            &self.list,
            &out.rtv_default,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );

        unsafe {
            self.list
                .CopyBufferRegion(&out.uav_readback, 0, &out.uav_default, 0, UAV_BUFFER_BYTES);
        }
        let mut dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(out.rtv_readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: out.rtv_footprint,
            },
        };
        let mut src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(out.rtv_default.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        unsafe {
            self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            ManuallyDrop::drop(&mut dst.pResource);
            ManuallyDrop::drop(&mut src.pResource);
        }

        transition(
            &self.list,
            &out.uav_default,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        transition(
            &self.list,
            &out.rtv_default,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
    }

    fn readback_output(&self, out: &OutputPair) -> ReadbackPair {
        let uav = readback_bytes(&out.uav_readback, UAV_VERIFY_BYTES);
        let row_pitch = out.rtv_footprint.Footprint.RowPitch as usize;
        let row_bytes = (RTV_WIDTH as usize) * RTV_PIXEL_BYTES;
        let total = row_pitch * (RTV_HEIGHT as usize);
        let pitched = readback_bytes(&out.rtv_readback, total);
        let mut rtv = Vec::with_capacity(RTV_TIGHT_BYTES);
        for y in 0..RTV_HEIGHT as usize {
            let start = y * row_pitch;
            rtv.extend_from_slice(&pitched[start..start + row_bytes]);
        }
        ReadbackPair { uav, rtv }
    }

    fn take_problems(&self) -> Option<Vec<String>> {
        let iq = self.info_queue.as_ref()?;
        let count = unsafe { iq.GetNumStoredMessages() };
        let mut problems = Vec::new();
        for idx in 0..count {
            let mut len = 0usize;
            let _ = unsafe { iq.GetMessage(idx, None, &mut len) };
            if len == 0 {
                continue;
            }
            let mut buf = vec![0u64; len.div_ceil(8)];
            let ptr = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if unsafe { iq.GetMessage(idx, Some(ptr), &mut len) }.is_ok() {
                let msg = unsafe { &*ptr };
                let superseded_query = msg.Severity == D3D12_MESSAGE_SEVERITY_WARNING
                    && msg.ID == CHECK_FEATURE_SUPPORT_SUPERSEDED;
                if msg.Severity.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0 && !superseded_query {
                    let text = if msg.pDescription.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(msg.pDescription.cast()) }
                            .to_string_lossy()
                            .into_owned()
                    };
                    problems.push(format!(
                        "[sev={:?} id={:?}] {}",
                        msg.Severity.0, msg.ID, text
                    ));
                }
            }
        }
        unsafe { iq.ClearStoredMessages() };
        Some(problems)
    }

    fn assert_info_queue_clean(&self, context: &str) {
        let problems = self.take_problems().unwrap_or_default();
        assert!(
            problems.is_empty(),
            "D3D12 Debug Layer / InfoQueue errors or warnings during {context}:\n{}",
            problems.join("\n")
        );
    }

    fn report(&self, test: &str, draws: usize, groups: u32) {
        let rejects = match self.take_problems() {
            Some(problems) => problems.len().to_string(),
            None => "unchecked".to_owned(),
        };
        let kind = if self.software { "SOFTWARE" } else { "PASS" };
        eprintln!(
            "{kind} SM 6.5 mesh_multidraw_hw_parity({test}): adapter=\"{}\" groups={groups} draws={draws} rejects={rejects}",
            self.adapter_name,
        );
    }

    /// Run `mesh_cull_sim_cs.dxil` to produce 9 x 32-byte GPU-culled records
    /// (`(groupCountX, 1, 1, 0)` at `32 * slot`, dwords 4..7 untouched) and
    /// transition the buffer to `after_state`.
    fn run_gpu_cull_simulation(
        &self,
        counts_slots_1_to_8: [u32; 8],
        after_state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let arg_buf = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            GPU_CULL_BUFFER_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        unsafe {
            self.list.SetPipelineState(&self.cull_pso);
            self.list.SetComputeRootSignature(&self.cull_root);
            self.list
                .SetComputeRoot32BitConstants(0, 8, counts_slots_1_to_8.as_ptr().cast(), 0);
            self.list
                .SetComputeRootUnorderedAccessView(1, arg_buf.GetGPUVirtualAddress());
            self.list.Dispatch(1, 1, 1);
        }

        transition(
            &self.list,
            &arg_buf,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after_state,
        );
        arg_buf
    }
}

fn try_open_mesh_device(
    adapter: &IDXGIAdapter1,
) -> Option<(ID3D12Device2, D3D12_MESH_SHADER_TIER)> {
    let mut device: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.ok()?;
    let device = device?;
    let mut opts7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            std::ptr::from_mut(&mut opts7).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
        )
    }
    .ok()?;
    if opts7.MeshShaderTier.0 < D3D12_MESH_SHADER_TIER_1.0 {
        return None;
    }
    let dev2 = device.cast::<ID3D12Device2>().ok()?;
    Some((dev2, opts7.MeshShaderTier))
}

fn decode_utf16_nul(wide: &[u16]) -> String {
    let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
    String::from_utf16_lossy(&wide[..len])
}

fn create_buffer(
    device: &ID3D12Device2,
    heap_type: D3D12_HEAP_TYPE,
    size_bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let initial_state = if heap_type == D3D12_HEAP_TYPE_DEFAULT {
        D3D12_RESOURCE_STATE_COMMON
    } else {
        initial_state
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            None,
            &mut resource,
        )
    }
    .expect("CreateCommittedResource buffer");
    resource.expect("buffer resource")
}

fn upload_bytes(resource: &ID3D12Resource, bytes: &[u8]) {
    let mut mapped: *mut c_void = null_mut();
    let read_none = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&read_none), Some(&mut mapped)) }.expect("upload Map");
    assert!(!mapped.is_null(), "upload Map returned null");
    unsafe {
        copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
        resource.Unmap(0, None);
    }
}

fn readback_bytes(resource: &ID3D12Resource, byte_len: usize) -> Vec<u8> {
    let mut mapped: *mut c_void = null_mut();
    let read_range = D3D12_RANGE {
        Begin: 0,
        End: byte_len,
    };
    unsafe { resource.Map(0, Some(&read_range), Some(&mut mapped)) }.expect("readback Map");
    assert!(!mapped.is_null(), "readback Map returned null");
    let mut out = vec![0u8; byte_len];
    let write_none = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe {
        copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), byte_len);
        resource.Unmap(0, Some(&write_none));
    }
    out
}

fn transition(
    list: &ID3D12GraphicsCommandList6,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
        ManuallyDrop::drop(&mut barrier.Anonymous.Transition);
    }
}

fn create_graphics_root_signature(device: &ID3D12Device2) -> ID3D12RootSignature {
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        // Param 1: 4 inline 32-bit Root Constants b1 (draw_slot, draw_seed, draw_tag, draw_flags)
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        // Param 2: Root UAV u0 (RWByteAddressBuffer output)
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    serialize_and_create_root_signature(device, &params)
}

fn create_cull_root_signature(device: &ID3D12Device2) -> ID3D12RootSignature {
    let params = [
        // Param 0: 8 inline 32-bit Root Constants b0 (target groupCountX for slots 1..=8)
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        // Param 1: Root UAV u0 (9 * 32-byte indirect argument buffer)
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    serialize_and_create_root_signature(device, &params)
}

fn serialize_and_create_root_signature(
    device: &ID3D12Device2,
    params: &[D3D12_ROOT_PARAMETER1],
) -> ID3D12RootSignature {
    root_with_flags(device, params, D3D12_ROOT_SIGNATURE_FLAG_NONE)
}

fn root_with_flags(
    device: &ID3D12Device2,
    params: &[D3D12_ROOT_PARAMETER1],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> ID3D12RootSignature {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: null(),
                Flags: flags,
            },
        },
    };
    let mut blob = None;
    let mut err_blob = None;
    let res =
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err_blob)) };
    if let Err(e) = res {
        let detail = err_blob
            .map(|b| unsafe {
                let ptr = b.GetBufferPointer().cast::<u8>();
                let len = b.GetBufferSize();
                String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned()
            })
            .unwrap_or_default();
        panic!("D3D12SerializeVersionedRootSignature failed: {e} ({detail})");
    }
    let blob = blob.expect("root signature blob");
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature")
}

fn create_mesh_pipeline_state(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
    mesh_dxil: &[u8],
) -> ID3D12PipelineState {
    create_mesh_pipeline_with_ps(device, root, mesh_dxil, PS_DXIL)
}

fn create_mesh_pipeline_with_ps(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
    mesh_dxil: &[u8],
    pixel_dxil: &[u8],
) -> ID3D12PipelineState {
    #[repr(C)]
    struct MeshPsoStream {
        flags: PsoSub<D3D12_PIPELINE_STATE_FLAGS>,
        root: PsoSub<*mut c_void>,
        ms: PsoSub<D3D12_SHADER_BYTECODE>,
        ps: PsoSub<D3D12_SHADER_BYTECODE>,
        blend: PsoSub<D3D12_BLEND_DESC>,
        sample_mask: PsoSub<u32>,
        rasterizer: PsoSub<D3D12_RASTERIZER_DESC>,
        depth_stencil: PsoSub<D3D12_DEPTH_STENCIL_DESC>,
        rt_formats: PsoSub<D3D12_RT_FORMAT_ARRAY>,
        dsv_format: PsoSub<DXGI_FORMAT>,
        sample_desc: PsoSub<DXGI_SAMPLE_DESC>,
        topology: PsoSub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }

    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;

    let rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        DepthClipEnable: true.into(),
        ..Default::default()
    };

    let depth_stencil = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: false.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
        DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        StencilEnable: false.into(),
        ..Default::default()
    };

    let mut rt_formats = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 1,
        RTFormats: [DXGI_FORMAT_UNKNOWN; 8],
    };
    rt_formats.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_UINT;

    let mut stream = MeshPsoStream {
        flags: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
            D3D12_PIPELINE_STATE_FLAG_NONE,
        ),
        root: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        ms: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: mesh_dxil.as_ptr().cast(),
                BytecodeLength: mesh_dxil.len(),
            },
        ),
        ps: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: pixel_dxil.as_ptr().cast(),
                BytecodeLength: pixel_dxil.len(),
            },
        ),
        blend: PsoSub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
        sample_mask: PsoSub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        rasterizer: PsoSub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rasterizer),
        depth_stencil: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            depth_stencil,
        ),
        rt_formats: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            rt_formats,
        ),
        dsv_format: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            DXGI_FORMAT_UNKNOWN,
        ),
        sample_desc: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        ),
        topology: PsoSub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        ),
    };

    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<MeshPsoStream>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
    };
    unsafe { device.CreatePipelineState(&desc) }.expect("CreatePipelineState SM 6.5 mesh")
}

fn create_cull_pipeline_state(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
) -> ID3D12PipelineState {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: CULL_CS_DXIL.as_ptr().cast(),
            BytecodeLength: CULL_CS_DXIL.len(),
        },
        NodeMask: 0,
        CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };
    let pso = unsafe { device.CreateComputePipelineState(&desc) }
        .expect("CreateComputePipelineState cull sim");
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    pso
}

fn create_layout_a_signature(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
) -> ID3D12CommandSignature {
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                    RootParameterIndex: 0,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: 1,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 4,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: size_of::<LayoutACommand>() as u32,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    unsafe { device.CreateCommandSignature(&desc, root, &mut sig) }
        .expect("CreateCommandSignature Layout A");
    sig.expect("Layout A signature")
}

fn create_layout_c_signature(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
) -> windows::core::Result<ID3D12CommandSignature> {
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                IncrementingConstant: D3D12_INDIRECT_ARGUMENT_DESC_0_5 {
                    RootParameterIndex: 1,
                    DestOffsetIn32BitValues: 0,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: GPU_CULL_RECORD_STRIDE as u32,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    unsafe { device.CreateCommandSignature(&desc, root, &mut sig) }?;
    Ok(sig.expect("Layout C signature"))
}

fn layout_a_draws() -> [DrawSpec; 8] {
    [
        DrawSpec {
            slot: 0,
            cbv: [0x101, 0x11, 0x0102_0304, 0x0010],
            seed: 0x1111_0001,
            tag: 0x01,
            flags: 0x03,
            group_count_x: 1,
        },
        DrawSpec {
            slot: 1,
            cbv: [0x202, 0x22, 0x1122_3344, 0x0020],
            seed: 0x2222_0002,
            tag: 0x02,
            flags: 0x05,
            group_count_x: 2,
        },
        DrawSpec {
            slot: 2,
            cbv: [0x303, 0x33, 0x2345_6789, 0x0030],
            seed: 0x3333_0003,
            tag: 0x03,
            flags: 0x07,
            group_count_x: 1,
        },
        DrawSpec {
            slot: 3,
            cbv: [0x404, 0x44, 0x3456_789A, 0x0040],
            seed: 0x4444_0004,
            tag: 0x04,
            flags: 0x09,
            group_count_x: 3,
        },
        DrawSpec {
            slot: 4,
            cbv: [0x505, 0x55, 0x4567_89AB, 0x0050],
            seed: 0x5555_0005,
            tag: 0x05,
            flags: 0x0B,
            group_count_x: 2,
        },
        DrawSpec {
            slot: 5,
            cbv: [0x606, 0x66, 0x5678_9ABC, 0x0060],
            seed: 0x6666_0006,
            tag: 0x06,
            flags: 0x0D,
            group_count_x: 1,
        },
        DrawSpec {
            slot: 6,
            cbv: [0x707, 0x77, 0x6789_ABCD, 0x0070],
            seed: 0x7777_0007,
            tag: 0x07,
            flags: 0x0F,
            group_count_x: 4,
        },
        DrawSpec {
            slot: 7,
            cbv: [0x808, 0x88, 0x789A_BCDE, 0x0080],
            seed: 0x8888_0008,
            tag: 0x08,
            flags: 0x11,
            group_count_x: 2,
        },
    ]
}

fn upload_cbv_slices(device: &ID3D12Device2, slices: &[[u32; 4]]) -> ID3D12Resource {
    let total = slices.len() * CBV_STRIDE;
    let buf = create_buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        total as u64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut bytes = vec![0u8; total];
    for (i, cbv) in slices.iter().enumerate() {
        let off = i * CBV_STRIDE;
        bytes[off..off + 16].copy_from_slice(&u32x4_to_le_bytes(*cbv));
    }
    upload_bytes(&buf, &bytes);
    buf
}

fn upload_layout_a_commands(
    device: &ID3D12Device2,
    cbv_base_va: u64,
    draws: &[DrawSpec],
) -> ID3D12Resource {
    let stride = size_of::<LayoutACommand>();
    let total = draws.len() * stride;
    let buf = create_buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        total as u64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut cmds = Vec::with_capacity(draws.len());
    for (i, draw) in draws.iter().enumerate() {
        cmds.push(LayoutACommand {
            cbv_gpu_va: cbv_base_va + (i * CBV_STRIDE) as u64,
            constants: draw.constants(),
            dispatch_mesh: [draw.group_count_x, 1, 1],
            _pad: 0,
        });
    }
    let raw = unsafe { std::slice::from_raw_parts(cmds.as_ptr().cast::<u8>(), total) };
    upload_bytes(&buf, raw);
    buf
}

fn assert_uav_slot_count(uav: &[u8], slot: usize, expected: u32) {
    let off = 1024 + slot * 4;
    let got = u32::from_le_bytes(uav[off..off + 4].try_into().unwrap());
    assert_eq!(
        got, expected,
        "UAV mesh-group count mismatch for slot {slot}"
    );
}

fn drawn_slots(uav: &[u8]) -> usize {
    uav[1024..1088]
        .chunks_exact(4)
        .filter(|count| *count != [0; 4])
        .count()
}

fn uav_total_groups(uav: &[u8]) -> u32 {
    u32::from_le_bytes(uav[1088..1092].try_into().unwrap())
}

#[test]
fn indirect_command_record_layouts_and_dxil_fixtures_are_valid() {
    assert_eq!(size_of::<LayoutACommand>(), 40);
    assert_eq!(offset_of!(LayoutACommand, cbv_gpu_va), 0);
    assert_eq!(offset_of!(LayoutACommand, constants), 8);
    assert_eq!(offset_of!(LayoutACommand, dispatch_mesh), 24);

    for (name, dxil) in [
        ("mesh_multidraw_ms.dxil", MS_DXIL),
        ("mesh_multidraw_ps.dxil", PS_DXIL),
        ("mesh_cull_sim_cs.dxil", CULL_CS_DXIL),
    ] {
        assert!(dxil.len() > 32, "{name} too small");
        assert_eq!(&dxil[..4], b"DXBC", "{name} missing DXBC container header");
        assert!(
            dxil[4..20].iter().any(|&b| b != 0),
            "{name} has an all-zero DXIL signature hash"
        );
    }
}

/// Test 1 (Layout A): Ascending Root CBV + Inline Root Constants + `DISPATCH_MESH`
/// multi-draw (`MaxCommandCount = 8`) vs 8 individual 1-command `ExecuteIndirect` draws.
#[test]
fn layout_a_ascending_cbv_constants_dispatch_mesh_multidraw_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = MeshGpuHarness::try_new() else {
        return;
    };

    let draws = layout_a_draws();
    let cbv_slices: Vec<[u32; 4]> = draws.iter().map(|d| d.cbv).collect();
    let cbv_buf = upload_cbv_slices(&gpu.device, &cbv_slices);
    let arg_buf = upload_layout_a_commands(
        &gpu.device,
        unsafe { cbv_buf.GetGPUVirtualAddress() },
        &draws,
    );
    let sig_a = create_layout_a_signature(&gpu.device, &gpu.gfx_root);

    let out_ref = gpu.create_output_pair(0);
    let out_cand = gpu.create_output_pair(1);

    // Reference Buffer A: 8 individual 1-command ExecuteIndirect calls.
    gpu.reset_list();
    gpu.begin_mesh_pass(&out_ref);
    for i in 0..draws.len() {
        let offset = (i * size_of::<LayoutACommand>()) as u64;
        unsafe {
            gpu.list
                .ExecuteIndirect(&sig_a, 1, &arg_buf, offset, None, 0);
        }
    }
    gpu.finish_mesh_pass_and_copy(&out_ref);

    // Candidate Buffer B: ONE batched ExecuteIndirect(MaxCommandCount = 8).
    gpu.begin_mesh_pass(&out_cand);
    unsafe {
        gpu.list.ExecuteIndirect(&sig_a, 8, &arg_buf, 0, None, 0);
    }
    gpu.finish_mesh_pass_and_copy(&out_cand);

    gpu.execute_and_wait();
    gpu.assert_info_queue_clean("Test 1 Layout A multi-draw parity");

    let ref_rb = gpu.readback_output(&out_ref);
    let cand_rb = gpu.readback_output(&out_cand);
    let (exp_uav, exp_rtv) = build_expected_outputs(&draws);

    assert_eq!(
        ref_rb.uav, cand_rb.uav,
        "Layout A UAV readback diverged (A != B)"
    );
    assert_eq!(
        ref_rb.rtv, cand_rb.rtv,
        "Layout A RTV readback diverged (A != B)"
    );
    assert_eq!(
        cand_rb.uav, exp_uav,
        "Layout A UAV readback diverged from CPU oracle"
    );
    assert_eq!(
        cand_rb.rtv, exp_rtv,
        "Layout A RTV readback diverged from CPU oracle"
    );
    assert_eq!(uav_total_groups(&cand_rb.uav), 16);

    gpu.report(
        "layout_a",
        drawn_slots(&cand_rb.uav),
        uav_total_groups(&cand_rb.uav),
    );
}

#[test]
fn post_execute_indirect_root_argument_restoration() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = MeshGpuHarness::try_new() else {
        return;
    };

    let batch_draws = layout_a_draws();
    let post_draw = DrawSpec {
        slot: 8,
        cbv: [0xC0DE_9000, 0x99, 0xFACE_B00C, 0x0900],
        seed: 0xCAFE_BEEF,
        tag: 0x1337,
        flags: 0x42,
        group_count_x: 2,
    };

    let mut all_cbvs: Vec<[u32; 4]> = batch_draws.iter().map(|d| d.cbv).collect();
    all_cbvs.push(post_draw.cbv);
    let cbv_buf = upload_cbv_slices(&gpu.device, &all_cbvs);
    let cbv_base_va = unsafe { cbv_buf.GetGPUVirtualAddress() };
    let post_cbv_va = cbv_base_va + (8 * CBV_STRIDE) as u64;

    let arg_buf = upload_layout_a_commands(&gpu.device, cbv_base_va, &batch_draws);
    let sig_a = create_layout_a_signature(&gpu.device, &gpu.gfx_root);
    let out = gpu.create_output_pair(0);

    gpu.reset_list();
    gpu.begin_mesh_pass(&out);
    unsafe {
        // Multi-draw ExecuteIndirect clobbers Root CBV (param 0) and Root Constants (param 1).
        gpu.list.ExecuteIndirect(&sig_a, 8, &arg_buf, 0, None, 0);

        // Immediately restore both modified root arguments before the next direct draw.
        let post_consts = post_draw.constants();
        gpu.list.SetGraphicsRootConstantBufferView(0, post_cbv_va);
        gpu.list
            .SetGraphicsRoot32BitConstants(1, 4, post_consts.as_ptr().cast(), 0);
        gpu.list.DispatchMesh(post_draw.group_count_x, 1, 1);
    }
    gpu.finish_mesh_pass_and_copy(&out);

    gpu.execute_and_wait();
    gpu.assert_info_queue_clean("Test 2 post-ExecuteIndirect root restoration");

    let rb = gpu.readback_output(&out);
    let mut combined = batch_draws.to_vec();
    combined.push(post_draw);
    let (exp_uav, exp_rtv) = build_expected_outputs(&combined);

    assert_eq!(
        rb.uav, exp_uav,
        "post-ExecuteIndirect UAV output mismatched restored root state"
    );
    assert_eq!(
        rb.rtv, exp_rtv,
        "post-ExecuteIndirect RTV output mismatched restored root state"
    );
    assert_uav_slot_count(&rb.uav, 8, post_draw.group_count_x);
    assert_eq!(uav_total_groups(&rb.uav), 18);

    gpu.report(
        "post_restore",
        drawn_slots(&rb.uav),
        uav_total_groups(&rb.uav),
    );
}

#[test]
fn indirect_tier_1_1_incrementing_constant_probe() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = MeshGpuHarness::try_new() else {
        return;
    };

    let mut opts0 = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            std::ptr::from_mut(&mut opts0).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .expect("CheckFeatureSupport D3D12_OPTIONS");

    let mut opts21 = D3D12_FEATURE_DATA_D3D12_OPTIONS21::default();
    let opts21_ok = unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS21,
            std::ptr::from_mut(&mut opts21).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS21>() as u32,
        )
    }
    .is_ok();

    let tier_1_1 = opts21_ok && opts21.ExecuteIndirectTier.0 >= D3D12_EXECUTE_INDIRECT_TIER_1_1.0;

    eprintln!(
        "MESH_INDIRECT_CAPS adapter=\"{}\" binding_tier={:?} mesh_shader_tier={:?} opts21_ok={} execute_indirect_tier={:?} tier_1_1={} work_graphs_tier={:?}",
        gpu.adapter_name,
        opts0.ResourceBindingTier.0,
        gpu.mesh_shader_tier.0,
        opts21_ok,
        opts21.ExecuteIndirectTier.0,
        tier_1_1,
        opts21.WorkGraphsTier.0,
    );

    if !tier_1_1 {
        gpu.assert_info_queue_clean("Test 3 capability query (Tier 1.0)");
        eprintln!(
            "SKIPPED incrementing constants: adapter=\"{}\" reports ExecuteIndirect tier {:?}, nothing was drawn",
            gpu.adapter_name, opts21.ExecuteIndirectTier.0,
        );
        return;
    }

    // Live Layout C execution: INCREMENTING_CONSTANT (0 bytes in arg buffer) + DISPATCH_MESH
    // directly over unmodified 32-byte GPU-culled records at offset = 32 (no spare copy!).
    let sig_c = create_layout_c_signature(&gpu.device, &gpu.gfx_root).expect(
        "ExecuteIndirectTier 1.1 reported supported but Layout C signature creation failed",
    );

    let shared_cbv = [0x00C1_0000, 0x5D, 0x1357_9BDF, 0x0C00];
    let cbv_buf = upload_cbv_slices(&gpu.device, &[shared_cbv]);
    let base_constants = [0xDEAD_BEEFu32, 0x1122_3344, 0x5566_7788, 0x0000_0099];
    let culled_counts = [2u32, 1, 0, 3, 0, 2, 1, 4];

    let out = gpu.create_output_pair(0);
    gpu.reset_list();
    let gpu_arg_buf =
        gpu.run_gpu_cull_simulation(culled_counts, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

    gpu.begin_mesh_pass(&out);
    unsafe {
        gpu.list
            .SetGraphicsRootConstantBufferView(0, cbv_buf.GetGPUVirtualAddress());
        gpu.list
            .SetGraphicsRoot32BitConstants(1, 4, base_constants.as_ptr().cast(), 0);
        // Offset 32 points straight at slot 1's (groupCountX, 1, 1, 0); stride 32 steps
        // directly across slots 1..=8 while hardware supplies draw_slot = 0..8 automatically.
        gpu.list.ExecuteIndirect(
            &sig_c,
            8,
            &gpu_arg_buf,
            GPU_CULL_RECORD_STRIDE as u64,
            None,
            0,
        );
    }
    gpu.finish_mesh_pass_and_copy(&out);

    gpu.execute_and_wait();
    gpu.assert_info_queue_clean("Test 3 Layout C INCREMENTING_CONSTANT execution");

    let rb = gpu.readback_output(&out);
    let expected_draws: Vec<DrawSpec> = culled_counts
        .iter()
        .enumerate()
        .map(|(cmd_idx, &groups)| DrawSpec {
            slot: cmd_idx as u32,
            cbv: shared_cbv,
            seed: base_constants[1],
            tag: base_constants[2],
            flags: base_constants[3],
            group_count_x: groups,
        })
        .collect();
    let (exp_uav, exp_rtv) = build_expected_outputs(&expected_draws);

    assert_eq!(
        rb.uav, exp_uav,
        "Layout C INCREMENTING_CONSTANT UAV readback diverged"
    );
    assert_eq!(
        rb.rtv, exp_rtv,
        "Layout C INCREMENTING_CONSTANT RTV readback diverged"
    );
    assert_uav_slot_count(&rb.uav, 2, 0);
    assert_uav_slot_count(&rb.uav, 4, 0);
    assert_eq!(uav_total_groups(&rb.uav), 13);

    gpu.report(
        "tier1_1_layout_c",
        drawn_slots(&rb.uav),
        uav_total_groups(&rb.uav),
    );
}

fn signature_refused(
    device: &ID3D12Device2,
    root: &ID3D12RootSignature,
    args: &[D3D12_INDIRECT_ARGUMENT_DESC],
) -> bool {
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: 40,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    unsafe { device.CreateCommandSignature(&desc, root, &mut signature) }.is_err()
}

#[test]
fn misordered_command_signatures_are_refused() {
    let constants = RootArgument::Constants {
        index: 1,
        offset: 0,
        count: 4,
    };
    let parameters = [
        RootParameter::Cbv,
        RootParameter::Constants(4),
        RootParameter::Uav,
    ];
    let plan = |roots: &[RootArgument]| SignaturePlan::dispatch_mesh(&parameters, roots, 40);
    assert!(plan(&[RootArgument::Cbv(0), constants]).is_ok());
    assert!(plan(&[constants, RootArgument::Cbv(0)]).is_err());

    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = MeshGpuHarness::try_new() else {
        return;
    };
    let view = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
            ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                RootParameterIndex: 0,
            },
        },
    };
    let words = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
            Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                RootParameterIndex: 1,
                DestOffsetIn32BitValues: 0,
                Num32BitValuesToSet: 4,
            },
        },
    };
    let dispatch = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        ..Default::default()
    };
    assert!(!signature_refused(
        &gpu.device,
        &gpu.gfx_root,
        &[view, words, dispatch]
    ));
    gpu.assert_info_queue_clean("the ordered control signature");
    if let Some(iq) = &gpu.info_queue {
        unsafe { iq.SetMuteDebugOutput(true) };
    }
    for (order, args) in [
        ("descending roots", [words, view, dispatch]),
        ("dispatch first", [dispatch, view, words]),
    ] {
        let refused = signature_refused(&gpu.device, &gpu.gfx_root, &args);
        let noted = gpu.take_problems();
        if gpu.software {
            eprintln!("SOFTWARE {order}: refused={refused} messages={noted:?}");
            continue;
        }
        assert!(refused, "the runtime accepted {order}");
        assert!(
            noted.is_none_or(|problems| !problems.is_empty()),
            "the info queue missed {order}"
        );
    }
    if let Some(iq) = &gpu.info_queue {
        unsafe { iq.SetMuteDebugOutput(false) };
    }
}

#[cfg(mesh_record_fixture)]
#[derive(Default)]
struct Rebinds {
    slots: Vec<u32>,
    tables: Vec<u64>,
}

#[cfg(mesh_record_fixture)]
impl MeshBatchBindings for Rebinds {
    fn bind_tables(&mut self, _: &ID3D12GraphicsCommandList7, key: u64) {
        self.tables.push(key);
    }

    fn dirty_roots(&mut self, mask: DirtyRootMask) {
        for slot in mask.slots() {
            if !self.slots.contains(&slot) {
                self.slots.push(slot);
            }
        }
    }
}

#[cfg(mesh_record_fixture)]
fn record_roots(gpu: &MeshGpuHarness) -> (ID3D12RootSignature, MeshSignatureCache, MeshRootSignatures) {
    let descriptor = |kind, register| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 3),
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 4, RegisterSpace: 0, Num32BitValues: 12 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 5),
    ];
    let root = root_with_flags(&gpu.device, &params, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED);
    let device: ID3D12Device = gpu.device.cast().unwrap();
    let cache = MeshSignatureCache::new(&device).unwrap();
    let layout = MeshRootLayout {
        draw_view: Some(MeshRootView { index: 5, kind: RootViewKind::Cbv }),
    };
    let mut parameters = [RootParameter::Cbv; 6];
    parameters[4] = RootParameter::Constants(12);
    let roots = cache.register_root(&device, &root, &parameters, layout).unwrap();
    (root, cache, roots)
}

#[test]
#[cfg(not(mesh_record_fixture))]
fn mesh_record_array_parity() {
    assert!(!require_gpu(), "set DXC when building the hardware parity suite");
}

#[test]
#[cfg(mesh_record_fixture)]
fn mesh_record_array_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut gpu) = MeshGpuHarness::try_new() else { return };
    let device: ID3D12Device = gpu.device.cast().unwrap();
    let list: ID3D12GraphicsCommandList7 = gpu.list.cast().unwrap();
    let (root, cache, _) = record_roots(&gpu);
    let pso = create_mesh_pipeline_with_ps(&gpu.device, &root,
        include_bytes!(concat!(env!("OUT_DIR"), "/mesh_record_ms.dxil")),
        include_bytes!(concat!(env!("OUT_DIR"), "/mesh_record_ps.dxil")));
    const STRIDE: usize = 8192;
    let groups = [2, 0, 1, 3, 0, 2, 1, 4, 0, 3, 1, 2];
    let mut records = vec![0u8; (groups.len() + 1) * STRIDE];
    let mut views = Vec::new();
    let mut materials = Vec::new();
    let mut args = Vec::new();
    let mut draws = Vec::new();
    for (i, count) in groups.into_iter().chain([1]).enumerate() {
        let slot = i as u32;
        let view = [101 + slot, 3 * slot, 17 ^ slot, 27 + slot];
        let material = 1234 + 13 * slot;
        let title = [slot, slot + 47, 3 * slot + 19, 7 * slot];
        let at = i * STRIDE;
        records[at..at + 16].copy_from_slice(&u32x4_to_le_bytes(title));
        records[at + 16..at + 32].copy_from_slice(&u32x4_to_le_bytes([2 * slot, 2 * slot + 1, 0, 0]));
        views.extend(u32x4_to_le_bytes(view));
        materials.extend(material.to_le_bytes());
        args.extend(u32x4_to_le_bytes([count, 1, 1, 0]));
        draws.push(DrawSpec { slot, cbv: view, seed: title[1], tag: title[2],
            flags: title[3] ^ material, group_count_x: count });
    }
    let upload = |bytes: &[u8]| {
        let buffer = create_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64,
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload_bytes(&buffer, bytes);
        buffer
    };
    let (records, views, materials, args) = (upload(&records), upload(&views), upload(&materials), upload(&args));
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind, NumDescriptors: 2 * draws.len() as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
        })
    }.unwrap();
    let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize;
    let mut next = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    for i in 0..draws.len() {
        for (buffer, format) in [
            (&views, DXGI_FORMAT_R32G32B32A32_UINT),
            (&materials, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT),
        ] {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: i as u64, NumElements: 1, ..Default::default() },
                },
            };
            unsafe { device.CreateShaderResourceView(buffer, Some(&desc), next) };
            next.ptr += step;
        }
    }
    let va = |buffer: &ID3D12Resource| unsafe { buffer.GetGPUVirtualAddress() };
    let bind_record = |i: usize| unsafe {
        list.SetGraphicsRootConstantBufferView(5, va(&records) + (i * STRIDE) as u64);
    };
    let reference = gpu.create_output_pair(0);
    let candidate = gpu.create_output_pair(1);
    let begin = |out| unsafe {
        gpu.begin_pass(out, &pso, &root);
        list.SetGraphicsRootShaderResourceView(0, va(&views));
        list.SetGraphicsRootShaderResourceView(1, va(&materials));
        list.SetGraphicsRootConstantBufferView(3, va(&records));
        list.SetGraphicsRoot32BitConstants(4, 12, [0u32; 12].as_ptr().cast(), 0);
    };
    gpu.reset_list();
    unsafe { list.SetDescriptorHeaps(&[Some(heap.clone())]) };
    begin(&reference);
    for (i, draw) in draws.iter().enumerate() {
        if draw.group_count_x == 0 { continue; }
        bind_record(i);
        unsafe { list.DispatchMesh(draw.group_count_x, 1, 1) };
    }
    gpu.finish_mesh_pass_and_copy(&reference);
    begin(&candidate);
    let window = [Some(MeshArgumentBuffer::new(&args, 0, (groups.len() * 16 - 4) as u64).unwrap())];
    let rings = MeshArgumentRings { slots16: &window, slots32: &[] };
    for i in 0..groups.len() {
        bind_record(i);
        let item = MeshBatchItem {
            pipeline_key: 1, sequence: i as u32, flags: 2,
            arg_offset_or_groups_x: (i * 16) as u32, groups_y_or_stride: 16,
            groups_z_or_ring: 0, arg_buffer_gpu_va: va(&args), draw_view_gpu_va: 0, table_compat_key: 0,
        };
        unsafe { cache.dispatch_one(&list, &item, rings) }.unwrap();
    }
    bind_record(groups.len());
    unsafe { list.DispatchMesh(1, 1, 1) };
    gpu.finish_mesh_pass_and_copy(&candidate);
    gpu.execute_and_wait();
    gpu.assert_info_queue_clean("mesh_record_array");
    let (expected_uav, expected_rtv) = build_expected_outputs(&draws);
    let (a, b) = (gpu.readback_output(&reference), gpu.readback_output(&candidate));
    assert_eq!(a.uav, expected_uav);
    assert_eq!(a.rtv, expected_rtv);
    assert_eq!(b.uav, a.uav);
    assert_eq!(b.rtv, a.rtv);
    gpu.report("mesh_record_array_sm66", drawn_slots(&b.uav), uav_total_groups(&b.uav));
}

#[test]
#[cfg(not(mesh_record_fixture))]
fn mesh_inline_cbv_record_parity() {
    assert!(!require_gpu(), "set DXC when building the hardware parity suite");
}

#[test]
#[cfg(not(mesh_record_fixture))]
fn mesh_inline_cbv_card_record_parity() {
    assert!(!require_gpu(), "set DXC when building the hardware parity suite");
}

#[test]
#[cfg(not(mesh_record_fixture))]
fn mesh_inline_cbv_fixed_records_parity_at_both_strides_and_direct() {
    assert!(!require_gpu(), "set DXC when building the hardware parity suite");
}

#[test]
#[cfg(not(mesh_record_fixture))]
fn mesh_inline_cbv_emit_bucket_matches_one_draw_at_a_time() {
    assert!(!require_gpu(), "set DXC when building the hardware parity suite");
}

#[cfg(mesh_record_fixture)]
mod inline_cbv {
    use super::*;

    const RECORD: usize = 59 * 16;
    const ALONE: usize = RECORD.next_multiple_of(256);
    const DRAW_BLOCK: usize = 80;
    const DRAW_SPANS: [[usize; 3]; 2] = [[16, 16, 16], [48, 32, 32]];
    const MATERIAL_SPANS: [[usize; 3]; 2] = [[0, 64, 16], [32, 80, 16]];
    const GROUPS: [u32; 12] = [2, 0, 1, 3, 0, 2, 1, 4, 0, 3, 1, 2];
    const CARDED: usize = 5;

    fn view(slot: u32) -> [u32; 4] {
        [101 + slot, 3 * slot, 17 ^ slot, 27 + slot]
    }

    fn title(slot: u32) -> [u32; 4] {
        [slot, slot + 47, 3 * slot + 19, 7 * slot]
    }

    fn draw_block(slot: u32, view: [u32; 4]) -> Vec<u8> {
        let mixed = [7 * slot + 3, 11 * slot + 5, 13 * slot + 9, 0x5a5a_0000 | slot];
        let salt = mixed.map(|word| word.wrapping_mul(31).wrapping_add(17));
        let first = std::array::from_fn(|at| view[at] ^ mixed[at] ^ salt[at]);
        [[0xDEAD_BEEF; 4], first, [0xDEAD_BEEF; 4], mixed, salt].into_iter().flat_map(u32x4_to_le_bytes).collect()
    }

    fn material(slot: u32) -> u32 {
        1234 + 13 * slot
    }

    fn material_block(slot: u32) -> Vec<u8> {
        let words = [material(slot) ^ 0x7777, !0, !0, !0, !0, !0, !0, !0, 5, 0x7777];
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    fn inline(record: &mut [u8], source: &[u8], spans: &[[usize; 3]]) {
        for &[from, to, bytes] in spans {
            let held = &source[from.min(source.len())..source.len().min(from + bytes)];
            record[to..to + held.len()].copy_from_slice(held);
            record[to + held.len()..to + bytes].fill(0);
        }
    }

    fn record(slot: u32, draw: &[u8]) -> Vec<u8> {
        let mut record = vec![0xEE; RECORD];
        record[..16].copy_from_slice(&u32x4_to_le_bytes(title(slot)));
        inline(&mut record, draw, &DRAW_SPANS);
        inline(&mut record, &material_block(slot), &MATERIAL_SPANS);
        record
    }

    fn spec(slot: u32, cbv: [u32; 4], group_count_x: u32) -> DrawSpec {
        let [_, seed, tag, flags] = title(slot);
        DrawSpec { slot, cbv, seed, tag, flags: flags ^ material(slot), group_count_x }
    }

    fn specs(view: impl Fn(u32) -> [u32; 4]) -> Vec<DrawSpec> {
        (0..).zip(GROUPS).map(|(slot, groups)| spec(slot, view(slot), groups)).collect()
    }

    fn argument(kind: u32, sequence: usize, at: u32, ring: u64, record: u64) -> MeshBatchItem {
        let stride = [1, 32, 16][kind as usize];
        MeshBatchItem {
            pipeline_key: 1, sequence: sequence as u32, flags: kind, arg_offset_or_groups_x: at,
            groups_y_or_stride: stride, groups_z_or_ring: u16::from(kind == 0), arg_buffer_gpu_va: ring,
            draw_view_gpu_va: record, table_compat_key: 7,
        }
    }

    struct Scene {
        gpu: MeshGpuHarness,
        list: ID3D12GraphicsCommandList7,
        root: ID3D12RootSignature,
        cache: MeshSignatureCache,
        roots: MeshRootSignatures,
        pso: ID3D12PipelineState,
        args: ID3D12Resource,
        heap: ID3D12DescriptorHeap,
        held: Vec<ID3D12Resource>,
    }

    fn upload(gpu: &MeshGpuHarness, bytes: &[u8]) -> ID3D12Resource {
        let size = bytes.len().next_multiple_of(256) as u64;
        let buffer = create_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        upload_bytes(&buffer, bytes);
        buffer
    }

    fn va(buffer: &ID3D12Resource) -> u64 {
        unsafe { buffer.GetGPUVirtualAddress() }
    }

    impl Scene {
        fn new() -> Option<Self> {
            let gpu = MeshGpuHarness::try_new()?;
            let list = gpu.list.cast().unwrap();
            let (root, cache, roots) = record_roots(&gpu);
            let pso = create_mesh_pipeline_with_ps(&gpu.device, &root,
                include_bytes!(concat!(env!("OUT_DIR"), "/mesh_inline_cbv_ms.dxil")),
                include_bytes!(concat!(env!("OUT_DIR"), "/mesh_inline_cbv_ps.dxil")));
            let args: Vec<u8> = GROUPS.into_iter().flat_map(|count| u32x4_to_le_bytes([count, 1, 1, 0])).collect();
            let args = upload(&gpu, &args);
            let heap = unsafe {
                gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
                })
            }.unwrap();
            Some(Self { gpu, list, root, cache, roots, pso, args, heap, held: Vec::new() })
        }

        fn reset_list(&self) {
            self.gpu.reset_list();
            unsafe { self.list.SetDescriptorHeaps(&[Some(self.heap.clone())]) };
        }

        fn hold(&mut self, bytes: &[u8]) -> u64 {
            let buffer = upload(&self.gpu, bytes);
            let at = va(&buffer);
            self.held.push(buffer);
            at
        }

        fn begin(&self, out: &OutputPair, records: u64) {
            self.gpu.begin_pass(out, &self.pso, &self.root);
            unsafe {
                self.list.SetGraphicsRootShaderResourceView(0, va(&self.args));
                self.list.SetGraphicsRootShaderResourceView(1, va(&self.args));
                self.list.SetGraphicsRootConstantBufferView(3, records);
                self.list.SetGraphicsRoot32BitConstants(4, 12, [0u32; 12].as_ptr().cast(), 0);
            }
        }

        fn alone(&self, record: u64, groups: u32) {
            if groups != 0 {
                unsafe {
                    self.list.SetGraphicsRootConstantBufferView(5, record);
                    self.list.DispatchMesh(groups, 1, 1);
                }
            }
        }

        fn batch(&mut self, draws: std::ops::Range<usize>, draw_block: impl Fn(u32) -> Vec<u8>) {
            let slots: Vec<_> = draws.clone().map(|slot| slot as u32).collect();
            let records = self.records(&slots, draw_block);
            let items: Vec<_> = draws.enumerate().map(|(nth, draw)| {
                argument(2, nth, (16 * draw) as u32, va(&self.args), records + (nth * ALONE) as u64)
            }).collect();
            let args = self.args.clone();
            self.fixed(&items, Some((&args, (GROUPS.len() * 16 - 4) as u64)));
        }

        fn records(&mut self, slots: &[u32], draw_block: impl Fn(u32) -> Vec<u8>) -> u64 {
            let mut records = Vec::new();
            for (nth, &slot) in (1..).zip(slots) {
                records.extend(record(slot, &draw_block(slot)));
                records.resize(nth * ALONE, 0xEE);
            }
            self.hold(&records)
        }

        fn fixed(&self, items: &[MeshBatchItem], ring: Option<(&ID3D12Resource, u64)>) {
            let window = [ring.map(|(ring, len)| MeshArgumentBuffer::new(ring, 0, len).unwrap())];
            let rings = MeshArgumentRings { slots16: &window, slots32: &window };
            for item in items {
                unsafe {
                    self.list.SetGraphicsRootConstantBufferView(5, item.draw_view_gpu_va);
                    self.cache.dispatch_one(&self.list, item, rings).unwrap();
                }
            }
        }

        fn barrier(&self, barriers: &[([D3D12_BARRIER_SYNC; 2], [D3D12_BARRIER_ACCESS; 2], &ID3D12Resource)]) {
            let mut barriers: Vec<_> = barriers.iter().map(|&(sync, access, buffer)| D3D12_BUFFER_BARRIER {
                SyncBefore: sync[0], SyncAfter: sync[1], AccessBefore: access[0], AccessAfter: access[1],
                pResource: ManuallyDrop::new(Some(buffer.clone())), Offset: 0, Size: u64::MAX,
            }).collect();
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: barriers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
            };
            unsafe { self.list.Barrier(&[group]) };
            for barrier in &mut barriers {
                unsafe { ManuallyDrop::drop(&mut barrier.pResource) };
            }
        }

        fn reference(&mut self, out: &OutputPair) {
            self.begin(out, va(&self.args));
            for (slot, groups) in (0..).zip(GROUPS) {
                let record = self.hold(&record(slot, &draw_block(slot, view(slot))));
                self.alone(record, groups);
            }
            self.gpu.finish_mesh_pass_and_copy(out);
        }
    }

    #[test]
    fn mesh_inline_cbv_record_parity() {
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut scene) = Scene::new() else { return };
        let (reference, candidate) = (scene.gpu.create_output_pair(0), scene.gpu.create_output_pair(1));
        scene.reset_list();
        scene.reference(&reference);
        scene.begin(&candidate, va(&scene.args));
        for draws in [0..7, 7..GROUPS.len()] {
            scene.batch(draws, |slot| draw_block(slot, view(slot)));
        }
        scene.gpu.finish_mesh_pass_and_copy(&candidate);
        scene.gpu.execute_and_wait();
        scene.gpu.assert_info_queue_clean("mesh_inline_cbv_record");
        let (uav, rtv) = build_expected_outputs(&specs(view));
        let (alone, batched) = (scene.gpu.readback_output(&reference), scene.gpu.readback_output(&candidate));
        assert_eq!((&alone.uav, &alone.rtv), (&uav, &rtv));
        assert_eq!((batched.uav, batched.rtv), (alone.uav, alone.rtv));
        scene.gpu.report("mesh_inline_cbv_record_sm66", drawn_slots(&uav), uav_total_groups(&uav));
    }

    #[test]
    fn mesh_inline_cbv_card_record_parity() {
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut scene) = Scene::new() else { return };
        let outputs = [0, 1].map(|slot| scene.gpu.create_output_pair(slot));
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(scene.root.clone())),
            ..Default::default()
        };
        let code: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh_inline_cbv_cs.dxil"));
        desc.CS = D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() };
        let writer: ID3D12PipelineState = unsafe { scene.gpu.device.CreateComputePipelineState(&desc) }.unwrap();
        unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
        let on_card = |bytes| create_buffer(&scene.gpu.device, D3D12_HEAP_TYPE_DEFAULT, bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let (source, slab) = (on_card(256 * GROUPS.len() as u64), on_card(2 * ALONE as u64));
        let stale = |slot| view(slot).map(|word| word ^ 0xFFFF);
        let last = CARDED + 2;

        scene.reset_list();
        unsafe {
            scene.list.SetPipelineState(&writer);
            scene.list.SetComputeRootSignature(&scene.root);
            scene.list.SetComputeRootUnorderedAccessView(2, va(&source));
            scene.list.Dispatch(GROUPS.len() as u32, 1, 1);
        }
        let writers = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW | D3D12_BARRIER_SYNC_COPY;
        let written = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
        let readers = D3D12_BARRIER_SYNC_DRAW | D3D12_BARRIER_SYNC_ALL_SHADING;
        let read = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER | D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        let (copy, from, to) = (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_DEST);
        for (out, whitelisted) in outputs.iter().zip([false, true]) {
            scene.begin(out, va(&scene.args));
            scene.batch(0..CARDED, |slot| draw_block(slot, view(slot)));
            for (nth, slot) in (CARDED..last).enumerate() {
                let mirror = record(slot as u32, &draw_block(slot as u32, stale(slot as u32)));
                if whitelisted {
                    let mirror = scene.hold(&mirror);
                    scene.alone(mirror, GROUPS[slot]);
                    continue;
                }
                let mut known = mirror;
                inline(&mut known, &[], &DRAW_SPANS);
                scene.hold(&known);
                let known = scene.held.last().unwrap().clone();
                let at = (nth * ALONE) as u64;
                let before = [([readers, copy], [read, to], &slab), ([writers, copy], [written, from], &source)];
                scene.barrier(&before[usize::from(nth == 0)..]);
                let mut done = 0;
                for [src, dst, bytes] in DRAW_SPANS {
                    let held = (DRAW_BLOCK - src).min(bytes);
                    unsafe {
                        if dst > done {
                            scene.list.CopyBufferRegion(&slab, at + done as u64, &known, done as u64, (dst - done) as u64);
                        }
                        scene.list.CopyBufferRegion(&slab, at + dst as u64, &source, (256 * slot + src) as u64, held as u64);
                    }
                    done = dst + held;
                }
                unsafe { scene.list.CopyBufferRegion(&slab, at + done as u64, &known, done as u64, (RECORD - done) as u64) };
                scene.barrier(&[([copy, readers], [to, read], &slab), ([copy, writers], [from, written], &source)]);
                scene.alone(va(&slab) + at, GROUPS[slot]);
            }
            scene.batch(last..GROUPS.len(), |slot| draw_block(slot, view(slot)));
            scene.gpu.finish_mesh_pass_and_copy(out);
        }
        scene.gpu.execute_and_wait();
        scene.gpu.assert_info_queue_clean("mesh_inline_cbv_card_record");
        let [card, mirrored] = outputs.each_ref().map(|out| scene.gpu.readback_output(out));
        let (uav, rtv) = build_expected_outputs(&specs(view));
        assert_eq!((&card.uav, &card.rtv), (&uav, &rtv), "the record holds what the compute shader wrote");
        let carded = |slot: u32| (CARDED..last).contains(&(slot as usize));
        let (stale_uav, stale_rtv) = build_expected_outputs(&specs(|slot| if carded(slot) { stale(slot) } else { view(slot) }));
        assert_eq!((&mirrored.uav, &mirrored.rtv), (&stale_uav, &stale_rtv), "a whitelisted range reads the CPU's older bytes");
        assert_ne!(stale_uav, uav);
        assert_ne!(stale_rtv, rtv);
        scene.gpu.report("mesh_inline_cbv_card_record_sm66", drawn_slots(&uav), uav_total_groups(&uav));
    }

    const RING_GROUPS: [u32; 8] = [2, 1, 0, 3, 0, 2, 1, 4];
    const RING_GAP: usize = 8;
    const RING_BYTES: usize = 9 * 16;

    fn ring16() -> Vec<u8> {
        let ring: Vec<u8> = std::iter::once(0).chain(RING_GROUPS).flat_map(|count| u32x4_to_le_bytes([count, 1, 1, 0])).collect();
        [&ring[..], &[0; RING_GAP], &ring].concat()
    }

    #[test]
    fn mesh_inline_cbv_fixed_records_parity_at_both_strides_and_direct() {
        const SLOTS: [u32; 6] = [0, 1, 3, 4, 7, 5];
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut scene) = Scene::new() else { return };
        let ring16 = upload(&scene.gpu, &ring16());
        for (kind, name) in [(1, "32B slots"), (2, "16B slots"), (0, "direct dispatches")] {
            let (reference, candidate) = (scene.gpu.create_output_pair(0), scene.gpu.create_output_pair(1));
            scene.reset_list();
            let ring32 = scene.gpu.run_gpu_cull_simulation(RING_GROUPS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            let ring = [None, Some(&ring32), Some(&ring16)][kind as usize];
            let records = scene.records(&SLOTS, |slot| draw_block(slot, view(slot)));
            assert!(records.is_multiple_of(256) && ALONE.is_multiple_of(256));
            let at = |nth: usize| records + (nth * ALONE) as u64;
            let groups = |slot: u32| RING_GROUPS[slot as usize].max(u32::from(kind == 0));
            scene.begin(&reference, va(&scene.args));
            for (nth, &slot) in SLOTS.iter().enumerate() {
                scene.alone(at(nth), groups(slot));
            }
            scene.gpu.finish_mesh_pass_and_copy(&reference);
            let items: Vec<_> = SLOTS.iter().enumerate().map(|(nth, &slot)| {
                let place = [groups(slot), 32 * (slot + 1), 16 * (slot + 1)][kind as usize];
                argument(kind, nth, place, ring.map_or(0, va), at(nth))
            }).collect();
            scene.begin(&candidate, va(&scene.args));
            scene.fixed(&items, ring.map(|ring| (ring, unsafe { ring.GetDesc() }.Width)));
            scene.gpu.finish_mesh_pass_and_copy(&candidate);
            scene.gpu.execute_and_wait();
            scene.gpu.assert_info_queue_clean(name);
            let specs: Vec<_> = SLOTS.into_iter().map(|slot| spec(slot, view(slot), groups(slot))).collect();
            let (uav, rtv) = build_expected_outputs(&specs);
            let (alone, fixed) = (scene.gpu.readback_output(&reference), scene.gpu.readback_output(&candidate));
            assert_eq!((&alone.uav, &alone.rtv), (&uav, &rtv), "{name}: one record at a time");
            assert_eq!((&fixed.uav, &fixed.rtv), (&uav, &rtv), "{name}: fixed records");
            scene.gpu.report("mesh_inline_cbv_fixed_records", drawn_slots(&uav), uav_total_groups(&uav));
        }
    }

    struct BucketCase {
        name: &'static str,
        kind: u32,
        draws: Vec<(u32, u32, u32)>,
        batched: MeshEmission,
    }

    fn bucket_cases() -> Vec<BucketCase> {
        let ring = |stride: u32, slots: &[u32], record: &dyn Fn(u32) -> u32| -> Vec<_> {
            slots.iter().map(|&slot| (record(slot), RING_GROUPS[slot as usize - 1], stride * slot)).collect()
        };
        let direct = |count: u32| (0..count).map(|slot| (slot, 1 + slot % 4, 1 + slot % 4)).collect();
        let all = [1, 2, 3, 4, 5, 6, 7, 8];
        let shared = |_| 9;
        let mut phases = ring(16, &all, &shared);
        phases[3..].iter_mut().for_each(|draw| draw.2 += (RING_BYTES + RING_GAP) as u32);
        let dispatch_only = |runs| MeshEmission { dispatch_only: runs, ..Default::default() };
        let case = |name, kind, draws, batched| BucketCase { name, kind, draws, batched };
        vec![
            case("root-CBV packed", 0, direct(8), MeshEmission { layout_a: 1, ..Default::default() }),
            case("one direct draw", 0, direct(1), MeshEmission { sequential: 1, ..Default::default() }),
            case("32B dispatch-only", 1, ring(32, &all, &shared), dispatch_only(1)),
            case("16B dispatch-only", 2, ring(16, &all, &shared), dispatch_only(1)),
            case("32B slots with a gap", 1, ring(32, &[1, 2, 3, 6, 7], &shared), dispatch_only(2)),
            case("16B slots at two dword phases", 2, phases, dispatch_only(2)),
            case("32B slots of distinct records", 1, ring(32, &all, &|slot| slot), dispatch_only(8)),
            case("16B slots of distinct records", 2, ring(16, &all, &|slot| slot), dispatch_only(8)),
        ]
    }

    #[test]
    fn mesh_inline_cbv_emit_bucket_matches_one_draw_at_a_time() {
        const POST: (u32, u32) = (11, 3);
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut scene) = Scene::new() else { return };
        let ring16 = upload(&scene.gpu, &ring16());
        let page_buffer = upload(&scene.gpu, &[0; 4096]);
        let mut page_bytes: *mut c_void = null_mut();
        unsafe { page_buffer.Map(0, None, Some(&mut page_bytes)) }.expect("page Map");
        let slots: Vec<_> = (0..GROUPS.len() as u32).collect();
        let records = scene.records(&slots, |slot| draw_block(slot, view(slot)));
        let at = |slot: u32| records + u64::from(slot) * ALONE as u64;
        let (reference, candidate) = (scene.gpu.create_output_pair(0), scene.gpu.create_output_pair(1));
        let (mut drawn, mut groups) = (0, 0);
        for BucketCase { name, kind, draws, batched } in bucket_cases() {
            scene.reset_list();
            let ring32 = scene.gpu.run_gpu_cull_simulation(RING_GROUPS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            let ring = [None, Some(&ring32), Some(&ring16)][kind as usize];
            scene.begin(&reference, va(&scene.args));
            for &(slot, groups, _) in &draws {
                scene.alone(at(slot), groups);
            }
            scene.alone(at(POST.0), POST.1);
            scene.gpu.finish_mesh_pass_and_copy(&reference);

            let items: Vec<_> = draws.iter().enumerate().map(|(nth, &(slot, _, place))| {
                argument(kind, nth, place, ring.map_or(0, va), at(slot))
            }).collect();
            let window = [ring.map(|ring| MeshArgumentBuffer::new(ring, 0, unsafe { ring.GetDesc() }.Width).unwrap())];
            let rings = MeshArgumentRings { slots32: &window, slots16: &window };
            let mapped = unsafe { std::slice::from_raw_parts_mut(page_bytes.cast::<u8>(), 4096) };
            let mut page = unsafe { MeshUploadPage::from_mapped(&page_buffer, 0, mapped) }.expect("upload page");
            let mut rebinds = Rebinds::default();
            scene.begin(&candidate, va(&scene.args));
            unsafe { scene.list.SetGraphicsRootConstantBufferView(5, at(POST.0)) };
            let emitted = unsafe {
                scene.cache.emit_bucket(&scene.list, &scene.roots, &items, rings, Some(&mut page), &mut rebinds)
            }.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(emitted, batched, "{name}");
            assert_eq!(rebinds.tables, [7], "{name}");
            assert_eq!(rebinds.slots, [5], "{name}");
            scene.alone(at(POST.0), POST.1);
            scene.gpu.finish_mesh_pass_and_copy(&candidate);
            scene.gpu.execute_and_wait();
            scene.gpu.assert_info_queue_clean(name);

            let specs: Vec<_> = draws.iter().map(|&(slot, groups, _)| (slot, groups)).chain([POST])
                .map(|(slot, groups)| spec(slot, view(slot), groups)).collect();
            let (uav, rtv) = build_expected_outputs(&specs);
            let (alone, batched) = (scene.gpu.readback_output(&reference), scene.gpu.readback_output(&candidate));
            assert_eq!((&alone.uav, &alone.rtv), (&uav, &rtv), "{name}: one draw at a time");
            assert_eq!((&batched.uav, &batched.rtv), (&uav, &rtv), "{name}: the bucket");
            drawn += drawn_slots(&uav);
            groups += uav_total_groups(&uav);
        }
        scene.gpu.report("mesh_inline_cbv_emit_bucket", drawn, groups);
    }
}
