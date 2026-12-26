//! Native GB202 D3D12 hardware equivalence + GBV validation test for
//! pure-native zero-GS `TOPO(19)` (`rect_list_ms` and `rect_expand_vs`) vs
//! `rect_list_gs` (`RectMode::GeometryShader`).

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, s};

use super::{Sub, create_rect_mesh_signature};

const RT_W: u32 = 64;
const RT_H: u32 = 64;
const RT_PIXELS: usize = (RT_W * RT_H) as usize;
const RT_ROW_PITCH: u32 = RT_W * 16; // 1024 bytes (multiple of 256)
const BG_SENTINEL: [f32; 4] = [-999.0, -999.0, -999.0, -999.0];
const VERT_STRIDE_INST: usize = 128;

#[repr(C)]
#[derive(Clone, Copy)]
struct SynthVertex {
    pos: [f32; 4],
    uv: [f32; 2],
    flat_f: f32,
    flat_u: u32,
}

impl Default for SynthVertex {
    fn default() -> Self {
        Self {
            pos: [f32::NAN; 4],
            uv: [0.0; 2],
            flat_f: 0.0,
            flat_u: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_rect_verts(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    corner_slot: usize,
    ccw: bool,
    uv_base: [f32; 2],
    flat_f_base: f32,
    flat_u_base: u32,
) -> [SynthVertex; 3] {
    let c = SynthVertex {
        pos: [x0, y0, 0.5, 1.0],
        uv: [uv_base[0], uv_base[1]],
        flat_f: flat_f_base,
        flat_u: flat_u_base,
    };
    let a = SynthVertex {
        pos: [x0, y1, 0.5, 1.0],
        uv: [uv_base[0], uv_base[1] + 0.5],
        flat_f: flat_f_base + 10.0,
        flat_u: flat_u_base + 100,
    };
    let b = SynthVertex {
        pos: [x1, y0, 0.5, 1.0],
        uv: [uv_base[0] + 0.5, uv_base[1]],
        flat_f: flat_f_base + 20.0,
        flat_u: flat_u_base + 200,
    };
    let (p_a, p_b) = if ccw { (b, a) } else { (a, b) };
    let mut out = match corner_slot {
        0 => [c, p_a, p_b],
        1 => [p_b, c, p_a],
        2 => [p_a, p_b, c],
        _ => unreachable!(),
    };
    out[0].flat_f = flat_f_base;
    out[0].flat_u = flat_u_base;
    out[1].flat_f = flat_f_base + 11.25;
    out[1].flat_u = flat_u_base + 101;
    out[2].flat_f = flat_f_base + 22.5;
    out[2].flat_u = flat_u_base + 202;
    out
}

fn make_nan_rect() -> [SynthVertex; 3] {
    let nan = f32::from_bits(0xffff_ffff);
    let v = SynthVertex {
        pos: [nan, nan, nan, nan],
        uv: [0.0, 0.0],
        flat_f: 0.0,
        flat_u: 0,
    };
    [v, v, v]
}

fn make_behind_camera_rect(x0: f32, y0: f32, x1: f32, y1: f32) -> [SynthVertex; 3] {
    let mut r = make_rect_verts(x0, y0, x1, y1, 0, false, [0.1, 0.2], 5.0, 7);
    r[0].pos[3] = 0.0;
    r[1].pos[3] = -1.0;
    r[2].pos[3] = -2.0;
    r
}

fn blackwell_agility_gbv_device() -> (ID3D12Device, bool, bool, &'static str) {
    // SAFETY: loads Agility SDK 1.620.2 (`.\D3D12\`) with Debug Layer + GBV on GB202.
    unsafe {
        let dxgi: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut i = 0;
        while let Ok(adapter) = dxgi.EnumAdapters1(i) {
            i += 1;
            let desc = adapter.GetDesc1().unwrap();
            let name = String::from_utf16_lossy(&desc.Description)
                .trim_end_matches('\0')
                .to_owned();
            if desc.VendorId == 0x10de
                && ((name.contains("RTX PRO 6000") && name.contains("Blackwell"))
                    || (name.contains("NVIDIA GeForce RTX 5090") && !name.contains("Laptop")))
            {
                println!(
                    "GB202 adapter: {name} ({:04x}:{:04x})",
                    desc.VendorId, desc.DeviceId
                );
                let mut config: Option<ID3D12SDKConfiguration1> = None;
                if D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).is_ok()
                    && let Some(config) = config
                    && let Ok(factory) = config
                        .CreateDeviceFactory::<_, ID3D12DeviceFactory>(620, s!(".\\D3D12\\"))
                {
                    let (debug_on, gbv_on) =
                        match factory.GetConfigurationInterface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                            Ok(debug) => {
                                debug.EnableDebugLayer();
                                let gbv = if let Ok(d1) = debug.cast::<ID3D12Debug1>() {
                                    d1.SetEnableGPUBasedValidation(true);
                                    true
                                } else {
                                    false
                                };
                                (true, gbv)
                            }
                            Err(e) => {
                                println!("Agility ID3D12Debug unavailable: {e:?}");
                                (false, false)
                            }
                        };
                    let mut device: Option<ID3D12Device> = None;
                    factory
                        .CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                        .expect("Agility 1.620.2 CreateDevice on GB202");
                    return (device.unwrap(), debug_on, gbv_on, "agility-1.620.2");
                }
                let mut debug: Option<ID3D12Debug> = None;
                let (debug_on, gbv_on) = if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(debug) = debug
                {
                    debug.EnableDebugLayer();
                    let gbv = if let Ok(d1) = debug.cast::<ID3D12Debug1>() {
                        d1.SetEnableGPUBasedValidation(true);
                        true
                    } else {
                        false
                    };
                    (true, gbv)
                } else {
                    (false, false)
                };
                let mut device = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
                return (device.unwrap(), debug_on, gbv_on, "system");
            }
        }
    }
    panic!("GB202 hardware test requires NVIDIA RTX PRO 6000 Blackwell or NVIDIA GeForce RTX 5090");
}

fn drain_info_queue(device: &ID3D12Device, context: &str) -> (bool, usize) {
    let Ok(info) = device.cast::<ID3D12InfoQueue>() else {
        return (false, 0);
    };
    let mut bad = 0usize;
    // SAFETY: valid D3D12InfoQueue attached to live device.
    unsafe {
        let count = info.GetNumStoredMessages();
        for idx in 0..count {
            let mut len = 0usize;
            if info.GetMessage(idx, None, &mut len).is_ok() && len > 0 {
                let mut buf = vec![0u8; len];
                let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if info.GetMessage(idx, Some(msg), &mut len).is_ok() {
                    let sev = (*msg).Severity;
                    if matches!(
                        sev,
                        D3D12_MESSAGE_SEVERITY_CORRUPTION
                            | D3D12_MESSAGE_SEVERITY_ERROR
                            | D3D12_MESSAGE_SEVERITY_WARNING
                    ) {
                        let text =
                            std::ffi::CStr::from_ptr((*msg).pDescription.cast()).to_string_lossy();
                        eprintln!("D3D12 [{context}] ({sev:?}): {text}");
                        bad += 1;
                    }
                }
            }
        }
        info.ClearStoredMessages();
    }
    (true, bad)
}

fn create_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid device and resource descriptor.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut res,
            )
            .expect("CreateCommittedResource(buffer)");
    }
    res.unwrap()
}

fn upload_bytes<T: Copy>(res: &ID3D12Resource, slice: &[T]) {
    // SAFETY: upload heap buffer sized >= slice byte length.
    unsafe {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        res.Map(0, None, Some(&mut ptr)).expect("Map(upload)");
        std::ptr::copy_nonoverlapping(
            slice.as_ptr().cast::<u8>(),
            ptr.cast::<u8>(),
            std::mem::size_of_val(slice),
        );
        res.Unmap(0, None);
    }
}

fn create_root_sig(device: &ID3D12Device, with_rect_consts: bool) -> ID3D12RootSignature {
    let mut params = vec![D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: larp_shader::emit::ROOT_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: if with_rect_consts {
            D3D12_SHADER_VISIBILITY_MESH
        } else {
            D3D12_SHADER_VISIBILITY_VERTEX
        },
    }];
    if with_rect_consts {
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: larp_shader::emit::RECT_DRAW_REGISTER,
                    RegisterSpace: larp_shader::emit::RECT_DRAW_SPACE,
                    Num32BitValues: larp_shader::emit::RECT_DRAW_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_MESH,
        });
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                ..Default::default()
            },
        },
    };
    let mut blob = None;
    let mut err = None;
    // SAFETY: `params` outlives serialization.
    unsafe {
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err))
            .unwrap_or_else(|e| {
                let msg = err
                    .map(|b| {
                        let s = std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        );
                        String::from_utf8_lossy(s).into_owned()
                    })
                    .unwrap_or_default();
                panic!("SerializeVersionedRootSignature failed: {e:?}: {msg}");
            });
        let blob = blob.unwrap();
        let bytes = std::slice::from_raw_parts(
            blob.GetBufferPointer().cast::<u8>(),
            blob.GetBufferSize(),
        );
        device
            .CreateRootSignature(0, bytes)
            .expect("CreateRootSignature")
    }
}

fn default_blend() -> D3D12_BLEND_DESC {
    let mut b = D3D12_BLEND_DESC::default();
    b.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    b
}

fn raster_desc(cull: D3D12_CULL_MODE, ccw: bool) -> D3D12_RASTERIZER_DESC {
    D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: cull,
        FrontCounterClockwise: ccw.into(),
        DepthClipEnable: true.into(),
        ..Default::default()
    }
}

fn make_gfx_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    gs: Option<&[u8]>,
    ps: &[u8],
    cull: D3D12_CULL_MODE,
    ccw: bool,
) -> ID3D12PipelineState {
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed COM pointer not released by desc.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        },
        BlendState: default_blend(),
        SampleMask: u32::MAX,
        RasterizerState: raster_desc(cull, ccw),
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    if let Some(gs) = gs {
        desc.GS = D3D12_SHADER_BYTECODE {
            pShaderBytecode: gs.as_ptr().cast(),
            BytecodeLength: gs.len(),
        };
    }
    // SAFETY: bytecode slices and root outlive PSO creation.
    let res = unsafe { device.CreateGraphicsPipelineState(&desc) };
    std::mem::forget(desc.pRootSignature);
    res.expect("CreateGraphicsPipelineState")
}

fn make_ms_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: &[u8],
    ps: &[u8],
    cull: D3D12_CULL_MODE,
    ccw: bool,
) -> ID3D12PipelineState {
    #[repr(C)]
    struct MsStream {
        root: Sub<*mut c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 1,
        ..Default::default()
    };
    targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut stream = MsStream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        ms: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: ms.as_ptr().cast(),
                BytecodeLength: ms.len(),
            },
        ),
        ps: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.as_ptr().cast(),
                BytecodeLength: ps.len(),
            },
        ),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, default_blend()),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        raster: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            raster_desc(cull, ccw),
        ),
        depth: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            D3D12_DEPTH_STENCIL_DESC::default(),
        ),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        samples: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ),
        topology: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        ),
    };
    let dev2: ID3D12Device2 = device.cast().expect("ID3D12Device2 required");
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: std::mem::size_of::<MsStream>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
    };
    // SAFETY: `stream` and referenced slices outlive `CreatePipelineState`.
    unsafe { dev2.CreatePipelineState(&desc) }.expect("CreatePipelineState(MS)")
}

struct GpuRunner {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    fence_val: u64,
    event: HANDLE,
    rt: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    readback: ID3D12Resource,
    vbuf: ID3D12Resource,
}

impl Drop for GpuRunner {
    fn drop(&mut self) {
        // SAFETY: valid Win32 event handle created in `new`.
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

impl GpuRunner {
    fn new(device: ID3D12Device) -> Self {
        // SAFETY: valid live GB202 D3D12Device.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList7 = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList7");
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();

            let rt_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(RT_W),
                Height: RT_H,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: BG_SENTINEL },
            };
            let mut rt: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &rt_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&clear),
                    &mut rt,
                )
                .expect("CreateCommittedResource(RT)");
            let rt = rt.unwrap();

            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("CreateDescriptorHeap(RTV)");
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&rt, None, rtv);

            let readback = create_buffer(
                &device,
                D3D12_HEAP_TYPE_READBACK,
                u64::from(RT_ROW_PITCH * RT_H),
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let vbuf = create_buffer(
                &device,
                D3D12_HEAP_TYPE_UPLOAD,
                (VERT_STRIDE_INST * 8 * std::mem::size_of::<SynthVertex>()) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            Self {
                device,
                queue,
                alloc,
                list,
                fence,
                fence_val: 0,
                event,
                rt,
                rtv_heap,
                rtv,
                readback,
                vbuf,
            }
        }
    }

    fn upload_verts(&self, verts: &[SynthVertex]) {
        upload_bytes(&self.vbuf, verts);
    }

    fn render_and_readback(
        &mut self,
        ctx: &str,
        record_draw: impl FnOnce(&ID3D12GraphicsCommandList7, u64),
    ) -> Vec<[f32; 4]> {
        // SAFETY: synchronized command allocator/list reuse after GPU fence wait.
        unsafe {
            let _keep_heap = &self.rtv_heap;
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();

            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: RT_W as f32,
                Height: RT_H as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let sc = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: RT_W as i32,
                bottom: RT_H as i32,
            };
            self.list.RSSetViewports(&[vp]);
            self.list.RSSetScissorRects(&[sc]);
            self.list.OMSetRenderTargets(1, Some(&self.rtv), false, None);
            self.list
                .ClearRenderTargetView(self.rtv, &BG_SENTINEL, None);

            record_draw(&self.list, self.vbuf.GetGPUVirtualAddress());

            let to_copy = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&self.rt),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            self.list.ResourceBarrier(&[to_copy]);

            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                            Width: RT_W,
                            Height: RT_H,
                            Depth: 1,
                            RowPitch: RT_ROW_PITCH,
                        },
                    },
                },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.rt),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            self.list
                .CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            std::mem::forget(dst_loc.pResource);
            std::mem::forget(src_loc.pResource);

            let to_rt = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&self.rt),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    }),
                },
            };
            self.list.ResourceBarrier(&[to_rt]);
            self.list.Close().unwrap();

            let cmd: ID3D12CommandList = self.list.cast().unwrap();
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.fence_val += 1;
            self.queue.Signal(&self.fence, self.fence_val).unwrap();
            self.fence
                .SetEventOnCompletion(self.fence_val, self.event)
                .unwrap();
            WaitForSingleObject(self.event, INFINITE);

            self.device
                .GetDeviceRemovedReason()
                .unwrap_or_else(|e| panic!("D3D12 DeviceRemoved after {ctx}: {e:?}"));
            let (_, bad) = drain_info_queue(&self.device, ctx);
            assert_eq!(bad, 0, "D3D12 Debug/GBV warnings or errors in {ctx}");

            let mut ptr: *mut c_void = std::ptr::null_mut();
            self.readback.Map(0, None, Some(&mut ptr)).unwrap();
            let raw = std::slice::from_raw_parts(ptr.cast::<[f32; 4]>(), RT_PIXELS);
            let out = raw.to_vec();
            self.readback.Unmap(0, None);
            out
        }
    }
}

fn compare_pixels(label: &str, reference: &[[f32; 4]], candidate: &[[f32; 4]]) -> usize {
    assert_eq!(reference.len(), candidate.len());
    let mut lit = 0usize;
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for (idx, (a, b)) in reference.iter().zip(candidate.iter()).enumerate() {
        if *a != BG_SENTINEL {
            lit += 1;
        }
        let mut diff = false;
        for c in 0..4 {
            let da = a[c];
            let db = b[c];
            if da.to_bits() != db.to_bits() {
                let abs = (da - db).abs();
                if abs > max_abs || abs.is_nan() {
                    max_abs = abs;
                }
                diff = true;
            }
        }
        if diff {
            if mismatches < 5 {
                let x = idx % RT_W as usize;
                let y = idx / RT_W as usize;
                eprintln!("  DIFF [{label}] pixel ({x},{y}): ref={a:?} cand={b:?}");
            }
            mismatches += 1;
        }
    }
    println!(
        "  [{label}] lit={lit}/{RT_PIXELS} mismatches={mismatches} max_abs_diff={max_abs:.6}"
    );
    assert_eq!(
        mismatches, 0,
        "{label}: expected 0 pixel mismatches vs GeometryShader (max_abs_diff={max_abs})"
    );
    lit
}

fn read_dxil(dir: &Path, name: &str) -> Vec<u8> {
    let p = dir.join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("missing DXIL fixture {}: {e}", p.display()))
}

#[test]
#[ignore = "requires a native GB202 D3D12 adapter and LARP_RECT_HW_DXIL_DIR"]
fn gb202_zero_gs_rect_pixel_exact_and_gbv_clean() {
    let dir = PathBuf::from(
        std::env::var("LARP_RECT_HW_DXIL_DIR")
            .unwrap_or_else(|_| r"C:\larp-ci\v072-zerogs\fixtures".to_string()),
    );
    let (device, debug_on, gbv_on, route) = blackwell_agility_gbv_device();
    let info_queue_active = device.cast::<ID3D12InfoQueue>().is_ok();
    println!("D3D12 route={route} debug={debug_on} gbv={gbv_on} info_queue={info_queue_active}");
    if std::env::var("LARP_REQUIRE_GBV").ok().as_deref() == Some("1") {
        assert!(debug_on && gbv_on, "D3D12 Debug Layer + GBV required by LARP_REQUIRE_GBV=1");
    }

    let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: valid device feature queries.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                std::ptr::from_mut(&mut o1).cast(),
                std::mem::size_of_val(&o1) as u32,
            )
            .unwrap();
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                std::ptr::from_mut(&mut o7).cast(),
                std::mem::size_of_val(&o7) as u32,
            )
            .unwrap();
    }
    println!(
        "GB202 WaveLaneCount=[{}, {}] MeshShaderTier={:?}",
        o1.WaveLaneCountMin, o1.WaveLaneCountMax, o7.MeshShaderTier
    );
    assert!(o1.WaveLaneCountMin >= 32);
    assert!(o7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0);

    let vs_dxil = read_dxil(&dir, "synth.vs.dxil");
    let ps_dxil = read_dxil(&dir, "synth.ps.dxil");
    let gs_dxil = read_dxil(&dir, "synth.gs.dxil");
    let ms_dxil = read_dxil(&dir, "synth.ms.dxil");
    let expand_dxil = read_dxil(&dir, "synth.expand.dxil");
    let ps_primid = read_dxil(&dir, "synth_primid.ps.dxil");
    let gs_primid = read_dxil(&dir, "synth_primid.gs.dxil");
    let ms_primid = read_dxil(&dir, "synth_primid.ms.dxil");

    let gfx_root = create_root_sig(&device, false);
    let ms_root = create_root_sig(&device, true);
    let rect_mesh_sig =
        create_rect_mesh_signature(&device, &ms_root, 1).expect("create_rect_mesh_signature");
    let draw_sig: ID3D12CommandSignature = {
        let arg = [D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            ..Default::default()
        }];
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 16,
            NumArgumentDescs: 1,
            pArgumentDescs: arg.as_ptr(),
            NodeMask: 0,
        };
        let mut sig = None;
        // SAFETY: `arg` outlives call.
        unsafe { device.CreateCommandSignature(&desc, None, &mut sig) }.unwrap();
        sig.unwrap()
    };
    let (clamp_root, clamp_pso) =
        crate::indirect::test_make_clamp(&device).expect("indirect::test_make_clamp");

    let mut gpu = GpuRunner::new(device.clone());

    let run_direct = |gpu: &mut GpuRunner,
                      pso_gs: &ID3D12PipelineState,
                      pso_ms: &ID3D12PipelineState,
                      pso_exp: Option<&ID3D12PipelineState>,
                      rects: u32,
                      instances: u32,
                      start_v: u32,
                      start_i: u32,
                      label: &str|
     -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Option<Vec<[f32; 4]>>) {
        let ref_px = gpu.render_and_readback(&format!("{label}:GS"), |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&gfx_root);
            list.SetPipelineState(pso_gs);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(rects * 3, instances, start_v, start_i);
        });
        let ms_px = gpu.render_and_readback(&format!("{label}:MS"), |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&ms_root);
            list.SetPipelineState(pso_ms);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            // D3D12 DrawInstanced SV_VertexID / SV_InstanceID are 0-based (b0[1..2] chunk offsets, b0[3] total_instances).
            let consts = [rects, 0u32, 0u32, instances];
            list.SetGraphicsRoot32BitConstants(1, 4, consts.as_ptr().cast(), 0);
            let gx = rects.div_ceil(larp_shader::emit::RECT_MS_GROUP_RECTS);
            list.DispatchMesh(gx, instances, 1);
        });
        let exp_px = pso_exp.map(|pso| {
            gpu.render_and_readback(&format!("{label}:ExpandVS"), |list, vbuf| unsafe {
                list.SetGraphicsRootSignature(&gfx_root);
                list.SetPipelineState(pso);
                list.SetGraphicsRootShaderResourceView(0, vbuf);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(rects * 6, instances, 0, start_i);
            })
        });
        (ref_px, ms_px, exp_px)
    };

    // === T1: All 3 corner orientations + non-rect triangle + flat float/uint + smooth UV ===
    println!("=== T1: All 3 corners + non-rect triangle + flat/int provoking vertex ===");
    let pso_gs_none = make_gfx_pso(&device, &gfx_root, &vs_dxil, Some(&gs_dxil), &ps_dxil, D3D12_CULL_MODE_NONE, false);
    let pso_ms_none = make_ms_pso(&device, &ms_root, &ms_dxil, &ps_dxil, D3D12_CULL_MODE_NONE, false);
    let pso_exp_none = make_gfx_pso(&device, &gfx_root, &expand_dxil, None, &ps_dxil, D3D12_CULL_MODE_NONE, false);
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 4];
        verts[0..3].copy_from_slice(&make_rect_verts(-0.9, 0.1, -0.1, 0.9, 0, false, [0.1, 0.2], 11.25, 101));
        verts[3..6].copy_from_slice(&make_rect_verts(0.1, 0.1, 0.9, 0.9, 1, false, [0.3, 0.4], 41.25, 111));
        verts[6..9].copy_from_slice(&make_rect_verts(-0.9, -0.9, -0.1, -0.1, 2, false, [0.5, 0.6], 71.25, 121));
        verts[9] = SynthVertex { pos: [0.1, -0.85, 0.5, 1.0], uv: [0.1, 0.1], flat_f: 91.5, flat_u: 301 };
        verts[10] = SynthVertex { pos: [0.45, -0.15, 0.5, 1.0], uv: [0.5, 0.9], flat_f: 92.5, flat_u: 302 };
        verts[11] = SynthVertex { pos: [0.9, -0.65, 0.5, 1.0], uv: [0.9, 0.3], flat_f: 93.5, flat_u: 303 };
        gpu.upload_verts(&verts);
        let (ref_px, ms_px, exp_px) = run_direct(
            &mut gpu, &pso_gs_none, &pso_ms_none, Some(&pso_exp_none), 4, 1, 0, 0, "T1",
        );
        let lit = compare_pixels("T1 MS vs GS", &ref_px, &ms_px);
        compare_pixels("T1 ExpandVS vs GS", &ref_px, exp_px.as_ref().unwrap());
        assert!(lit > 1500, "expected >1500 lit pixels in T1, got {lit}");
    }

    // === T2: Full 6-way CullMode x FrontCounterClockwise matrix on CW + CCW rects ===
    println!("=== T2: 6-way CullMode x FrontCounterClockwise (CW + CCW winding parity) ===");
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 2];
        verts[0..3].copy_from_slice(&make_rect_verts(-0.95, 0.15, -0.4, 0.85, 0, false, [0.1, 0.1], 1.5, 10));
        verts[3..6].copy_from_slice(&make_rect_verts(-0.25, 0.15, 0.25, 0.85, 1, false, [0.2, 0.1], 2.5, 20));
        verts[6..9].copy_from_slice(&make_rect_verts(0.4, 0.15, 0.95, 0.85, 2, false, [0.3, 0.1], 3.5, 30));
        verts[9..12].copy_from_slice(&make_rect_verts(-0.95, -0.85, -0.4, -0.15, 0, true, [0.1, 0.5], 4.5, 40));
        verts[12..15].copy_from_slice(&make_rect_verts(-0.25, -0.85, 0.25, -0.15, 1, true, [0.2, 0.5], 5.5, 50));
        verts[15..18].copy_from_slice(&make_rect_verts(0.4, -0.85, 0.95, -0.15, 2, true, [0.3, 0.5], 6.5, 60));
        gpu.upload_verts(&verts);

        let mut lit_counts = Vec::new();
        for (cull_name, cull) in [
            ("NONE", D3D12_CULL_MODE_NONE),
            ("FRONT", D3D12_CULL_MODE_FRONT),
            ("BACK", D3D12_CULL_MODE_BACK),
        ] {
            for ccw in [false, true] {
                let tag = format!("T2_{cull_name}_ccw{ccw}");
                let p_gs = make_gfx_pso(&device, &gfx_root, &vs_dxil, Some(&gs_dxil), &ps_dxil, cull, ccw);
                let p_ms = make_ms_pso(&device, &ms_root, &ms_dxil, &ps_dxil, cull, ccw);
                let p_exp = make_gfx_pso(&device, &gfx_root, &expand_dxil, None, &ps_dxil, cull, ccw);
                let (ref_px, ms_px, exp_px) = run_direct(
                    &mut gpu, &p_gs, &p_ms, Some(&p_exp), 6, 1, 0, 0, &tag,
                );
                let lit = compare_pixels(&format!("{tag} MS vs GS"), &ref_px, &ms_px);
                compare_pixels(&format!("{tag} ExpandVS vs GS"), &ref_px, exp_px.as_ref().unwrap());
                lit_counts.push((tag, lit));
            }
        }
        let lit_none = lit_counts[0].1;
        let lit_front = lit_counts[2].1;
        let lit_back = lit_counts[4].1;
        assert!(lit_front > 300 && lit_back > 300, "culling must keep one half live");
        assert_eq!(lit_front + lit_back, lit_none, "FRONT + BACK must partition NONE exactly");
    }

    // === T3 & T4: Instancing (SV_InstanceID + nonzero StartVertex/StartInstance) + MS Chunking ===
    println!("=== T3/T4: Instancing (nonzero StartVertex/StartInstance) + MS Chunking ===");
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 6];
        for inst in 0..4usize {
            let y0 = -0.9 + inst as f32 * 0.44;
            let y1 = y0 + 0.34;
            let base0 = inst * VERT_STRIDE_INST;
            verts[base0..base0 + 3].copy_from_slice(&make_rect_verts(-0.9, y0, -0.4, y1, 0, false, [0.1, 0.1], 10.0 + inst as f32, 100 + inst as u32));
            verts[base0 + 3..base0 + 6].copy_from_slice(&make_rect_verts(-0.2, y0, 0.3, y1, 1, true, [0.2, 0.2], 20.0 + inst as f32, 200 + inst as u32));
            verts[base0 + 6..base0 + 9].copy_from_slice(&make_rect_verts(0.45, y0, 0.9, y1, 2, false, [0.3, 0.3], 30.0 + inst as f32, 300 + inst as u32));
        }
        gpu.upload_verts(&verts);
        // Nonzero StartVertex=7 (% 3 != 0!) and StartInstance=2 verify zero-IA 0-based SV_VertexID / SV_InstanceID parity across GS, MS, ExpandVS!
        let (ref_px, ms_px, exp_px) = run_direct(
            &mut gpu, &pso_gs_none, &pso_ms_none, Some(&pso_exp_none), 3, 4, 7, 2, "T3_inst_nonzero_starts",
        );
        let lit3 = compare_pixels("T3 inst+starts MS vs GS", &ref_px, &ms_px);
        compare_pixels("T3 inst+starts ExpandVS vs GS", &ref_px, exp_px.as_ref().unwrap());
        assert!(lit3 > 1000);

        // T4: Verify MS multi-chunk dispatch (2 rect chunks x 2 instance chunks) matches single unchunked GS draw bit-for-bit!
        let ms_chunked = gpu.render_and_readback("T4_ms_chunked", |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&ms_root);
            list.SetPipelineState(&pso_ms_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            for &(rect_n, base_rect) in &[(2u32, 0u32), (1u32, 2u32)] {
                for &(inst_n, base_inst) in &[(2u32, 0u32), (2u32, 2u32)] {
                    let consts = [rect_n, base_rect, base_inst, base_inst + inst_n];
                    list.SetGraphicsRoot32BitConstants(1, 4, consts.as_ptr().cast(), 0);
                    list.DispatchMesh(1, inst_n, 1);
                }
            }
        });
        let lit4 = compare_pixels("T4 MS 2x2 chunked vs GS", &ref_px, &ms_chunked);
        assert_eq!(lit4, lit3);
    }

    // === T5 & T6: Pre-raster NaN + w<=0 compaction ===
    println!("=== T5/T6: NaN & w<=0 compaction (all-NaN + mixed 25-rect 3-group wave) ===");
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 2];
        for r in 0..10 {
            verts[r * 3..r * 3 + 3].copy_from_slice(&make_nan_rect());
        }
        gpu.upload_verts(&verts);
        let (ref_px, ms_px, exp_px) = run_direct(
            &mut gpu, &pso_gs_none, &pso_ms_none, Some(&pso_exp_none), 10, 1, 0, 0, "T5_all_nan",
        );
        let lit5 = compare_pixels("T5 all-NaN MS vs GS", &ref_px, &ms_px);
        compare_pixels("T5 all-NaN ExpandVS vs GS", &ref_px, exp_px.as_ref().unwrap());
        assert_eq!(lit5, 0, "all-NaN wave must produce 0 lit pixels");

        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 2];
        for r in 0..25 {
            verts[r * 3..r * 3 + 3].copy_from_slice(&make_nan_rect());
        }
        verts[2 * 3..2 * 3 + 3].copy_from_slice(&make_behind_camera_rect(-0.8, -0.8, 0.8, 0.8));
        verts[3 * 3..3 * 3 + 3].copy_from_slice(&make_rect_verts(-0.9, 0.1, -0.1, 0.9, 0, false, [0.1, 0.1], 13.0, 13));
        verts[8 * 3..8 * 3 + 3].copy_from_slice(&make_rect_verts(0.1, 0.1, 0.9, 0.9, 1, true, [0.2, 0.2], 18.0, 18));
        verts[21 * 3..21 * 3 + 3].copy_from_slice(&make_rect_verts(-0.9, -0.9, -0.1, -0.1, 2, false, [0.3, 0.3], 31.0, 31));
        verts[24 * 3..24 * 3 + 3].copy_from_slice(&make_rect_verts(0.1, -0.9, 0.9, -0.1, 0, true, [0.4, 0.4], 34.0, 34));
        gpu.upload_verts(&verts);
        let (ref_px, ms_px, exp_px) = run_direct(
            &mut gpu, &pso_gs_none, &pso_ms_none, Some(&pso_exp_none), 25, 1, 0, 0, "T6_mixed_25",
        );
        let lit6 = compare_pixels("T6 mixed-25 MS vs GS", &ref_px, &ms_px);
        compare_pixels("T6 mixed-25 ExpandVS vs GS", &ref_px, exp_px.as_ref().unwrap());
        assert!(lit6 > 1500);
    }

    // === T7: SV_PrimitiveID linkage + compaction preservation ===
    println!("=== T7: SV_PrimitiveID PSG1 linkage across NaN compaction ===");
    {
        let p_gs = make_gfx_pso(&device, &gfx_root, &vs_dxil, Some(&gs_primid), &ps_primid, D3D12_CULL_MODE_NONE, false);
        let p_ms = make_ms_pso(&device, &ms_root, &ms_primid, &ps_primid, D3D12_CULL_MODE_NONE, false);
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 2];
        for r in 0..12 {
            verts[r * 3..r * 3 + 3].copy_from_slice(&make_nan_rect());
        }
        verts[2 * 3..2 * 3 + 3].copy_from_slice(&make_rect_verts(-0.9, 0.1, -0.1, 0.9, 0, false, [0.1, 0.1], 2.0, 2));
        verts[4 * 3..4 * 3 + 3].copy_from_slice(&make_rect_verts(0.1, 0.1, 0.9, 0.9, 1, false, [0.2, 0.2], 4.0, 4));
        verts[5 * 3..5 * 3 + 3].copy_from_slice(&make_rect_verts(-0.9, -0.9, -0.1, -0.1, 2, true, [0.3, 0.3], 5.0, 5));
        verts[11 * 3..11 * 3 + 3].copy_from_slice(&make_rect_verts(0.1, -0.9, 0.9, -0.1, 0, true, [0.4, 0.4], 11.0, 11));
        gpu.upload_verts(&verts);
        let (ref_px, ms_px, _) = run_direct(&mut gpu, &p_gs, &p_ms, None, 12, 1, 0, 0, "T7_primid");
        let lit7 = compare_pixels("T7 SV_PrimitiveID MS vs GS", &ref_px, &ms_px);
        assert!(lit7 > 1500);
        let mut seen_pids = std::collections::BTreeSet::new();
        for px in &ms_px {
            if *px != BG_SENTINEL {
                let pid = (px[3] / 1024.0).floor() as u32;
                seen_pids.insert(pid);
            }
        }
        let expected: std::collections::BTreeSet<u32> = [2, 4, 5, 11].into_iter().collect();
        println!("  [T7] observed SV_PrimitiveID set = {seen_pids:?}");
        assert_eq!(seen_pids, expected, "SV_PrimitiveID must preserve uncompacted rect indices");
    }

    // === T8: End-to-End ExecuteIndirect with REAL indirect::SOURCE + create_rect_mesh_signature ===
    println!("=== T8: ExecuteIndirect via indirect::SOURCE (MS + ExpandVS vs GS) ===");
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 4];
        // Instance 0 (SV_InstanceID == 0), SV_VertexID 0..12: 4 rects (3 live corners + 1 NaN)
        verts[0..3].copy_from_slice(&make_rect_verts(-0.9, 0.4, -0.35, 0.9, 0, false, [0.1, 0.1], 10.5, 11));
        verts[3..6].copy_from_slice(&make_nan_rect());
        verts[6..9].copy_from_slice(&make_rect_verts(-0.25, 0.4, 0.25, 0.9, 1, true, [0.2, 0.2], 20.5, 22));
        verts[9..12].copy_from_slice(&make_rect_verts(0.35, 0.4, 0.9, 0.9, 2, false, [0.3, 0.3], 30.5, 33));
        // Instance 1 (SV_InstanceID == 1), SV_VertexID 0..12: 4 rects in middle row
        let i1 = VERT_STRIDE_INST;
        verts[i1..i1 + 3].copy_from_slice(&make_rect_verts(-0.9, -0.2, -0.35, 0.3, 1, false, [0.4, 0.1], 40.5, 44));
        verts[i1 + 3..i1 + 6].copy_from_slice(&make_rect_verts(-0.25, -0.2, 0.25, 0.3, 2, false, [0.5, 0.2], 50.5, 55));
        verts[i1 + 6..i1 + 9].copy_from_slice(&make_nan_rect());
        verts[i1 + 9..i1 + 12].copy_from_slice(&make_rect_verts(0.35, -0.2, 0.9, 0.3, 0, true, [0.6, 0.3], 60.5, 66));
        // Instance 2 (SV_InstanceID == 2), SV_VertexID 0..3: 1 rect in bottom row
        let i2 = 2 * VERT_STRIDE_INST;
        verts[i2..i2 + 3].copy_from_slice(&make_rect_verts(-0.7, -0.9, 0.7, -0.35, 0, false, [0.7, 0.7], 70.5, 77));
        gpu.upload_verts(&verts);

        let src_records_gs: [[u32; 4]; 4] = [
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [12, 2, 7, 1],
            [3, 3, 15, 2],
        ];
        let src_records_guarded: [[u32; 4]; 4] = [
            [0, 1, 0, 0],
            [0x4000_0000, 1, 0, 0],
            [12, 2, 7, 1],
            [3, 3, 15, 2],
        ];
        let arg_buf_gs = create_buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        upload_bytes(&arg_buf_gs, &src_records_gs);
        let arg_buf_src = create_buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        upload_bytes(&arg_buf_src, &src_records_guarded);

        let dst_buf_ms = create_buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let dst_buf_exp = create_buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let budget_buf = create_buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let ref_px = gpu.render_and_readback("T8:GS_indirect", |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&gfx_root);
            list.SetPipelineState(&pso_gs_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.ExecuteIndirect(&draw_sig, 4, &arg_buf_gs, 0, None, 0);
        });

        let ms_px = gpu.render_and_readback("T8:MS_indirect", |list, vbuf| unsafe {
            list.SetComputeRootSignature(&clamp_root);
            list.SetPipelineState(&clamp_pso);
            let consts: [u32; 6] = [0, 16, 4, 0, 64, 0];
            list.SetComputeRoot32BitConstants(0, 6, consts.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, dst_buf_ms.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, budget_buf.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            let bb = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                pResource: std::mem::transmute_copy(&dst_buf_ms),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb },
            };
            list.Barrier(&[group]);
            std::mem::forget(bb.pResource);

            list.SetGraphicsRootSignature(&ms_root);
            list.SetPipelineState(&pso_ms_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.ExecuteIndirect(&rect_mesh_sig, 4, &dst_buf_ms, 0, None, 0);
        });

        let exp_px = gpu.render_and_readback("T8:ExpandVS_indirect", |list, vbuf| unsafe {
            list.SetComputeRootSignature(&clamp_root);
            list.SetPipelineState(&clamp_pso);
            let consts: [u32; 6] = [0, 16, 4, 0, 16, 0];
            list.SetComputeRoot32BitConstants(0, 6, consts.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, dst_buf_exp.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, budget_buf.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            let bb = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                pResource: std::mem::transmute_copy(&dst_buf_exp),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb },
            };
            list.Barrier(&[group]);
            std::mem::forget(bb.pResource);

            list.SetGraphicsRootSignature(&gfx_root);
            list.SetPipelineState(&pso_exp_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.ExecuteIndirect(&draw_sig, 4, &dst_buf_exp, 0, None, 0);
        });

        let lit8 = compare_pixels("T8 ExecuteIndirect MS vs GS", &ref_px, &ms_px);
        compare_pixels("T8 ExecuteIndirect ExpandVS vs GS", &ref_px, &exp_px);
        assert!(lit8 > 1500);

        // === T8b: Batched RECT_BATCH_SOURCE table-mode pre-pass (1 Dispatch + 1 Barrier -> MS & ExpandVS vs GS) ===
        println!("=== T8b: Batched RECT_BATCH_SOURCE pre-pass (MS + ExpandVS vs GS, 1 Dispatch + 1 Barrier) ===");
        let (batch_root, batch_pso) =
            crate::indirect::test_make_rect_batch(&device).expect("indirect::test_make_rect_batch");
        // Table packs all 4 MS records (rec_flags = 2) + all 4 ExpandVS records (rec_flags = 0) into 1 buffer!
        // Layout in dst_batch: [0..112) = 4 x 28B MS records (words 0..28), [112..176) = 4 x 16B ExpandVS records (words 28..44).
        let mut table_words: Vec<u32> = Vec::with_capacity(8 * 6);
        for rec_idx in 0..4u32 {
            table_words.extend_from_slice(&[rec_idx * 4, rec_idx * 7, 4, rec_idx, 0, 2]);
        }
        for rec_idx in 0..4u32 {
            table_words.extend_from_slice(&[rec_idx * 4, 28 + rec_idx * 4, 4, rec_idx, 0, 0]);
        }
        let batch_table_buf = create_buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        upload_bytes(&batch_table_buf, &table_words);
        let dst_batch_buf = create_buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let batch_ms_px = gpu.render_and_readback("T8b:BatchMS_indirect", |list, vbuf| unsafe {
            list.SetComputeRootSignature(&batch_root);
            list.SetPipelineState(&batch_pso);
            let consts: [u32; 6] = [8, 0, 0, 0, 0, 0];
            list.SetComputeRoot32BitConstants(0, 6, consts.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, arg_buf_src.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, batch_table_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, dst_batch_buf.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            let bb = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                pResource: std::mem::transmute_copy(&dst_batch_buf),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb },
            };
            list.Barrier(&[group]);
            std::mem::forget(bb.pResource);

            list.SetGraphicsRootSignature(&ms_root);
            list.SetPipelineState(&pso_ms_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.ExecuteIndirect(&rect_mesh_sig, 4, &dst_batch_buf, 0, None, 0);
        });

        let batch_exp_px = gpu.render_and_readback("T8b:BatchExpandVS_indirect", |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&gfx_root);
            list.SetPipelineState(&pso_exp_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.ExecuteIndirect(&draw_sig, 4, &dst_batch_buf, 28 * 4, None, 0);
        });

        let lit8b = compare_pixels("T8b Batched Prepass MS vs GS", &ref_px, &batch_ms_px);
        compare_pixels("T8b Batched Prepass ExpandVS vs GS", &ref_px, &batch_exp_px);
        assert!(lit8b > 1500);
    }

    // === T9: High-instance Z-fold mode (word2 bit 31 = 1) + total_instances partial-slice clamping ===
    println!("=== T9: High-instance Z-fold mode (word2 bit 31) + total_instances clamp ===");
    {
        let mut verts = vec![SynthVertex::default(); VERT_STRIDE_INST * 4];
        for inst in 0..3usize {
            let y0 = -0.85 + inst as f32 * 0.6;
            let y1 = y0 + 0.45;
            let base = inst * VERT_STRIDE_INST;
            verts[base..base + 3].copy_from_slice(&make_rect_verts(
                -0.8, y0, 0.8, y1, inst, inst == 1, [0.1, 0.2], 50.0 + inst as f32, 500 + inst as u32,
            ));
        }
        let base3 = 3 * VERT_STRIDE_INST;
        verts[base3..base3 + 3].copy_from_slice(&make_rect_verts(
            -0.95, -0.95, 0.95, 0.95, 0, false, [0.9, 0.9], 999.0, 999,
        ));
        gpu.upload_verts(&verts);
        let ref_px = gpu.render_and_readback("T9:GS_3inst", |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&gfx_root);
            list.SetPipelineState(&pso_gs_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 3, 0, 0);
        });
        let ms_zfold = gpu.render_and_readback("T9:MS_zfold_clamp", |list, vbuf| unsafe {
            list.SetGraphicsRootSignature(&ms_root);
            list.SetPipelineState(&pso_ms_none);
            list.SetGraphicsRootShaderResourceView(0, vbuf);
            let consts = [1u32, 0u32, 0x8000_0000u32, 3u32];
            list.SetGraphicsRoot32BitConstants(1, 4, consts.as_ptr().cast(), 0);
            list.DispatchMesh(1, 4, 1);
        });
        let lit9 = compare_pixels("T9 Z-fold clamp MS vs GS", &ref_px, &ms_zfold);
        assert!(lit9 > 1500);
    }

    let (_, final_bad) = drain_info_queue(&device, "final");
    assert_eq!(final_bad, 0, "final D3D12 InfoQueue check must have 0 warnings/errors");
    println!("ALL 9 GB202 ZERO-GS HARDWARE EQUIVALENCE TESTS PASSED: 0 PIXEL DIFFS, 0 GBV WARNINGS!");
}


#[test]
#[ignore = "requires a native GB202 D3D12 adapter (validates space4 tight slot bounds + CopyDescriptors under GBV)"]
fn gb202_space4_tight_slots_and_cpu_copy_gbv_clean() {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;

    let (device, debug_on, gbv_on, route) = blackwell_agility_gbv_device();
    println!("space4 GB202 route={route} debug={debug_on} gbv={gbv_on}");
    if std::env::var("LARP_REQUIRE_GBV").ok().as_deref() == Some("1") {
        assert!(debug_on && gbv_on, "D3D12 Debug Layer + GBV required by LARP_REQUIRE_GBV=1");
    }

    let mut params = Vec::new();
    crate::pipeline::cs_canon::push_static_views_table(&mut params, D3D12_SHADER_VISIBILITY_ALL);
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let root: ID3D12RootSignature = unsafe {
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()),
        )
    }
    .unwrap();

    let compile_cs = |src: &str| -> ID3D12PipelineState {
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        let r = unsafe {
            D3DCompile(
                src.as_ptr().cast(),
                src.len(),
                None,
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut err),
            )
        };
        if let Err(e) = r {
            let msg = err
                .map(|b| unsafe {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        b.GetBufferPointer().cast::<u8>(),
                        b.GetBufferSize(),
                    ))
                    .into_owned()
                })
                .unwrap_or_default();
            panic!("cs_5_1 compile failed: {e:?}: {msg}");
        }
        let code = code.unwrap();
        unsafe {
            device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.GetBufferPointer(),
                        BytecodeLength: code.GetBufferSize(),
                    },
                    ..Default::default()
                })
                .unwrap()
        }
    };

    // Shader 1: UAV-only (u0, u1 in space4) -> tight 2-slot alloc with table_base = first - 32.
    let pso_uav_only = compile_cs(
        r#"
        RWByteAddressBuffer out0 : register(u0, space4);
        RWByteAddressBuffer out1 : register(u1, space4);
        [numthreads(1, 1, 1)]
        void main() {
            out0.Store(0, 0x11223344u);
            out1.Store(0, 0x55667788u);
        }
        "#,
    );

    // Shader 2: Mixed SRV (t0, t2) + UAV (u0, u1) -> tight 34-slot alloc + batched CopyDescriptors.
    let pso_mixed = compile_cs(
        r#"
        ByteAddressBuffer in0 : register(t0, space4);
        ByteAddressBuffer in2 : register(t2, space4);
        RWByteAddressBuffer out0 : register(u0, space4);
        RWByteAddressBuffer out1 : register(u1, space4);
        [numthreads(1, 1, 1)]
        void main() {
            uint a = in0.Load(0);
            uint b = in2.Load(0);
            out0.Store(0, a + b);
            out1.Store(0, a ^ b);
        }
        "#,
    );

    // Shader 3: SRV-only (t0..t3, with t1 null) -> tight 4-slot alloc with STAGED tail headroom.
    let pso_srv_only = compile_cs(
        r#"
        ByteAddressBuffer in0 : register(t0, space4);
        ByteAddressBuffer in1 : register(t1, space4);
        ByteAddressBuffer in3 : register(t3, space4);
        [numthreads(1, 1, 1)]
        void main() {
            uint s = in0.Load(0) + in1.Load(0) + in3.Load(0);
            if (s == 0xDEAD0000u) { DeviceMemoryBarrier(); }
        }
        "#,
    );

    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize;
    let cpu_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let sv_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: 256,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let cpu_start = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr };
    let sv_cpu_start = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
    let sv_gpu_start = unsafe { sv_heap.GetGPUDescriptorHandleForHeapStart().ptr };
    let cpu_at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + i as usize * step };
    let sv_cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sv_cpu_start + i as usize * step };
    let sv_gpu = |i: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu_start + i as u64 * step as u64 };

    let in_a = create_buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let in_b = create_buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    upload_bytes(&in_a, &[100u32; 4]);
    upload_bytes(&in_b, &[23u32; 4]);
    let out_0 = create_buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    let out_1 = create_buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    let rb_p1_0 = create_buffer(&device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    let rb_p1_1 = create_buffer(&device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    let rb_0 = create_buffer(&device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    let rb_1 = create_buffer(&device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    };
    let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 4, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
        },
    };
    unsafe {
        device.CreateShaderResourceView(&in_a, Some(&raw_srv), cpu_at(0));
        device.CreateShaderResourceView(&in_b, Some(&raw_srv), cpu_at(1));
        device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw_srv), cpu_at(2));
        device.CreateUnorderedAccessView(&out_0, None::<&ID3D12Resource>, Some(&raw_uav), cpu_at(3));
        device.CreateUnorderedAccessView(&out_1, None::<&ID3D12Resource>, Some(&raw_uav), cpu_at(4));
    }

    // 1. UAV-only table: tight 2-slot alloc at first=64, table_base = first - 32 = 32 -> u0 at 64, u1 at 65.
    let uav_dsts = [sv_cpu(64), sv_cpu(65)];
    let uav_srcs = [cpu_at(3), cpu_at(4)];
    unsafe { device.CopyDescriptors(2, uav_dsts.as_ptr(), None, 2, uav_srcs.as_ptr(), None, kind) };

    // 2. Mixed table: tight 34-slot alloc at first=70 (table_base=70) -> t0=70, t2=72, u0=102, u1=103.
    let mix_dsts = [sv_cpu(70), sv_cpu(72), sv_cpu(102), sv_cpu(103)];
    let mix_srcs = [cpu_at(0), cpu_at(1), cpu_at(3), cpu_at(4)];
    unsafe { device.CopyDescriptors(4, mix_dsts.as_ptr(), None, 4, mix_srcs.as_ptr(), None, kind) };

    // 3. SRV-only table: tight 4-slot alloc at first=120 (table_base=120; 120+48=168 <= 256).
    let srv_dsts = [sv_cpu(120), sv_cpu(121), sv_cpu(123)];
    let srv_srcs = [cpu_at(0), cpu_at(2), cpu_at(1)];
    unsafe { device.CopyDescriptors(3, srv_dsts.as_ptr(), None, 3, srv_srcs.as_ptr(), None, kind) };

    let queue: ID3D12CommandQueue = unsafe {
        device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap()
    };
    let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
    let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };

    let transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    };

    unsafe {
        list.SetDescriptorHeaps(&[Some(sv_heap.clone())]);
        list.SetComputeRootSignature(&root);

        // Pass 1: UAV-only (table_base = 32 = 64 - 32)
        list.ResourceBarrier(&[
            transition(&out_0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&out_1, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        list.SetPipelineState(&pso_uav_only);
        list.SetComputeRootDescriptorTable(0, sv_gpu(32));
        list.Dispatch(1, 1, 1);

        list.ResourceBarrier(&[
            transition(&out_0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&out_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyBufferRegion(&rb_p1_0, 0, &out_0, 0, 16);
        list.CopyBufferRegion(&rb_p1_1, 0, &out_1, 0, 16);
        list.ResourceBarrier(&[
            transition(&out_0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&out_1, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);

        // Pass 2: Mixed SRV+UAV (table_base = 70)
        list.SetPipelineState(&pso_mixed);
        list.SetComputeRootDescriptorTable(0, sv_gpu(70));
        list.Dispatch(1, 1, 1);

        // Pass 3: SRV-only with null t1 (table_base = 120)
        list.SetPipelineState(&pso_srv_only);
        list.SetComputeRootDescriptorTable(0, sv_gpu(120));
        list.Dispatch(1, 1, 1);

        list.ResourceBarrier(&[
            transition(&out_0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&out_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);

        list.CopyBufferRegion(&rb_0, 0, &out_0, 0, 16);
        list.CopyBufferRegion(&rb_1, 0, &out_1, 0, 16);
        list.Close().unwrap();

        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let ev = windows::Win32::System::Threading::CreateEventA(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, ev).unwrap();
        windows::Win32::System::Threading::WaitForSingleObject(ev, 10_000);
        let _ = windows::Win32::Foundation::CloseHandle(ev);
        device
            .GetDeviceRemovedReason()
            .unwrap_or_else(|e| panic!("D3D12 DeviceRemoved in space4_tight_slots_gbv: {e:?}"));
    }

    let read_u32 = |rb: &ID3D12Resource| -> u32 {
        unsafe {
            let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            rb.Map(0, Some(&range), Some(&mut ptr)).unwrap();
            let v = *ptr.cast::<u32>();
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            rb.Unmap(0, Some(&empty));
            v
        }
    };
    let (p1_0, p1_1, p2_0, p2_1) = (read_u32(&rb_p1_0), read_u32(&rb_p1_1), read_u32(&rb_0), read_u32(&rb_1));
    println!("space4 readbacks: p1=({p1_0:#x}, {p1_1:#x}) p2=({p2_0}, {p2_1}) fence={}", unsafe { fence.GetCompletedValue() });
    assert_eq!(p1_0, 0x11223344, "space4 UAV-only table_base=first-32 u0");
    assert_eq!(p1_1, 0x55667788, "space4 UAV-only table_base=first-32 u1");
    assert_eq!(p2_0, 123, "space4 mixed t0(100) + t2(23) == 123");
    assert_eq!(p2_1, 100 ^ 23, "space4 mixed t0(100) ^ t2(23)");
    let (_, bad) = drain_info_queue(&device, "space4_tight_slots_gbv");
    assert_eq!(bad, 0, "space4 tight slots + batched CopyDescriptors must produce 0 GBV warnings/errors");
    println!("GB202 SPACE4 TIGHT-SLOT + CPU-COPY GBV TEST PASSED: 0 ERRORS, 0 GBV WARNINGS!");
}


#[test]
#[ignore = "requires a native GB202 D3D12 adapter (validates PS space4 64-SRV + PS_S2 canonical root + CPU-copy under GBV)"]
fn gb202_ps_space4_tight_slots_and_cpu_copy_gbv_clean() {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::core::s;

    let (device, debug_on, gbv_on, route) = blackwell_agility_gbv_device();
    println!("ps_space4 GB202 route={route} debug={debug_on} gbv={gbv_on}");
    if std::env::var("LARP_REQUIRE_GBV").ok().as_deref() == Some("1") {
        assert!(debug_on && gbv_on, "D3D12 Debug Layer + GBV required by LARP_REQUIRE_GBV=1");
    }

    // Build the exact canonical VertexS23 graphics root signature (37 DW: 4 PS_S2 promo CBVs + 1-DW PS space4 table).
    let kind = crate::pipeline::gfx_canon::GfxCanonKind::VertexS23;
    let (params, _ranges) = crate::pipeline::gfx_canon::desc(kind, crate::pipeline::host::RootDataStatic::Off);
    assert_eq!(
        crate::pipeline::host::root_signature_dwords(&params),
        crate::pipeline::gfx_canon::VS_S23_DWORDS
    );
    let ps_space4_param = kind.ps_static_views_param().expect("VertexS23 exposes PS space4 table");
    let ps_promo_base = kind.ps_promo_base();
    let samplers = crate::pipeline::gfx_canon::shared_samplers(false);
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    let mut rs_blob: Option<ID3DBlob> = None;
    let mut rs_err: Option<ID3DBlob> = None;
    let rs_res = unsafe { D3D12SerializeVersionedRootSignature(&rs_desc, &mut rs_blob, Some(&mut rs_err)) };
    if let Err(e) = rs_res {
        let msg = rs_err
            .map(|b| unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    b.GetBufferPointer().cast::<u8>(),
                    b.GetBufferSize(),
                ))
                .into_owned()
            })
            .unwrap_or_default();
        panic!("VertexS23 root serialize failed: {e:?}: {msg}");
    }
    let rs_blob = rs_blob.unwrap();
    let root: ID3D12RootSignature = unsafe {
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize()),
        )
    }
    .unwrap();

    let compile = |src: &str, target: windows::core::PCSTR| -> ID3DBlob {
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        let r = unsafe {
            D3DCompile(
                src.as_ptr().cast(),
                src.len(),
                None,
                None,
                None,
                s!("main"),
                target,
                0,
                0,
                &mut code,
                Some(&mut err),
            )
        };
        if let Err(e) = r {
            let msg = err
                .map(|b| unsafe {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        b.GetBufferPointer().cast::<u8>(),
                        b.GetBufferSize(),
                    ))
                    .into_owned()
                })
                .unwrap_or_default();
            panic!("shader compile failed: {e:?}: {msg}");
        }
        code.unwrap()
    };

    let vs_code = compile(
        r#"
        float4 main(uint vid : SV_VertexID) : SV_Position {
            float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
            return float4(p, 0.0, 1.0);
        }
        "#,
        s!("vs_5_1"),
    );

    // Build a real Pixel Shader reading 48 SRVs in space4 (t0..t47, exercising t32..t47 beyond CS 32-SRV cap!)
    // plus all 4 PS_S2 promoted root CBVs (b0..b3, space2). Slot t13 is intentionally bound to a null SRV (0).
    let mut ps_src = String::new();
    for reg in 0..4u32 {
        ps_src.push_str(&format!("cbuffer Cb{reg} : register(b{reg}, space2) {{ uint c{reg}; }};\n"));
    }
    for reg in 0..48u32 {
        ps_src.push_str(&format!("ByteAddressBuffer s{reg} : register(t{reg}, space4);\n"));
    }
    ps_src.push_str("uint main() : SV_Target0 {\n    uint acc = c0 + c1 + c2 + c3;\n");
    for reg in 0..48u32 {
        ps_src.push_str(&format!("    acc += s{reg}.Load(0);\n"));
    }
    ps_src.push_str("    return acc;\n}\n");
    let ps_code = compile(&ps_src, s!("ps_5_1"));

    let mut rt_blend = D3D12_RENDER_TARGET_BLEND_DESC::default();
    rt_blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { vs_code.GetBufferPointer() },
            BytecodeLength: unsafe { vs_code.GetBufferSize() },
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { ps_code.GetBufferPointer() },
            BytecodeLength: unsafe { ps_code.GetBufferSize() },
        },
        BlendState: D3D12_BLEND_DESC {
            AlphaToCoverageEnable: false.into(),
            IndependentBlendEnable: false.into(),
            RenderTarget: [rt_blend; 8],
        },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: false.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC::default(),
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    pso_desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
    let pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(&pso_desc) }.unwrap();

    // Heaps: CPU-only staging heap (64 slots) + shader-visible CBV/SRV/UAV heap (256 slots, 80-slot tail room) + RTV heap.
    let cbv_srv_kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let step = unsafe { device.GetDescriptorHandleIncrementSize(cbv_srv_kind) } as usize;
    let cpu_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: cbv_srv_kind,
                NumDescriptors: 64,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let sv_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: cbv_srv_kind,
                NumDescriptors: 256,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let rtv_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap()
    };
    let cpu_start = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr };
    let sv_cpu_start = unsafe { sv_heap.GetCPUDescriptorHandleForHeapStart().ptr };
    let sv_gpu_start = unsafe { sv_heap.GetGPUDescriptorHandleForHeapStart().ptr };
    let rtv_handle = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
    let cpu_at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + i as usize * step };
    let sv_cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sv_cpu_start + i as usize * step };
    let sv_gpu = |i: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: sv_gpu_start + i as u64 * step as u64 };

    // Create 4 PS_S2 CBVs (values 1000, 2000, 3000, 4000) and 48 SRV source buffers (t13 is null SRV = 0).
    let cb_buf = create_buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 4 * 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    unsafe {
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        cb_buf.Map(0, None, Some(&mut p)).unwrap();
        for i in 0..4usize {
            *p.cast::<u8>().add(i * 256).cast::<u32>() = ((i + 1) * 1000) as u32;
        }
        cb_buf.Unmap(0, None);
    }
    let cb_va = unsafe { cb_buf.GetGPUVirtualAddress() };

    let srv_buf = create_buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 48 * 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut expected: u32 = 1000 + 2000 + 3000 + 4000;
    unsafe {
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        srv_buf.Map(0, None, Some(&mut p)).unwrap();
        for i in 0..48u32 {
            let val = (i + 1) * 7;
            *p.cast::<u8>().add(i as usize * 16).cast::<u32>() = val;
            if i != 13 {
                expected += val;
            }
        }
        srv_buf.Unmap(0, None);
    }

    // Populate CPU-only staging descriptors (t13 = null raw SRV) and batched-copy tight 48 slots into sv_heap[80..128].
    for i in 0..48u32 {
        let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: if i == 13 { 0 } else { i as u64 * 4 },
                    NumElements: 4,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        unsafe {
            if i == 13 {
                device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw_srv), cpu_at(i));
            } else {
                device.CreateShaderResourceView(&srv_buf, Some(&raw_srv), cpu_at(i));
            }
        }
    }
    // Tight 48-slot table at table_base = 80 (80 + 80 = 160 <= 256 declared bounds!).
    let table_base = 80u32;
    let dsts: [D3D12_CPU_DESCRIPTOR_HANDLE; 48] = std::array::from_fn(|i| sv_cpu(table_base + i as u32));
    let srcs: [D3D12_CPU_DESCRIPTOR_HANDLE; 48] = std::array::from_fn(|i| cpu_at(i as u32));
    unsafe {
        device.CopyDescriptors(48, dsts.as_ptr(), None, 48, srcs.as_ptr(), None, cbv_srv_kind);
    }

    // 4x4 R32_UINT render target + 256B readback buffer.
    let mut rt: Option<ID3D12Resource> = None;
    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    unsafe {
        device
            .CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut rt)
            .unwrap();
    }
    let rt = rt.unwrap();
    unsafe { device.CreateRenderTargetView(&rt, None, rtv_handle) };
    let rb = create_buffer(&device, D3D12_HEAP_TYPE_READBACK, 1024, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    let queue: ID3D12CommandQueue = unsafe {
        device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap()
    };
    let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap() };
    let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap() };
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };

    let transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(res) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    };

    let sampler_heap: ID3D12DescriptorHeap = unsafe {
        device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
    };

    unsafe {
        list.SetDescriptorHeaps(&[Some(sv_heap.clone()), Some(sampler_heap.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pso);
        for i in 0..4u32 {
            list.SetGraphicsRootConstantBufferView(ps_promo_base + i, cb_va + u64::from(i) * 256);
        }
        list.SetGraphicsRootDescriptorTable(ps_space4_param, sv_gpu(table_base));
        list.OMSetRenderTargets(1, Some(&rtv_handle), false, None);
        let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 4.0, Height: 4.0, MinDepth: 0.0, MaxDepth: 1.0 };
        let sc = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 4, bottom: 4 };
        list.RSSetViewports(&[vp]);
        list.RSSetScissorRects(&[sc]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);

        list.ResourceBarrier(&[transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_UINT,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rt),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        list.Close().unwrap();

        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let ev = windows::Win32::System::Threading::CreateEventA(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, ev).unwrap();
        windows::Win32::System::Threading::WaitForSingleObject(ev, 10_000);
        let _ = windows::Win32::Foundation::CloseHandle(ev);
        device
            .GetDeviceRemovedReason()
            .unwrap_or_else(|e| panic!("D3D12 DeviceRemoved in ps_space4_tight_slots_gbv: {e:?}"));
    }

    let got = unsafe {
        let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 256 };
        rb.Map(0, Some(&range), Some(&mut ptr)).unwrap();
        let v = *ptr.cast::<u32>();
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        rb.Unmap(0, Some(&empty));
        v
    };
    let _ = DXGI_FORMAT_UNKNOWN;
    println!("ps_space4 readback: got={got} expected={expected} fence={}", unsafe { fence.GetCompletedValue() });
    assert_eq!(got, expected, "PS space4 48-SRV (with null t13) + 4 PS_S2 CBVs must sum bit-exact");
    let (_, bad) = drain_info_queue(&device, "ps_space4_tight_slots_gbv");
    assert_eq!(bad, 0, "PS space4 tight slots + PS_S2 + batched CopyDescriptors must produce 0 GBV warnings/errors");
    println!("GB202 PS SPACE4 TIGHT-SLOT + PS_S2 + CPU-COPY GBV TEST PASSED: 0 ERRORS, 0 GBV WARNINGS!");
}
